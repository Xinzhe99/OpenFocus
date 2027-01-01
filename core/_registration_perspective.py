"""Perspective warp execution, stage validation, and alignment plan application."""
from dataclasses import asdict, dataclass
import gc
import json
import math

import cv2
import numpy as np


def _perspective_source_file(frame, should_cancel, *, sha256=None):
    """Build a file-backed SourceFingerprint without decoding full-resolution pixels."""
    from core.openfocus_alignment import (
        SourceFingerprint, _file_digest, _source_context, _source_file_identity,
    )
    path, page, stamp = _source_file_identity(frame)
    if sha256 is None:
        from core import frame_resolution_cache
        from core._alignment_fingerprint import _unrepaired
        sha256 = frame_resolution_cache.file_digest(_unrepaired(frame), lambda: _file_digest(path, should_cancel))
    source = SourceFingerprint(tuple(frame.shape), np.dtype(frame.dtype).str, sha256,
                               path, page, stamp, _source_context(frame), digest_kind='file')
    source.validate_file()
    return source


def _perspective_source(frame, image, should_cancel):
    from core.openfocus_alignment import (
        SourceFingerprint, _pixel_digest, _source_context, _source_file_identity,
    )
    path, page, stamp = _source_file_identity(frame)
    source = SourceFingerprint(tuple(image.shape), image.dtype.str,
                               _pixel_digest(image, should_cancel, source=frame),
                               path, page, stamp, _source_context(frame))
    source.validate_file()
    return source


def _merge_cancel_callbacks(primary, secondary):
    if primary is None:
        return secondary
    if secondary is None or secondary is primary:
        return primary
    return lambda: bool(primary() or secondary())


def _perspective_near_lanczos_boundary(inverse, x, y, width, height, sx0, sy0, min_denom, should_cancel):
    from core import _alignment_kernels
    from core import registration as _reg

    x1, y1 = x + width, y + height
    magnitude = np.abs(inverse) @ (x1 - 1, y1 - 1, 1)
    eps = 64 * np.finfo(np.float64).eps
    denom = min_denom - eps * magnitude[2]
    if denom <= 0:
        return True
    numerator = max(magnitude[0] + sx0 * magnitude[2], magnitude[1] + sy0 * magnitude[2])
    bins = float(cv2.INTER_TAB_SIZE)
    tolerance = bins * eps * numerator / denom * (1 + magnitude[2] / denom)
    if not math.isfinite(tolerance) or tolerance >= 0.25:
        return True

    if (inverse[2, 0] == inverse[2, 1] == inverse[0, 1] == inverse[1, 0] == 0
            and inverse[0, 0] == inverse[1, 1] == inverse[2, 2]):
        x, y, x1, y1 = 0, 0, 1, 1
    elif _alignment_kernels.available():
        for start in range(y, y1, 128):
            _reg._check_cancel(should_cancel)
            if _alignment_kernels.perspective_has_rounding_edge(
                    inverse, x, x1, start, min(start + 128, y1), bins, tolerance):
                return True
        return False

    from core.resource_policy import require_memory
    require_memory(6 * (x1 - x) * np.dtype(np.float64).itemsize)
    xs = np.arange(x, x1, dtype=np.float64)
    ax, ay, aw = inverse[:, 0, None] * xs
    for row in range(y, y1):
        _reg._check_cancel(should_cancel)
        shift = inverse[:, 1] * row + inverse[:, 2]
        scale = bins / (aw + shift[2])
        for values, offset in ((ax, shift[0]), (ay, shift[1])):
            coords = (values + offset) * scale
            if np.any(np.abs(coords - np.floor(coords) - 0.5) <= tolerance):
                return True
    return False


def _slice_crop_channels(arr, y, x, height, width, channels):
    cropped = arr[y:y + height, x:x + width] if (y is not None and x is not None) else arr
    if channels is not None and cropped.ndim == 3 and cropped.shape[2] != channels:
        cropped = cropped[:, :, :channels]
    return cropped


@dataclass(frozen=True)
class PerspectiveWarp:
    source: object
    matrix: tuple
    matrix_dtype: str
    dsize: tuple
    should_cancel: object = None
    method: str = ''
    interpolation: str = 'lanczos'

    def _is_integer_crop(self, src_shape, src_dtype):
        a, b, tx, c, d, ty, p, q, r = self.matrix
        width, height = self.dsize
        return (
            a == d == r == 1 and b == c == p == q == 0
            and src_dtype in (np.uint8, np.uint16)
            and (len(src_shape) == 2 or (len(src_shape) == 3 and 1 <= src_shape[2] <= 4))
            and max(src_shape[0], src_shape[1], width, height) < 32767
            and 0 <= -tx <= src_shape[1] - width
            and 0 <= -ty <= src_shape[0] - height
            and int(tx) == tx and int(ty) == ty
        )

    def _integer_crop_pixels(self, image, top, left, width, height, *,
                             channels=None, destination=None, cancel_fn=None):
        from core import registration as _reg
        from core.openfocus_alignment import _copy_bgr_rev_crop, _is_bgr_rev

        crop = image[top:top + height, left:left + width]
        if crop.shape[2:] == (1,):
            crop = crop[:, :, 0]
        if channels is not None and crop.ndim == 3:
            crop = crop[:, :, :channels]
        if destination is not None:
            for start in range(0, height, 128):
                _reg._check_cancel(cancel_fn)
                destination[start:start + 128] = crop[start:start + 128]
            return destination
        return _copy_bgr_rev_crop(crop, _is_bgr_rev(image), cancel_fn, workers=_reg._warp_thread_budget())

    def _run_cv_warp(self, src, M, dsize, flags, threads, *, destination=None, should_cancel=None):
        from core import _lanczos_warp
        from core import registration as _reg
        warped = _lanczos_warp.warp(src, M, dsize, flags, threads=threads,
                                    destination=destination, should_cancel=should_cancel)
        if warped is not None:
            return warped
        out_f16 = src.dtype == np.float16
        cv_src = src.astype(np.float32) if out_f16 else src
        args = ((cv_src, M, dsize)
                if (destination is None or (out_f16 and destination.dtype == np.float16))
                else (cv_src, M, dsize, destination))
        if threads <= 1:
            warped = cv2.warpPerspective(*args, flags=flags, borderMode=cv2.BORDER_CONSTANT)
        else:
            with _reg._warp_threads_lock:
                previous = cv2.getNumThreads()
                cv2.setNumThreads(threads)
                try:
                    warped = cv2.warpPerspective(*args, flags=flags, borderMode=cv2.BORDER_CONSTANT)
                finally:
                    cv2.setNumThreads(0 if previous == 1 else previous)
        if out_f16:
            if destination is not None and destination.dtype == np.float16:
                destination[...] = warped.astype(np.float16)
                return destination
            return warped.astype(np.float16)
        return warped

    def _apply_to_image(self, image, *, should_cancel=None, destination=None):
        from core import _alignment_kernels as _native_kernels
        from core import registration as _reg
        from core.openfocus_alignment import _is_bgr_rev, _swap_bgr_inplace

        cancel_fn = self.should_cancel if should_cancel is None else should_cancel
        _reg._check_cancel(cancel_fn)
        width, height = self.dsize
        if self._is_integer_crop(image.shape, image.dtype):
            _, _, tx, _, _, ty, _, _, _ = self.matrix
            return self._integer_crop_pixels(
                image, -int(ty), -int(tx), width, height, destination=destination, cancel_fn=cancel_fn,
            )
        matrix = np.asarray(self.matrix, dtype=self.matrix_dtype).reshape(3, 3)
        backend = _reg._deferred_ecc_gpu.get()
        if backend is not None and self.interpolation == 'lanczos' and image.dtype != np.float16:
            bgr_rev = _is_bgr_rev(image)
            extra = {'destination': destination} if destination is not None else {}
            result = backend.warp(image[..., ::-1] if bgr_rev else image, matrix, self.dsize,
                                  cancel_fn, bgr_rev=bgr_rev, method=self.method, **extra)
            _reg._check_cancel(cancel_fn)
            if result is not None:
                return result
        bgr_rev = _is_bgr_rev(image) and _native_kernels.available()
        threads = _reg._warp_thread_budget()
        warped = self._run_cv_warp(
            image[..., ::-1] if bgr_rev else image, matrix, self.dsize,
            _reg.interpolation_flag(self.interpolation), threads,
            destination=destination, should_cancel=cancel_fn,
        )
        _reg._check_cancel(cancel_fn)
        if bgr_rev:
            warped = _swap_bgr_inplace(warped, cancel_fn, workers=threads)
        if backend is not None:
            backend.note_cpu_warp(self.method)
        return warped

    def __call__(self, image):
        from core import registration as _reg
        with _reg.measure_deferred_alignment():
            self.source.validate_pixels(image, self.should_cancel)
            return self._apply_to_image(image)

    def call_with_source(self, source_frame, image, *, should_cancel=None):
        """Validate against the original source descriptor before applying the warp."""
        from core import registration as _reg
        cancel_fn = _merge_cancel_callbacks(self.should_cancel, should_cancel)
        with _reg.measure_deferred_alignment():
            self.source.validate_pixels(image, cancel_fn, source=source_frame)
            return self._apply_to_image(image, should_cancel=cancel_fn)

    def _call_mapped_jpeg(self, source_frame, image, *, should_cancel=None):
        """Warp packed BGR pixels into an owned mapping with bounded CPU workspace."""
        from core import registration as _reg
        from core.frame_storage import create_frame, frame_region
        from core.resource_policy import ResourceLimitError, require_memory

        cancel_fn = _merge_cancel_callbacks(self.should_cancel, should_cancel)
        with _reg.measure_deferred_alignment():
            integer_crop = self._is_integer_crop(image.shape, image.dtype)
            required = 128 * 1024 + (0 if integer_crop else _perspective_cpu_tile_bytes(self.dsize))
            try:
                require_memory(required)
            except ResourceLimitError:
                from core.source_frames import SOURCE_CACHE
                SOURCE_CACHE.clear()
                gc.collect()
                require_memory(required)
            with frame_region(image) as pixels:
                self.source.validate_pixels(pixels, cancel_fn, source=source_frame)
                output = create_frame(_perspective_output_shape(image.shape, self.dsize), image.dtype)
                with frame_region(output, write=True, writeback=True) as destination:
                    _reg._check_cancel(cancel_fn)
                    warped = self._apply_to_image(pixels, should_cancel=cancel_fn, destination=destination)
                    if warped is not destination:
                        np.copyto(destination, warped)
            _reg._check_cancel(cancel_fn)
            return output

    def _full_warp_crop(self, image, x, y, width, height, channels, should_cancel):
        from core import _alignment_kernels
        from core import registration as _reg
        from core.openfocus_alignment import _is_bgr_rev
        from core.resource_policy import require_memory

        src_channels = image.shape[2] if image.ndim == 3 else 1
        packed = (0 if image.flags.c_contiguous or (_is_bgr_rev(image) and _alignment_kernels.available())
                  else image.nbytes)
        require_memory(
            math.prod(self.dsize) * src_channels * image.dtype.itemsize
            + max(packed, width * height * (channels or src_channels) * image.dtype.itemsize),
        )
        _reg._check_cancel(should_cancel)
        full = self._apply_to_image(image, should_cancel=should_cancel)
        _reg._check_cancel(should_cancel)
        if full.shape[:2] == (height, width) and (channels is None or full.ndim == 2):
            return full
        return _slice_crop_channels(full, y, x, height, width, channels).copy(order='C')

    def warp_region(self, source_or_image, x, y, width, height, *, channels=None, should_cancel=None):
        """Compute one destination rectangle bit-identical to full warp[y:y+h, x:x+w]."""
        from core import registration as _reg
        from core.source_frames import is_direct_rgb_tiff, resolve_frame

        cancel_fn = _merge_cancel_callbacks(self.should_cancel, should_cancel)
        _reg._check_cancel(cancel_fn)
        dsize_w, dsize_h = self.dsize
        if x < 0 or y < 0 or width < 0 or height < 0 or x + width > dsize_w or y + height > dsize_h:
            raise ValueError('Requested region does not fit the frame')
        direct_tiff = is_direct_rgb_tiff(source_or_image)
        image = None if direct_tiff else (
            source_or_image if isinstance(source_or_image, np.ndarray)
            else resolve_frame(source_or_image, should_cancel=cancel_fn)
        )
        with _reg.measure_deferred_alignment():
            return self._warp_region_resolved(
                source_or_image, image, direct_tiff, x, y, width, height,
                channels=channels, cancel_fn=cancel_fn,
            )

    def _warp_region_resolved(self, source_or_image, image, direct_tiff, x, y, width, height, *,
                              channels=None, cancel_fn=None):
        from core import _alignment_kernels as _native_kernels
        from core import registration as _reg
        from core.openfocus_alignment import (
            _is_bgr_rev, _swap_bgr_inplace, _validate_direct_rgb_source, _with_direct_tiff_view,
        )
        from core.resource_policy import require_memory
        from core.source_frames import _read_direct_rgb_tiff_region, resolve_frame

        if direct_tiff:
            _validate_direct_rgb_source(self.source, source_or_image, cancel_fn)
        else:
            src_obj = None if isinstance(source_or_image, np.ndarray) else source_or_image
            self.source.validate_pixels(image, cancel_fn, source=src_obj)

        src_shape = tuple(source_or_image.shape)
        src_dtype = np.dtype(source_or_image.dtype)
        drop_singleton = len(src_shape) == 3 and src_shape[2] == 1
        out_ch = None if (len(src_shape) == 2 or drop_singleton) else (
            channels if channels is not None else src_shape[2])
        out_shape = (height, width) if out_ch is None else (height, width, out_ch)
        if width == 0 or height == 0:
            return np.empty(out_shape, dtype=src_dtype)

        if self._is_integer_crop(src_shape, src_dtype):
            _, _, tx, _, _, ty, _, _, _ = self.matrix
            left, top = -int(tx) + x, -int(ty) + y
            if direct_tiff:
                return _read_direct_rgb_tiff_region(
                    source_or_image, left, top, width, height,
                    channels=channels if not drop_singleton else None, should_cancel=cancel_fn,
                )
            require_memory(math.prod(out_shape) * src_dtype.itemsize)
            return self._integer_crop_pixels(
                image, top, left, width, height, channels=channels, cancel_fn=cancel_fn,
            )

        M64 = np.asarray(self.matrix, dtype=self.matrix_dtype).astype(np.float64).reshape(3, 3)
        ok, M_inv = cv2.invert(M64)
        corners = np.array([
            [float(x), float(y), 1.0], [float(x + width - 1), float(y), 1.0],
            [float(x + width - 1), float(y + height - 1), 1.0], [float(x), float(y + height - 1), 1.0],
        ], dtype=np.float64).T
        sc = (M_inv @ corners) if ok else None
        unsafe = not ok or not np.all(np.isfinite(sc)) or np.any(sc[2] <= 1e-6) or max(src_shape[:2]) >= 32767
        if not unsafe:
            sx, sy = sc[0] / sc[2], sc[1] / sc[2]
            unsafe = max(np.max(np.abs(sx)), np.max(np.abs(sy))) >= 32760
        if unsafe:
            if direct_tiff:
                image = resolve_frame(source_or_image, should_cancel=cancel_fn)
            return self._full_warp_crop(image, x, y, width, height, channels, cancel_fn)

        halo = 8
        sx0 = max(0, int(math.floor(float(np.min(sx)))) - halo)
        sy0 = max(0, int(math.floor(float(np.min(sy)))) - halo)
        sx1 = min(src_shape[1], int(math.ceil(float(np.max(sx)))) + halo + 1)
        sy1 = min(src_shape[0], int(math.ceil(float(np.max(sy)))) + halo + 1)
        if sx0 >= sx1 or sy0 >= sy1:
            require_memory(math.prod(out_shape) * src_dtype.itemsize)
            return np.zeros(out_shape, dtype=src_dtype)

        backend = _reg._deferred_ecc_gpu.get()
        if backend is not None and self.interpolation == 'lanczos' and src_dtype != np.float16:
            if direct_tiff:
                warped = _with_direct_tiff_view(
                    source_or_image, src_shape, src_dtype,
                    lambda rgb: backend.warp(rgb, M64, self.dsize, cancel_fn, bgr_rev=True,
                                             region=(x, y, width, height), method=self.method),
                )
            else:
                bgr_rev = _is_bgr_rev(image)
                warped = backend.warp(image[..., ::-1] if bgr_rev else image, M64, self.dsize,
                                      cancel_fn, bgr_rev=bgr_rev, region=(x, y, width, height), method=self.method)
            if warped is not None:
                if channels is not None and warped.ndim == 3 and warped.shape[2] != channels:
                    return np.array(warped[:, :, :channels], copy=True, order='C')
                return warped

        if _perspective_near_lanczos_boundary(
                M_inv, x, y, width, height, sx0, sy0, float(np.min(sc[2])), cancel_fn):
            if direct_tiff:
                image = resolve_frame(source_or_image, should_cancel=cancel_fn)
            return self._full_warp_crop(image, x, y, width, height, channels, cancel_fn)

        T_shift = np.array([[1.0, 0.0, float(x)], [0.0, 1.0, float(y)], [0.0, 0.0, 1.0]], dtype=np.float64)
        T_src = np.array([[1.0, 0.0, float(-sx0)], [0.0, 1.0, float(-sy0)], [0.0, 0.0, 1.0]], dtype=np.float64)
        M_sub_inv = T_src @ (M_inv @ T_shift)

        threads = _reg._warp_thread_budget()
        flags = _reg.interpolation_flag(self.interpolation) | cv2.WARP_INVERSE_MAP
        src_ch = src_shape[2] if len(src_shape) == 3 else 1
        out_bytes = height * width * src_ch * src_dtype.itemsize
        have_native = _native_kernels.available()
        if direct_tiff:
            sub_bytes = (sy1 - sy0) * (sx1 - sx0) * src_ch * src_dtype.itemsize
            require_memory(out_bytes + (0 if have_native else sub_bytes))
            warped = _with_direct_tiff_view(
                source_or_image, src_shape, src_dtype,
                lambda rgb: self._run_cv_warp(
                    rgb[sy0:sy1, sx0:sx1] if have_native else np.ascontiguousarray(rgb[sy0:sy1, sx0:sx1, ::-1]),
                    M_sub_inv, (width, height), flags, threads,
                ),
            )
            bgr_rev = have_native
        else:
            bgr_rev = _is_bgr_rev(image) and have_native
            require_memory(out_bytes)
            warped = self._run_cv_warp(
                (image[..., ::-1] if bgr_rev else image)[sy0:sy1, sx0:sx1],
                M_sub_inv, (width, height), flags, threads,
            )
        if bgr_rev:
            warped = _swap_bgr_inplace(warped, cancel_fn, workers=threads)

        if backend is not None:
            backend.note_cpu_warp(self.method)
        if channels is not None and warped.ndim == 3 and warped.shape[2] != channels:
            return np.array(warped[:, :, :channels], copy=True, order='C')
        return warped


_ORIGINAL_PERSPECTIVE_CALL = PerspectiveWarp.__call__


def _perspective_output_shape(shape, dsize):
    channels = () if shape[2:] == (1,) else shape[2:]
    return (dsize[1], dsize[0]) + channels


def _perspective_cpu_tile_bytes(dsize):
    width, height = dsize
    return min(height, (width * height + 65535) // 65536) * 16 * 1024


def _perspective_scratch_bytes(frame, warp, shape):
    from core.source_frames import SourceFrame

    if (type(frame) is not SourceFrame or frame._rgb_tiff_offset is not None
            or not (frame._jpeg_components or frame.raw_sensor_shape)
            or frame.scale != 1.0 or frame.transforms):
        return None
    output = math.prod(shape) * frame.dtype.itemsize
    hash_bytes = 128 * 1024
    if warp._is_integer_crop(frame.shape, frame.dtype):
        return output + hash_bytes
    from core._perspective_gpu import _MAX_SIDE, _MAX_WORKSPACE_BYTES, _MIN_PIXELS
    width, height = warp.dsize
    band_bytes = (min(frame.nbytes, _MAX_WORKSPACE_BYTES)
                  if width * height >= _MIN_PIXELS and max(width, height, *frame.shape[:2]) <= _MAX_SIDE else 0)
    return output + hash_bytes + max(_perspective_cpu_tile_bytes(warp.dsize), band_bytes)


@dataclass(frozen=True)
class PerspectiveStage:
    method: str
    sources: tuple
    matrices: tuple
    matrix_dtypes: tuple
    bounds: tuple
    dsize: tuple
    interpolation: str = 'lanczos'

    def __post_init__(self):
        from core import registration as _reg
        count = len(self.sources)
        if (self.method not in ('homography', 'ecc') or count < 2
                or not all(isinstance(v, tuple) for v in
                           (self.sources, self.matrices, self.matrix_dtypes, self.bounds, self.dsize))
                or len(self.matrices) != count or len(self.matrix_dtypes) != count
                or len(self.bounds) != 4 or len(self.dsize) != 2
                or any(type(v) is not int or v <= 0 for v in self.dsize)
                or any(type(v) is not int for v in self.bounds)
                or self.interpolation not in _reg._INTERPOLATION_FLAGS):
            raise ValueError('Invalid perspective stage geometry')
        top, bottom, left, right = self.bounds
        height, width = self.sources[0].shape[:2]
        if top < bottom and left < right:
            if not (0 <= top < bottom <= height and 0 <= left < right <= width
                    and self.dsize == (right - left, bottom - top)):
                raise ValueError('Invalid perspective crop')
        elif self.dsize != (width, height):
            raise ValueError('Invalid uncropped perspective size')
        for source, matrix, dtype in zip(self.sources, self.matrices, self.matrix_dtypes):
            if (not isinstance(matrix, tuple) or len(matrix) != 9
                    or np.dtype(dtype) not in (np.dtype('float32'), np.dtype('float64'))
                    or not np.all(np.isfinite(matrix))
                    or len(source.shape) not in (2, 3) or any(v <= 0 for v in source.shape)
                    or np.dtype(source.dtype).kind not in 'uf'
                    or len(source.sha256) != 64
                    or any(v not in '0123456789abcdef' for v in source.sha256)):
                raise ValueError('Invalid perspective transform or source')

    def validate_sources(self, sources, *, should_cancel=None):
        from core import registration as _reg
        from core.openfocus_alignment import _source_context, _source_file_identity
        from core.source_frames import ProcessedFrame
        if len(sources) != len(self.sources):
            raise ValueError('Perspective source count changed')
        for frame, source in zip(sources, self.sources):
            _reg._check_cancel(should_cancel)
            source.validate_file()
            if (tuple(frame.shape) != source.shape or np.dtype(frame.dtype).str != source.dtype
                    or _source_file_identity(frame) != (source.path, source.page, source.file_stamp)
                    or (not (isinstance(frame, ProcessedFrame) and isinstance(frame.processor, PerspectiveWarp))
                        and _source_context(frame) != source.context)):
                raise ValueError('Perspective source identity changed')
            if isinstance(frame, np.ndarray):
                source.validate_pixels(frame, should_cancel)

    def apply(self, images, *, defer_warps, should_cancel=None, workers=1):
        from core import registration as _reg
        from core.source_frames import process_frame, resolve_frame
        self.validate_sources(images, should_cancel=should_cancel)
        frames = []
        for image, source, matrix, dtype in zip(images, self.sources, self.matrices, self.matrix_dtypes):
            warp = PerspectiveWarp(source, matrix, dtype, self.dsize, should_cancel,
                                   method=self.method, interpolation=self.interpolation)
            shape = _perspective_output_shape(image.shape, self.dsize)
            frames.append(process_frame(image, warp, shape=shape, should_cancel=should_cancel,
                                        scratch_bytes=_perspective_scratch_bytes(image, warp, shape)))
        if defer_warps:
            return frames
        with _reg._bounded_registration_map(resolve_frame, frames, workers, should_cancel,
                                            stage='registration.warp') as results:
            return [_reg.store_frame(image) for image in results]


@dataclass(frozen=True)
class PerspectiveAlignmentPlan:
    """Ordered OpenCV resamplings; independent of the wide alignment plan schema."""
    stages: tuple
    parameters: str
    downscale_width: int

    def __post_init__(self):
        if (not isinstance(self.stages, tuple) or not self.stages
                or any(not isinstance(stage, PerspectiveStage) for stage in self.stages)
                or type(self.downscale_width) is not int or self.downscale_width <= 0
                or not isinstance(json.loads(self.parameters), dict)):
            raise ValueError('Invalid perspective alignment plan')
        for previous, current in zip(self.stages, self.stages[1:]):
            if len(previous.sources) != len(current.sources):
                raise ValueError('Perspective stage source count changed')
            for before, after in zip(previous.sources, current.sources):
                if (after.shape != _perspective_output_shape(before.shape, previous.dsize)
                        or before.dtype != after.dtype
                        or (before.path, before.page, before.file_stamp) !=
                           (after.path, after.page, after.file_stamp)):
                    raise ValueError('Perspective stage source chain changed')

    def validate_sources(self, sources, *, should_cancel=None):
        self.stages[0].validate_sources(sources, should_cancel=should_cancel)

    def to_dict(self):
        return {'version': 1, 'backend': 'opencv-perspective-v1', **asdict(self)}

    @classmethod
    def from_dict(cls, data):
        from core.openfocus_alignment import SourceFingerprint
        if data['version'] != 1 or data['backend'] != 'opencv-perspective-v1':
            raise ValueError('Unsupported perspective plan version')
        stages = tuple(
            PerspectiveStage(
                item['method'],
                tuple(SourceFingerprint.from_dict(s) for s in item['sources']),
                tuple(tuple(m) for m in item['matrices']),
                tuple(item['matrix_dtypes']),
                tuple(item['bounds']),
                tuple(item['dsize']),
                interpolation=item.get('interpolation', 'lanczos'),
            )
            for item in data['stages']
        )
        return cls(stages, data['parameters'], data['downscale_width'])


class _DescriptorSource:
    """Source identity backed only by descriptor metadata.

    Used when no consumer needs a content digest: the warps are applied from
    frames already resolved by this call, so no new pixel or file hash is owed.
    """
    __slots__ = ('shape', 'dtype', 'sha256', 'path', 'page', 'file_stamp', 'context', 'digest_kind')

    def __init__(self, frame):
        from core.openfocus_alignment import _source_context, _source_file_identity
        self.shape = tuple(frame.shape)
        self.dtype = np.dtype(frame.dtype).str
        self.sha256 = '0' * 64
        self.path, self.page, self.file_stamp = _source_file_identity(frame)
        self.context = _source_context(frame)
        self.digest_kind = 'descriptor'

    def validate_file(self):
        pass

    def validate_direct_source(self, source_frame, should_cancel=None):
        return False

    def validate_pixels(self, image, should_cancel=None, *, source=None):
        from core import registration as _reg
        _reg._check_cancel(should_cancel)
        if tuple(image.shape) != self.shape or np.dtype(image.dtype).str != self.dtype:
            raise ValueError('Alignment source shape or dtype changed')


def _apply_perspective_warps(images, matrices, crop, dsize, workers,
                             should_cancel, defer_warps, *, method, sources,
                             bounds, plan_callback=None, interpolation='lanczos'):
    """Keep every stage's resampling, matrix precision and crop."""
    final = tuple(crop @ matrix if crop is not None else matrix.copy() for matrix in matrices)
    if any(source is None for source in sources):
        sources = tuple(_DescriptorSource(frame) if source is None else source
                        for frame, source in zip(images, sources))
    stage = PerspectiveStage(
        method, tuple(sources),
        tuple(tuple(float(v) for v in matrix.flat) for matrix in final),
        tuple(matrix.dtype.str for matrix in final),
        tuple(int(v) for v in bounds), dsize, interpolation=interpolation,
    )
    if plan_callback is not None:
        plan_callback(stage)
    return stage.apply(images, defer_warps=defer_warps, should_cancel=should_cancel, workers=workers)


def apply_alignment_plan(sources, plan, *, defer_warps=False, should_cancel=None):
    """Apply a validated cached or fresh plan, preserving original source order."""
    from core import registration as _reg
    if isinstance(plan, PerspectiveAlignmentPlan):
        result = sources
        for stage in plan.stages:
            result = stage.apply(result, defer_warps=True, should_cancel=should_cancel)
            _reg._record_grouped_crop(*stage.bounds)
        if defer_warps:
            return result
        from core.source_frames import resolve_frame
        return [_reg.store_frame(resolve_frame(frame, should_cancel=should_cancel)) for frame in result]
    from functools import partial
    from core.openfocus_alignment import (
        _ORIGINAL_APPLY_ALIGNMENT, alignment_resolution_bytes, apply_alignment, apply_alignment_region,
    )
    from core.source_frames import resolve_frame

    plan.validate_sources(sources, should_cancel=should_cancel)
    for transform in plan.transforms:
        _reg._check_cancel(should_cancel)
        _reg._report_openfocus_transform(transform, plan.reference_index)
    h, w = sources[0].shape[:2]
    left, top, right, bottom = 0, 0, w, h
    if getattr(plan, 'auto_crop', True):
        bounds = [t.valid_bounds for t in plan.transforms]
        left, top = max(b[0] for b in bounds), max(b[1] for b in bounds)
        right, bottom = min(b[2] for b in bounds), min(b[3] for b in bounds)
        if top >= bottom or left >= right:
            raise ValueError('Registration transforms have no common valid crop')
    _reg._record_grouped_crop(top, bottom, left, right)
    plan_interp = getattr(plan, 'interpolation', None)
    use_direct_region = apply_alignment is _ORIGINAL_APPLY_ALIGNMENT
    result = []
    for source, transform in zip(sources, plan.transforms):
        _reg._check_cancel(should_cancel)
        kw = {'interpolation': plan_interp} if plan_interp is not None else {}
        processor = partial(apply_alignment, transform=transform, should_cancel=should_cancel, **kw)
        if defer_warps:
            from core.source_frames import crop_frame, process_frame
            aligned = process_frame(source, processor, should_cancel=should_cancel,
                                    scratch_bytes=alignment_resolution_bytes(source))
            if (left, top, right, bottom) != (0, 0, source.shape[1], source.shape[0]):
                aligned = crop_frame(aligned, left, top, right - left, bottom - top,
                                     should_cancel=should_cancel, store_source=False)
        elif use_direct_region:
            aligned = _reg.store_frame(apply_alignment_region(
                source, transform, left, top, right - left, bottom - top,
                should_cancel=should_cancel, interpolation=plan_interp,
            ))
        else:
            aligned = _reg.store_frame(processor(resolve_frame(source, should_cancel=should_cancel))[top:bottom, left:right])
        result.append(aligned)
    _reg._check_cancel(should_cancel)
    return result
