"""
图像序列配准统一接口

提供三种配准方法的统一调用接口:
1. Homography (单应性对齐)
2. ECC (ECC对齐)
3. Both (组合配准: Homography + ECC)
"""
from constants import RESOURCE_PREFERENCE_DEFAULT
import concurrent.futures  # noqa: F401
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
import json
import math
import os
import threading
import time
from typing import List, Optional, Union

import cv2
import numpy as np

from core.frame_storage import store_frame
from core.registration_errors import RejectedAlignmentFrame
from core.render_device import RenderDevice
from utils.logging_setup import get_logger, log_action, log_operation
from utils.performance_profile import current as _profile
from utils.sorting import natural_sort_key as _image_sort_key

logger = get_logger(__name__)

_ORIGINAL_FIND_TRANSFORM_ECC = cv2.findTransformECC
_ORIGINAL_SIFT_CREATE = getattr(cv2, 'SIFT_create', None)
_ecc_native_lock = threading.Lock()
_ecc_native_solver = None
_ecc_native_loaded = False
_IMAGE_EXTENSIONS = frozenset({'.jpg', '.jpeg', '.jpe', '.jfif', '.png', '.bmp', '.tif', '.tiff', '.webp'})


def _load_ecc_native():
    """Load the native CPU homography ECC solver once, falling back cleanly if unavailable."""
    global _ecc_native_solver, _ecc_native_loaded
    if _ecc_native_loaded:
        return _ecc_native_solver
    with _ecc_native_lock:
        if not _ecc_native_loaded:
            try:
                from core._ecc_native import find_transform_ecc_homography
                _ecc_native_solver = find_transform_ecc_homography
            except Exception:
                _ecc_native_solver = None
            _ecc_native_loaded = True
    return _ecc_native_solver


grouped_crop_offsets = ContextVar('grouped_crop_offsets', default=None)
alignment_report = ContextVar('alignment_report', default=None)

_warp_threads_lock = threading.RLock()
_deferred_warp_threads = ContextVar('deferred_warp_threads', default=None)
_deferred_ecc_gpu = ContextVar('deferred_ecc_gpu', default=None)

_deferred_alignment_timers_lock = threading.Lock()
_deferred_alignment_timers = []
_deferred_alignment_tls = threading.local()


class DeferredAlignmentTimer:
    """Measure wall-clock time spent inside deferred alignment warps."""

    def __init__(self):
        self._lock = threading.Lock()
        self._active = 0
        self._started = 0.0
        self._elapsed = 0.0
        self._warps = 0

    def _enter(self):
        with self._lock:
            if self._active == 0:
                self._started = time.monotonic()
            self._active += 1
            self._warps += 1

    def _exit(self):
        with self._lock:
            self._active -= 1
            if self._active == 0:
                self._elapsed += max(0.0, time.monotonic() - self._started)

    def add_elapsed(self, seconds: float) -> None:
        dt = float(seconds)
        if dt > 0.0:
            with self._lock:
                self._elapsed += dt

    def record_warp(self) -> None:
        with self._lock:
            self._warps += 1

    @property
    def elapsed(self) -> float:
        with self._lock:
            if self._active > 0:
                return self._elapsed + max(0.0, time.monotonic() - self._started)
            return self._elapsed

    @property
    def warps(self) -> int:
        with self._lock:
            return self._warps


@contextmanager
def deferred_alignment_timer():
    """Observe wall-clock time spent applying deferred alignment transforms."""
    timer = DeferredAlignmentTimer()
    with _deferred_alignment_timers_lock:
        _deferred_alignment_timers.append(timer)
    try:
        yield timer
    finally:
        with _deferred_alignment_timers_lock:
            try:
                _deferred_alignment_timers.remove(timer)
            except ValueError:
                pass


@contextmanager
def measure_deferred_alignment():
    """Attribute this block's wall-clock span to all active alignment timers."""
    producer_state = getattr(_deferred_alignment_tls, "producer", None)
    if producer_state is not None:
        if _deferred_alignment_timers:
            with _deferred_alignment_timers_lock:
                timers = tuple(_deferred_alignment_timers)
            for timer in timers:
                timer.record_warp()
        if producer_state["depth"] == 0:
            producer_state["started"] = time.monotonic()
        producer_state["depth"] += 1
        try:
            yield
        finally:
            producer_state["depth"] -= 1
            if producer_state["depth"] == 0:
                producer_state["warp_seconds"] += max(0.0, time.monotonic() - producer_state["started"])
        return
    if not _deferred_alignment_timers:
        yield
        return
    with _deferred_alignment_timers_lock:
        timers = tuple(_deferred_alignment_timers)
    if not timers:
        yield
        return
    for timer in timers:
        timer._enter()
    try:
        yield
    finally:
        for timer in timers:
            timer._exit()


class DeferredAlignmentPipeline:
    """Measure unoverlapped consumer wait attributable to pipelined producer warps."""

    def __init__(self):
        self._lock = threading.Lock()
        self._producer_total = 0.0
        self._producer_warp = 0.0
        self._wait_seconds = 0.0

    def wrap_producer(self, fn):
        """Wrap a producer callable so warp time is separated from consumer fusion."""

        def wrapped(*args, **kwargs):
            prev = getattr(_deferred_alignment_tls, "producer", None)
            state = {"depth": 0, "started": 0.0, "warp_seconds": 0.0}
            _deferred_alignment_tls.producer = state
            started = time.monotonic()
            try:
                return fn(*args, **kwargs)
            finally:
                task_dt = max(0.0, time.monotonic() - started)
                warp_dt = max(0.0, min(task_dt, state["warp_seconds"]))
                if prev is None:
                    if hasattr(_deferred_alignment_tls, "producer"):
                        del _deferred_alignment_tls.producer
                else:
                    _deferred_alignment_tls.producer = prev
                with self._lock:
                    self._producer_total += task_dt
                    self._producer_warp += warp_dt

        return wrapped

    @contextmanager
    def wait_scope(self):
        """Measure blocking consumer wait while waiting on producer futures."""
        started = time.monotonic()
        try:
            yield
        finally:
            dt = max(0.0, time.monotonic() - started)
            if dt > 0.0:
                with self._lock:
                    self._wait_seconds += dt

    def flush_to_active_timers(self) -> float:
        """Attribute unoverlapped warp share to all active alignment timers."""
        with self._lock:
            total, warp, wait_s = self._producer_total, self._producer_warp, self._wait_seconds
        if total <= 0.0 or warp <= 0.0 or wait_s <= 0.0:
            return 0.0
        attributed = wait_s * min(1.0, warp / total)
        if not _deferred_alignment_timers:
            return attributed
        with _deferred_alignment_timers_lock:
            timers = tuple(_deferred_alignment_timers)
        for timer in timers:
            timer.add_elapsed(attributed)
        return attributed


@contextmanager
def deferred_alignment_pipeline():
    """Scope concurrent producer-consumer deferred alignment attribution."""
    pipeline = DeferredAlignmentPipeline()
    try:
        yield pipeline
    finally:
        pipeline.flush_to_active_timers()


@contextmanager
def deferred_warp_threads(threads):
    token = _deferred_warp_threads.set(threads)
    try:
        yield
    finally:
        _deferred_warp_threads.reset(token)


@contextmanager
def deferred_ecc_warp_accelerator(enabled):
    """Share one admitted OpenCL workspace across a prepared stack."""
    backend = None
    if enabled:
        from core._perspective_gpu import ExactPerspectiveGpu
        backend = ExactPerspectiveGpu()
    token = _deferred_ecc_gpu.set(backend)
    try:
        yield backend
    finally:
        _deferred_ecc_gpu.reset(token)
        if backend is not None:
            backend.close()


def carry_warp_accelerator(function):
    """Run ``function`` on a pool thread with the submitting thread's warp accelerator."""
    backend = _deferred_ecc_gpu.get()
    if backend is None:
        return function

    def carried(*args, **kwargs):
        token = _deferred_ecc_gpu.set(backend)
        try:
            return function(*args, **kwargs)
        finally:
            _deferred_ecc_gpu.reset(token)

    return carried


def exchange_opencv_threads(threads):
    with _warp_threads_lock:
        previous = cv2.getNumThreads()
        cv2.setNumThreads(threads)
        return previous


@contextmanager
def _serial_ecc_native_threads():
    from threadpoolctl import threadpool_limits

    previous = exchange_opencv_threads(0)
    try:
        with threadpool_limits(limits=1, user_api='blas'):
            yield
    finally:
        exchange_opencv_threads(0 if previous == 1 else previous)


_BOUNDED_PARALLEL_BACKENDS = ('TBB', 'ONETBB', 'OPENMP', 'PTHREADS', 'CONCURRENCY', 'MS-CONCURRENCY')
_BOUNDED_PARALLEL_PLUGINS = ('TBB', 'ONETBB', 'OPENMP')


def _bounded_backend_name(name):
    return isinstance(name, str) and bool(name.strip()) and name.strip().split()[0].upper() in _BOUNDED_PARALLEL_BACKENDS


def _active_backend_bounds_threads():
    """True when OpenCV's active parallel backend caps a call's workers."""
    current = getattr(cv2, 'currentParallelFramework', None)
    if current is not None:
        return _bounded_backend_name(current())
    for variable in ('OPENCV_PARALLEL_BACKEND', 'OPENCV_PARALLEL_PRIORITY_LIST'):
        for name in os.environ.get(variable, '').replace(';', ',').split(','):
            if name.strip() and name.strip().upper() not in _BOUNDED_PARALLEL_PLUGINS:
                return False
    for line in cv2.getBuildInformation().splitlines():
        label, _, value = line.partition(':')
        if label.strip() == 'Parallel framework':
            return _bounded_backend_name(value)
    return False


def _warp_thread_budget():
    """Threads lent to a warp on this thread; one outside a lending scope."""
    try:
        threads = _deferred_warp_threads.get()
        threads = threads() if callable(threads) else threads
        if threads is None:
            return 1
        threads = max(1, int(threads))
        return 1 if (threads == 1 or not _active_backend_bounds_threads()) else threads
    except Exception:
        logger.debug("Warp thread budget lookup failed; lending no threads", exc_info=True)
        return 1


def _report_alignment(frame_index, method, status, **details):
    report = alignment_report.get()
    if report is not None:
        details = {key: value.tolist() if isinstance(value, np.ndarray) else value
                   for key, value in details.items()}
        report.append({'frame_index': frame_index, 'method': method, 'status': status, **details})


def _report_reference(method, index=0):
    _report_alignment(index, method, 'reference', transform=np.eye(3).tolist())


def _record_grouped_crop(top, bottom, left, right):
    offsets = grouped_crop_offsets.get()
    if offsets is not None:
        if top >= bottom or left >= right:
            raise ValueError('Registration has no common valid region; disable grouping or use better aligned inputs')
        offsets.append((left, top, right, bottom))


def _compute_valid_region_from_transforms(H_matrices, img_shape, margin=2):
    """通过变换矩阵计算所有图像的公共有效区域"""
    h, w = img_shape
    if grouped_crop_offsets.get() is not None:
        if min(h, w) <= 8:
            raise ValueError('Grouped registration requires images larger than 8 pixels in each dimension')
        corners = np.array([[4, w - 4, w - 4, 4], [4, 4, h - 4, h - 4], [1, 1, 1, 1]], dtype=np.float64)
        left, top, right, bottom = 0.0, 0.0, float(w), float(h)
        for matrix in H_matrices:
            transformed = np.asarray(matrix, dtype=np.float64) @ corners
            denom = transformed[2]
            if (not np.all(np.isfinite(transformed)) or np.any(np.abs(denom) < 1e-10)
                    or not (np.all(denom > 0) or np.all(denom < 0))):
                raise ValueError('Grouped registration cannot safely crop this projective transform; disable grouping')
            x, y = transformed[:2] / denom
            if not (x[0] < x[1] and x[3] < x[2] and y[0] < y[3] and y[1] < y[2]):
                raise ValueError('Grouped registration cannot safely crop this rotated or projective transform; disable grouping')
            left, right = max(left, x[0], x[3]), min(right, x[1], x[2])
            top, bottom = max(top, y[0], y[1]), min(bottom, y[2], y[3])
        return int(np.ceil(top)), int(np.floor(bottom)), int(np.ceil(left)), int(np.floor(right))

    corners = np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]], dtype=np.float32).T
    top, bottom, left, right = 0.0, float(h), 0.0, float(w)
    for H in H_matrices:
        if H is None:
            continue
        transformed = H @ corners
        w_coords = np.where(np.abs(transformed[2:3, :]) < 1e-10, 1e-10, transformed[2:3, :])
        xy = transformed[:2, :] / w_coords
        x_coords, y_coords = xy[0, :], xy[1, :]
        left = max(left, max(0, max(x_coords[0], x_coords[3])))
        right = min(right, min(w, min(x_coords[1], x_coords[2])))
        top = max(top, max(0, max(y_coords[0], y_coords[1])))
        bottom = min(bottom, min(h, min(y_coords[2], y_coords[3])))
    return (
        int(np.ceil(top + margin)), int(np.floor(bottom - margin)),
        int(np.ceil(left + margin)), int(np.floor(right - margin)),
    )


_INTERPOLATION_FLAGS = {
    'lanczos': cv2.INTER_LANCZOS4,
    'cubic': cv2.INTER_CUBIC,
    'linear': cv2.INTER_LINEAR,
}


def interpolation_flag(interpolation: str) -> int:
    """Resolve OpenFocus interpolation name to the corresponding OpenCV flag."""
    key = 'lanczos' if interpolation is None else str(interpolation).lower()
    if key not in _INTERPOLATION_FLAGS:
        raise ValueError(f"Unsupported interpolation: {interpolation!r} (expected 'lanczos', 'cubic', or 'linear')")
    return _INTERPOLATION_FLAGS[key]


def normalize_alignment_roi(alignment_roi, img_shape):
    """Validate and clamp an (x, y, w, h) alignment detection area to source dimensions."""
    if alignment_roi is None:
        return None
    if len(alignment_roi) != 4:
        raise ValueError('alignment_roi must be a 4-tuple (x, y, w, h)')
    from utils.validators import intersect_roi
    h, w = int(img_shape[0]), int(img_shape[1])
    rx, ry, rw, rh = (int(round(float(v))) for v in alignment_roi)
    area = intersect_roi(rx, ry, rw, rh, w, h)
    if area is None or area[2] < 8 or area[3] < 8:
        raise ValueError('alignment_roi must be at least 8x8 pixels within the source image')
    return area


def conjugate_roi_matrix(matrix, rx: int, ry: int):
    """Translate a 3x3 transform estimated in ROI coordinates back to full-frame coordinates."""
    m64 = np.asarray(matrix, dtype=np.float64)
    is_affine = m64.shape == (2, 3)
    if is_affine:
        m64 = np.vstack([m64, np.array([[0.0, 0.0, 1.0]], dtype=np.float64)])
    t_pos = np.array([[1.0, 0.0, float(rx)], [0.0, 1.0, float(ry)], [0.0, 0.0, 1.0]], dtype=np.float64)
    t_neg = np.array([[1.0, 0.0, float(-rx)], [0.0, 1.0, float(-ry)], [0.0, 0.0, 1.0]], dtype=np.float64)
    full = t_pos @ m64 @ t_neg
    if abs(full[2, 2]) > 1e-12:
        full = full / full[2, 2]
    out = full[:2, :] if is_affine else full
    return out.astype(np.asarray(matrix).dtype, copy=False)


def validate_transform_bounds(
    matrix, img_shape, *, max_shift_x_ratio=None, max_shift_y_ratio=None,
    max_rotation_deg=None, max_scale_change=None, center=None,
):
    """Return a failure reason string if a 3x3 transform violates geometric bounds, else None."""
    if (max_shift_x_ratio is None and max_shift_y_ratio is None
            and max_rotation_deg is None and max_scale_change is None):
        return None
    h, w = float(img_shape[0]), float(img_shape[1])
    cx, cy = (w / 2.0, h / 2.0) if center is None else (float(center[0]), float(center[1]))
    m = np.asarray(matrix, dtype=np.float64).reshape(3, 3)
    if not np.all(np.isfinite(m)) or abs(m[2, 2]) < 1e-12:
        return 'motion outside limits'
    m = m / m[2, 2]
    p = m @ np.array([cx, cy, 1.0], dtype=np.float64)
    if not np.all(np.isfinite(p)) or p[2] <= 1e-6:
        return 'motion outside limits'
    px, py = p[0] / p[2], p[1] / p[2]
    inv_w = 1.0 / p[2]
    jac = np.array([
        [(m[0, 0] - px * m[2, 0]) * inv_w, (m[0, 1] - px * m[2, 1]) * inv_w],
        [(m[1, 0] - py * m[2, 0]) * inv_w, (m[1, 1] - py * m[2, 1]) * inv_w],
    ], dtype=np.float64)
    if not np.all(np.isfinite(jac)) or np.linalg.det(jac) <= 1e-6:
        return 'motion outside limits'

    for delta, ratio, span, msg in (
        (px - cx, max_shift_x_ratio, w, 'horizontal shift outside limits'),
        (py - cy, max_shift_y_ratio, h, 'vertical shift outside limits'),
    ):
        if ratio is not None:
            r = float(ratio)
            if abs(delta) > span * r + (0.25 if r == 0.0 else 1e-4):
                return msg

    u, s, vt = np.linalg.svd(jac)
    rot_mat = u @ vt
    if np.linalg.det(rot_mat) < 0:
        u[:, -1] *= -1
        rot_mat = u @ vt
    rot_deg = abs(math.degrees(math.atan2(rot_mat[1, 0], rot_mat[0, 0])))
    scale_change = max(abs(float(s[0]) - 1.0), abs(float(s[1]) - 1.0))

    if max_rotation_deg is not None:
        rlim = float(max_rotation_deg)
        if rot_deg > rlim + (0.05 if rlim == 0.0 else 1e-4):
            return 'rotation outside limits'
    if max_scale_change is not None:
        slim = float(max_scale_change)
        if scale_change > slim + (0.002 if slim == 0.0 else 1e-4):
            return 'scale change outside limits'
    return None


def _registration_gray(image, *, is_rgb=False):
    if image.ndim == 2:
        return image
    if image.shape[2] == 1:
        return image[:, :, 0]
    from core.openfocus_alignment import _is_bgr_rev
    if _is_bgr_rev(image):
        image = image[..., ::-1]
        is_rgb = True
    if image.dtype in (np.float16, np.float64):
        image = image.astype(np.float32)
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY if is_rgb else cv2.COLOR_BGR2GRAY)


def _list_image_paths(directory):
    return sorted(
        (os.path.join(directory, name) for name in os.listdir(directory)
         if os.path.splitext(name)[1].lower() in _IMAGE_EXTENSIONS),
        key=_image_sort_key,
    )


def _worker_count(thread_count):
    try:
        return max(1, int(thread_count))
    except (TypeError, ValueError):
        return min(8, os.cpu_count() or 1)


def raw_worker_limit():
    """Most RAW photos unpacked for alignment at once, each on a core of its own. Memory may allow fewer."""
    return max(4, os.cpu_count() or 1)


def _cap_raw_workers(images, max_workers, downscale_width, roi, *, is_luma):
    from core.raw_proxy import estimate_raw_proxy_decode_bytes, is_raw_proxy_candidate
    has_raw = any(
        getattr(img, 'raw_sensor_shape', ()) or is_raw_proxy_candidate(img)
        or (is_luma and getattr(img, 'linear_metadata', None) is not None)
        for img in images
    )
    workers = min(raw_worker_limit(), max_workers) if has_raw else max_workers
    if workers > 1 and has_raw:
        from core import resource_policy
        snap = resource_policy.probe_memory()
        if snap.ram_known:
            ceiling = resource_policy.ram_ceiling(snap)
            per_worker = max(
                (estimate_raw_proxy_decode_bytes(img, downscale_width if roi is None else None, is_luma=is_luma)
                 for img in images if is_raw_proxy_candidate(img)),
                default=0,
            )
            if not is_luma:
                per_worker = max(per_worker, max(
                    _sift_bytes(img.shape if roi is None else (roi[3], roi[2]), downscale_width) for img in images))
            if per_worker > 0:
                workers = max(1, min(workers, int(ceiling // per_worker)))
    return workers


def _crop_proxy_roi(proxy, roi, w_orig, h_orig):
    rx, ry, rw, rh = roi
    sx, sy = proxy.shape[1] / float(w_orig), proxy.shape[0] / float(h_orig)
    px0 = max(0, min(proxy.shape[1] - 1, int(round(rx * sx))))
    py0 = max(0, min(proxy.shape[0] - 1, int(round(ry * sy))))
    px1 = min(proxy.shape[1], max(px0 + 1, int(round((rx + rw) * sx))))
    py1 = min(proxy.shape[0], max(py0 + 1, int(round((ry + rh) * sy))))
    return np.ascontiguousarray(proxy[py0:py1, px0:px1])


def _resolve_with_identity(source, should_cancel, *, large_stack, area_gpu=None,
                           clamp_threads=False, need_pixels=True, want_identity=True,
                           compute_digest=True):
    from core._alignment_fingerprint import _build_descriptor_source_fingerprint, _unrepaired
    from core.openfocus_alignment import _can_use_file_digest
    from core.source_frames import (
        resolve_frame, source_area_resizer, without_source_cache_growth,
        without_storing_resolved_frames,
    )

    identity = None
    if want_identity:
        # Without its pixels, a repaired photo is known by the file and the repair, which the context names.
        photo = source if need_pixels else _unrepaired(source)
        if _can_use_file_digest(photo) or (photo is not source and not compute_digest):
            identity = (
                _perspective_source_file(source, should_cancel)
                if compute_digest else _build_descriptor_source_fingerprint(source)
            )
        if identity is not None and not need_pixels:
            return None, identity
    cache_scope = without_source_cache_growth() if large_stack else nullcontext()
    store_scope = without_storing_resolved_frames() if large_stack else nullcontext()
    resize_scope = source_area_resizer(area_gpu) if area_gpu is not None else nullcontext()
    thread_scope = deferred_warp_threads(1) if clamp_threads else nullcontext()
    with cache_scope, store_scope, resize_scope, thread_scope:
        pixels = resolve_frame(source, should_cancel=should_cancel)
    if want_identity and identity is None:
        identity = _perspective_source(source, pixels, should_cancel)
    return (pixels if need_pixels else None), identity


def _resolve_crop_geometry(H_matrices, img_shape, auto_crop):
    h_orig, w_orig = img_shape
    if auto_crop:
        top, bottom, left, right = _compute_valid_region_from_transforms(H_matrices, (h_orig, w_orig))
        _record_grouped_crop(top, bottom, left, right)
        if top < bottom and left < right:
            target_w, target_h = right - left, bottom - top
            offset_x, offset_y, do_crop = -left, -top, True
        else:
            logger.warning("Invalid crop region, skipping crop.")
            target_w, target_h, offset_x, offset_y, do_crop = w_orig, h_orig, 0, 0, False
    else:
        top, bottom, left, right = 0, h_orig, 0, w_orig
        _record_grouped_crop(top, bottom, left, right)
        target_w, target_h, offset_x, offset_y, do_crop = w_orig, h_orig, 0, 0, False
    T_crop = np.array([[1, 0, offset_x], [0, 1, offset_y], [0, 0, 1]], dtype=np.float32)
    return (top, bottom, left, right), (target_w, target_h), T_crop, do_crop


def _warp_device_label(warp):
    if warp is not None and warp.gpu_warps:
        return RenderDevice.from_opencl(warp.device_name, cpu_shared=bool(warp.cpu_warps)).display_name
    return RenderDevice().display_name


def _warp_and_save_perspective(
    images, H_matrices, bounds, dsize, T_crop, do_crop, max_workers, should_cancel,
    defer_warps, method, source_identities, plan_callback, interpolation,
    accelerate_warp, output_path, img_filenames,
):
    with deferred_ecc_warp_accelerator(accelerate_warp and interpolation == 'lanczos' and
                                       (not defer_warps or output_path)) as warp:
        aligned_images = _apply_perspective_warps(
            images, H_matrices, T_crop if do_crop else None, dsize, max_workers, should_cancel,
            defer_warps, method=method, sources=source_identities, bounds=bounds,
            plan_callback=plan_callback, interpolation=interpolation,
        )
        _save_registration(aligned_images, output_path, img_filenames, should_cancel)
    return aligned_images, warp, _warp_device_label(warp)



class RegistrationCancelled(Exception):
    """Raised when a render cancellation flag fires mid-registration."""


def _check_cancel(should_cancel):
    if should_cancel is not None and should_cancel():
        raise RegistrationCancelled()



from core._alignment_fingerprint import (  # noqa: E402,F401
    _JpegEccPreparation, _decode_jpeg_ecc, _plan_jpeg_ecc,
)


class ImageRegistration:
    """图像序列配准统一接口类"""

    _UNSET_STAGE_ROI = object()

    def __init__(self, method='homography', downscale_width=None,
                 max_shift_ratio=None, brightness_reference='first',
                 use_gpu=False, parameters=None, *, defer_warps=False, accelerate_ecc=True,
                 alignment_roi=None, max_shift_x_ratio=None, max_shift_y_ratio=None,
                 max_rotation_deg=None, max_scale_change=None, auto_crop=None,
                 interpolation=None, recover_ecc=False, compute_digest=True):
        from core.algorithms import alignment_steps, registration_parameter_specs, resolve_registration_parameters

        self.method = method
        self.steps = alignment_steps(method)
        spec_keys = {item.key for item in registration_parameter_specs(method)}
        raw_params = dict(parameters) if parameters is not None else {}

        self.alignment_roi = alignment_roi
        self.max_shift_x_ratio = max_shift_x_ratio
        self.max_shift_y_ratio = max_shift_y_ratio
        self._explicit_auto_crop = None if auto_crop is None else bool(auto_crop)
        self.auto_crop = True if auto_crop is None else bool(auto_crop)
        self.openfocus_interpolation = interpolation

        if 'alignment_roi' in raw_params and 'alignment_roi' not in spec_keys:
            extra_roi = raw_params.pop('alignment_roi')
            if self.alignment_roi is None:
                self.alignment_roi = extra_roi
        if 'rotation' in spec_keys and 'max_rotation_deg' in raw_params:
            raw_params.setdefault('rotation', float(raw_params.pop('max_rotation_deg')))
        if 'magnification' in spec_keys and 'max_scale_change' in raw_params:
            raw_params.setdefault('magnification', float(raw_params.pop('max_scale_change')) * 100.0)

        values = resolve_registration_parameters(method, raw_params)
        if max_shift_ratio is not None:
            for key in ('max_shift_x_ratio', 'max_shift_y_ratio'):
                if key in spec_keys:
                    values[key] = max_shift_ratio
        for key, val in (
            ('max_shift_x_ratio', max_shift_x_ratio),
            ('max_shift_y_ratio', max_shift_y_ratio),
            ('auto_crop', None if auto_crop is None else bool(auto_crop)),
            ('interpolation', interpolation),
        ):
            if val is not None and key in spec_keys:
                values[key] = val
        if max_rotation_deg is not None:
            for key in ('max_rotation_deg', 'rotation'):
                if key in spec_keys:
                    values[key] = max_rotation_deg
                    break
        if max_scale_change is not None:
            if 'max_scale_change' in spec_keys:
                values['max_scale_change'] = max_scale_change
            elif 'magnification' in spec_keys:
                values['magnification'] = float(max_scale_change) * 100.0

        self.parameters = resolve_registration_parameters(method, values)
        if auto_crop is None and 'auto_crop' in self.parameters:
            self.auto_crop = bool(self.parameters['auto_crop'])
        if self.openfocus_interpolation is not None:
            interpolation_flag(self.openfocus_interpolation)
        self._downscale_width_explicit = downscale_width is not None
        self.downscale_width = int(downscale_width) if downscale_width is not None else 1024
        self.brightness_reference = brightness_reference if brightness_reference in ('first', 'last') else 'first'
        self.use_gpu = bool(use_gpu)
        self.accelerate_ecc = bool(accelerate_ecc)
        self.defer_warps = bool(defer_warps)
        self.compute_digest = bool(compute_digest)
        self.ecc_recovery_report = [] if recover_ecc else None
        self.alignment_plan = None
        self._perspective_stages = []
        self._dispatch = []
        self._active_stage_roi = self._UNSET_STAGE_ROI

    @property
    def dispatch(self):
        return tuple(self._dispatch)

    def _record_dispatch(self, method, **devices):
        from core.render_context import RegistrationDispatch
        self._dispatch.append(RegistrationDispatch(method, **devices))

    def process(self, input_source: Union[str, List[np.ndarray]],
                output_path: Optional[str] = None, thread_count: int = 4,
                should_cancel=None, resource_preference=RESOURCE_PREFERENCE_DEFAULT,
                progress_callback=None) -> List[np.ndarray]:
        """执行图像配准"""
        from core.algorithms import get_registration, resolve_runner
        from core.frame_storage import estimate_registration_space, scratch_directory, select_scratch
        from core.image_loader import UnsupportedTransparency, _has_transparency, admit_image_decode, decode_image
        from core.resource_policy import Workload, heavy_job, plan_execution, registration_working_set
        from core.source_frames import (
            SOURCE_CACHE, frame_resolution_bytes, materialize_frames, process_frame,
            resolve_frame, scan_source, scratch_source_headers, select_frame_scratch,
        )

        with heavy_job(should_cancel), scratch_directory():
            _check_cancel(should_cancel)
            SOURCE_CACHE.adapt_to_memory()
            self.alignment_plan = None
            if self.ecc_recovery_report is not None:
                self.ecc_recovery_report.clear()
            self._perspective_stages = []
            self._dispatch.clear()
            if self.steps == ('openfocus',):
                sources = input_source if input_source is not None else []
                if not isinstance(sources, str) and not hasattr(sources, '__len__'):
                    sources = tuple(sources)
                return resolve_runner(get_registration('openfocus').runner)(
                    self, sources, thread_count=thread_count, should_cancel=should_cancel,
                    output_path=output_path, progress_callback=progress_callback, **self.parameters,
                )

            filenames = None
            deferred = self.defer_warps and not self.use_gpu
            if isinstance(input_source, str):
                paths = _list_image_paths(input_source)
                if deferred:
                    images = []
                    for path in paths:
                        _check_cancel(should_cancel)
                        for source in scan_source(path, header_only=True, page_index=-1, should_cancel=should_cancel):
                            if source.ndim == 3 and source.shape[2] == 4:
                                if _has_transparency(resolve_frame(source, should_cancel=should_cancel)):
                                    raise UnsupportedTransparency('Registration of transparent images is unsupported')
                                _check_cancel(should_cancel)
                                source = process_frame(source, lambda p: cv2.cvtColor(p, cv2.COLOR_BGRA2BGR),
                                                       shape=source.shape[:2] + (3,), should_cancel=should_cancel)
                            images.append(source)
                else:
                    headers = scratch_source_headers(paths, should_cancel)
                    if headers:
                        input_bytes = sum(f.nbytes for f in headers)
                        select_scratch(input_bytes, paths, preferred_size=(
                            input_bytes + estimate_registration_space(headers, len(self.steps))))
                    images = []
                    for path in paths:
                        _check_cancel(should_cancel)
                        admit_image_decode(path)
                        image = decode_image(path)
                        if image is None:
                            raise ValueError(f"Could not decode registration frame: {path}")
                        images.append(store_frame(image))
                filenames = [os.path.basename(p) for p in paths]
            else:
                from collections.abc import Sequence
                if deferred:
                    images = list(input_source) if input_source is not None else []
                else:
                    staging = (estimate_registration_space(input_source, len(self.steps))
                               if isinstance(input_source, Sequence) else 0)
                    images = (materialize_frames(input_source, should_cancel, preferred_staging_bytes=staging,
                                                 thread_count=thread_count, resource_preference=resource_preference)
                              if input_source is not None else [])
            if deferred and images and self.steps:
                select_frame_scratch(images, preferred_size=estimate_registration_space(images[:2], len(self.steps)),
                                     should_cancel=should_cancel)
            if images and 'openfocus' in self.steps and self.parameters['reference_frame'] > len(images):
                raise ValueError(f"OpenFocus reference frame {self.parameters['reference_frame']} is outside the stack of {len(images)} frames")

            for image in images or ():
                _check_cancel(should_cancel)
                if image.ndim == 3 and image.shape[2] == 4 and _has_transparency(resolve_frame(image, should_cancel=should_cancel)):
                    raise UnsupportedTransparency("Registration of transparent images is unsupported")

            if images is None or len(images) < 2:
                _check_cancel(should_cancel)
                if images:
                    for step in self.steps:
                        _report_reference(step)
                    _save_registration(images, output_path, filenames, should_cancel)
                return images if images is not None else []
            if not self.steps:
                _save_registration(images, output_path, filenames, should_cancel)
                return images

            workers = 1
            if not deferred or self.steps != ('ecc',):
                height, width = images[0].shape[:2]
                channels = images[0].shape[2] if images[0].ndim == 3 else 1
                if deferred and all(step in ('homography', 'ecc') for step in self.steps):
                    scale = min(1.0, self.downscale_width / float(max(1, width)))
                    feature_scratch = max(1, round(height * scale) * round(width * scale)) * 32 + 16 * 1024 * 1024
                    fixed = 0
                    per_worker = max(max(frame_resolution_bytes(img), img.nbytes) + feature_scratch for img in images)
                else:
                    fixed, per_worker = registration_working_set(
                        height, width, max(img.size * 16 + frame_resolution_bytes(img) for img in images),
                    )
                plan = plan_execution(Workload(
                    algorithm='registration', frames=len(images), height=height, width=width,
                    channels=channels, itemsize=images[0].dtype.itemsize, fixed_bytes=fixed,
                    per_worker_bytes=per_worker, outer_tasks=len(images), parallel_layer='outer',
                ), preference=resource_preference, user_threads=thread_count)
                workers = min(plan.workers, plan.max_in_flight)
                log_action('registration_plan', method=self.method, frames=len(images),
                           shape=images[0].shape, workers=workers, native_threads=plan.native_threads,
                           ram_budget=plan.ram_budget, vram_budget=plan.vram_budget, gpu_requested=self.use_gpu)

            result = images
            stage_roi = self.alignment_roi
            for step in self.steps:
                _check_cancel(should_cancel)
                spec = get_registration(step)
                if deferred and step not in ('homography', 'ecc', 'openfocus'):
                    result = materialize_frames(result, should_cancel, thread_count=thread_count,
                                                resource_preference=resource_preference)
                parameters = {item.key: self.parameters[item.key] for item in spec.parameters}
                self._active_stage_roi = stage_roi
                stage_input_shape = result[0].shape[:2]
                stage_count_before = len(self._perspective_stages)
                with log_operation('registration_stage', method=step, parameters=parameters,
                                   provider='OpenCV', estimation_device='CPU',
                                   frames=len(result), shape=result[0].shape) as operation, \
                        _profile().stage(f'step.{step}'):
                    try:
                        execution = {'thread_count': workers, 'should_cancel': should_cancel}
                        if step == 'ecc' and progress_callback is not None:
                            execution['progress_callback'] = progress_callback
                        if deferred and step == 'ecc':
                            budget = _plan_deferred_ecc(
                                result, self.downscale_width, self.accelerate_ecc,
                                resource_preference, thread_count, should_cancel, alignment_roi=stage_roi,
                            )
                            execution.update(thread_count=budget.workers, stage_budget=budget)
                        result = resolve_runner(spec.runner)(self, result, **execution, **parameters)
                        _check_cancel(should_cancel)
                    except RegistrationCancelled:
                        operation.cancel()
                        raise
                    finally:
                        self._active_stage_roi = self._UNSET_STAGE_ROI
                if stage_roi is not None and len(self._perspective_stages) > stage_count_before:
                    top_b, bottom_b, left_b, right_b = self._perspective_stages[-1].bounds
                    if top_b < bottom_b and left_b < right_b:
                        rx, ry, rw, rh = normalize_alignment_roi(stage_roi, stage_input_shape)
                        stage_h, stage_w = result[0].shape[:2]
                        nx, ny = max(0, rx - left_b), max(0, ry - top_b)
                        nw = min(stage_w, rx + rw - left_b) - nx
                        nh = min(stage_h, ry + rh - top_b) - ny
                        stage_roi = (nx, ny, nw, nh) if nw >= 8 and nh >= 8 else None

            if len(self._perspective_stages) == len(self.steps):
                self.alignment_plan = PerspectiveAlignmentPlan(
                    tuple(self._perspective_stages),
                    json.dumps(self.parameters, sort_keys=True, separators=(',', ':'), allow_nan=False),
                    self.downscale_width,
                )
            else:
                self.alignment_plan = None
            _save_registration(result, output_path, filenames, should_cancel)
            return result

    def _process_homography(self, input_source: Union[str, List[np.ndarray]],
                            output_path: Optional[str] = None, thread_count: int = 4,
                            should_cancel=None, failure_policy='continue',
                            max_shift_x_ratio=None, max_shift_y_ratio=None,
                            max_rotation_deg=None, max_scale_change=None,
                            auto_crop=True, interpolation='lanczos') -> List[np.ndarray]:
        roi = self.alignment_roi if self._active_stage_roi is self._UNSET_STAGE_ROI else self._active_stage_roi
        return _align_homography_impl(
            input_source, output_path, downscale_width=self.downscale_width,
            thread_count=thread_count, should_cancel=should_cancel, failure_policy=failure_policy,
            defer_warps=self.defer_warps and not self.use_gpu, plan_callback=self._perspective_stages.append,
            dispatch_callback=self._record_dispatch, accelerate_warp=self.accelerate_ecc,
            alignment_roi=roi, max_shift_x_ratio=max_shift_x_ratio, max_shift_y_ratio=max_shift_y_ratio,
            max_rotation_deg=max_rotation_deg, max_scale_change=max_scale_change,
            auto_crop=auto_crop, interpolation=interpolation,
        )

    def _process_ecc(self, input_source: Union[str, List[np.ndarray]],
                     output_path: Optional[str] = None, thread_count: int = 4,
                     should_cancel=None, failure_policy='continue', *, stage_budget=None,
                     progress_callback=None, max_shift_x_ratio=None, max_shift_y_ratio=None,
                     max_rotation_deg=None, max_scale_change=None,
                     auto_crop=True, interpolation='lanczos', iterations=50,
                     epsilon=1e-4) -> List[np.ndarray]:
        roi = self.alignment_roi if self._active_stage_roi is self._UNSET_STAGE_ROI else self._active_stage_roi
        # Narrow only the DEFAULT working width; an explicit request from the
        # caller is always honored.
        ecc_width = (800 if (not self._downscale_width_explicit
                             and self.downscale_width > 800) else self.downscale_width)
        try:
            with _serial_ecc_native_threads() if stage_budget is not None else nullcontext():
                return _align_ecc_impl(
                    input_source, output_path, downscale_width=ecc_width,
                    thread_count=thread_count, should_cancel=should_cancel, use_gpu=self.use_gpu,
                    failure_policy=failure_policy, defer_warps=self.defer_warps,
                    plan_callback=self._perspective_stages.append, accelerate_ecc=self.accelerate_ecc,
                    stage_budget=stage_budget, dispatch_callback=self._record_dispatch,
                    progress_callback=progress_callback, alignment_roi=roi,
                    max_shift_x_ratio=max_shift_x_ratio, max_shift_y_ratio=max_shift_y_ratio,
                    max_rotation_deg=max_rotation_deg, max_scale_change=max_scale_change,
                    auto_crop=auto_crop, interpolation=interpolation,
                    recovery_report=self.ecc_recovery_report, iterations=iterations, epsilon=epsilon,
                    compute_digest=self.compute_digest,
                )
        except RejectedAlignmentFrame as error:
            _report_alignment(error.frame_index, 'ecc', 'failed', reason=error.reason,
                              reference_index=error.frame_index - 1)
            raise

    def set_method(self, method):
        from core.algorithms import alignment_steps, resolve_registration_parameters
        steps = alignment_steps(method)
        parameters = resolve_registration_parameters(method)
        self.method = method
        self.steps = steps
        self.parameters = parameters

    def get_info(self) -> dict:
        return {'method': self.method}

    def __repr__(self) -> str:
        return f"ImageRegistration(method='{self.method}')"


def register_images(input_source: Union[str, List[np.ndarray]],
                    method: str = 'homography',
                    output_path: Optional[str] = None) -> List[np.ndarray]:
    """便捷函数:一次性完成图像配准"""
    return ImageRegistration(method=method).process(input_source, output_path=output_path)


from core._registration_ecc import (  # noqa: E402, F401
    _EccStageBudget, _align_ecc_impl, _can_relax_ecc_scale, _ecc_resize_geometry,
    _ecc_solve_bytes, _plan_deferred_ecc, _stabilisation_impl,
)
from core._registration_homography import (  # noqa: E402, F401
    _align_homography_impl, _align_openfocus_impl, _bounded_registration_map,
    _create_sift, _prepare_and_estimate_pairs, _report_openfocus_transform,
    _save_registration, _sift_bytes,
)
from core._registration_perspective import (  # noqa: E402, F401
    _ORIGINAL_PERSPECTIVE_CALL, PerspectiveAlignmentPlan, PerspectiveStage,
    PerspectiveWarp, _DescriptorSource, _apply_perspective_warps,
    _merge_cancel_callbacks, _perspective_cpu_tile_bytes, _perspective_near_lanczos_boundary,
    _perspective_output_shape, _perspective_scratch_bytes, _perspective_source,
    _perspective_source_file, _slice_crop_channels, apply_alignment_plan,
)
