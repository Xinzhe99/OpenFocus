"""
图像序列配准统一接口

提供三种配准方法的统一调用接口:
1. Homography (单应性对齐)
2. ECC (ECC对齐)
3. Both (组合配准: Homography + ECC)
"""

import argparse
import concurrent.futures
from collections import OrderedDict, deque
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import asdict, dataclass
import gc
import hashlib
import json
import math
import os
import sys
import threading
import time
from typing import List, Optional, Union

import cv2
import numpy as np

from core.frame_storage import capture_scratch, run_with_scratch, store_frame
from core.registration_errors import RejectedAlignmentFrame
from utils.logging_setup import get_logger, log_action, log_operation
from utils.performance_profile import current as _profile
from utils.sorting import natural_sort_key as _image_sort_key

logger = get_logger(__name__)

_ORIGINAL_FIND_TRANSFORM_ECC = cv2.findTransformECC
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


def _cap_raw_workers(images, max_workers, downscale_width, roi, *, is_luma):
    from core.raw_proxy import estimate_raw_proxy_decode_bytes, is_raw_proxy_candidate
    has_raw = any(
        getattr(img, 'raw_sensor_shape', ()) or is_raw_proxy_candidate(img)
        or (is_luma and getattr(img, 'linear_metadata', None) is not None)
        for img in images
    )
    workers = min(4, max_workers) if has_raw else max_workers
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
                           clamp_threads=False, need_pixels=True, want_identity=True):
    from core.openfocus_alignment import _can_use_file_digest
    from core.source_frames import resolve_frame, source_area_resizer, without_source_cache_growth

    identity = None
    if want_identity:
        identity = _perspective_source_file(source, should_cancel) if _can_use_file_digest(source) else None
        if identity is not None and not need_pixels:
            return None, identity
    cache_scope = without_source_cache_growth() if large_stack else nullcontext()
    resize_scope = source_area_resizer(area_gpu) if area_gpu is not None else nullcontext()
    thread_scope = deferred_warp_threads(1) if clamp_threads else nullcontext()
    with cache_scope, resize_scope, thread_scope:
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
        return ('CPU / ' if warp.cpu_warps else '') + warp.device_name
    return 'CPU'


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


def _align_homography_impl(
    input_source, output_path=None, img_filenames=None, downscale_width=1600,
    thread_count: int = 4, should_cancel=None, failure_policy='continue', *,
    defer_warps=False, plan_callback=None, dispatch_callback=None, accelerate_warp=True,
    alignment_roi=None, max_shift_x_ratio=None, max_shift_y_ratio=None,
    max_rotation_deg=None, max_scale_change=None, auto_crop=True, interpolation='lanczos',
):
    """商业级图像对齐算法优化版"""
    interpolation_flag(interpolation)
    images = input_source
    num_images = len(images)
    if num_images:
        _report_reference('homography')
    if num_images < 2:
        return images

    h_orig, w_orig = images[0].shape[:2]
    roi = normalize_alignment_roi(alignment_roi, (h_orig, w_orig))
    roi_center = (roi[0] + roi[2] / 2.0, roi[1] + roi[3] / 2.0) if roi is not None else None
    H_global = np.eye(3, dtype=np.float32)
    H_matrices = [np.eye(3, dtype=np.float32)]

    logger.info("Aligning %d images using Sequential Homography (Parallel Optimized)...", num_images)
    from core.frame_resolution_cache import within_retention_limit
    large_stack = not within_retention_limit(images)

    def get_features_task(source):
        from core.raw_proxy import decode_raw_rgb_proxy
        proxy_gray = None
        if roi is None or roi[2] > downscale_width:
            proxy_target_w = (downscale_width if roi is None
                              else max(1, int(round(w_orig * downscale_width / float(roi[2])))))
            if w_orig > proxy_target_w:
                proxy_rgb = decode_raw_rgb_proxy(source, proxy_target_w, dtype=np.uint8, should_cancel=should_cancel)
                if proxy_rgb is not None:
                    proxy_gray = _registration_gray(proxy_rgb)
                    del proxy_rgb
        if proxy_gray is not None:
            _, identity = _resolve_with_identity(
                source, should_cancel, large_stack=large_stack, clamp_threads=True, need_pixels=False,
            )
            if roi is not None:
                gray = _crop_proxy_roi(proxy_gray, roi, w_orig, h_orig)
                scale = gray.shape[1] / float(roi[2])
            else:
                gray = proxy_gray
                scale = proxy_gray.shape[1] / float(w_orig)
            kps, des = cv2.SIFT_create().detectAndCompute(gray, None)
            return kps, des, scale, identity

        img, identity = _resolve_with_identity(
            source, should_cancel, large_stack=large_stack, clamp_threads=True,
        )
        if roi is not None:
            rx, ry, rw, rh = roi
            img = img[ry:ry + rh, rx:rx + rw]
        if img.dtype == np.float16:
            img = img.astype(np.float32)
        w = img.shape[1]
        scale = downscale_width / float(w) if w > downscale_width else 1.0
        img_small = (cv2.resize(img, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
                     if scale < 1.0 else img)
        float_divisor = None
        if np.issubdtype(img_small.dtype, np.floating):
            maximum = float(np.max(img_small))
            float_divisor = maximum if maximum > 255.0 else (1.0 if maximum <= 1.0 else 255.0)
        gray = _registration_gray(img_small)
        del img_small
        if gray.dtype != np.uint8:
            divisor = 65535.0 if gray.dtype == np.uint16 else (float_divisor if float_divisor is not None else 1.0)
            gray = (gray.astype(np.float32) / divisor * 255.0).round().clip(0, 255).astype(np.uint8)
        kps, des = cv2.SIFT_create().detectAndCompute(gray, None)
        return kps, des, scale, identity

    max_workers = _worker_count(thread_count)
    knn_chunk_rows = 1536
    aborted = threading.Event()
    match_pool = concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) if max_workers > 1 else None

    def _filter_chunk_pairs(chunk, offset):
        kept = []
        for match_pair in chunk:
            if len(match_pair) == 2 and match_pair[0].distance < 0.70 * match_pair[1].distance:
                if offset:
                    match_pair[0].queryIdx += offset
                kept.append(match_pair)
        return kept

    def _match_chunk(query_slice, offset, train_des):
        if aborted.is_set() or (should_cancel is not None and should_cancel()):
            return ()
        return _filter_chunk_pairs(cv2.BFMatcher(cv2.NORM_L2).knnMatch(query_slice, train_des, k=2), offset)

    def match_descriptors(curr_des, train_des):
        _check_cancel(should_cancel)
        if aborted.is_set() or curr_des is None or train_des is None or len(curr_des) < 2 or len(train_des) < 2:
            return ()
        n_query = len(curr_des)
        if n_query * len(train_des) > 400_000_000:
            try:
                flann = cv2.FlannBasedMatcher({'algorithm': 1, 'trees': 4}, {'checks': 64}).knnMatch(curr_des, train_des, k=2)
                _check_cancel(should_cancel)
                return flann
            except cv2.error:
                _check_cancel(should_cancel)
                if aborted.is_set():
                    return ()
        if match_pool is None or n_query <= knn_chunk_rows:
            all_matches = []
            for start in range(0, n_query, knn_chunk_rows):
                _check_cancel(should_cancel)
                all_matches.extend(_match_chunk(curr_des[start:start + knn_chunk_rows], start, train_des))
            _check_cancel(should_cancel)
            return all_matches
        futures = []
        for start in range(0, n_query, knn_chunk_rows):
            if aborted.is_set():
                break
            _check_cancel(should_cancel)
            futures.append(match_pool.submit(_match_chunk, curr_des[start:start + knn_chunk_rows], start, train_des))
        all_matches = []
        try:
            for fut in futures:
                _check_cancel(should_cancel)
                while True:
                    try:
                        chunk = fut.result(timeout=0.05)
                        break
                    except concurrent.futures.TimeoutError:
                        _check_cancel(should_cancel)
                all_matches.extend(chunk)
            _check_cancel(should_cancel)
        except BaseException:
            aborted.set()
            for pending_fut in futures:
                pending_fut.cancel()
            raise
        return all_matches

    @contextmanager
    def _clamped_opencv_threads():
        if max_workers <= 1:
            yield
            return
        with _warp_threads_lock:
            previous = cv2.getNumThreads()
            serial = 1 if _active_backend_bounds_threads() else 0
            cv2.setNumThreads(serial)
            try:
                yield
            finally:
                cv2.setNumThreads(serial if previous == 1 else previous)

    def _reject_or_fallback(idx, last_index, reason, **extra):
        if failure_policy == 'fail':
            _report_alignment(idx, 'homography', 'failed', reason=reason, reference_index=last_index, **extra)
            raise RejectedAlignmentFrame('Homography', idx, reason)
        _report_alignment(idx, 'homography', 'fallback', reason=reason, reference_index=last_index,
                          transform=H_global, **extra)
        H_matrices.append(H_global.copy())

    feature_workers = _cap_raw_workers(images, max_workers, downscale_width, roi, is_luma=False)
    with _clamped_opencv_threads(), _bounded_registration_map(
            get_features_task, images, feature_workers, should_cancel, stage='registration.features') as features:
        try:
            last_kps, last_des, last_scale, identity = next(features)
            source_identities = [identity]
            last_index = 0
            trajectory_failed = False

            for idx, (curr_kps, curr_des, curr_scale, identity) in enumerate(features, 1):
                source_identities.append(identity)
                _check_cancel(should_cancel)
                if curr_des is None or len(curr_kps) < 4 or last_des is None:
                    logger.warning("Frame %d features insufficient. Keeping original position.", idx) if failure_policy != 'fail' else None
                    _reject_or_fallback(idx, last_index, 'insufficient features')
                    continue

                good_matches = [
                    m for pair in match_descriptors(curr_des, last_des)
                    if len(pair) == 2 and pair[0].distance < 0.70 * pair[1].distance
                    for m in (pair[0],)
                ]
                _check_cancel(should_cancel)
                if len(good_matches) < 6:
                    logger.warning("Frame %d poor matches (%d). Keeping previous trajectory.", idx, len(good_matches)) if failure_policy != 'fail' else None
                    _reject_or_fallback(idx, last_index, 'insufficient matches', match_count=len(good_matches))
                    continue

                pts_curr = np.float32([curr_kps[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2) / curr_scale
                pts_last = np.float32([last_kps[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2) / last_scale
                H_local, mask = cv2.findHomography(pts_curr, pts_last, cv2.RANSAC, 5.0)
                _check_cancel(should_cancel)
                if H_local is not None and roi is not None:
                    H_local = conjugate_roi_matrix(H_local, roi[0], roi[1])
                bound_reason = (
                    validate_transform_bounds(
                        H_local, (h_orig, w_orig),
                        max_shift_x_ratio=max_shift_x_ratio, max_shift_y_ratio=max_shift_y_ratio,
                        max_rotation_deg=max_rotation_deg, max_scale_change=max_scale_change,
                        center=roi_center,
                    )
                    if H_local is not None else 'homography estimation failed'
                )
                if bound_reason is not None:
                    logger.warning("Frame %d alignment rejected (%s).", idx, bound_reason)
                    if failure_policy == 'fail':
                        _report_alignment(idx, 'homography', 'failed', reason=bound_reason,
                                          reference_index=last_index, match_count=len(good_matches))
                        raise RejectedAlignmentFrame('Homography', idx, bound_reason)
                    _report_alignment(idx, 'homography', 'fallback', reason=bound_reason,
                                      reference_index=last_index, transform=H_global, match_count=len(good_matches))
                    trajectory_failed = True
                    H_matrices.append(H_global.copy())
                else:
                    H_global = np.matmul(H_global, H_local)
                    H_matrices.append(H_global.copy())
                    details = {'match_count': len(good_matches)}
                    if mask is not None:
                        details['inlier_count'] = int(np.count_nonzero(mask))
                    if trajectory_failed:
                        details['reason'] = 'reference alignment fell back'
                    _report_alignment(idx, 'homography', 'fallback' if trajectory_failed else 'aligned',
                                      reference_index=last_index, transform=H_global, **details)
                last_kps, last_des, last_scale, last_index = curr_kps, curr_des, curr_scale, idx
        except BaseException:
            aborted.set()
            raise
        finally:
            if match_pool is not None:
                match_pool.shutdown(wait=True, cancel_futures=True)
    del last_kps, last_des

    bounds, dsize, T_crop, do_crop = _resolve_crop_geometry(H_matrices, (h_orig, w_orig), auto_crop)
    aligned_images, _, warp_device = _warp_and_save_perspective(
        images, H_matrices, bounds, dsize, T_crop, do_crop, max_workers, should_cancel,
        defer_warps, 'homography', source_identities, plan_callback, interpolation,
        accelerate_warp, output_path, img_filenames,
    )
    if dispatch_callback is not None:
        dispatch_callback('homography', estimation='CPU', warp=warp_device)
    return aligned_images


class RegistrationCancelled(Exception):
    """Raised when a render cancellation flag fires mid-registration."""


def _check_cancel(should_cancel):
    if should_cancel is not None and should_cancel():
        raise RegistrationCancelled()


def _perspective_source_file(frame, should_cancel, *, sha256=None):
    """Build a file-backed SourceFingerprint without decoding full-resolution pixels."""
    from core.openfocus_alignment import (
        SourceFingerprint, _file_digest, _source_context, _source_file_identity,
    )
    path, page, stamp = _source_file_identity(frame)
    if sha256 is None:
        from core import frame_resolution_cache
        sha256 = frame_resolution_cache.file_digest(frame, lambda: _file_digest(path, should_cancel))
    source = SourceFingerprint(tuple(frame.shape), np.dtype(frame.dtype).str, sha256,
                               path, page, stamp, _source_context(frame), digest_kind='file')
    source.validate_file()
    return source


@dataclass(frozen=True)
class _JpegEccPreparation:
    size: tuple[int, int]
    scale: float
    flags: int
    encoded_bytes: int
    workspace_bytes: int


def _plan_jpeg_ecc(source, downscale_width, *, metadata_only=False):
    """Plan direct grayscale decoding for a full-size JPEG source."""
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
    if metadata_only:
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
    for divisor, flag in ((8, cv2.IMREAD_REDUCED_GRAYSCALE_8), (4, cv2.IMREAD_REDUCED_GRAYSCALE_4),
                          (2, cv2.IMREAD_REDUCED_GRAYSCALE_2), (1, cv2.IMREAD_GRAYSCALE)):
        dec_w, dec_h = (raw_width + divisor - 1) // divisor, (raw_height + divisor - 1) // divisor
        if dec_w >= req_w and dec_h >= req_h:
            break
    coefficients = 0 if source._jpeg_single_scan else _jpeg_full_buffer_bytes(raw_width, raw_height, bands)
    encoded = source.fingerprint[0]
    workspace = encoded + coefficients + 2 * dec_w * dec_h + 2 * width * height + 128 * raw_width + 128 * 1024
    return _JpegEccPreparation((width, height), scale, flag, encoded, workspace)


def _decode_jpeg_ecc(source, plan, should_cancel, *, want_identity=True):
    from core.source_frames import _admit_source_decode, _orient

    source.validate_source()
    with _admit_source_decode(plan.workspace_bytes, should_cancel):
        with open(source.path, 'rb') as stream:
            encoded = stream.read(plan.encoded_bytes + 1)
        if len(encoded) != plan.encoded_bytes:
            raise OSError(f'Source changed since it was opened; reopen the stack: {source.path}')
        _check_cancel(should_cancel)
        identity = (_perspective_source_file(source, should_cancel, sha256=hashlib.sha256(encoded).hexdigest())
                    if want_identity else None)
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
            _check_cancel(should_cancel)
            if _alignment_kernels.perspective_has_rounding_edge(
                    inverse, x, x1, start, min(start + 128, y1), bins, tolerance):
                return True
        return False

    from core.resource_policy import require_memory
    require_memory(6 * (x1 - x) * np.dtype(np.float64).itemsize)
    xs = np.arange(x, x1, dtype=np.float64)
    ax, ay, aw = inverse[:, 0, None] * xs
    for row in range(y, y1):
        _check_cancel(should_cancel)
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
        from core.openfocus_alignment import _copy_bgr_rev_crop, _is_bgr_rev

        crop = image[top:top + height, left:left + width]
        if crop.shape[2:] == (1,):
            crop = crop[:, :, 0]
        if channels is not None and crop.ndim == 3:
            crop = crop[:, :, :channels]
        if destination is not None:
            for start in range(0, height, 128):
                _check_cancel(cancel_fn)
                destination[start:start + 128] = crop[start:start + 128]
            return destination
        return _copy_bgr_rev_crop(crop, _is_bgr_rev(image), cancel_fn, workers=_warp_thread_budget())

    def _run_cv_warp(self, src, M, dsize, flags, threads, *, destination=None, should_cancel=None):
        from core import _lanczos_warp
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
            with _warp_threads_lock:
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
        from core.openfocus_alignment import _is_bgr_rev, _swap_bgr_inplace

        cancel_fn = self.should_cancel if should_cancel is None else should_cancel
        _check_cancel(cancel_fn)
        width, height = self.dsize
        if self._is_integer_crop(image.shape, image.dtype):
            _, _, tx, _, _, ty, _, _, _ = self.matrix
            return self._integer_crop_pixels(
                image, -int(ty), -int(tx), width, height, destination=destination, cancel_fn=cancel_fn,
            )
        matrix = np.asarray(self.matrix, dtype=self.matrix_dtype).reshape(3, 3)
        backend = _deferred_ecc_gpu.get()
        if backend is not None and self.interpolation == 'lanczos' and image.dtype != np.float16:
            bgr_rev = _is_bgr_rev(image)
            extra = {'destination': destination} if destination is not None else {}
            result = backend.warp(image[..., ::-1] if bgr_rev else image, matrix, self.dsize,
                                  cancel_fn, bgr_rev=bgr_rev, method=self.method, **extra)
            _check_cancel(cancel_fn)
            if result is not None:
                return result
        bgr_rev = _is_bgr_rev(image) and _native_kernels.available()
        threads = _warp_thread_budget()
        warped = self._run_cv_warp(
            image[..., ::-1] if bgr_rev else image, matrix, self.dsize,
            interpolation_flag(self.interpolation), threads,
            destination=destination, should_cancel=cancel_fn,
        )
        _check_cancel(cancel_fn)
        if bgr_rev:
            warped = _swap_bgr_inplace(warped, cancel_fn, workers=threads)
        if backend is not None:
            backend.note_cpu_warp(self.method)
        return warped

    def __call__(self, image):
        with measure_deferred_alignment():
            self.source.validate_pixels(image, self.should_cancel)
            return self._apply_to_image(image)

    def call_with_source(self, source_frame, image, *, should_cancel=None):
        """Validate against the original source descriptor before applying the warp."""
        cancel_fn = _merge_cancel_callbacks(self.should_cancel, should_cancel)
        with measure_deferred_alignment():
            self.source.validate_pixels(image, cancel_fn, source=source_frame)
            return self._apply_to_image(image, should_cancel=cancel_fn)

    def _call_mapped_jpeg(self, source_frame, image, *, should_cancel=None):
        """Warp packed BGR pixels into an owned mapping with bounded CPU workspace."""
        from core.frame_storage import create_frame, frame_region
        from core.resource_policy import ResourceLimitError, require_memory

        cancel_fn = _merge_cancel_callbacks(self.should_cancel, should_cancel)
        with measure_deferred_alignment():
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
                    _check_cancel(cancel_fn)
                    warped = self._apply_to_image(pixels, should_cancel=cancel_fn, destination=destination)
                    if warped is not destination:
                        np.copyto(destination, warped)
            _check_cancel(cancel_fn)
            return output

    def _full_warp_crop(self, image, x, y, width, height, channels, should_cancel):
        from core import _alignment_kernels
        from core.openfocus_alignment import _is_bgr_rev
        from core.resource_policy import require_memory

        src_channels = image.shape[2] if image.ndim == 3 else 1
        packed = (0 if image.flags.c_contiguous or (_is_bgr_rev(image) and _alignment_kernels.available())
                  else image.nbytes)
        require_memory(
            math.prod(self.dsize) * src_channels * image.dtype.itemsize
            + max(packed, width * height * (channels or src_channels) * image.dtype.itemsize),
        )
        _check_cancel(should_cancel)
        full = self._apply_to_image(image, should_cancel=should_cancel)
        _check_cancel(should_cancel)
        if full.shape[:2] == (height, width) and (channels is None or full.ndim == 2):
            return full
        return _slice_crop_channels(full, y, x, height, width, channels).copy(order='C')

    def warp_region(self, source_or_image, x, y, width, height, *, channels=None, should_cancel=None):
        """Compute one destination rectangle bit-identical to full warp[y:y+h, x:x+w]."""
        from core.source_frames import is_direct_rgb_tiff, resolve_frame

        cancel_fn = _merge_cancel_callbacks(self.should_cancel, should_cancel)
        _check_cancel(cancel_fn)
        dsize_w, dsize_h = self.dsize
        if x < 0 or y < 0 or width < 0 or height < 0 or x + width > dsize_w or y + height > dsize_h:
            raise ValueError('Requested region does not fit the frame')
        direct_tiff = is_direct_rgb_tiff(source_or_image)
        image = None if direct_tiff else (
            source_or_image if isinstance(source_or_image, np.ndarray)
            else resolve_frame(source_or_image, should_cancel=cancel_fn)
        )
        with measure_deferred_alignment():
            return self._warp_region_resolved(
                source_or_image, image, direct_tiff, x, y, width, height,
                channels=channels, cancel_fn=cancel_fn,
            )

    def _warp_region_resolved(self, source_or_image, image, direct_tiff, x, y, width, height, *,
                              channels=None, cancel_fn=None):
        from core import _alignment_kernels as _native_kernels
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

        backend = _deferred_ecc_gpu.get()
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

        threads = _warp_thread_budget()
        flags = interpolation_flag(self.interpolation) | cv2.WARP_INVERSE_MAP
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
        count = len(self.sources)
        if (self.method not in ('homography', 'ecc') or count < 2
                or not all(isinstance(v, tuple) for v in
                           (self.sources, self.matrices, self.matrix_dtypes, self.bounds, self.dsize))
                or len(self.matrices) != count or len(self.matrix_dtypes) != count
                or len(self.bounds) != 4 or len(self.dsize) != 2
                or any(type(v) is not int or v <= 0 for v in self.dsize)
                or any(type(v) is not int for v in self.bounds)
                or self.interpolation not in _INTERPOLATION_FLAGS):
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
        from core.openfocus_alignment import _source_context, _source_file_identity
        from core.source_frames import ProcessedFrame
        if len(sources) != len(self.sources):
            raise ValueError('Perspective source count changed')
        for frame, source in zip(sources, self.sources):
            _check_cancel(should_cancel)
            source.validate_file()
            if (tuple(frame.shape) != source.shape or np.dtype(frame.dtype).str != source.dtype
                    or _source_file_identity(frame) != (source.path, source.page, source.file_stamp)
                    or (not (isinstance(frame, ProcessedFrame) and isinstance(frame.processor, PerspectiveWarp))
                        and _source_context(frame) != source.context)):
                raise ValueError('Perspective source identity changed')
            if isinstance(frame, np.ndarray):
                source.validate_pixels(frame, should_cancel)

    def apply(self, images, *, defer_warps, should_cancel=None, workers=1):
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
        with _bounded_registration_map(resolve_frame, frames, workers, should_cancel,
                                       stage='registration.warp') as results:
            return [store_frame(image) for image in results]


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
        _check_cancel(should_cancel)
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


@contextmanager
def _bounded_registration_map(function, values, workers, should_cancel=None, *,
                              stage=None, max_in_flight=None):
    """Consume ordered results with a bounded number of retained tasks."""
    profile = _profile()
    _check_cancel(should_cancel)
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=workers)
    in_flight = workers if max_in_flight is None else max(workers, int(max_in_flight))
    pending = deque()
    source = iter(values)
    scratch = capture_scratch()
    ecc_gpu = _deferred_ecc_gpu.get()

    def _raise_if_failed():
        for future in pending:
            if future.done() and future.exception() is not None:
                future.result()

    def submit_one():
        _check_cancel(should_cancel)
        _raise_if_failed()
        try:
            value = next(source)
        except StopIteration:
            return
        _check_cancel(should_cancel)
        _raise_if_failed()
        pending.append(pool.submit(run_with_scratch, scratch, run, value))

    def run(value):
        token = _deferred_ecc_gpu.set(ecc_gpu) if ecc_gpu is not None else None
        try:
            _check_cancel(should_cancel)
            if stage is not None and profile.enabled:
                with profile.stage(stage):
                    result = function(value)
            else:
                result = function(value)
            _check_cancel(should_cancel)
            return result
        finally:
            if token is not None:
                _deferred_ecc_gpu.reset(token)

    def consume():
        for _ in range(in_flight):
            submit_one()
        while pending:
            _check_cancel(should_cancel)
            _raise_if_failed()
            future = pending[0]
            done, _ = concurrent.futures.wait((future,), timeout=0.05)
            if not done:
                continue
            result = future.result()
            del done, future
            pending.popleft()
            _check_cancel(should_cancel)
            yield result
            del result
            submit_one()

    results = consume()
    try:
        yield results
    finally:
        results.close()
        for future in pending:
            future.cancel()
        pool.shutdown(wait=True, cancel_futures=True)
        pending.clear()
        close = getattr(source, 'close', None)
        if close is not None:
            close()


def _prepare_and_estimate_pairs(values, prepare, estimate, workers, should_cancel=None, *,
                                on_prepared=None, window=None, budget=None,
                                progress_callback=None):
    """Prepare each value and estimate each adjacent pair in one bounded pool."""
    profile = _profile()
    _check_cancel(should_cancel)
    count = len(values)
    if count < 2:
        raise ValueError('pair estimation needs at least two values')
    window = max(2, int(window if window is not None else workers + 1))
    prepare_bytes = budget.prepare_bytes if budget is not None else 0
    solve_bytes = budget.solve_bytes if budget is not None else 0
    task_bytes = budget.task_bytes if budget is not None else 0
    batch_prepares = prepare_bytes + solve_bytes > task_bytes
    prepare_until = min(window, count) if batch_prepares else count
    scratch = capture_scratch()

    def staged(stage, function, *args):
        held = list(args)

        def run():
            try:
                _check_cancel(should_cancel)
                if profile.enabled:
                    with profile.stage(stage):
                        result = function(*held)
                else:
                    result = function(*held)
                _check_cancel(should_cancel)
                return result
            finally:
                held.clear()

        return run

    from threadpoolctl import ThreadpoolController

    def init_worker():
        ThreadpoolController().select(user_api='openmp').limit(limits=1)

    with ThreadpoolController().select(user_api='openmp').limit(limits=1):
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=workers, initializer=init_worker)
        prepared, ready, estimates = {}, {}, {}
        identities, results = [None] * count, [None] * (count - 1)
        completed_estimates = next_prepare = 0
        next_estimate = 1
        try:
            while next_estimate < count or estimates:
                _check_cancel(should_cancel)
                for future in (*prepared.values(), *estimates.values()):
                    if future.done() and future.exception() is not None:
                        future.result()
                for index in [idx for idx, fut in estimates.items() if fut.done()]:
                    results[index - 1] = estimates.pop(index).result()
                    completed_estimates += 1
                    if progress_callback is not None:
                        progress_callback(completed_estimates, count - 1)
                        _check_cancel(should_cancel)
                if batch_prepares and not estimates and next_estimate == prepare_until:
                    prepare_until = min(count, prepare_until + window - 1)
                work_left = task_bytes - solve_bytes * len(estimates)
                if prepare_bytes:
                    work_left -= prepare_bytes * sum(not fut.done() for fut in prepared.values())
                while (work_left >= solve_bytes and next_estimate < count
                       and (not batch_prepares or next_prepare == prepare_until)
                       and next_estimate in prepared and prepared[next_estimate - 1].done()
                       and prepared[next_estimate].done()):
                    prepared[next_estimate - 1].result()
                    prepared[next_estimate].result()
                    prepared.pop(next_estimate - 1)
                    previous, current = ready.pop(next_estimate - 1), ready[next_estimate]
                    estimates[next_estimate] = pool.submit(
                        run_with_scratch, scratch,
                        staged('registration.estimate', estimate, next_estimate, previous, current),
                    )
                    del previous, current
                    work_left -= solve_bytes
                    next_estimate += 1
                retained = set(prepared)
                for index in estimates:
                    retained.update((index - 1, index))
                while next_prepare < prepare_until and len(retained) < window and work_left >= prepare_bytes:
                    index = next_prepare

                    def prepare_one(index=index, value=values[index]):
                        result = prepare(value)
                        identities[index] = result[-1]
                        if on_prepared is not None:
                            on_prepared(index, result)
                        ready[index] = result

                    prepared[index] = pool.submit(
                        run_with_scratch, scratch,
                        staged('registration.prepare', carry_warp_accelerator(prepare_one)),
                    )
                    work_left -= prepare_bytes
                    retained.add(index)
                    next_prepare += 1
                if next_estimate >= count and not estimates:
                    break
                waiting = [fut for fut in (*prepared.values(), *estimates.values()) if not fut.done()]
                if waiting:
                    concurrent.futures.wait(waiting, timeout=0.05, return_when=concurrent.futures.FIRST_COMPLETED)
                waiting.clear()
        finally:
            for future in list(prepared.values()) + list(estimates.values()):
                future.cancel()
            pool.shutdown(wait=True, cancel_futures=True)
            prepared.clear()
            ready.clear()
            estimates.clear()
    _check_cancel(should_cancel)
    return results, identities


def _save_registration(images, output_path, filenames, should_cancel):
    """Publish only after all transforms succeed; each file commits atomically."""
    _check_cancel(should_cancel)
    if not output_path:
        return
    import tempfile
    from core.source_frames import resolve_frame
    from utils.file_modes import apply_destination_mode
    from utils.image_utils import imwrite_auto

    os.makedirs(output_path, exist_ok=True)
    for index, image in enumerate(images):
        _check_cancel(should_cancel)
        image = resolve_frame(image, should_cancel=should_cancel)
        _check_cancel(should_cancel)
        name = filenames[index] if filenames else f'frame_{index:04d}.png'
        destination = os.path.join(output_path, name)
        fd, temporary = tempfile.mkstemp(prefix='.align-', suffix=os.path.splitext(name)[1], dir=output_path)
        os.close(fd)
        try:
            if not imwrite_auto(temporary, image):
                raise OSError(f"Could not save aligned frame: {name}")
            _check_cancel(should_cancel)
            apply_destination_mode(temporary, destination)
            os.replace(temporary, destination)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
    _check_cancel(should_cancel)


def _report_openfocus_transform(transform, reference_index):
    if alignment_report.get() is None:
        return
    _report_alignment(
        transform.source_index, 'openfocus',
        'reference' if transform.source_index == reference_index else
        'fallback' if transform.failure else 'aligned',
        transform=np.linalg.inv(transform.inverse_matrix),
        detector_parameters=list(transform.f8), pair_parameters=list(transform.pair_f8),
        reference_index=transform.reference_index, rounds=transform.rounds,
        **({'reason': transform.failure} if transform.failure else {}),
    )


def apply_alignment_plan(sources, plan, *, defer_warps=False, should_cancel=None):
    """Apply a validated cached or fresh plan, preserving original source order."""
    if isinstance(plan, PerspectiveAlignmentPlan):
        result = sources
        for stage in plan.stages:
            result = stage.apply(result, defer_warps=True, should_cancel=should_cancel)
            _record_grouped_crop(*stage.bounds)
        if defer_warps:
            return result
        from core.source_frames import resolve_frame
        return [store_frame(resolve_frame(frame, should_cancel=should_cancel)) for frame in result]
    from functools import partial
    from core.openfocus_alignment import (
        _ORIGINAL_APPLY_ALIGNMENT, alignment_resolution_bytes, apply_alignment, apply_alignment_region,
    )
    from core.source_frames import resolve_frame

    plan.validate_sources(sources, should_cancel=should_cancel)
    for transform in plan.transforms:
        _check_cancel(should_cancel)
        _report_openfocus_transform(transform, plan.reference_index)
    h, w = sources[0].shape[:2]
    left, top, right, bottom = 0, 0, w, h
    if getattr(plan, 'auto_crop', True):
        bounds = [t.valid_bounds for t in plan.transforms]
        left, top = max(b[0] for b in bounds), max(b[1] for b in bounds)
        right, bottom = min(b[2] for b in bounds), min(b[3] for b in bounds)
        if top >= bottom or left >= right:
            raise ValueError('Registration transforms have no common valid crop')
    _record_grouped_crop(top, bottom, left, right)
    plan_interp = getattr(plan, 'interpolation', None)
    use_direct_region = apply_alignment is _ORIGINAL_APPLY_ALIGNMENT
    result = []
    for source, transform in zip(sources, plan.transforms):
        _check_cancel(should_cancel)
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
            aligned = store_frame(apply_alignment_region(
                source, transform, left, top, right - left, bottom - top,
                should_cancel=should_cancel, interpolation=plan_interp,
            ))
        else:
            aligned = store_frame(processor(resolve_frame(source, should_cancel=should_cancel))[top:bottom, left:right])
        result.append(aligned)
    _check_cancel(should_cancel)
    return result


def _align_openfocus_impl(input_source, output_path=None, img_filenames=None, *,
                        should_cancel=None, max_shift_ratio=.05, max_shift_x_ratio=None,
                        max_shift_y_ratio=None, failure_policy='continue',
                        reference_frame=1, rotation=0., magnification=3.,
                        alignment_roi=None, auto_crop=True, interpolation=None,
                        defer_warps=False, plan_callback=None, dispatch_callback=None):
    """Wide detector using the verified search and sampling behavior."""
    from dataclasses import replace
    from core.frame_resolution_cache import ScopedCache, current, within_retention_limit
    from core.frame_storage import scratch_directory
    from core.openfocus_alignment import _alignment_spill_bytes, estimate_alignment_plan
    from core.source_frames import resolve_frame, scratch_source_headers, select_frame_scratch, without_source_cache_growth

    images = input_source
    if isinstance(input_source, str):
        paths = _list_image_paths(input_source)
        images = [replace(f, shape=f.shape[:2]) if f.grayscale else f for f in scratch_source_headers(paths, should_cancel)]
        img_filenames = [os.path.basename(p) for p in paths]
    if images is None or not len(images):
        return []
    cache = current()
    large_stack = not within_retention_limit(images)
    cache_reads = cache.reuse_only() if large_stack and isinstance(cache, ScopedCache) else nullcontext()
    source_reads = without_source_cache_growth() if large_stack else nullcontext()
    with scratch_directory():
        height, width = images[0].shape[:2]
        select_frame_scratch(
            images, working_size=_alignment_spill_bytes(height, width, len(images), reference_frame),
            should_cancel=should_cancel,
        )
        try:
            with cache_reads, source_reads:
                plan = estimate_alignment_plan(
                    images, max_shift_ratio=max_shift_ratio, max_shift_x_ratio=max_shift_x_ratio,
                    max_shift_y_ratio=max_shift_y_ratio, reference_frame=reference_frame,
                    rotation=rotation, magnification=magnification, alignment_roi=alignment_roi,
                    auto_crop=auto_crop, interpolation=interpolation, should_cancel=should_cancel,
                    failure_policy=failure_policy,
                )
        except RejectedAlignmentFrame as error:
            for transform in error.completed_transforms:
                _report_openfocus_transform(transform, reference_frame - 1)
            _report_alignment(error.frame_index, 'openfocus', 'failed', reason=error.reason)
            raise
        if plan_callback is not None:
            plan_callback(plan)
        result = apply_alignment_plan(images, plan, defer_warps=defer_warps, should_cancel=should_cancel)
        if output_path:
            _save_registration((resolve_frame(f, should_cancel=should_cancel) for f in result),
                               output_path, img_filenames, should_cancel)
        if dispatch_callback is not None and len(images) > 1:
            dispatch_callback('openfocus', estimation='CPU', warp='CPU')
        return result


def _ecc_resize_geometry(shape, downscale_width):
    h, w = shape[:2]
    scale = downscale_width / float(w) if w > downscale_width else 1.0
    return (round(h * scale), round(w * scale), scale) if scale < 1.0 else (h, w, scale)


def _ecc_solve_bytes(pixels):
    return (30 * 4 + 4) * pixels + 128 * 1024


@dataclass(frozen=True)
class _EccStageBudget:
    workers: int
    task_bytes: int
    prepare_bytes: int
    solve_bytes: int
    jpeg_inputs: dict[int, _JpegEccPreparation]
    accelerate_ecc: bool = True


def _plan_deferred_ecc(images, downscale_width, accelerate_ecc, preference, thread_count,
                       should_cancel, *, alignment_roi=None):
    from core.openfocus_alignment import _hash_scratch_bytes, _is_bgr_rev
    from core.resource_policy import cpu_capacity, probe_resources, ram_ceiling, require_memory
    from core.source_frames import SourceFrame, frame_resolution_bytes, is_direct_rgb_tiff

    if accelerate_ecc:
        from core._ecc_area_gpu import _AXIS, _TILE_ROWS

    max_pixels = prepare_bytes = prepare_bytes_cpu = 0
    jpeg_inputs = {}
    for frame in images:
        _check_cancel(should_cancel)
        h, w, scale = _ecc_resize_geometry(frame.shape, downscale_width)
        pixels = max(1, h) * max(1, w)
        max_pixels = max(max_pixels, pixels)
        jpeg = None if alignment_roi is not None else _plan_jpeg_ecc(frame, downscale_width)
        if jpeg is not None:
            jpeg_inputs[id(frame)] = jpeg
            req = max(jpeg.workspace_bytes, 2 * pixels + 64 * 1024)
            prepare_bytes = max(prepare_bytes, req)
            prepare_bytes_cpu = max(prepare_bytes_cpu, req)
            continue
        channels = frame.shape[2] if frame.ndim == 3 else 1
        itemsize = frame.dtype.itemsize
        decode = frame_resolution_bytes(frame)
        decoded = frame.nbytes if decode else 0
        packed = (0 if ((isinstance(frame, np.ndarray) and (frame.flags.c_contiguous or _is_bgr_rev(frame)))
                        or (type(frame) is SourceFrame and frame._rgb_tiff_offset is None)
                        or (is_direct_rgb_tiff(frame) and frame._rgb_tiff_offset % frame.dtype.alignment == 0))
                  else frame.nbytes)
        color, gray = pixels * channels * itemsize, pixels * itemsize
        prepare = max(decode, decoded + _hash_scratch_bytes(frame), 2 * gray + 64 * 1024)
        if scale < 1.0:
            resize_scratch = 32 * (sum(frame.shape[:2]) + h + w * channels)
            prepare_cpu = max(prepare, decoded + packed + color + resize_scratch, color + gray)
            if accelerate_ecc and frame.dtype == np.uint8:
                stripe_src_rows = min(frame.shape[0], math.ceil(_TILE_ROWS / max(scale, 1e-6)) + 2)
                gpu_stripe = (min(frame.nbytes, stripe_src_rows * frame.shape[1] * channels * itemsize)
                              + min(color, _TILE_ROWS * w * channels * itemsize) + _AXIS.itemsize * (h + w))
                resize_scratch = max(resize_scratch, gpu_stripe)
            prepare = max(prepare, decoded + packed + color + resize_scratch, color + gray)
        else:
            prepare_cpu = prepare = max(prepare, decoded + packed + gray)
        prepare_bytes = max(prepare_bytes, prepare)
        prepare_bytes_cpu = max(prepare_bytes_cpu, prepare_cpu)

    gray_bytes, solve_bytes = 6 * max_pixels, _ecc_solve_bytes(max_pixels)
    snapshot = probe_resources()
    ceiling_ram = ram_ceiling(snapshot)
    if (accelerate_ecc and 2 * gray_bytes + max(prepare_bytes, solve_bytes) > ceiling_ram
            and 2 * gray_bytes + max(prepare_bytes_cpu, solve_bytes) <= ceiling_ram):
        accelerate_ecc = False
        prepare_bytes = prepare_bytes_cpu
    ram = require_memory(2 * gray_bytes + max(prepare_bytes, solve_bytes), snapshot)
    ceiling = cpu_capacity(snapshot, preference)
    if thread_count is not None and thread_count > 0:
        ceiling = min(ceiling, int(thread_count))
    workers = max(1, min(ceiling, len(images) - 1,
                         (ram - gray_bytes) // (solve_bytes + gray_bytes),
                         (ram - gray_bytes - prepare_bytes) // gray_bytes))
    if not jpeg_inputs and any(getattr(f, 'raw_sensor_shape', ()) or getattr(f, 'linear_metadata', None) is not None
                               for f in images):
        workers = min(4, workers)
    task_bytes = ram - (workers + 1) * gray_bytes
    log_action('registration_plan', method='ecc', frames=len(images), shape=images[0].shape,
               workers=workers, native_threads=1, ram_budget=ram, vram_budget=0,
               gpu_requested=False, accelerated_resize_requested=accelerate_ecc,
               prepare_bytes=prepare_bytes, solve_bytes=solve_bytes,
               retained_gray_bytes=(workers + 1) * gray_bytes, reduced_jpeg_frames=len(jpeg_inputs))
    return _EccStageBudget(workers, task_bytes, prepare_bytes, solve_bytes, jpeg_inputs, accelerate_ecc)


def _can_relax_ecc_scale(pair_inverse, composed, shape, center):
    if validate_transform_bounds(pair_inverse, shape, max_scale_change=1.0, center=center):
        return False
    try:
        inverse = np.linalg.inv(composed)
    except np.linalg.LinAlgError:
        return False
    if not np.all(np.isfinite(inverse)) or abs(inverse[2, 2]) < 1e-12:
        return False
    h, w = shape
    px, py = inverse[2, :2] / inverse[2, 2]
    if min(1 + px * w, 1 + py * h, 1 + px * w + py * h) <= 1e-6:
        return False
    top, bottom, left, right = _compute_valid_region_from_transforms((inverse,), shape, margin=0)
    return bottom > top and right > left and (bottom - top) * (right - left) >= h * w * 0.20


def _stack_may_repeat(images):
    """Cheap descriptor-level check before paying for content hashes.

    The pair cache can only hit when two frames share content. Distinct
    descriptors make a repeat implausible; a miss only re-runs the
    deterministic solver, so the output cannot change.
    """
    from core.openfocus_alignment import _source_file_identity

    seen = set()
    for frame in images:
        path, page, stamp = _source_file_identity(frame)
        key = (path, page, stamp) if path else id(frame)
        if key in seen:
            return True
        seen.add(key)
    return False


def _align_ecc_impl(
    input_source, output_path=None, img_filenames=None, downscale_width=1000,
    thread_count: int = 4, should_cancel=None, use_gpu: bool = False,
    failure_policy='continue', *, defer_warps=False, plan_callback=None,
    accelerate_ecc=True, stage_budget=None, dispatch_callback=None,
    progress_callback=None, alignment_roi=None,
    max_shift_x_ratio=None, max_shift_y_ratio=None,
    max_rotation_deg=None, max_scale_change=None,
    auto_crop=True, interpolation='lanczos', recovery_report=None,
    iterations=50, epsilon=1e-4,
):
    """基于 ECC (增强相关系数) 的高精度图像栈对齐算法"""
    interpolation_flag(interpolation)
    images = input_source
    if len(images):
        _report_reference('ecc')
    if len(images) < 2:
        return images

    accelerate_resize = accelerate_ecc and (stage_budget is None or stage_budget.accelerate_ecc)
    area_gpu = None
    if accelerate_resize:
        from core._ecc_area_gpu import ExactAreaGpu
        area_gpu = ExactAreaGpu(should_cancel=should_cancel)

    h_orig, w_orig = images[0].shape[:2]
    roi = normalize_alignment_roi(alignment_roi, (h_orig, w_orig))
    roi_center = (roi[0] + roi[2] / 2.0, roi[1] + roi[3] / 2.0) if roi is not None else None
    H_global = np.eye(3, dtype=np.float32)
    H_matrices = [np.eye(3, dtype=np.float32)]
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iterations, epsilon)

    ecc_native = pyr_builder = pyr_solver = None
    use_pyr_reuse = False
    if cv2.findTransformECC is _ORIGINAL_FIND_TRANSFORM_ECC:
        ecc_native = _load_ecc_native()
        if ecc_native is not None:
            from core._ecc_native import (
                build_ecc_pyramid as _build_ecc_pyramid,
                find_transform_ecc_homography as _default_ecc_native,
                find_transform_ecc_homography_pyramids as _solve_ecc_pyramids,
            )
            if ecc_native is _default_ecc_native:
                use_pyr_reuse = True
                pyr_builder, pyr_solver = _build_ecc_pyramid, _solve_ecc_pyramids

    recent_pairs = OrderedDict() if len(images) > 2 and _stack_may_repeat(images) else None
    recent_pairs_lock = threading.Lock()
    from core.frame_resolution_cache import within_retention_limit
    large_stack = not within_retention_limit(images)
    need_identity = defer_warps or plan_callback is not None

    def _gpu_stage1(pixels, target_h, target_w):
        """Device-resident ECC pyramid for ``pixels``, or None when it cannot run."""
        if not (use_gpu and fast_mode and use_pyr_reuse):
            return None
        if pixels.dtype not in (np.uint8, np.uint16):
            return None
        from core import _ecc_gpu
        if not _ecc_gpu.gpu_available():
            return None
        from core.openfocus_alignment import _is_bgr_rev
        coeffs = None
        if pixels.ndim == 3 and pixels.shape[2] >= 3 and _is_bgr_rev(pixels):
            pixels = pixels[..., ::-1]
            coeffs = (0.299, 0.587, 0.114)
        try:
            return _ecc_gpu.stage1_pyramid(
                pixels, out_w=int(target_w), out_h=int(target_h), coeffs=coeffs)
        except Exception:
            logger.debug('ECC GPU stage1 failed; using the CPU preprocess', exc_info=True)
            return None

    def preprocess(source):
        from core.openfocus_alignment import _is_bgr_rev
        from core.raw_proxy import decode_raw_luma_proxy

        jpeg = None if roi is not None else (
            stage_budget.jpeg_inputs.get(id(source)) if stage_budget is not None
            else _plan_jpeg_ecc(source, downscale_width))
        if jpeg is not None:
            pixels, identity = _decode_jpeg_ecc(source, jpeg, should_cancel, want_identity=need_identity)
            scale = jpeg.scale
        else:
            raw_proxy = None
            raw_target_w = (downscale_width if roi is None
                            else max(1, int(round(w_orig * downscale_width / float(roi[2])))))
            if (roi is None or roi[2] > downscale_width) and w_orig > raw_target_w:
                raw_proxy = decode_raw_luma_proxy(source, raw_target_w, dtype=np.uint16, should_cancel=should_cancel)
            if raw_proxy is not None:
                _, identity = _resolve_with_identity(source, should_cancel, large_stack=large_stack,
                                                     need_pixels=False, want_identity=need_identity)
                if roi is not None:
                    pixels = _crop_proxy_roi(raw_proxy, roi, w_orig, h_orig)
                    target_h, target_w, scale = _ecc_resize_geometry(roi[2:][::-1], downscale_width)
                else:
                    pixels = raw_proxy
                    target_h, target_w, scale = _ecc_resize_geometry(source.shape, downscale_width)
                if pixels.shape[:2] != (target_h, target_w):
                    device = _gpu_stage1(pixels, target_h, target_w)
                    if device is not None:
                        return device, scale, None, identity
                    pixels = cv2.resize(pixels, (target_w, target_h), interpolation=cv2.INTER_AREA)
            else:
                pixels, identity = _resolve_with_identity(
                    source, should_cancel, large_stack=large_stack, area_gpu=area_gpu,
                    want_identity=need_identity,
                )
                is_rgb = False
                if roi is not None:
                    rx, ry, rw, rh = roi
                    pixels = pixels[ry:ry + rh, rx:rx + rw]
                target_height, _, scale = _ecc_resize_geometry(pixels.shape, downscale_width)
                if scale < 1.0:
                    device = _gpu_stage1(pixels, target_height, downscale_width)
                    if device is not None:
                        return device, scale, None, identity
                    resized = (
                        area_gpu.resize(pixels, (downscale_width, target_height))
                        if (area_gpu is not None and target_height > 0
                            and target_height / pixels.shape[0] == scale
                            and pixels.dtype == np.uint8 and pixels.shape[0] * pixels.shape[1] >= 16_000_000)
                        else None
                    )
                    if resized is not None:
                        pixels = resized
                    else:
                        is_rgb = _is_bgr_rev(pixels)
                        if is_rgb:
                            pixels = pixels[..., ::-1]
                        if pixels.dtype == np.float16:
                            pixels = pixels.astype(np.float32)
                        pixels = cv2.resize(pixels, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                    del resized
                pixels = _registration_gray(pixels, is_rgb=is_rgb)
        device = _gpu_stage1(pixels, pixels.shape[0], pixels.shape[1])
        if device is not None:
            return device, scale, None, identity
        pixels = cv2.GaussianBlur(pixels, (5, 5), 0)
        gray = np.divide(pixels, 65535.0 if pixels.dtype == np.uint16 else 255.0, dtype=np.float32)
        del pixels
        if recent_pairs is None:
            key = None
        elif identity is not None:
            key = (gray.shape, identity)
        else:
            key = (gray.shape, hashlib.blake2b(memoryview(gray), digest_size=16).digest())
        return (pyr_builder(gray) if use_pyr_reuse else gray), scale, key, identity

    from core.precision import is_fast as _is_fast
    fast_mode = _is_fast()
    warm_warp = [None]
    logger.info("Aligning %d images using ECC (Parallel Optimized)...", len(images))
    max_workers = _worker_count(thread_count)
    source_identities = []

    def _compute_pair_transform(pair):
        idx, prev_gray, curr_gray, scale_factor, previous_key, current_key = pair
        key = previous_key, current_key
        cacheable = recent_pairs is not None and previous_key is not None and current_key is not None
        if cacheable:
            with recent_pairs_lock:
                cached = recent_pairs.get(key)
                if cached is not None:
                    recent_pairs.move_to_end(key)
                    return cached
        cc = warp_matrix = None
        try:
            if use_pyr_reuse:
                from fusion_methods._openfocus_gpu_base import GpuError
                from core._ecc_gpu import DevicePyramid
                if isinstance(prev_gray, DevicePyramid) and isinstance(curr_gray, DevicePyramid):
                    from core._ecc_native import _scale_homography
                    from core._ecc_gpu import find_transform_ecc_homography_device_gpu
                    warm = warm_warp[0] if (max_workers == 1 and fast_mode) else None
                    device_init = None
                    if warm is not None and np.all(np.isfinite(warm)) and abs(warm[2, 2]) > 1e-9:
                        ch, cw = prev_gray.level_shape(len(prev_gray) - 1)
                        h0, w0 = prev_gray.shape
                        device_init = _scale_homography(warm / warm[2, 2], cw / float(w0), ch / float(h0))
                    try:
                        cc, warp_matrix = find_transform_ecc_homography_device_gpu(
                            prev_gray, curr_gray, max_iter=iterations, eps=epsilon,
                            W_coarsest_init=device_init)
                    except GpuError:
                        cc = warp_matrix = None
                    if cc is None or warp_matrix is None:
                        cc, warp_matrix = pyr_solver(
                            prev_gray.host_levels(),
                            curr_gray.host_levels(),
                            max_iter=iterations, eps=epsilon,
                            num_threads=max_workers if len(images) == 2 else 1,
                            fast=fast_mode, use_gpu=use_gpu, w_init=warm)
                else:
                    cc, warp_matrix = pyr_solver(
                        prev_gray, curr_gray, max_iter=iterations, eps=epsilon,
                        num_threads=max_workers if len(images) == 2 else 1,
                        fast=fast_mode, use_gpu=use_gpu,
                        w_init=warm_warp[0] if (max_workers == 1 and use_gpu and fast_mode) else None)
            elif ecc_native is not None:
                cc, warp_matrix = ecc_native(prev_gray, curr_gray, max_iter=iterations, eps=epsilon)
            if cc is None or warp_matrix is None:
                _check_cancel(should_cancel)
                tpl_full = prev_gray[0] if use_pyr_reuse else prev_gray
                src_full = curr_gray[0] if use_pyr_reuse else curr_gray
                cc, warp_matrix = cv2.findTransformECC(
                    tpl_full, src_full, np.eye(3, 3, dtype=np.float32),
                    cv2.MOTION_HOMOGRAPHY, criteria, None, 1,
                )
            if warp_matrix is None or cc is None or not np.isfinite(cc):
                if failure_policy == 'fail':
                    raise RejectedAlignmentFrame('ECC', idx, 'ECC failed to converge')
                return None, None
            if max_workers == 1 and use_gpu and fast_mode and warp_matrix is not None:
                warm_warp[0] = np.array(warp_matrix, dtype=np.float64, copy=True)
            warp_matrix[0, 2] /= scale_factor
            warp_matrix[1, 2] /= scale_factor
            warp_matrix[2, 0] *= scale_factor
            warp_matrix[2, 1] *= scale_factor
            if roi is not None:
                warp_matrix = conjugate_roi_matrix(warp_matrix, roi[0], roi[1])
        except cv2.error as exc:
            _check_cancel(should_cancel)
            if recovery_report is not None and exc.code not in (None, cv2.Error.StsNoConv):
                raise
            if failure_policy == 'fail':
                raise RejectedAlignmentFrame('ECC', idx, 'ECC failed to converge') from exc
            return None, None
        result = warp_matrix, cc
        if cacheable and cc is not None and np.isfinite(cc):
            with recent_pairs_lock:
                recent_pairs[key] = result
                recent_pairs.move_to_end(key)
                if len(recent_pairs) > 32:
                    recent_pairs.popitem(last=False)
        return result

    from contextlib import closing
    lazy_warps = accelerate_ecc and any(
        isinstance(getattr(frame, 'processor', None), PerspectiveWarp) for frame in images)
    with closing(area_gpu) if area_gpu is not None else nullcontext(), \
            deferred_ecc_warp_accelerator(lazy_warps) as estimate_warp:
        if max_workers == 1:
            profile = _profile()

            def _prepare_seq(image):
                _check_cancel(should_cancel)
                with deferred_warp_threads(1):
                    if profile.enabled:
                        with profile.stage('registration.prepare'):
                            res = preprocess(image)
                    else:
                        res = preprocess(image)
                _check_cancel(should_cancel)
                return res

            pair_transforms = []
            prev_data, scale_factor, prev_key, identity = _prepare_seq(images[0])
            source_identities.append(identity)
            for idx, image in enumerate(images[1:], 1):
                curr_data, _, curr_key, identity = _prepare_seq(image)
                source_identities.append(identity)
                pair = (idx, prev_data, curr_data, scale_factor, prev_key, curr_key)
                _check_cancel(should_cancel)
                if profile.enabled:
                    with profile.stage('registration.estimate'):
                        transform = _compute_pair_transform(pair)
                else:
                    transform = _compute_pair_transform(pair)
                _check_cancel(should_cancel)
                pair_transforms.append(transform)
                if progress_callback is not None:
                    progress_callback(len(pair_transforms), len(images) - 1)
                    _check_cancel(should_cancel)
                prev_data, prev_key = curr_data, curr_key
        else:
            scale_of = []
            ecc_workers = _cap_raw_workers(images, max_workers, downscale_width, roi, is_luma=True)

            def _prepare_frame(image):
                with deferred_warp_threads(1):
                    return preprocess(image)

            pair_transforms, prepared_identities = _prepare_and_estimate_pairs(
                images, _prepare_frame,
                lambda idx, prev, curr: _compute_pair_transform(
                    (idx, prev[0], curr[0], scale_of[0], prev[2], curr[2])),
                ecc_workers, should_cancel,
                on_prepared=lambda index, prep: scale_of.append(prep[1]) if index == 0 else None,
                budget=stage_budget, progress_callback=progress_callback,
            )
            source_identities.extend(prepared_identities)

        if area_gpu is not None:
            log_action('registration_ecc_resize', device=area_gpu.device_name or 'CPU',
                       gpu_resizes=area_gpu.frames_resized, frames=len(images))
    if estimate_warp is not None and estimate_warp.gpu_warps:
        log_action('registration_estimate_warp', method='ecc', device=estimate_warp.device_name,
                   gpu_warps=estimate_warp.gpu_warps, cpu_warps=estimate_warp.cpu_warps)

    trajectory_failed = False
    for idx, (warp_matrix, cc) in enumerate(pair_transforms, start=1):
        _check_cancel(should_cancel)
        bound_reason = 'ECC failed to converge' if cc is None else None
        scale_relaxed = False
        if bound_reason is None:
            local_3x3 = warp_matrix
            try:
                pair_inv = np.linalg.inv(local_3x3.astype(np.float64))
            except np.linalg.LinAlgError:
                pair_inv = None
            bound_reason = (
                validate_transform_bounds(
                    pair_inv, (h_orig, w_orig),
                    max_shift_x_ratio=max_shift_x_ratio, max_shift_y_ratio=max_shift_y_ratio,
                    max_rotation_deg=max_rotation_deg, max_scale_change=max_scale_change, center=roi_center,
                ) if pair_inv is not None else 'motion outside limits'
            )
            if (recovery_report is not None and bound_reason == 'scale change outside limits'
                    and max_scale_change > 0 and cc >= 0.65
                    and _can_relax_ecc_scale(pair_inv, local_3x3 @ H_global, (h_orig, w_orig), roi_center)):
                scale_relaxed, bound_reason = True, None
        if bound_reason is not None:
            if failure_policy == 'fail':
                raise RejectedAlignmentFrame('ECC', idx, bound_reason)
            logger.warning("ECC frame %d fell back (%s). Assuming no motion.", idx + 1, bound_reason)
            H_inv = H_matrices[-1]
        else:
            H_global = local_3x3 @ H_global
            H_inv = np.linalg.inv(H_global)
        H_matrices.append(H_inv)

        reason = bound_reason or ('reference alignment fell back' if trajectory_failed else None)
        trajectory_failed = trajectory_failed or bound_reason is not None
        status = 'fallback' if reason else 'aligned'
        details = {'reference_index': idx - 1, 'transform': H_inv}
        if cc is not None and bound_reason is None:
            details['quality'] = float(cc)
        if reason is not None:
            details['reason'] = reason
        if scale_relaxed:
            details['scale_limit_relaxed'] = True
        _report_alignment(idx, 'ecc', status, **details)
        if recovery_report is not None and (bound_reason is not None or scale_relaxed):
            recovery_report.append({'frame_index': idx, 'method': 'ecc', 'status': status,
                                    **{k: v for k, v in details.items() if k != 'transform'}})
            log_action('registration.ecc_recovery', frame_number=idx + 1,
                       scale_limit_relaxed=scale_relaxed, reason=bound_reason, quality=cc)

    bounds, dsize, T_crop, do_crop = _resolve_crop_geometry(H_matrices, (h_orig, w_orig), auto_crop)
    target_w, target_h = dsize

    HAS_CUPY = False
    cp = None
    if use_gpu:
        try:
            import cupy as cp
            import cupyx.scipy.ndimage
            from core.resource_policy import ResourceLimitError, ResourceSnapshot, vram_budget
            free, total = cp.cuda.runtime.memGetInfo()
            budget = vram_budget(ResourceSnapshot(free_vram=int(free), total_vram=int(total), device_kind="CUDA"))
            if target_h * target_w * 192 + max(image.nbytes for image in images) > budget:
                raise ResourceLimitError("Insufficient VRAM for explicit CuPy alignment")
            HAS_CUPY = True
            logger.info("Explicit CuPy alignment uses linear interpolation.")
        except ImportError as error:
            raise RuntimeError("Explicit CuPy alignment backend is unavailable") from error

    resize_info = {
        'resize_accelerator': area_gpu.device_name if area_gpu and area_gpu.frames_resized else None,
        'resize_fallback': bool((not HAS_CUPY and accelerate_ecc and not accelerate_resize)
                                or (area_gpu and area_gpu.fell_back)),
    }
    if defer_warps:
        log_action('registration_warp_deferred', method='ecc', frames=len(images), shape=(target_h, target_w))
    elif HAS_CUPY:
        log_action('registration_warp', method='ecc', provider='CuPy', device='CUDA',
                   shape=(target_h, target_w), frames=len(images), gpu_requested=True)

    if not HAS_CUPY:
        aligned_images, warp, warp_device = _warp_and_save_perspective(
            images, H_matrices, bounds, dsize, T_crop, do_crop, max_workers, should_cancel,
            defer_warps, 'ecc', source_identities, plan_callback, interpolation,
            accelerate_ecc, output_path, img_filenames,
        )
        if not defer_warps or output_path:
            log_action('registration_warp', method='ecc', device=warp_device,
                       provider='OpenCL' if warp_device != 'CPU' else 'OpenCV',
                       shape=(target_h, target_w), frames=len(images), gpu_requested=accelerate_ecc,
                       gpu_warps=warp.gpu_warps if warp is not None else 0)
        if dispatch_callback is not None:
            dispatch_callback('ecc', estimation='CPU', warp=warp_device, **resize_info)
        return aligned_images

    def warp_task(args):
        from core.source_frames import resolve_frame
        img, H = args
        img = resolve_frame(img, should_cancel=should_cancel)
        H_final = T_crop @ H if do_crop else H
        img_gpu = cp.asarray(img)
        y_grid, x_grid = cp.meshgrid(cp.arange(target_h), cp.arange(target_w), indexing='ij')
        coords = cp.stack([x_grid, y_grid, cp.ones_like(x_grid)]).reshape(3, -1)
        src_coords = cp.asarray(np.linalg.inv(H_final)) @ coords
        divisor = cp.where(cp.abs(src_coords[2]) < 1e-10, 1e-10, src_coords[2])
        src_x, src_y = (src_coords[0] / divisor).reshape(target_h, target_w), (src_coords[1] / divisor).reshape(target_h, target_w)
        planes = (img_gpu,) if img.ndim == 2 else (img_gpu[:, :, c] for c in range(img.shape[2]))
        channels = [cupyx.scipy.ndimage.map_coordinates(p, cp.stack([src_y, src_x]), order=1, mode='constant', cval=0)
                    for p in planes]
        return cp.asnumpy(channels[0] if len(channels) == 1 else cp.stack(channels, axis=2)).astype(img.dtype)

    with _bounded_registration_map(warp_task, zip(images, H_matrices), 1, should_cancel, stage='registration.warp') as results:
        aligned_images = [store_frame(image) for image in results]
    _save_registration(aligned_images, output_path, img_filenames, should_cancel)
    if dispatch_callback is not None:
        dispatch_callback('ecc', estimation='CPU', warp='CUDA (CuPy)', **resize_info)
    return aligned_images


def _stabilisation_impl(input_source, output_path=None, filenames=None):
    """Stabilize images from directory path or image list."""
    img_filenames = filenames
    if isinstance(input_source, str):
        from utils.image_utils import imread_unicode
        img_paths = _list_image_paths(input_source)
        images = [imread_unicode(p, cv2.IMREAD_COLOR) for p in img_paths]
        img_filenames = [os.path.basename(p) for p in img_paths]
    else:
        images = input_source

    n_frames = len(images)
    h, w = images[0].shape[:2]
    prev_gray = images[0] if images[0].ndim == 2 else cv2.cvtColor(images[0], cv2.COLOR_BGR2GRAY)
    transforms = np.zeros((n_frames, 3), np.float32)
    feature_params = dict(maxCorners=200, qualityLevel=0.01, minDistance=30, blockSize=3)
    lk_params = dict(winSize=(15, 15), maxLevel=2, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))

    for i in range(n_frames - 1):
        curr = images[i + 1]
        curr_gray = curr if curr.ndim == 2 else cv2.cvtColor(curr, cv2.COLOR_BGR2GRAY)
        prev_pts = cv2.goodFeaturesToTrack(prev_gray, **feature_params)
        if prev_pts is not None:
            curr_pts, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, prev_pts, None, **lk_params)
            idx = status.ravel() == 1
            prev_pts, curr_pts = prev_pts[idx], curr_pts[idx]
            m = cv2.estimateAffinePartial2D(prev_pts, curr_pts)[0] if len(prev_pts) >= 4 else None
            if m is not None:
                transforms[i] = [m[0, 2], m[1, 2], np.arctan2(m[1, 0], m[0, 0])]
                prev_gray = curr_gray
                continue
        if i > 0:
            transforms[i] = transforms[i - 1]
    transforms[-1] = transforms[-2]

    radius = 30
    trajectory = np.cumsum(transforms, axis=0)
    smoothed = np.copy(trajectory)
    kernel = np.ones(2 * radius + 1) / (2 * radius + 1)
    padding = np.pad(trajectory, ((radius, radius), (0, 0)), 'edge')
    for i in range(3):
        smoothed[:, i] = np.convolve(padding[:, i], kernel, mode='valid')
    difference = smoothed - trajectory

    stabilized_images = []
    T = cv2.getRotationMatrix2D((w / 2, h / 2), 0, 1.04)
    if output_path:
        os.makedirs(output_path, exist_ok=True)
    for i, frame in enumerate(images):
        dx, dy, da = difference[i]
        m = np.array([[np.cos(da), -np.sin(da), dx], [np.sin(da), np.cos(da), dy]], dtype=np.float32)
        warped = cv2.warpAffine(cv2.warpAffine(frame, m, (w, h)), T, (w, h))
        stabilized_images.append(store_frame(warped))
        if output_path:
            from utils.image_utils import imwrite_auto
            name = img_filenames[i] if img_filenames else f'frame_{i:04d}.png'
            imwrite_auto(os.path.join(output_path, name), warped, exif=b'')
    return stabilized_images


class ImageRegistration:
    """图像序列配准统一接口类"""

    _UNSET_STAGE_ROI = object()

    def __init__(self, method='homography', downscale_width=1024,
                 max_shift_ratio=None, brightness_reference='first',
                 use_gpu=False, parameters=None, *, defer_warps=False, accelerate_ecc=True,
                 alignment_roi=None, max_shift_x_ratio=None, max_shift_y_ratio=None,
                 max_rotation_deg=None, max_scale_change=None, auto_crop=None,
                 interpolation=None, recover_ecc=False):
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
                should_cancel=None, resource_preference="balanced",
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
                    output_path=output_path, **self.parameters,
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
        from core.precision import FAST, precision_mode
        # fast mode narrows only the DEFAULT working width; an explicit request
        # from the caller is always honored, and bit-exact keeps legacy widths.
        ecc_width = (800 if (precision_mode() == FAST and not self._downscale_width_explicit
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


def main():
    """Command line interface"""
    from core.algorithms import registration_algorithms
    parser = argparse.ArgumentParser(description='Image Stack Registration Tool')
    parser.add_argument('--input_path', default='./coral_best_zoom', help='Input image directory path')
    parser.add_argument('--output', default=r'E:\FinishedProjects\XuChuang\regi_test', help='Output directory path')
    parser.add_argument('--mode', default='homography',
                        choices=[spec.id for spec in registration_algorithms()],
                        help='Registered alignment method')
    args = parser.parse_args()
    start_time = time.time()
    try:
        print(f"\n=== {args.mode.upper()} Alignment ===")
        output_dir = os.path.join(args.output, f'{args.mode}_result')
        processed_images = ImageRegistration(method=args.mode).process(args.input_path, output_dir)
        print(f"Alignment completed. Results saved to: {output_dir}")
        print(f"Processed {len(processed_images)} images")
        print(f"\nTotal processing time: {time.time() - start_time:.2f} seconds")
    except Exception as e:
        print(f"Error: {e}")
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
