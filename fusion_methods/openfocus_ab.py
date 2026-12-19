"""Shared input preparation and frame-order helpers for OpenFocus fusion."""
import os
from typing import List

import cv2
import numpy as np
from constants import OPENFOCUS_MAX_IN_FLIGHT_FRAMES

from core.frame_storage import capture_scratch, create_frame, run_with_scratch, store_frame
from utils.sorting import natural_sort_key

_IMAGE_EXTS = ('.png', '.jpg', '.jpeg', '.jpe', '.jfif', '.webp', '.tif', '.tiff', '.bmp')


def _collect_directory_sources(directory, should_cancel=None):
    """Collect naturally ordered image files and their header-only frames."""
    from core.source_frames import scan_source

    _check_cancel(should_cancel)
    paths = []
    for name in sorted(os.listdir(directory), key=natural_sort_key):
        _check_cancel(should_cancel)
        path = os.path.join(directory, name)
        if name.lower().endswith(_IMAGE_EXTS) and os.path.isfile(path):
            paths.append(path)
    frames = []
    for path in paths:
        _check_cancel(should_cancel)
        frames.extend(scan_source(path, header_only=True,
                                  should_cancel=lambda: _check_cancel(should_cancel)))
    return frames, paths


def _require_fusion_frames(frames):
    if frames is None or len(frames) < 2:
        from locales import trans
        raise ValueError(trans.get('msg_render_need_images_text'))


def _collect_images(input_source, *, normalize=True, should_cancel=None) -> List[np.ndarray]:
    """Load frames; public callers retain the historical 0–255 normalization."""
    _check_cancel(should_cancel)
    if isinstance(input_source, (list, tuple)):
        frames = [f for f in input_source if f is not None]
        _require_fusion_frames(frames)
        if not normalize:
            return frames
        from core.source_frames import materialize_frames
        frames = materialize_frames(frames, should_cancel)
        return [store_frame(_prepare_frame(f, None, should_cancel)) if f.dtype == np.uint16 else f
                for f in frames]

    if isinstance(input_source, str) and os.path.isdir(input_source):
        if not normalize:
            frames, _ = _collect_directory_sources(input_source, should_cancel)
            _require_fusion_frames(frames)
            return frames
        from core.image_loader import admit_image_decode, decode_image

        files = [f for f in sorted(os.listdir(input_source), key=natural_sort_key)
                 if f.lower().endswith(_IMAGE_EXTS)]
        _require_fusion_frames(files)
        frames = []
        for name in files:
            _check_cancel(should_cancel)
            path = os.path.join(input_source, name)
            admit_image_decode(path)
            img = decode_image(path)
            if img is None:
                raise RuntimeError(f"Unable to read image: {name}")
            if img.dtype == np.uint16:
                img = img.astype(np.float32) * (255.0 / 65535.0)
            frames.append(store_frame(img))
        return frames

    raise ValueError("input_source must be a list of frames or a directory")


def _check_cancel(should_cancel):
    if should_cancel is not None and should_cancel():
        from core.registration import RegistrationCancelled
        raise RegistrationCancelled()


def _frame_pass_workers(frames, img_resize, algorithm, thread_count, *, activity_only=False):
    """Admit complete independent producers, including their retained result."""
    from fusion_methods._openfocus_execution import frame_parallelism_allowed, uses_rows
    if uses_rows() or not frame_parallelism_allowed() or thread_count == 1 or len(frames) < 2:
        return 1
    from core import resource_policy as policy
    from core.multi_focus_fusion import memory_budget_bytes
    from core.source_frames import frame_resolution_bytes, source_cache_growth_bytes

    h, w = frames[0].shape[:2]
    if img_resize:
        w, h = map(int, img_resize)
    fixed = 4 * 1024 * 1024 + h * w * (12 if activity_only else 16)
    per_worker = h * w * 80
    if img_resize:
        for source in frames:
            sh, sw = source.shape[:2]
            channels = source.shape[2] if len(source.shape) == 3 else 1
            per_worker = max(per_worker, (sh * sw + h * w) * channels * 8)
    per_worker += max((frame_resolution_bytes(frame) for frame in frames), default=0)
    if algorithm != 'openfocus_a':
        fixed += source_cache_growth_bytes(frames)
    budget = min(memory_budget_bytes(), policy.frame_ram_budget(policy.probe_memory()))
    if fixed + 2 * per_worker > budget:
        return 1
    plan = policy.plan_execution(
        policy.Workload(algorithm=algorithm, frames=len(frames), height=h, width=w,
                        fixed_bytes=fixed, per_worker_bytes=per_worker,
                        outer_tasks=min(len(frames), OPENFOCUS_MAX_IN_FLIGHT_FRAMES)),
        preference='maximum' if thread_count is not None else 'balanced',
        user_threads=thread_count, ram_budget_override=budget)
    return plan.workers


def _ordered_frame_results(count, produce, workers, should_cancel):
    """Produce a worker-sized window and yield only in source-index order."""
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor, wait
    from threading import Event
    from core.registration import carry_warp_accelerator, deferred_alignment_pipeline
    from fusion_methods._openfocus_execution import _worker_native_limit

    stop = Event()

    def cancelled():
        return stop.is_set() or (should_cancel is not None and should_cancel())

    if workers <= 1:
        for index in range(count):
            _check_cancel(cancelled)
            yield index, produce(index, cancelled)
        return

    with deferred_alignment_pipeline() as timing_pipeline:
        from contextvars import copy_context
        produce = timing_pipeline.wrap_producer(carry_warp_accelerator(produce))
        scratch = capture_scratch()
        with ThreadPoolExecutor(max_workers=workers, initializer=_worker_native_limit) as pool:
            window = deque()
            next_index = 0
            try:
                while next_index < min(workers, count):
                    window.append(pool.submit(
                        copy_context().run, run_with_scratch, scratch, produce, next_index, cancelled))
                    next_index += 1
                index = 0
                while window:
                    _check_cancel(cancelled)
                    for pending in window:
                        if pending.done() and pending.exception() is not None:
                            pending.result()
                    if not window[0].done():
                        with timing_pipeline.wait_scope():
                            wait((window[0],), timeout=0.05)
                        continue
                    future = window.popleft()
                    result = future.result()
                    del future
                    _check_cancel(cancelled)
                    yield index, result
                    del result
                    index += 1
                    _check_cancel(cancelled)
                    if next_index < count:
                        window.append(pool.submit(
                            copy_context().run, run_with_scratch, scratch, produce, next_index, cancelled))
                        next_index += 1
            finally:
                stop.set()
                for future in window:
                    future.cancel()
                window.clear()


def _prepare_frame(frame, img_resize, should_cancel):
    """Convert one frame in rows; retain conversion-before-resize semantics."""
    _check_cancel(should_cancel)
    from core.source_frames import resolve_frame
    frame = np.asarray(resolve_frame(frame))
    if img_resize is None:
        if frame.dtype == np.float32:
            return frame
        result = create_frame(frame.shape, np.float32)
        for start in range(0, frame.shape[0], 128):
            _check_cancel(should_cancel)
            rows = slice(start, min(frame.shape[0], start + 128))
            result[rows] = (frame[rows].astype(np.float32) * (255.0 / 65535.0)
                            if frame.dtype == np.uint16 else frame[rows])
        return result
    if frame.dtype == np.uint16:
        frame = _prepare_frame(frame, None, should_cancel)
    w, h = img_resize
    frame = cv2.resize(frame, (int(w), int(h)), interpolation=cv2.INTER_AREA)
    return frame if frame.dtype == np.float32 else frame.astype(np.float32)


def _luminance(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    take = min(img.shape[2], 3)
    if take == 1:
        return img[:, :, 0]
    weights = np.array([0.114, 0.587, 0.299], dtype=np.float32)[:take]
    out = cv2.transform(img[:, :, :take], weights.reshape(1, -1))
    return out if out.ndim == 2 else out[:, :, 0]


def _window_variance(gray: np.ndarray, radius: int) -> np.ndarray:
    """Compute local window variance via separable box blur."""
    k = max(1, int(radius)) * 2 + 1
    mean = cv2.blur(gray, (k, k))
    mean_sq = cv2.blur(gray * gray, (k, k))
    return np.maximum(mean_sq - mean * mean, 0.0)


def frame_sharpness_curve(frames, radius: int = 3, max_dim: int = 256):
    """Return per-frame mean window variance on downsampled luma (diagnostic only)."""
    curve = []
    for f in frames:
        g = _luminance(np.asarray(f).astype(np.float32))
        h, w = g.shape[:2]
        if max(h, w) > max_dim:
            s = max_dim / float(max(h, w))
            g = cv2.resize(g, (max(1, int(round(w * s))), max(1, int(round(h * s)))),
                           interpolation=cv2.INTER_AREA)
        curve.append(float(_window_variance(g, radius).mean()))
    return np.asarray(curve, np.float64)


def detect_stack_flip(curve, min_frames: int = 5, threshold: float = -0.7,
                      min_range: float = 0.10) -> bool:
    """Return True when sharpness decreases monotonically along frame order."""
    c = np.asarray(curve, np.float64)
    n = int(c.size)
    if n < min_frames:
        return False
    med = float(np.median(c))
    if med <= 0.0 or float(c.max() - c.min()) / med < min_range:
        return False
    ranks = np.argsort(np.argsort(c)).astype(np.float64)
    idx = np.arange(n, dtype=np.float64)
    idx -= idx.mean()
    ranks -= ranks.mean()
    denom = float(np.sqrt((idx * idx).sum() * (ranks * ranks).sum()))
    return False if denom <= 0.0 else float((idx * ranks).sum() / denom) <= threshold


def sort_frames_for_openfocus(frames, mode: str = "asc"):
    """Normalize frame order by mode ('asc', 'desc', or 'off'); returns (frames, flipped)."""
    frames = list(frames)
    if mode == "desc" and len(frames) > 1:
        return frames[::-1], True
    return frames, False
