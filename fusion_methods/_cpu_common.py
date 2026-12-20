"""Shared CPU execution, cancellation, border, and buffer helpers for fusion methods."""
from collections import deque
import concurrent.futures
import os
import numpy as np
from core.frame_storage import run_with_scratch

U8_NORM_LUT = np.arange(256, dtype=np.float32) / np.float32(255.0)
EMPTY_F32_LUT = np.empty(0, dtype=np.float32)
ROW_PARALLEL_PIXELS = 512 * 512

def norm_mode_and_array(raw):
    contig = raw if type(raw) is np.ndarray else (raw.view(np.ndarray) if isinstance(raw, np.ndarray) else np.ascontiguousarray(raw))
    if not contig.flags.c_contiguous:
        contig = np.ascontiguousarray(contig)
    if contig.dtype == np.uint8:
        return 0, contig
    if contig.dtype == np.uint16:
        return 1, contig
    return 2, (contig if contig.dtype == np.float32 else contig.astype(np.float32))

def check_cancel(should_cancel) -> None:
    if should_cancel is not None and should_cancel():
        from core.registration import RegistrationCancelled
        raise RegistrationCancelled()

def resolve_uncached(source, should_cancel=None):
    from core.source_frames import resolve_frame, without_source_cache_growth
    with without_source_cache_growth():
        return resolve_frame(source, should_cancel=should_cancel)

def monotonic_progress(progress_callback):
    if progress_callback is None:
        return None
    reported = -1

    def _report(index, total):
        nonlocal reported
        if index > reported:
            progress_callback(index, total)
            reported = index

    return _report

def resolve_workers(thread_count, default_cap: int = 12) -> int:
    default = min(default_cap, max(1, os.cpu_count() or 4))
    if thread_count is None:
        return default
    try:
        return max(1, int(thread_count))
    except (TypeError, ValueError):
        return default

def dispatch_strips(executor, workers: int, start: int, stop: int, fn, cancel_fn, min_rows: int = 32) -> None:
    total = stop - start
    if total <= 0:
        return
    strips = 1 if (workers <= 1 or executor is None or total < min_rows * 2) else min(workers, max(1, total // min_rows))
    if strips <= 1:
        fn(start, stop)
        return
    step = (total + strips - 1) // strips
    futures = [executor.submit(fn, y, min(stop, y + step)) for y in range(start, stop, step)]
    pending = set(futures)
    try:
        while pending:
            cancel_fn()
            done, pending = concurrent.futures.wait(pending, timeout=0.05, return_when=concurrent.futures.FIRST_COMPLETED)
            for fut in done:
                fut.result()
    except BaseException:
        for fut in futures:
            fut.cancel()
        concurrent.futures.wait(futures)
        raise

def reflect_span(lo: int, hi: int, rad: int, n: int, *, reflect101: bool = False):
    if rad <= 0 or n <= 1:
        return lo, hi
    if n <= 2 * rad + 1:
        return 0, n
    r_lo, r_hi = max(0, lo - rad), min(n, hi + rad)
    if lo < rad:
        r_hi = max(r_hi, min(n, rad - lo + (1 if reflect101 else 0)))
    if hi > n - rad:
        r_lo = min(r_lo, max(0, (2 * (n - 1) - (hi - 1 + rad)) if reflect101 else (2 * n - hi - rad)))
    return r_lo, r_hi

def gf_bounds(lo_win: int, hi_win: int, rad: int, n: int):
    if n <= 2 * rad + 1:
        return 0, n, 0, n
    a0, a1 = max(0, lo_win - rad), min(n, hi_win + rad + 1)
    return a0, a1, max(0, a0 - rad), min(n, a1 + rad)

def valid_raw_channels(raw) -> bool:
    return raw.ndim == 2 or (raw.ndim == 3 and raw.shape[2] in (3, 4))

def normalized_pixels(img, channel=None, rows=None):
    if rows is not None:
        img = img[rows]
    if channel is not None:
        img = img[:, :, channel]
    if img.dtype == np.uint16:
        img = img.astype(np.float32) * (255.0 / 65535.0)
    return img.astype(np.float32) / 255.0

def compute_prefetch_slots(num_items: int, pixels: int, staging_bytes_per_px: int, thread_count: int, max_slots: int = 2) -> int:
    if num_items <= 0:
        return 0
    from core import resource_policy as _rp
    from fusion_methods import _frame_prefetch
    frame_est = max(1, pixels * 3 * 2)
    return _frame_prefetch.prefetch_window(_rp.ram_ceiling(_rp.probe_memory()), pixels * staging_bytes_per_px + frame_est,
                                           frame_est, num_items, max_slots=max_slots, thread_count=thread_count)

def iter_prefetched_indices(indices, stack_ori, prefetch_slots: int, scratch, resolve_raw, should_cancel, *,
                            progress_callback=None, progress_offset: int = 0, total_steps: int = 0, total_items: int = 0):
    from fusion_methods import _frame_prefetch
    sources = [stack_ori[i] for i in indices]
    slots = min(prefetch_slots, max(0, len(indices) - 1)) if indices else 0
    pref = _frame_prefetch._iter_prefetched(sources, lambda pos, _src, cancelled: run_with_scratch(scratch, resolve_raw, indices[pos], cancelled),
                                            enabled=slots > 0, should_cancel=should_cancel, max_in_flight=max(1, slots))
    next_p = 0
    try:
        for pos, raw in pref:
            idx = indices[pos]
            while next_p < idx:
                if progress_callback is not None:
                    progress_callback(progress_offset + next_p + 1, total_steps)
                next_p += 1
            check_cancel(should_cancel)
            yield idx, raw
            del raw
            if progress_callback is not None:
                progress_callback(progress_offset + idx + 1, total_steps)
            next_p = idx + 1
        while next_p < total_items:
            if progress_callback is not None:
                progress_callback(progress_offset + next_p + 1, total_steps)
            next_p += 1
    finally:
        pref.close()

def reduce_active_bboxes(row_parallel: bool, strip_pool, row_workers: int, h: int, w: int, num_imgs: int, bbox_fn, idx_map):
    if not row_parallel:
        return bbox_fn(idx_map, num_imgs, 0, h)
    step = max(64, (h + row_workers - 1) // row_workers)
    futs = [strip_pool.submit(bbox_fn, idx_map, num_imgs, y, min(h, y + step)) for y in range(0, h, step)]
    wins = np.zeros(num_imgs, np.int64)
    ymin, ymax = np.full(num_imgs, h, np.int32), np.full(num_imgs, -1, np.int32)
    xmin, xmax = np.full(num_imgs, w, np.int32), np.full(num_imgs, -1, np.int32)
    for fut in futs:
        w_p, y0_p, y1_p, x0_p, x1_p = fut.result()
        wins += w_p
        np.minimum(ymin, y0_p, out=ymin)
        np.maximum(ymax, y1_p, out=ymax)
        np.minimum(xmin, x0_p, out=xmin)
        np.maximum(xmax, x1_p, out=xmax)
    return wins, ymin, ymax, xmin, xmax

def run_bounded_window(indices, max_workers: int, scratch, worker_fn, on_result, cancel_fn) -> None:
    from contextvars import copy_context
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        window, pos, n = deque(), 0, len(indices)
        try:
            while pos < n or window:
                cancel_fn()
                while pos < n and len(window) < max_workers:
                    idx = indices[pos]
                    window.append((idx, pool.submit(
                        copy_context().run, run_with_scratch, scratch, worker_fn, idx)))
                    pos += 1
                for _, pending in window:
                    if pending.done() and pending.exception() is not None:
                        pending.result()
                idx, fut = window[0]
                if not fut.done():
                    concurrent.futures.wait((fut,), timeout=0.05)
                    continue
                window.popleft()
                res = fut.result()
                del fut
                cancel_fn()
                on_result(idx, res)
                del res
        finally:
            for _, fut in window:
                fut.cancel()
            window.clear()

def try_gpu_fuse(fuse_cls, *args, device_callback=None, fallback_logger=None,
                 fallback_label=None, fallback_shape=None, **kwargs):
    from core.source_frames import SOURCE_CACHE
    from fusion_methods._openfocus_gpu import GpuError, log_fallback
    gpu = None
    try:
        gpu = fuse_cls()
        result = gpu.fuse(*args, **kwargs)
        if device_callback is not None:
            device_callback(gpu.device_name)
        return result
    except GpuError as exc:
        if getattr(kwargs.get('device_ingest'), 'is_streaming', False):
            raise
        if fallback_logger is not None:
            from utils.logging_setup import get_logger
            cause = f': {exc.__cause__}' if exc.__cause__ is not None else ''
            get_logger(fallback_logger).warning(
                '%s GPU fallback to CPU for shape=%s device=%s: %s%s',
                fallback_label or fuse_cls.__name__, fallback_shape,
                getattr(gpu, 'device_name', 'OpenCL'), exc, cause)
        else:
            log_fallback(exc)
        return None
    finally:
        SOURCE_CACHE.clear()
