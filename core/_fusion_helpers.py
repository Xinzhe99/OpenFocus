"""Helper primitives for multi-focus fusion, extracted from :mod:`core.multi_focus_fusion`."""

import concurrent.futures
import contextvars
import os
import sys
import threading
from contextlib import nullcontext
from typing import List, Optional, Tuple

import numpy as np

from constants import FUSION_IMAGE_EXTS as _IMAGE_EXTS
from core import frame_resolution_cache as _frc, image_loader, raw_proxy, resource_policy as policy, source_frames
from core.frame_storage import (ScratchSpaceError, capture_scratch, create_frame, run_with_scratch,
                                store_frame)
from core.registration import _check_cancel, carry_warp_accelerator
from utils.image_utils import apply_exposure_gain
from utils.logging_setup import log_debug
from utils.sorting import natural_sort_key

_PLANNED_TILE_OVERLAP_FLOOR = 128


def _memory_budget_bytes() -> int:
    mff = sys.modules.get('core.multi_focus_fusion')
    if mff is not None and hasattr(mff, 'memory_budget_bytes'):
        return mff.memory_budget_bytes()
    return policy.ram_ceiling(policy.probe_memory())


def _list_dir_images(directory: str) -> List[str]:
    return [f for f in sorted(os.listdir(directory), key=natural_sort_key) if f.lower().endswith(_IMAGE_EXTS)]


def _reuse_only_ctx(condition: bool = True):
    scope = _frc.current() if condition else None
    return scope.reuse_only() if isinstance(scope, _frc.ScopedCache) else nullcontext()


def _root_source_frame(frame):
    while isinstance(frame, source_frames.ProcessedFrame):
        frame = frame.source
    return frame


def _tile_axis_starts(length, block, overlap, grid=1):
    grid = 1 if (grid := max(1, int(grid))) and (block < grid or (overlap and block - grid < 2 and length > block)) else grid
    step = max(grid, ((max(1, block - overlap)) // grid) * grid) if grid > 1 else max(1, block - overlap)
    last, starts = ((length - block + grid - 1) // grid) * grid, []
    for start in range(0, length, step):
        start = min(start, last)
        if not starts or start != starts[-1]:
            starts.append(start)
    return starts


def _effective_tile_overlap(overlap, block):
    overlap = max(0, min(int(overlap), int(block) // 2))
    return 0 if overlap == 1 else overlap


def _has_lazy_raw_source(frame) -> bool:
    cur = frame
    while isinstance(cur, source_frames.ProcessedFrame):
        if isinstance(cur, (source_frames.PreparedFrame, source_frames.RetainedFrame)):
            return False
        cur = cur.source
    return (isinstance(cur, source_frames.SourceFrame) and not isinstance(cur, (source_frames.PreparedFrame, source_frames.RetainedFrame))
            and bool(cur.raw_sensor_shape or cur.linear_metadata is not None))


def _uncached_raw_targets(frames, scope, should_cancel):
    return [(idx, f) for idx, f in enumerate(frames)
            if not source_frames.frame_has_mapped_pixels(f) and not source_frames.is_direct_rgb_tiff(f)
            and _has_lazy_raw_source(f) and (scope is None or scope.get(f, should_cancel=should_cancel) is None)]


class _SlidingRawPrefetcher:
    def __init__(self, targets, depth: int, should_cancel, *, omp_workers: int):
        self._targets, self._depth = list(targets), max(1, int(depth))
        self._should_cancel, self._omp_workers = should_cancel, max(1, int(omp_workers))
        self._scratch, self._lock, self._stop = capture_scratch(), threading.Lock(), threading.Event()
        self._pool: Optional[concurrent.futures.ThreadPoolExecutor] = None
        self._futures, self._submitted, self._next_pos, self._max_in_flight = {}, set(), 0, 0
        self._wrapped_resolve = carry_warp_accelerator(self._decode_one)

    def _cancelled(self) -> bool:
        return self._stop.is_set() or (self._should_cancel is not None and self._should_cancel())

    def _decode_one(self, orig_frame):
        def _run():
            with policy.reserve_decode_bytes(raw_proxy.estimate_raw_full_decode_bytes(orig_frame)), raw_proxy.raw_decode_openmp_scope(self._omp_workers):
                return source_frames.resolve_frame(orig_frame, should_cancel=self._cancelled)
        return run_with_scratch(self._scratch, _run)

    def _fill_locked(self) -> None:
        if self._stop.is_set() or self._pool is None:
            return
        while self._next_pos < len(self._targets) and len(self._futures) < self._depth:
            idx, orig_frame = self._targets[self._next_pos]
            self._next_pos += 1
            if idx not in self._submitted:
                self._submitted.add(idx)
                self._futures[idx] = self._pool.submit(contextvars.copy_context().run, self._wrapped_resolve, orig_frame)
                self._max_in_flight = max(self._max_in_flight, len(self._futures))

    def start(self) -> None:
        with self._lock:
            if not self._stop.is_set() and self._pool is None:
                self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=self._depth, thread_name_prefix="raw-prefetch")
                self._fill_locked()

    def take(self, idx: int, orig_frame):
        _check_cancel(self._should_cancel)
        with self._lock:
            if (fut := self._futures.pop(idx, None)) is None:
                self._submitted.add(idx)
                self._fill_locked()
        if fut is None:
            with raw_proxy.raw_decode_openmp_scope(self._omp_workers):
                return source_frames.resolve_frame(orig_frame, should_cancel=self._should_cancel)
        while not fut.done():
            if self._should_cancel is not None and self._should_cancel():
                self.close()
                _check_cancel(self._should_cancel)
            concurrent.futures.wait((fut,), timeout=0.05)
        result = fut.result()
        with self._lock:
            self._fill_locked()
        return result

    def close(self) -> None:
        self._stop.set()
        with self._lock:
            pending, pool = list(self._futures.values()), self._pool
            self._futures.clear()
            self._pool = None
        for fut in pending:
            fut.cancel()
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)


def _prepare_raw_prefetch_sources(frames, should_cancel, *, image_shape: Tuple[int, int],
                                  use_gpu: bool, allow_pool: bool = True, requested_thread_count: Optional[int]):
    if not (targets := _uncached_raw_targets(frames, _frc.current(), should_cancel)):
        return frames, None
    target_indices = {idx for idx, _ in targets}
    per_slot = max(source_frames.frame_resolution_bytes(f, metadata_only=True) for _, f in targets)
    decode_workspace = max(per_slot, max(raw_proxy.estimate_raw_full_decode_bytes(f) for _, f in targets))
    h, w = image_shape
    if not allow_pool:
        depth, omp_single = 1, (2 if (h * w >= 30_000_000 and use_gpu) else 3 if use_gpu else 4)
    else:
        max_depth = min(2 if (h * w >= 30_000_000 and use_gpu) else 3, max(1, int(requested_thread_count))) if requested_thread_count else (2 if (h * w >= 30_000_000 and use_gpu) else 3)
        from core import raw_sessions
        slot_cost = max(per_slot + decode_workspace, 64 * 1024 * 1024)

        def depth_for(extra):
            snapshot = raw_sessions.with_kept_memory(policy.probe_memory(), extra)
            budget = policy.ram_ceiling(snapshot) if extra else _memory_budget_bytes()
            depth = min(max_depth, len(targets), max(1, max(0, budget - min(512 * 1024 * 1024, budget // 4)) // slot_cost),
                        max(1, policy.available_decode_budget(snapshot) // slot_cost))
            while depth > 1:
                try:
                    policy.require_memory(depth * max(slot_cost, 1), snapshot, user_limit=budget)
                    break
                except policy.ResourceLimitError:
                    depth -= 1
            return depth

        # Kept RAW sessions must not lower the prefetch depth.
        depth = raw_sessions.match_plan(depth_for)
        log_debug('raw_prefetch_depth', depth=depth, frames=len(targets), slot_bytes=slot_cost)
        omp_single = min(4, max(1, int(requested_thread_count or 4)))
    prefetcher = _SlidingRawPrefetcher(targets, depth, should_cancel, omp_workers=(min(8, depth * 3) if not use_gpu else depth * 2)) if depth >= 2 else None
    def _make_resolver(i, orig):
        def _run(_unused):
            if prefetcher is not None:
                return prefetcher.take(i, orig)
            with raw_proxy.raw_decode_openmp_scope(omp_single):
                return source_frames.resolve_frame(orig, should_cancel=should_cancel)
        return _run
    wrapped = [
        source_frames.process_frame(np.empty((0,), dtype=f.dtype), _make_resolver(idx, f), shape=f.shape,
                                    should_cancel=should_cancel, scratch_bytes=source_frames.frame_resolution_bytes(f, metadata_only=True),
                                    store_source=False)
        if idx in target_indices else f for idx, f in enumerate(frames)]
    return wrapped, prefetcher


def _materialize_streaming_stack(frames, should_cancel):
    if not (pending := [idx for idx, _ in _uncached_raw_targets(frames, _frc.current(), should_cancel)]) or sum(source_frames.frame_resolution_bytes(frames[i], metadata_only=True) for i in pending) > policy.frame_ram_budget(policy.probe_memory()) // 2:
        return frames
    per_worker = max(1, max((source_frames.frame_resolution_bytes(frames[i], metadata_only=True) for i in pending), default=0)
                     + max((int(getattr(frames[i], 'nbytes', 0)) for i in pending), default=0))
    workers = max(1, min(4, len(pending), max(per_worker, _memory_budget_bytes()) // per_worker))
    scratch, result = capture_scratch(), list(frames)
    def _resolve_one(idx: int):
        _check_cancel(should_cancel)
        with source_frames.without_source_cache_growth(), raw_proxy.raw_decode_openmp_scope(workers):
            arr = source_frames.resolve_frame(frames[idx], should_cancel=should_cancel)
        _check_cancel(should_cancel)
        return store_frame(arr)
    work_fn = carry_warp_accelerator(_resolve_one)
    try:
        with _reuse_only_ctx():
            if workers == 1:
                for idx in pending:
                    result[idx] = work_fn(idx)
            else:
                with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                    from contextvars import copy_context
                    futures = {idx: pool.submit(copy_context().run, run_with_scratch, scratch, work_fn, idx) for idx in pending}
                    try:
                        for idx in pending:
                            _check_cancel(should_cancel)
                            result[idx] = futures[idx].result()
                    finally:
                        for fut in futures.values():
                            fut.cancel()
        return result
    except ScratchSpaceError:
        log_debug('streaming_stack_materialize_skipped', reason='scratch space exhausted')
        return frames


def _planned_tile_overlap(overlap, admitted_block, planned_block):
    overlap, admitted_block, planned_block = max(0, int(overlap)), int(admitted_block), int(planned_block)
    if admitted_block <= 0 or planned_block >= admitted_block:
        return overlap
    mff = sys.modules.get('core.multi_focus_fusion')
    floor = getattr(mff, '_PLANNED_TILE_OVERLAP_FLOOR', _PLANNED_TILE_OVERLAP_FLOOR)
    return max((overlap * planned_block + admitted_block // 2) // admitted_block, min(overlap, floor))


def _ai_effective_tiling(n_frames, block_size, h, w, overlap, batch_pref, min_tile_edge=1):
    from fusion_methods.neural_common import ATTENTION_PAD_ALIGN
    block = max(1, min(int(block_size), int(h), int(w)))
    overlap = _effective_tile_overlap(overlap, block)
    def starts(length):
        values = sorted(set(_tile_axis_starts(length, block, overlap, ATTENTION_PAD_ALIGN)))
        return sorted(set(values[:-1] + [length - block])) if length - values[-1] < min_tile_edge else values
    return block, 1, [(x, y, min(x + block, w), min(y + block, h)) for y in starts(int(h)) for x in starts(int(w))]


def _resolve_model_weights(model_path, default_weights):
    from utils.weights import weights_path
    return weights_path(os.path.basename(default_weights)) if (not model_path or model_path == default_weights) else model_path


def _native_normalize_f32():
    try:
        from core._native import load_native
        native = load_native()
        return None if native is None else getattr(native, "of_normalize_f32_rows", None)
    except (ImportError, OSError, RuntimeError, AttributeError, ValueError, TypeError):
        return None


def _normalize_float_image(frame, should_cancel=None, out=None):
    if (not isinstance(frame, np.ndarray) or frame.ndim not in (2, 3)
            or frame.dtype not in (np.uint8, np.uint16, np.float64)
            or (frame.ndim == 3 and frame.shape[2] <= 0)):
        return None
    native = _native_normalize_f32()
    if native is None:
        return None
    if out is None:
        out = np.empty(frame.shape, dtype=np.float32)
    if out.dtype != np.float32 or out.shape != frame.shape or not out.flags.c_contiguous:
        return None
    scale = 255.0 / 65535.0 if frame.dtype == np.uint16 else 1.0
    height = frame.shape[0]
    try:
        if should_cancel is None:
            if native(frame, out, 0, height, scale, 0) != 0:
                return None
        else:
            for y in range(0, height, 128):
                _check_cancel(should_cancel)
                if native(frame, out, y, min(y + 128, height), scale, 1) != 0:
                    return None
    except (ImportError, OSError, RuntimeError, AttributeError, ValueError, TypeError):
        return None
    return out


def _normalize_fuse_input(images):
    if not any(frame.dtype == np.uint16 for frame in images):
        return images, False
    out = []
    for frame in images:
        if frame.dtype == np.uint16:
            normalized = _normalize_float_image(frame)
            out.append(normalized if normalized is not None else frame.astype(np.float32) * (255.0 / 65535.0))
        elif frame.dtype == np.float32:
            out.append(frame)
        else:
            normalized = _normalize_float_image(frame)
            out.append(normalized if normalized is not None else frame.astype(np.float32))
    return out, True


def _normalize_float_frame(frame, should_cancel):
    if frame.dtype == np.float32:
        return frame, False
    out = create_frame(frame.shape, np.float32)
    if _normalize_float_image(frame, should_cancel, out=out) is not None:
        return out, True
    for y in range(0, frame.shape[0], 128):
        _check_cancel(should_cancel)
        strip = frame[y:y + 128].astype(np.float32)
        if frame.dtype == np.uint16:
            strip *= 255.0 / 65535.0
        out[y:y + 128] = strip
    return out, True


def _crop_dir_frames(img_dir, files, coords, ram_budget, should_cancel, exposure_gains=None, *, store_output=False):
    crops = []
    for idx, name in enumerate(files):
        _check_cancel(should_cancel)
        path = os.path.join(img_dir, name)
        image_loader.admit_image_decode(path, user_limit=ram_budget)
        if (full := image_loader.decode_image(path)) is None:
            raise RuntimeError(f"Unable to read image: {path if store_output else name}")
        region = full[coords[1]:coords[3], coords[0]:coords[2]] if coords is not None else full
        crop = store_frame(region) if store_output else region.copy()
        del full
        crops.append(apply_exposure_gain(crop, exposure_gains[idx]) if exposure_gains is not None else crop)
    return crops


def _wait_next_tiles(window, fast_unordered: bool):
    """Pop completed tile futures in completion order, or strict FIFO when requested."""
    if not fast_unordered:
        return [window.popleft().result()]
    done, rest = concurrent.futures.wait(window, return_when=concurrent.futures.FIRST_COMPLETED)
    window.clear()
    window.extend(rest)
    return [fut.result() for fut in done]
