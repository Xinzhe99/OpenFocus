import concurrent.futures
import contextvars
import importlib
import os
import threading
import time
from contextlib import nullcontext
from dataclasses import replace
from typing import Any, List, Optional, Tuple, Union

import numpy as np

from constants import FRAME_RAM_BUDGET_BYTES, TILE_BLOCK_SIZE, TILE_OVERLAP, TILE_THRESHOLD
from core import exposure_proxy, frame_resolution_cache as _frc, frame_storage as _fs, image_loader, raw_proxy, resource_policy as policy, source_frames
from core.algorithm_adapters import _stack_footprint_exceeds
from core.algorithms import FUSION_DEFAULT, _NEURAL_TILE_RUNNERS, get_fusion, resolve_fusion_parameters, resolve_runner
from core.frame_storage import (capture_scratch, create_frame, create_transient_frame, is_mapped_frame,
                                run_with_scratch, store_frame)
from core.registration import RegistrationCancelled, _check_cancel, carry_warp_accelerator
from core.render_context import FusionDetails
from core.render_device import RenderDevice
from utils import memory
from utils.image_utils import _exposure_lut, apply_exposure_gain, normalize_fuse_input
from utils.logging_setup import get_logger, log_action, log_debug
from utils.performance_profile import current as _profile
from utils.sorting import natural_sort_key

logger = get_logger(__name__)

_DEFAULT_TILE_ENABLED, _DEFAULT_TILE_BLOCK_SIZE, _DEFAULT_TILE_OVERLAP, _DEFAULT_TILE_THRESHOLD = True, TILE_BLOCK_SIZE, TILE_OVERLAP, TILE_THRESHOLD
_DEFAULT_AI_BATCH_SIZE, _PREPARED_CACHE_BYTES, _MAX_NEURAL_CHUNK_BYTES, _PLANNED_TILE_OVERLAP_FLOOR = 2, 2 * 1024 ** 3, 256 * 1024 ** 2, 128
_IMAGE_EXTS = ('.png', '.jpg', '.jpeg', '.jpe', '.jfif', '.webp', '.tif', '.tiff', '.bmp')
_OPENFOCUS_FAMILY = frozenset(('openfocus_a', 'openfocus_b', 'openfocus_c'))
_NATIVE_U16_ALGOS = frozenset(('dct', 'guided_filter', 'gfgfgf', 'dtcwt'))

_STACKMFF_AVAILABLE_CACHE = _NEURAL_DEVICE_KIND = _OPENFOCUS_GPU_NAME = None


def set_tile_mode(enabled: bool):
    global _DEFAULT_TILE_ENABLED
    _DEFAULT_TILE_ENABLED = bool(enabled)


def set_tile_params(block_size: Optional[int] = None, overlap: Optional[int] = None, threshold: Optional[int] = None):
    global _DEFAULT_TILE_BLOCK_SIZE, _DEFAULT_TILE_OVERLAP, _DEFAULT_TILE_THRESHOLD
    if block_size is not None:
        _DEFAULT_TILE_BLOCK_SIZE = max(1, int(block_size))
    if overlap is not None:
        _DEFAULT_TILE_OVERLAP = max(0, int(overlap))
    if threshold is not None:
        _DEFAULT_TILE_THRESHOLD = max(1, int(threshold))


def get_tile_params() -> dict:
    return {'tile_enabled': bool(_DEFAULT_TILE_ENABLED), 'tile_block_size': int(_DEFAULT_TILE_BLOCK_SIZE),
            'tile_overlap': int(_DEFAULT_TILE_OVERLAP), 'tile_threshold': int(_DEFAULT_TILE_THRESHOLD)}


def is_ai_fusion_available() -> bool:
    global _STACKMFF_AVAILABLE_CACHE
    if _STACKMFF_AVAILABLE_CACHE is None:
        try:
            _STACKMFF_AVAILABLE_CACHE = importlib.util.find_spec('onnxruntime') is not None
        except (ImportError, ValueError):
            _STACKMFF_AVAILABLE_CACHE = False
    return _STACKMFF_AVAILABLE_CACHE


def ensure_neural_device_kind():
    global _NEURAL_DEVICE_KIND
    try:
        from fusion_methods.neural_runtime import resolve_device
        kind = resolve_device(True)
        _NEURAL_DEVICE_KIND = kind if kind != 'CPU' else 'N/A'
    except Exception:
        get_logger(__name__).exception('Neural provider detection failed')
        _NEURAL_DEVICE_KIND = 'N/A'
    return _NEURAL_DEVICE_KIND


def neural_device_kind():
    from fusion_methods.neural_runtime import cached_device
    kind = cached_device()
    return ('N/A' if kind == 'CPU' else kind) if kind is not None else _NEURAL_DEVICE_KIND


def openfocus_gpu_available():
    return None if _OPENFOCUS_GPU_NAME is None else bool(_OPENFOCUS_GPU_NAME)


def openfocus_gpu_name():
    return _OPENFOCUS_GPU_NAME or None


def ensure_openfocus_gpu_available():
    global _OPENFOCUS_GPU_NAME
    if _OPENFOCUS_GPU_NAME is None:
        from fusion_methods._openfocus_gpu import probe_device_name
        _OPENFOCUS_GPU_NAME = probe_device_name()
    return bool(_OPENFOCUS_GPU_NAME)


def short_render_device_name(report):
    names = []
    for device in report.replace(' / ', ' + ').split(' + '):
        if device.startswith('OpenCL: '):
            device = device.removeprefix('OpenCL: ')
        else:
            backend, sep, model = device.partition(' (')
            if sep and model.endswith(')') and backend in ('DirectML', 'CUDA', 'ROCm', 'OpenVINO GPU', 'CoreML'):
                device = model[:-1]
        if device not in names:
            names.append(device)
    return ' + '.join(names)


def estimate_peak_bytes(algorithm: str, frames, block_size: int = None, workers: int = 1,
                        height: int = None, width: int = None) -> int:
    if not frames or getattr(frames[0], "ndim", 0) < 2:
        return 0
    first, spec, estimates = frames[0], get_fusion(algorithm), {}
    h = int(height) if height is not None else first.shape[0]
    w = int(width) if width is not None else first.shape[1]
    if spec.resource_estimator:
        fixed, per_worker = resolve_runner(spec.resource_estimator)(
            block_size or h, block_size or w, resolve_fusion_parameters(algorithm), len(frames))
        estimates = {'fixed_bytes': fixed, 'per_worker_bytes': per_worker}
    fixed, per_worker = policy.estimate_working_set(policy.Workload(
        algorithm=algorithm, frames=len(frames), height=h, width=w,
        channels=min(3, first.shape[2]) if first.ndim == 3 else 1,
        itemsize=np.dtype(first.dtype).itemsize, block_size=block_size, **estimates))
    return fixed + max(1, int(workers)) * per_worker


def memory_budget_bytes() -> int:
    return policy.ram_ceiling(policy.probe_memory())


memory.configure_opencv_memory()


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
        max_depth = min(2 if (h * w >= 30_000_000 and use_gpu) else 3, max(1, int(requested_thread_count))) if requested_thread_count is not None else (2 if (h * w >= 30_000_000 and use_gpu) else 3)
        budget, snapshot = memory_budget_bytes(), policy.probe_memory()
        slot_cost = max(per_slot + decode_workspace, 64 * 1024 * 1024)
        depth = min(max_depth, len(targets), max(1, max(0, budget - min(512 * 1024 * 1024, budget // 4)) // slot_cost), max(1, policy.available_decode_budget(snapshot) // slot_cost))
        while depth > 1:
            try:
                policy.require_memory(depth * max(slot_cost, 1), snapshot, user_limit=budget)
                break
            except policy.ResourceLimitError:
                depth -= 1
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
    workers = max(1, min(4, len(pending), max(per_worker, memory_budget_bytes()) // per_worker))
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
                    futures = {idx: pool.submit(run_with_scratch, scratch, work_fn, idx) for idx in pending}
                    try:
                        for idx in pending:
                            _check_cancel(should_cancel)
                            result[idx] = futures[idx].result()
                    finally:
                        for fut in futures.values():
                            fut.cancel()
        return result
    except _fs.ScratchSpaceError:
        log_debug('streaming_stack_materialize_skipped', reason='scratch space exhausted')
        return frames


def _planned_tile_overlap(overlap, admitted_block, planned_block):
    overlap, admitted_block, planned_block = max(0, int(overlap)), int(admitted_block), int(planned_block)
    if admitted_block <= 0 or planned_block >= admitted_block:
        return overlap
    return max((overlap * planned_block + admitted_block // 2) // admitted_block, min(overlap, _PLANNED_TILE_OVERLAP_FLOOR))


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


def _normalize_float_frame(frame, should_cancel):
    if frame.dtype == np.float32:
        return frame, False
    out = create_frame(frame.shape, np.float32)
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


class MultiFocusFusion:
    """多焦点图像融合统一接口类"""

    BASE_CORRECTION_SIGMA = 32.0
    BASE_CORRECTION_DOWNSAMPLE = 8
    BASE_CORRECTION_DOWNSAMPLE_MIN_PIXELS = 65536

    @property
    def descriptor(self):
        return get_fusion(self.algorithm)

    def __init__(self, algorithm: str = FUSION_DEFAULT, use_gpu: bool = True, tile_enabled: bool = True,
                 tile_block_size: int = TILE_BLOCK_SIZE, tile_overlap: int = TILE_OVERLAP,
                 tile_threshold: int = TILE_THRESHOLD, ai_batch_size: int = 2, base_frame: str = "none",
                 sort_mode: str = "asc", exposure_match: bool = True, resource_preference: str = "balanced",
                 fusion_parameters=None, *, exposure_reference_index: int | None = None, exposure_match_rgb: bool = False):
        self._ensure_supported_algorithm(algorithm)
        self.algorithm, self.use_gpu = algorithm, bool(use_gpu)
        self.fusion_parameters = resolve_fusion_parameters(algorithm, fusion_parameters)
        self.fusion_details = self._actual_device = self.prepared_cache = self.ecc_warp_device = None
        self.device_transfer_counts = {}
        self._fallback_reasons, self._device_lock, self.registration_warp_devices = (), threading.Lock(), {}
        self.tile_enabled, self.tile_block_size = bool(tile_enabled), int(tile_block_size)
        self.tile_overlap, self.tile_threshold = int(tile_overlap), int(tile_threshold)
        self.ai_batch_size = max(1, int(ai_batch_size))
        self.base_frame = base_frame if base_frame in ("none", "last", "first") else "none"
        self.sort_mode = sort_mode if sort_mode in ("asc", "desc", "off") else "asc"
        self.exposure_match, self.exposure_reference_index = bool(exposure_match), exposure_reference_index
        self.exposure_match_rgb, self.deferred_alignment_seconds = bool(exposure_match_rgb), 0.0
        self.retain_aligned_pixels = self.retain_preparation = False
        from core.resource_policy import PREFERENCES
        self.resource_preference = resource_preference if resource_preference in PREFERENCES else "balanced"
        self._validate_environment()

    def _ensure_supported_algorithm(self, algorithm: str) -> None:
        get_fusion(algorithm)

    def _validate_environment(self):
        if self.descriptor.environment is not None:
            resolve_runner(self.descriptor.environment)(self)

    def _record_openfocus_device(self, device):
        with self._device_lock:
            if self._actual_device is None or self._actual_device == device:
                self._actual_device = device
            elif device not in self._actual_device.split(' / '):
                self._actual_device += ' / ' + device

    def _classical_kwargs(self, kwargs, *, with_gpu=True):
        out = dict(thread_count=kwargs.get('thread_count'), should_cancel=kwargs.get('should_cancel'),
                   progress_callback=kwargs.get('progress_callback'), device_callback=self._record_openfocus_device)
        if with_gpu:
            out['use_gpu'] = self.use_gpu
        for key in ('device_ingest', 'device_epilogue'):
            if kwargs.get(key) is not None:
                out[key] = kwargs[key]
        return out

    def _neural_kwargs(self, model_path, default_weights, should_cancel, progress_callback, kwargs):
        return (_resolve_model_weights(model_path, default_weights), self.use_gpu), dict(
            should_cancel=should_cancel, progress_callback=progress_callback,
            thread_count=kwargs.get('thread_count'), resource_preference=self.resource_preference,
            execution_plan=kwargs.get('execution_plan'), tile_plan=kwargs.get('tile_plan'))

    def _fuse_gfgfgf(self, input_source, img_resize=None, kernel_size: int = 7, **kwargs):
        try:
            from fusion_methods.gfg_fgf import gfgfgf_impl
        except Exception as exc:
            raise RuntimeError("GFG-FGF fusion requires the gfg_fgf module.") from exc
        return gfgfgf_impl(input_source, img_resize, kernel_size=kernel_size, **self._classical_kwargs(kwargs))

    def _fuse_openfocus_a(self, input_source, img_resize=None, radius: int = 8, **kwargs):
        from fusion_methods.openfocus_a import openfocus_a_impl
        return openfocus_a_impl(input_source, img_resize, kernel_size=2 * radius + 1, blend_smoothing=kwargs.get('smoothing', 4.),
                                live_preview=kwargs.get('live_preview'), **self._classical_kwargs(kwargs))

    def _fuse_openfocus_b(self, input_source, img_resize=None, radius: int = 8, **kwargs):
        from fusion_methods.openfocus_bc import openfocus_b_impl
        return openfocus_b_impl(
            input_source, img_resize, kernel_size=2 * radius + 1, depth_smoothing=kwargs.get('smoothing', 4.) * .24,
            depth_override=kwargs.get('depth_override'), _depth_override_is_codes=kwargs.get('_depth_override_is_codes', False),
            feather=kwargs.get('feather', 3), focus_callback=kwargs.get('focus_callback'),
            live_preview=kwargs.get('live_preview'), **self._classical_kwargs(kwargs))

    def _fuse_openfocus_c(self, input_source, img_resize=None, **kwargs):
        from fusion_methods.openfocus_bc import openfocus_c_impl
        return openfocus_c_impl(input_source, img_resize, blend_smoothing=kwargs.get('smoothing', 4.) * .6,
                                focus_callback=kwargs.get('focus_callback'), live_preview=kwargs.get('live_preview'),
                                **self._classical_kwargs(kwargs))

    def _base_frame_image(self, input_source, which: Optional[str] = None, exposure_gains=None,
                          deferred_exposure=False, *, should_cancel=None) -> Optional[np.ndarray]:
        which = which if which in ("last", "first") else self.base_frame
        pos, frame, gain = (-1 if which == "last" else 0), None, None
        if isinstance(input_source, (list, tuple)) and input_source:
            frame, gain = input_source[pos], (exposure_gains[pos] if exposure_gains else None)
        elif isinstance(input_source, str) and os.path.isdir(input_source) and (files := _list_dir_images(input_source)):
            gain, path = (exposure_gains[pos] if exposure_gains else None), os.path.join(input_source, files[pos])
            image_loader.admit_image_decode(path, user_limit=memory_budget_bytes())
            frame = image_loader.decode_image(path)
        if frame is None:
            return None
        frame = source_frames.resolve_frame(frame, should_cancel=should_cancel)
        if deferred_exposure and gain is not None and frame.dtype == np.uint8 and not any(i.dtype == np.uint16 for i in input_source):
            frame, gain = apply_exposure_gain(frame, gain), None
        out, _ = _normalize_float_frame(frame, should_cancel)
        return apply_exposure_gain(out, gain) if gain is not None and (isinstance(input_source, str) or deferred_exposure) else out

    def exposure_reference_for(self, frame_count: int) -> int | None:
        if not self.exposure_match or not frame_count:
            return None
        if (index := self.exposure_reference_index) is None:
            return frame_count - 1 if self.descriptor.sort_frames and self.sort_mode == 'desc' else 0
        if not 0 <= index < frame_count:
            raise ValueError('Exposure reference index is outside the input stack')
        return index

    def _maybe_sort_input(self, input_source, should_cancel=None):
        if self.sort_mode == "off" or not self.descriptor.sort_frames:
            return input_source
        from fusion_methods.openfocus_ab import _collect_images, sort_frames_for_openfocus
        if isinstance(input_source, (list, tuple)):
            frames, flipped = sort_frames_for_openfocus([f for f in input_source if f is not None], self.sort_mode)
        elif isinstance(input_source, str) and os.path.isdir(input_source):
            frames, flipped = sort_frames_for_openfocus(_collect_images(input_source, should_cancel=should_cancel), self.sort_mode)
        else:
            return input_source
        if flipped:
            logger.info("stack frames reversed per sort mode 'desc' "
                        "(OpenFocus family: base reference / depth labels now anchor to the other end).")
        return frames

    def _exposure_gains_for_source(self, input_source, should_cancel=None, *,
                                   normalize_uint16=False, reference_index=0, thread_count=None):
        from utils.image_utils import _exposure_gain_for_means, _exposure_mean
        _check_cancel(should_cancel)
        if isinstance(input_source, str) or not input_source:
            return []
        frames, scope, match_rgb = list(input_source), _frc.current(), self.exposure_match_rgb
        large_stack = not _frc.within_retention_limit(frames)
        def _measure(frame):
            _check_cancel(should_cancel)
            if isinstance(frame, np.ndarray):
                return _exposure_mean(frame, should_cancel, normalize_uint16=normalize_uint16, match_rgb=match_rgb)
            cached = scope.get(frame, should_cancel=should_cancel) if scope is not None else None
            cached = (frame.cached_pixels() if isinstance(frame, source_frames.SourceFrame) else None) if cached is None else cached
            if cached is not None:
                with _fs.frame_region(cached) as pixels:
                    return _exposure_mean(pixels, should_cancel, normalize_uint16=normalize_uint16, match_rgb=match_rgb)
            if (pm := exposure_proxy.raw_proxy_exposure_mean(frame, should_cancel,
                                                             normalize_uint16=normalize_uint16, match_rgb=match_rgb)) is not None:
                return pm
            if (jm := exposure_proxy.fast_proxy_exposure_mean(frame, should_cancel,
                                                              normalize_uint16=normalize_uint16, match_rgb=match_rgb)) is not None:
                return jm
            with _reuse_only_ctx(large_stack or not isinstance(frame, source_frames.SourceFrame)), (
                    source_frames.without_source_cache_growth() if large_stack else nullcontext()), _fs.frame_region(
                    source_frames.resolve_frame(frame, should_cancel=should_cancel)) as pixels:
                return _exposure_mean(pixels, should_cancel, normalize_uint16=normalize_uint16, match_rgb=match_rgb)
        try:
            req_threads = int(thread_count) if thread_count is not None else 0
        except (TypeError, ValueError):
            req_threads = 0
        # 1/8 thumbnails are a few megabytes, so an all-proxy stack may run wider.
        proxy_ready = bool(frames) and all(exposure_proxy.is_jpeg_exposure_proxy(f) for f in frames)
        worker_cap = max(4, min(12, (os.cpu_count() or 1) // 2)) if proxy_ready else 4
        workers = 1 if (len(frames) == 1 or req_threads == 1) else min(worker_cap, len(frames), max(1, os.cpu_count() or 1))
        if workers > 1 and req_threads > 0:
            workers = min(workers, req_threads)
        if workers > 1:
            def _worker_bytes(f):
                if isinstance(f, (np.ndarray, source_frames.RetainedFrame, source_frames.PreparedFrame)) or (
                        scope is not None and scope.get(f, should_cancel=should_cancel) is not None) or (
                        isinstance(f, source_frames.SourceFrame) and f.cached_pixels() is not None):
                    return 0
                if exposure_proxy.is_jpeg_exposure_proxy(f):
                    return exposure_proxy.estimate_proxy_decode_bytes(f)
                chain = raw_proxy.unwrap_raw_geometry_chain(f)
                return max(raw_proxy.estimate_raw_proxy_decode_bytes(chain[0], 1024, is_luma=False),
                           raw_proxy.estimate_raw_full_decode_bytes(chain[0])) if chain is not None else source_frames.frame_resolution_bytes(f)
            if (wb := max((_worker_bytes(f) for f in frames), default=0)) > 0 and (snap := policy.probe_memory()).ram_known:
                workers = max(1, min(workers, int(policy.ram_ceiling(snap) // max(1, wb))))
        if workers <= 1:
            means = [_measure(f) for f in frames]
        else:
            scratch = capture_scratch()
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers, thread_name_prefix='openfocus-exp') as pool:
                # Executor threads start from a blank context, so carry the
                # submitting context (precision mode, retention flags) per frame.
                futures = [pool.submit(run_with_scratch, scratch, context.run, _measure, f)
                           for context, f in zip([contextvars.copy_context() for _ in frames], frames)]
                try:
                    means = [(_check_cancel(should_cancel), fut.result())[1] for fut in futures]
                finally:
                    for fut in futures:
                        fut.cancel()
        target = means[reference_index]
        return [_exposure_gain_for_means(m, target) for m in means]

    def _gpu_base_correction(self, fused, base, *, out_dtype, should_cancel):
        """Base-correct on the OpenCL device; ``None`` on fallback."""
        from core.precision import is_fast
        if not (is_fast() and self.use_gpu and openfocus_gpu_available()):
            return None
        from fusion_methods._openfocus_gpu_base import GpuError, log_fallback
        from fusion_methods._openfocus_gpu_post import base_correction
        try:
            return base_correction(fused, base, sigma=self.BASE_CORRECTION_SIGMA,
                                   scale=self.BASE_CORRECTION_DOWNSAMPLE,
                                   out_dtype=out_dtype, should_cancel=should_cancel)
        except GpuError as exc:
            log_fallback('OpenCL GPU post epilogue', exc)
            return None

    def _apply_base_correction(self, fused, input_source, exposure_gains=None, deferred_exposure=False, *,
                               should_cancel=None, thread_count=None, exact=None):
        if fused is None or self.base_frame == "none":
            return fused
        import cv2
        from utils.memory import scoped_opencv_threads
        if (base := self._base_frame_image(input_source, self.base_frame, exposure_gains, deferred_exposure, should_cancel=should_cancel)) is None:
            return fused
        if self.descriptor.promotes_color:
            from fusion_methods.dct import _ensure_color_image
            base = _ensure_color_image(base)
        elif base.ndim == 3 and fused.ndim == 3:
            base = base[:, :, :fused.shape[2]]
        if base.shape[:2] != fused.shape[:2]:
            base = cv2.resize(base, (fused.shape[1], fused.shape[0]),
                              interpolation=getattr(cv2, f'INTER_{self.descriptor.resize_interpolation.upper()}'))
        if base.ndim == 3 and base.shape[2] == 1:
            base = base[:, :, 0]
        policy.require_memory(fused.size * 12 + base.size * base.itemsize, user_limit=memory_budget_bytes())
        out, sigma = (fused if fused.dtype == np.float32 else fused.astype(np.float32)), float(self.BASE_CORRECTION_SIGMA)
        height, width = out.shape[:2]
        if exact is None:
            from core.precision import BIT_EXACT, precision_mode
            exact = (precision_mode() == BIT_EXACT
                     or height * width < self.BASE_CORRECTION_DOWNSAMPLE_MIN_PIXELS)
        scale = self.BASE_CORRECTION_DOWNSAMPLE
        gpu_base = base
        if gpu_base.ndim == 2 and out.ndim == 3:
            gpu_base = gpu_base[..., None]
        if gpu_base.ndim == 3 and out.ndim == 3 and gpu_base.shape[2] != out.shape[2]:
            gpu_base = None
        if not exact and gpu_base is not None:
            # An 8-bit fused buffer quantizes on the device so only the final
            # uint8 plane crosses PCIe; everything else stays float32.
            gpu_dtype = np.uint8 if fused.dtype == np.uint8 else np.float32
            corrected = self._gpu_base_correction(out, gpu_base, out_dtype=gpu_dtype,
                                                  should_cancel=should_cancel)
            if corrected is not None:
                return corrected if corrected.dtype == fused.dtype else corrected.astype(fused.dtype, copy=False)
        _check_cancel(should_cancel)
        with scoped_opencv_threads(thread_count or None):
            if exact:
                low_out = cv2.GaussianBlur(out, (0, 0), sigma)
                _check_cancel(should_cancel)
                low_base = cv2.GaussianBlur(base, (0, 0), sigma)
            else:
                small = (max(1, width // scale), max(1, height // scale))
                low_out = cv2.GaussianBlur(cv2.resize(out, small, interpolation=cv2.INTER_AREA), (0, 0), sigma / scale)
                _check_cancel(should_cancel)
                low_base = cv2.GaussianBlur(cv2.resize(base, small, interpolation=cv2.INTER_AREA), (0, 0), sigma / scale)
        _check_cancel(should_cancel)
        low_base = low_base[:, :, None] if low_base.ndim == 2 and low_out.ndim == 3 else (
            low_base[:, :, 0] if low_base.ndim == 3 and low_out.ndim == 2 else low_base)
        np.subtract(low_base, low_out, out=low_out)
        if exact:
            corrected = low_out.reshape(out.shape)
        else:
            diff = low_out[..., 0] if low_out.ndim == 3 and low_out.shape[2] == 1 else low_out
            corrected = cv2.resize(diff, (width, height), interpolation=cv2.INTER_LINEAR)
            if corrected.ndim == 2 and out.ndim == 3:
                corrected = corrected[..., None]
            if corrected.shape != out.shape:
                corrected = np.ascontiguousarray(np.broadcast_to(corrected, out.shape))
        np.add(out, corrected, out=corrected)
        np.clip(corrected, 0, 255, out=corrected)
        return corrected.astype(fused.dtype, copy=False)

    def _validate_dct_environment(self) -> None:
        try:
            import cv2  # noqa: F401
        except ImportError as exc:
            raise RuntimeError("DCT fusion requires OpenCV. Install it with: pip install opencv-python-headless") from exc
        self._validate_spatial_environment()

    def _validate_transform_environment(self) -> None:
        if importlib.util.find_spec("dtcwt"):
            importlib.import_module("dtcwt")
            return
        raise RuntimeError(
            "DTCWT fusion requires dtcwt, scipy and six. On Python 3.13+ "
            "install six, then install dtcwt==0.14.0 with --no-deps; see the user manual for the upstream NumPy constraint.")

    def _validate_spatial_environment(self) -> None:
        if self.use_gpu and not self.descriptor.opencl:
            logger.info("%s fusion runs on CPU only; switching to CPU mode.", self.descriptor.display_name)
            self.use_gpu = False

    def _validate_ai_environment(self) -> None:
        if not is_ai_fusion_available():
            raise RuntimeError(f"{self.descriptor.display_name} fusion requires ONNX Runtime. Install it with: pip install onnxruntime")

    def fuse(self, input_source: Union[str, List[np.ndarray]], img_resize: Optional[Tuple[int, int]] = None,
             should_cancel=None, progress_callback=None, *, cpu_fallback_callback=None, **kwargs) -> np.ndarray:
        """Fuse under one cancellable lease, including preparation and publication."""
        from core.registration import deferred_alignment_timer, deferred_ecc_warp_accelerator
        from utils.logging_setup import image_result_details, log_operation
        self.fusion_details, self.device_transfer_counts = None, {}
        inference = nullcontext()
        if self.descriptor.neural:
            from fusion_methods import neural_runtime
            inference = neural_runtime.inference_job(on_cpu_fallback=cpu_fallback_callback)
        with policy.heavy_job(should_cancel), inference, _fs.scratch_directory(), log_operation(
                'fusion', method=self.algorithm, checkpoint=kwargs.get('model_path') or self.descriptor.weights,
                use_gpu=self.use_gpu, tile_enabled=self.tile_enabled) as operation:
            self._actual_device = self.ecc_warp_device = None
            self._fallback_reasons, self.registration_warp_devices, self.deferred_alignment_seconds = (), {}, 0.0
            try:
                for attempt in range(2):
                    try:
                        with deferred_alignment_timer() as align_timer, deferred_ecc_warp_accelerator(self.use_gpu) as warp:
                            result = self._fuse_under_lease(input_source, img_resize, should_cancel, progress_callback, ecc_warp=warp, **kwargs)
                        break
                    except MemoryError:
                        if attempt or self.algorithm != 'stackmffv4' or not neural_runtime.reclaim_reused_v4_cuda_worker():
                            raise
                        log_debug('v4_retry_after_releasing_cuda_worker')
                        neural_runtime.start_inference_job()
            except RegistrationCancelled:
                operation.cancel()
                raise
            self.deferred_alignment_seconds = align_timer.elapsed
            if align_timer.warps:
                _profile().set('deferred_alignment', seconds=round(align_timer.elapsed, 6), warps=align_timer.warps)
            if warp is not None and warp.gpu_warps:
                self.ecc_warp_device = ('CPU / ' if warp.cpu_warps else '') + warp.device_name
                self.registration_warp_devices = warp.devices_by_method
                _profile().set('ecc_warp', device=self.ecc_warp_device, accelerated=warp.gpu_warps, cpu=warp.cpu_warps)
                log_action('deferred_ecc_warp', device=self.ecc_warp_device, accelerated=warp.gpu_warps, cpu=warp.cpu_warps)
            cpu_fallback = False
            if self.descriptor.neural:
                self._actual_device = neural_runtime.actual_device_report()
                diag = neural_runtime.device_diagnostics()
                self._fallback_reasons, cpu_fallback = diag['fallback_reasons'], diag['fallback_cpu']
            if self.fusion_details is not None:
                self.fusion_details = replace(self.fusion_details, device=self._actual_device or RenderDevice().display_name,
                                              cpu_fallback=cpu_fallback, fallback_reasons=self._fallback_reasons)
            log_action('fusion_result', method=self.algorithm,
                       checkpoint=kwargs.get('model_path') or self.descriptor.weights,
                       device=self._actual_device or RenderDevice().display_name, **image_result_details(result))
            return result

    def _resolve_lease_input(self, input_source, img_resize, streaming_sources, should_cancel, thread_count):
        if streaming_sources and isinstance(input_source, str) and os.path.isdir(input_source):
            input_source = [f for name in _list_dir_images(input_source)
                            for f in (_check_cancel(should_cancel), source_frames.scan_source(
                                os.path.join(input_source, name), header_only=True,
                                should_cancel=lambda: bool(_check_cancel(should_cancel))))[1]]
        native_neural_tiles = False
        if isinstance(input_source, str) and os.path.isdir(input_source):
            if not (names := _list_dir_images(input_source)):
                raise ValueError(f"No image files found in directory: {input_source}")
            paths = [os.path.join(input_source, n) for n in names]
            if headers := source_frames.scratch_source_headers(paths, should_cancel):
                input_bytes = sum(f.nbytes for f in headers)
                _fs.select_scratch(input_bytes, paths, preferred_size=input_bytes + _fs.estimate_fusion_space(headers, self.exposure_match))
            frames = _crop_dir_frames(input_source, names, None, memory_budget_bytes(), should_cancel, store_output=True)
            return frames, [(f.size, f.dtype) for f in frames], native_neural_tiles
        if not isinstance(input_source, (list, tuple)) or not len(input_source):
            raise ValueError("Fusion requires a non-empty image stack or directory")
        if streaming_sources:
            input_source, snapshot_bytes = list(input_source), 0
            if self.descriptor.neural and self.tile_enabled:
                snapshot_bytes = sum(f.nbytes for f in input_source)
                prep_bytes = 4 * sum(f.size for f in input_source) if any(f.dtype == np.uint16 for f in input_source) else snapshot_bytes
                native_neural_tiles = img_resize is None and prep_bytes > _PREPARED_CACHE_BYTES
                if not native_neural_tiles:
                    snapshot_bytes += _fs.estimate_fusion_space(input_source, self.exposure_match)
            elif self.algorithm == 'openfocus_b':
                snapshot_bytes = sum(f.nbytes for f in input_source) + input_source[0].shape[0] * input_source[0].shape[1] * 48
            source_frames.select_frame_scratch(
                input_source,
                preferred_size=snapshot_bytes if self.descriptor.neural else _fs.estimate_fusion_space(input_source, self.exposure_match) + snapshot_bytes,
                should_cancel=should_cancel)
        else:
            with _profile().stage('materialize'):
                input_source = source_frames.materialize_frames(
                    input_source, should_cancel, preferred_staging_bytes=_fs.estimate_fusion_space(input_source, self.exposure_match),
                    thread_count=thread_count, resource_preference=self.resource_preference)
        frame_specs = [(f.size, f.dtype) for f in input_source]
        def validate_alpha(pixels):
            if image_loader._has_transparency(pixels):
                raise image_loader.UnsupportedTransparency("Transparent frames require the CLI PNG workflow")
            return pixels[:, :, :3]
        for i, frame in enumerate(input_source):
            _check_cancel(should_cancel)
            if frame.ndim == 3 and frame.shape[2] == 4:
                if streaming_sources:
                    input_source[i] = source_frames.process_frame(frame, validate_alpha, shape=frame.shape[:2] + (3,),
                                                                  should_cancel=should_cancel, scratch_bytes=0)
                else:
                    validate_alpha(frame)
        return input_source, frame_specs, native_neural_tiles

    def _run_full_frame_with_plan(self, spec, input_source, img_resize, first, h, w, count,
                                 mask_regions, reuse_only, streaming_sources,
                                  should_cancel, progress_callback, live_preview, kwargs):
        req_threads = kwargs.get('thread_count')
        if not spec.neural:
            height, width = max(h, img_resize[1] if img_resize else h), max(w, img_resize[0] if img_resize else w)
            native_fam, estimates, fixed, per_worker, decode_peak = self.algorithm in _OPENFOCUS_FAMILY, {}, 0, 0, 0
            if spec.resource_estimator:
                fixed, per_worker = resolve_runner(spec.resource_estimator)(height, width, kwargs, count)
                if streaming_sources:
                    if native_fam and img_resize is None and all(f.dtype in (np.uint8, np.uint16) for f in input_source):
                        per_worker = min(per_worker, policy.frame_ram_budget(policy.probe_memory()))
                    decode_peak = max(source_frames.frame_resolution_bytes(f) for f in input_source)
                    per_worker += decode_peak
                    if not native_fam:
                        fixed += source_frames.source_cache_growth_bytes(input_source)
                estimates = {'fixed_bytes': fixed, 'per_worker_bytes': per_worker}
            workload_kw = dict(algorithm=self.algorithm, frames=count, height=height, width=width, channels=3,
                               itemsize=np.dtype(first.dtype).itemsize)
            try:
                plan = policy.plan_execution(
                    policy.Workload(**workload_kw, outer_tasks=count if spec.parallel_frames else 1, **estimates),
                    preference=self.resource_preference, user_threads=req_threads, ram_budget_override=memory_budget_bytes())
            except policy.ResourceLimitError:
                if img_resize is not None or not native_fam or not policy.probe_memory().ram_known:
                    raise
                import gc
                source_frames.SOURCE_CACHE.clear()
                gc.collect()
                budget_now = memory_budget_bytes()
                cap_worker = min(per_worker, min(height, 128) * width * 64)
                min_worker = max(1, (decode_peak or cap_worker) if streaming_sources else cap_worker)
                if budget_now <= 0 or fixed + min_worker > budget_now:
                    raise
                plan = policy.plan_execution(
                    policy.Workload(**workload_kw, outer_tasks=1, fixed_bytes=fixed, per_worker_bytes=min_worker),
                    preference=self.resource_preference, user_threads=1, ram_budget_override=budget_now)
                log_action('openfocus_low_ram_degrade', algorithm=self.algorithm, required_bytes=fixed + min_worker, budget_bytes=budget_now)
            kwargs['thread_count'] = plan.native_threads if native_fam else plan.workers
            if spec.ordered_plan:
                kwargs['execution_plan'] = plan
        kwargs.update(should_cancel=should_cancel, progress_callback=progress_callback)
        if spec.supports_live_preview and live_preview is not None:
            kwargs['live_preview'] = live_preview
        run_input, prefetcher = input_source, None
        if streaming_sources and self.algorithm in ('openfocus_a', 'openfocus_c') and not mask_regions and req_threads != 1:
            run_input, prefetcher = _prepare_raw_prefetch_sources(
                input_source, should_cancel, image_shape=(h, w), use_gpu=bool(self.use_gpu), allow_pool=True, requested_thread_count=req_threads)
        with _reuse_only_ctx(reuse_only), _profile().stage('full_frame'):
            if prefetcher is not None:
                prefetcher.start()
            try:
                return resolve_runner(spec.runner)(self, run_input, img_resize, **kwargs)
            finally:
                if prefetcher is not None:
                    prefetcher.close()

    def _apply_lease_exposure(self, input_source, *, native_codes, streaming_sources, deferred_exposure,
                              native_u16_backend, native_u16_algo, normalize_with_gain, processed_reference,
                             normalized_owned, reuse_only, requested_thread_count, should_cancel):
        from core.registration import deferred_warp_threads
        scope_ctx = deferred_warp_threads(policy.native_thread_ceiling(self.resource_preference, requested_thread_count))
        if native_codes:
            scope = _frc.current()
            with _reuse_only_ctx(reuse_only), _profile().stage('exposure_gains'), scope_ctx:
                if (fast_exp := exposure_proxy.fast_jpeg_exposure_frames(input_source, self._exposure_gains_for_source, should_cancel, reference_index=processed_reference, thread_count=requested_thread_count, retain_aligned_pixels=self.retain_aligned_pixels)) is not None:
                    return fast_exp
                ref = input_source[processed_reference] if processed_reference is not None and isinstance(input_source, list) else None
                proxy_target = (exposure_proxy.raw_proxy_exposure_mean(ref, should_cancel, normalize_uint16=True, match_rgb=self.exposure_match_rgb)
                                if ref is not None and (scope is None or scope.get(ref, should_cancel=should_cancel) is None) else None)
                if proxy_target is not None:
                    store_src = _frc.within_retention_limit(input_source) and not reuse_only
                    input_source = [source_frames.process_frame(
                        f, source_frames._ExposureGain(1.0 if f is ref else None, proxy_target, should_cancel),
                        store_source=store_src, should_cancel=should_cancel,
                        scratch_bytes=f.nbytes + source_frames._exposure_workspace_bytes(f)) for f in input_source]
                else:
                    input_source = source_frames.match_exposure_frames(input_source, should_cancel, reference_index=processed_reference, match_rgb=self.exposure_match_rgb)
            return input_source, None
        with _profile().stage('exposure_gains'), scope_ctx:
            gains = self._exposure_gains_for_source(
                input_source, should_cancel, reference_index=processed_reference,
                normalize_uint16=deferred_exposure or native_u16_backend or normalize_with_gain, thread_count=requested_thread_count)
        _check_cancel(should_cancel)
        if streaming_sources and not deferred_exposure:
            input_source = source_frames.exposure_frames(
                input_source, gains, should_cancel, normalize=normalize_with_gain and not (native_u16_algo and all(g == 1.0 for g in gains)))
            if not self.retain_aligned_pixels:
                input_source = [replace(f, store_source=False) if type(f) is source_frames.ProcessedFrame else f for f in input_source]
        elif gains is not None and isinstance(input_source, list) and not deferred_exposure:
            matched = []
            for frame, gain in zip(input_source, gains):
                _check_cancel(should_cancel)
                if gain == 1.0:
                    matched.append(frame)
                    continue
                adjusted = frame if id(frame) in normalized_owned else create_transient_frame(frame.shape, frame.dtype)
                lut = None
                if frame.dtype in (np.uint8, np.uint16) and not isinstance(gain, tuple):
                    lut = _exposure_lut(float(gain), frame.dtype, 65535.0 if frame.dtype == np.uint16 else 255.0)
                for y in range(0, frame.shape[0], 128):
                    _check_cancel(should_cancel)
                    strip = adjusted[y:y + 128]
                    if strip.flags.c_contiguous:
                        apply_exposure_gain(frame[y:y + 128], gain, out=strip, lut=lut)
                    else:
                        strip[...] = apply_exposure_gain(frame[y:y + 128], gain, lut=lut)
                matched.append(adjusted)
            input_source = matched
        return input_source, gains

    def _snapshot_native_sources(self, input_source, native_sources, preparation_options, spec,
                                 img_resize, h, w, height, width, count, needs_tiles,
                                can_proxy_b_depth, large_native_stack, over_native_cap, progress_callback,
                                 ecc_warp, kwargs, should_cancel):
        indices = [i for i, f in enumerate(input_source) if isinstance(_root_source_frame(f), source_frames.SourceFrame)]
        method_b = self.algorithm == 'openfocus_b'
        required = stage = method_b and self.tile_enabled and needs_tiles and img_resize is None
        if indices and not required:
            fixed, worker = resolve_runner(spec.resource_estimator)(max(h, height), max(w, width), kwargs, count)
            decode, budget = max(source_frames.frame_resolution_bytes(f) for f in input_source), memory_budget_bytes()
            if img_resize is None and all(f.dtype in (np.uint8, np.uint16) for f in input_source):
                worker = min(worker, policy.frame_ram_budget(policy.probe_memory()))
            required = fixed + worker + decode > budget
            expensive = max(128 * 1024 ** 2, min(budget // 4, FRAME_RAM_BUDGET_BYTES))
            total_disk = sum(int(getattr(input_source[i], 'nbytes', 0)) for i in indices) if method_b else 0
            has_disk = (method_b and 32 * 1024 * 1024 <= total_disk <= _frc.NATIVE_PREPARED_FRAME_LIMIT_BYTES
                        and any(isinstance(input_source[i], source_frames.ProcessedFrame) for i in indices)
                        and _fs.assess_scratch(0, total_disk, 0).get('status') == 'ok')
            from core.precision import is_fast
            proxy_b = can_proxy_b_depth or (method_b and img_resize is None and (
                (self.use_gpu and is_fast() and ensure_openfocus_gpu_available())
                or (h >= 256 and w >= 256 and not self.retain_preparation
                    and all(raw_proxy.unwrap_raw_geometry_chain(f) is not None for f in input_source))))
            stage = required if proxy_b else (required or has_disk or (
                method_b and total_disk <= _frc.NATIVE_PREPARED_FRAME_LIMIT_BYTES
                and decode > expensive and any(source_frames.frame_resolution_bytes(input_source[i]) > expensive for i in indices)))
        if indices and stage:
            sources = [input_source[i] for i in indices]
            try:
                with (_reuse_only_ctx(large_native_stack or over_native_cap or not self.retain_aligned_pixels),
                      source_frames.without_source_cache_growth(),
                      _profile().stage('snapshot_openfocus_b' if method_b else 'snapshot_native_sources')):
                    prepared = source_frames.materialize_for_repeated_access(
                        sources, should_cancel, thread_count=kwargs.get('thread_count', 0),
                        resource_preference=self.resource_preference, progress_callback=getattr(progress_callback, 'preparation', None),
                        required=required, staging_bytes=height * width * 48, parallel_processed=not large_native_stack)
            except (_fs.ScratchSpaceError, policy.ResourceLimitError) as exc:
                if required:
                    raise
                reason = 'scratch write failed' if isinstance(exc, _fs.ScratchSpaceError) else 'memory ceiling reached'
                log_debug('fusion_b_snapshots_skipped', reason=reason)
                prepared = sources
            if prepared is not sources:
                if ecc_warp is not None:
                    ecc_warp.close()
                input_source = list(input_source)
                for idx, frame in zip(indices, prepared):
                    input_source[idx] = frame
                source_frames.SOURCE_CACHE.clear()
        if native_sources is not None and all(isinstance(f, source_frames.PreparedFrame) or source_frames.is_direct_rgb_tiff(f) for f in input_source):
            return input_source, source_frames.NativePreparedCache(input_source, native_sources, preparation_options)
        return input_source, None

    @staticmethod
    def _validate_streaming_sources(sources, should_cancel):
        for frame in sources:
            _check_cancel(should_cancel)
            source_frames.validate_frame_source(frame)

    def _lookup_prepared_cache(self, input_source, identity_sources, h, w, img_resize,
                               processed_reference, tile_raw_exposure, should_cancel):
        cached, cached_gains, native_sources = self.prepared_cache, None, None
        options = (self.exposure_match, self.sort_mode, img_resize, processed_reference,
                   self.exposure_match and self.exposure_match_rgb)
        if (self.algorithm == 'openfocus_b' and self.retain_preparation
                and sum(f.nbytes for f in input_source) + h * w <= _frc.NATIVE_PREPARED_FRAME_LIMIT_BYTES):
            native_sources = source_frames.NativePreparedCache.source_identities(identity_sources, should_cancel)
        reuse_native = isinstance(cached, source_frames.NativePreparedCache) and cached.options == options and cached.matches(native_sources)
        native_cache = cached if reuse_native else None
        if isinstance(cached, source_frames.NativePreparedCache):
            if reuse_native:
                cached = cached.frames
                log_action('fusion_b_preparation_reused', frames=len(cached))
            else:
                cached = self.prepared_cache = None
        elif isinstance(cached, source_frames.TileExposureCache) and cached.options == options and (cached.gains is not None) == tile_raw_exposure:
            cached_gains, cached = cached.gains, cached.frames
        else:
            cached = self.prepared_cache = None
        return cached, cached_gains, native_sources, native_cache, reuse_native, options

    def _resolve_tiling_flag(self, spec, input_source, streaming_sources, height, width, kwargs):
        if not (self.tile_enabled and spec.external_tiling_supported):
            return False
        if spec.tile_decider:
            device, ctx = 'CPU', {}
            if spec.neural:
                from fusion_methods.neural_runtime import resolve_job_device
                device = resolve_job_device(self.use_gpu, linear_layers=self.algorithm == 'stackmffv4', model_path=kwargs.get('model_path'))
            if spec.tile_on_memory_pressure and streaming_sources:
                ctx = {'parameters': kwargs, 'memory_overhead': max(
                    source_frames.frame_resolution_bytes(f) for f in input_source) + source_frames.source_cache_growth_bytes(input_source)}
            return resolve_runner(spec.tile_decider)(input_source, self.tile_threshold, height=height, width=width, device=device, **ctx)
        return max(height, width) > self.tile_threshold if (spec.external_tiling_default or self.tile_threshold != _DEFAULT_TILE_THRESHOLD) else False

    def _fuse_under_lease(self, input_source, img_resize, should_cancel, progress_callback, *, ecc_warp=None, **kwargs):
        _check_cancel(should_cancel)
        source_frames.SOURCE_CACHE.adapt_to_memory()
        self._tile_grid = None
        supplied, values = kwargs.pop('parameters', None), dict(self.fusion_parameters)
        if supplied is not None:
            resolve_fusion_parameters(self.algorithm, supplied)
            values.update(supplied)
        parameter_keys = {p.key for p in self.descriptor.parameters}
        for key in tuple(kwargs):
            if key in parameter_keys:
                values[key] = kwargs.pop(key)
        mask_regions, mask_focus, focus_callback = kwargs.pop('mask_regions', ()), [], kwargs.get('focus_callback')
        if mask_regions and focus_callback is not None:
            kwargs['focus_callback'] = lambda positions, scale: mask_focus.__setitem__(slice(None), [positions, scale])
        streaming_ingest = kwargs.pop('_streaming_device_ingest', None)
        if unknown := set(kwargs) - {'thread_count', 'model_path', 'execution_plan', 'block_size', 'focus_callback', 'live_preview', 'sharpen_output', 'sharpen_strength'}:
            raise ValueError(f'Unknown fusion parameters: {sorted(unknown)}')
        sharpen_output = bool(kwargs.pop('sharpen_output', False))
        sharpen_strength_value = kwargs.pop('sharpen_strength', None)
        if sharpen_output:
            from utils.output_sharpen import DEFAULT_SHARPEN_STRENGTH, validate_sharpen_strength
            sharpen_strength = (DEFAULT_SHARPEN_STRENGTH if sharpen_strength_value is None
                                else validate_sharpen_strength(sharpen_strength_value))
        else:
            sharpen_strength = 0
        live_preview, parameters = kwargs.pop('live_preview', None), resolve_fusion_parameters(self.algorithm, values)
        kwargs.update(parameters)
        is_dct = self.descriptor.runner == get_fusion('dct').runner
        if is_dct:
            if img_resize is not None:
                raise ValueError("DCT fusion does not support dynamic resizing. Resize images before processing.")
            if 'block_size' in kwargs:
                kwargs['block_size'] = max(2, int(kwargs['block_size']))
        native_codes, spec = self.algorithm in _OPENFOCUS_FAMILY, self.descriptor
        streaming_sources = spec.streaming_sources
        input_source, frame_specs, native_neural_tiles = self._resolve_lease_input(
            input_source, img_resize, streaming_sources, should_cancel, kwargs.get('thread_count', 0))
        first, count = input_source[0], len(input_source)
        if not self.use_gpu and self.algorithm in ('openfocus_b', 'openfocus_c'):
            from core._native import load_native
            if not hasattr(load_native(), 'of_depth_axis_iir'):
                from fusion_methods._depth_kernel import prepare_depth_kernel
                prepare_depth_kernel(guided=kwargs['smoothing'] is None or kwargs['smoothing'] > 0, should_cancel=should_cancel)
        h, w = first.shape[:2]
        exposure_reference = self.exposure_reference_for(count)
        processed_reference = (count - 1 - exposure_reference) if exposure_reference is not None and spec.sort_frames and self.sort_mode == 'desc' else exposure_reference
        width, height = (int(img_resize[0]), int(img_resize[1])) if img_resize else (w, h)
        if spec.runner == get_fusion('dtcwt').runner and img_resize is None:
            from fusion_methods.dtcwt import _check_spatial_shapes
            _check_spatial_shapes(input_source)
        needs_tiles = self._resolve_tiling_flag(spec, input_source, streaming_sources, height, width, kwargs)
        identity_sources = input_source
        tiling = self.tile_enabled and needs_tiles
        resize_for_tiles = tiling and img_resize is not None and self.algorithm not in ('openfocus_b', 'openfocus_c')
        has_uint16, native_neural_tiles = any(f.dtype == np.uint16 for f in input_source), (native_neural_tiles and needs_tiles)
        tile_raw_exposure = self.algorithm in ('stackmffv3', 'stackmffv4') and self.exposure_match and tiling and img_resize is None and has_uint16
        cached_preparation, cached_gains, native_sources, native_cache, reuse_native, preparation_options = self._lookup_prepared_cache(
            input_source, identity_sources, h, w, img_resize, processed_reference, tile_raw_exposure, should_cancel)
        streaming_gains = getattr(streaming_ingest, 'exposure_gains', None)
        deferred_exposure = streaming_gains is None and not getattr(streaming_ingest, 'handles_exposure', False) and (
            tile_raw_exposure or (not streaming_sources or native_neural_tiles) and tiling and isinstance(input_source, list)
            and not resize_for_tiles and (img_resize is None or self.algorithm not in ('openfocus_b', 'openfocus_c')))
        native_u16_algo = self.algorithm in _NATIVE_U16_ALGOS and img_resize is None and all(f.dtype in (np.uint8, np.uint16, np.float32) for f in input_source)
        native_u16_backend = native_codes or (native_u16_algo and not self.exposure_match)
        normalize_sources = not deferred_exposure and not native_u16_backend and has_uint16
        normalize_with_gain = normalize_sources and streaming_sources and self.exposure_match
        snapshot = policy.probe_memory()
        policy.require_memory(max((
            min(f.shape[0], 128) * int(np.prod(f.shape[1:]))
            * (4 + (f.dtype.itemsize if self.exposure_match and not deferred_exposure and not normalize_sources and f.dtype in (np.uint8, np.uint16) else 0))
            for f in input_source), default=0), snapshot, user_limit=memory_budget_bytes())
        _check_cancel(should_cancel)
        if not reuse_native:
            with _profile().stage('sort'):
                input_source = self._maybe_sort_input(input_source, should_cancel)
        reuse_preparation = reuse_native or (cached_preparation is not None and spec.neural and tiling and streaming_sources and (tile_raw_exposure or not native_neural_tiles))
        before_snapshot = input_source
        native_stack_bytes = sum(f.nbytes for f in input_source)
        large_native_stack = native_codes and native_stack_bytes > _PREPARED_CACHE_BYTES
        over_native_cap = native_codes and native_stack_bytes > _frc.NATIVE_PREPARED_FRAME_LIMIT_BYTES
        if not reuse_preparation and (native_neural_tiles or large_native_stack or (streaming_sources and not native_codes)):
            with _profile().stage('prepare_tile_sources'):
                input_source = source_frames.map_native_rgb_tiffs(input_source, should_cancel)
        if native_neural_tiles and not reuse_preparation:
            scope = _frc.current()
            if not all(source_frames.frame_has_mapped_pixels(f) or source_frames.is_direct_rgb_tiff(f)
                       or (isinstance(scope, _frc.ScopedCache) and scope.enabled and not scope.read_only and scope.get(f, should_cancel=should_cancel) is not None)
                       for f in input_source):
                before_snapshot = input_source
                with _reuse_only_ctx(), _profile().stage('snapshot_tile_sources'):
                    input_source = source_frames.materialize_for_repeated_access(
                        input_source, should_cancel, thread_count=kwargs.get('thread_count', 0),
                        resource_preference=self.resource_preference, progress_callback=getattr(progress_callback, 'preparation', None))
        normalized_owned = set()
        if reuse_preparation:
            self._validate_streaming_sources(identity_sources, should_cancel)
            input_source = cached_preparation
        elif normalize_sources and streaming_sources and not normalize_with_gain:
            input_source = source_frames.normalize_frames(input_source, should_cancel)
        elif normalize_sources and not streaming_sources:
            normalized_frames = []
            for frame in input_source:
                _check_cancel(should_cancel)
                norm, owned = _normalize_float_frame(frame, should_cancel)
                if owned:
                    normalized_owned.add(id(norm))
                normalized_frames.append(norm)
            input_source = normalized_frames
        req_threads, _scope_now = kwargs.get('thread_count'), _frc.current()
        can_proxy_b_depth = (
            streaming_sources and self.algorithm == 'openfocus_b' and img_resize is None and min(h, w) >= 256
            and not self.retain_preparation and not self.retain_aligned_pixels and all(
                not isinstance(f, np.ndarray) and (_scope_now is None or _scope_now.get(f, should_cancel=should_cancel) is None)
                and not (hasattr(f, 'cached_pixels') and f.cached_pixels() is not None)
                and raw_proxy.unwrap_raw_geometry_chain(f) is not None for f in input_source))
        reuse_only = streaming_sources and not self.retain_aligned_pixels and (self.algorithm in ('openfocus_a', 'openfocus_c') or can_proxy_b_depth)
        if over_native_cap and self.algorithm == 'openfocus_b':
            # Beyond the native prepared cap the non-forced full-frame pass borrows
            # cached frames under reuse_only instead of building a whole-stack copy.
            reuse_only = True
        exposure_gains_ = streaming_gains if streaming_gains is not None else (cached_gains if reuse_preparation else None)
        if not reuse_preparation and self.exposure_match and streaming_gains is None and not getattr(streaming_ingest, 'handles_exposure', False):
            input_source, exposure_gains_ = self._apply_lease_exposure(
                input_source, native_codes=native_codes, streaming_sources=streaming_sources,
                deferred_exposure=deferred_exposure, native_u16_backend=native_u16_backend,
                native_u16_algo=native_u16_algo, normalize_with_gain=normalize_with_gain,
                processed_reference=processed_reference, normalized_owned=normalized_owned,
                reuse_only=reuse_only, requested_thread_count=req_threads, should_cancel=should_cancel)
        neural_streaming_tiles = spec.neural and tiling and streaming_sources
        if neural_streaming_tiles and not (reuse_preparation or native_neural_tiles):
            before_snapshot = input_source
            input_source = source_frames.materialize_for_repeated_access(
                input_source, should_cancel, thread_count=kwargs.get('thread_count', 0),
                resource_preference=self.resource_preference, progress_callback=getattr(progress_callback, 'preparation', None))
        if (neural_streaming_tiles and not reuse_preparation and getattr(self, 'retain_preparation', False)
                and sum(f.nbytes for f in input_source) <= _PREPARED_CACHE_BYTES):
            if tile_raw_exposure and all(source_frames.frame_has_mapped_pixels(f) or source_frames.is_direct_rgb_tiff(f) for f in input_source):
                self.prepared_cache = source_frames.TileExposureCache(input_source, tuple(exposure_gains_), preparation_options)
            elif not tile_raw_exposure and not native_neural_tiles and input_source is not before_snapshot:
                self.prepared_cache = source_frames.TileExposureCache(input_source, None, preparation_options)
        if native_codes and streaming_sources and not reuse_native:
            input_source, native_cache = self._snapshot_native_sources(
                input_source, native_sources, preparation_options, spec, img_resize, h, w, height, width, count,
                needs_tiles, can_proxy_b_depth, large_native_stack, over_native_cap, progress_callback, ecc_warp, kwargs, should_cancel)
        if streaming_sources and not native_codes and not spec.neural and not self.retain_aligned_pixels and not mask_regions and min(h, w) >= 256 and req_threads != 1:
            with _profile().stage('prepare_streaming_stack'):
                input_source = _materialize_streaming_stack(input_source, should_cancel)
        tile_source, tile_resize = input_source, img_resize
        if resize_for_tiles:
            with _profile().stage('resize_sources'):
                tile_source, tile_resize = self._resize_tile_sources(input_source, img_resize, should_cancel), None
        _check_cancel(should_cancel)
        source_all_uint8 = all(dtype == np.uint8 for _, dtype in frame_specs)
        device_epilogue_plan = None
        if (self.use_gpu and not tiling and not mask_regions and img_resize is None and height * width >= self.BASE_CORRECTION_DOWNSAMPLE_MIN_PIXELS
                and self.algorithm in ('openfocus_a', 'openfocus_b', 'openfocus_c', 'guided_filter', 'gfgfgf', 'dct', 'dtcwt')):
            from core.precision import is_fast
            if is_fast() and ensure_openfocus_gpu_available():
                from fusion_methods._openfocus_gpu_base import GpuError
                from fusion_methods._openfocus_gpu_post import DeviceEpiloguePlan, GpuPostChain
                from core._device_ingest_handoff import build_device_ingest_plan
                try:
                    chain = streaming_ingest.chain if streaming_ingest is not None else GpuPostChain()
                except GpuError:
                    chain = None
                if chain is not None:
                    kwargs['device_ingest'] = streaming_ingest if streaming_ingest is not None else build_device_ingest_plan(chain, input_source, exposure_gains_)
                    if self.algorithm in ('openfocus_a', 'openfocus_b', 'openfocus_c'):
                        device_epilogue_plan = DeviceEpiloguePlan(
                            base_frame_index=None if self.base_frame == 'none' else (count - 1 if self.base_frame == 'last' else 0),
                            base_sigma=self.BASE_CORRECTION_SIGMA,
                            base_scale=self.BASE_CORRECTION_DOWNSAMPLE,
                            sharpen_strength=sharpen_strength,
                            out_dtype=np.dtype(np.uint8 if source_all_uint8 else np.float32),
                            chain=chain)
                        kwargs['device_epilogue'] = device_epilogue_plan
        if self.algorithm == 'stackmffv2' and tiling:
            result = self._fuse_stackmffv2(
                tile_source, tile_resize, should_cancel=should_cancel, progress_callback=progress_callback,
                tile_size=self.tile_block_size, tile_overlap=self.tile_overlap,
                exposure_gains=exposure_gains_ if deferred_exposure else None, source_all_uint8=source_all_uint8, **kwargs)
        elif tiling and (tile_resize is None or self.algorithm not in ('openfocus_b', 'openfocus_c')):
            kws = dict(kwargs)
            algorithm_block = kws.pop('block_size', 8 if is_dct else None)
            if spec.depth is None or not spec.depth.render_attached:
                kws.pop('focus_callback', None)
            with _profile().stage('tiled'):
                result = self._fuse_tiled(
                    tile_source, algorithm=self.algorithm, img_resize=tile_resize, block_size=self.tile_block_size,
                    overlap=self.tile_overlap, should_cancel=should_cancel, progress_callback=progress_callback,
                    exposure_gains=exposure_gains_ if deferred_exposure else None, deferred_exposure=deferred_exposure,
                    algorithm_block_size=algorithm_block if is_dct else None, source_all_uint8=source_all_uint8,
                    live_preview=live_preview if spec.supports_live_preview else None, **kws)
        else:
            _check_cancel(should_cancel)
            result = self._run_full_frame_with_plan(
                spec, input_source, img_resize, first, h, w, count, mask_regions,
                reuse_only, streaming_sources, should_cancel, progress_callback, live_preview, kwargs)
        _check_cancel(should_cancel)
        epilogue_applied = device_epilogue_plan is not None and device_epilogue_plan.applied
        if not epilogue_applied:
            with _reuse_only_ctx(reuse_only), _profile().stage('base_correction'):
                result = self._apply_base_correction(
                    result, input_source, exposure_gains_, deferred_exposure, should_cancel=should_cancel,
                    thread_count=kwargs.get('thread_count'))
        if mask_regions:
            from core.masked_fusion import compose_masked_fusion
            with _profile().stage('fusion_masks', resources=True):
                result = compose_masked_fusion(
                    self, result, input_source, mask_regions, parameters,
                    reverse=spec.sort_frames and self.sort_mode == 'desc', gains=exposure_gains_ if deferred_exposure else None,
                    focus=mask_focus, focus_callback=focus_callback, progress_callback=progress_callback,
                    should_cancel=should_cancel, ecc_warp=ecc_warp, thread_count=kwargs.get('thread_count'),
                    model_path=kwargs.get('model_path'), algorithm_block_size=kwargs.get('block_size') if is_dct else None)
        _check_cancel(should_cancel)
        if streaming_sources:
            self._validate_streaming_sources(identity_sources, should_cancel)
        if native_cache is not None:
            self.prepared_cache = (native_cache if native_cache.matches(
                source_frames.NativePreparedCache.source_identities(identity_sources, should_cancel)) else None)
        if sharpen_strength and result is not None and not epilogue_applied:
            from utils import output_sharpen
            result = output_sharpen.sharpen_output(result, should_cancel, strength=sharpen_strength,
                                                   thread_count=kwargs.get('thread_count'))
        result = result if is_mapped_frame(result) else store_frame(result)
        options = [('exposure_match', self.exposure_match), ('base_frame', self.base_frame)]
        if exposure_reference is not None:
            options.extend((('exposure_reference_index', exposure_reference), ('exposure_match_rgb', self.exposure_match_rgb)))
        if spec.sort_frames:
            options.append(('reverse_order', self.sort_mode == 'desc'))
        self.fusion_details = FusionDetails(self.algorithm, (width, height), tuple(parameters.items()), tuple(options),
                                            self._tile_grid, tile_request=(self.tile_block_size, self.tile_overlap) if self._tile_grid else None)
        if device_epilogue_plan is not None:
            chain = device_epilogue_plan.chain
            self.device_transfer_counts = {
                'gpu_upload_count_per_frame': chain.gpu_upload_count_per_frame,
                'gpu_readback_count': chain.gpu_readback_count,
                'frame_uploads': chain.frame_uploads,
                'frames': chain.frames_seen,
                'epilogue_applied': device_epilogue_plan.applied,
            }
        return result

    def _fuse_guided_filter(self, input_source, img_resize=None, kernel_size: int = 31, **kwargs) -> np.ndarray:
        from fusion_methods.gff import gff_impl
        return gff_impl(input_source, img_resize, kernel_size=kernel_size, **self._classical_kwargs(kwargs))

    def _fuse_dct(self, input_source, img_resize=None, block_size: int = 8, kernel_size: int = 7, **kwargs) -> np.ndarray:
        from fusion_methods.dct import dct_focus_stack_fusion
        if img_resize is not None:
            raise ValueError("DCT fusion does not support dynamic resizing. Resize images before processing.")
        return dct_focus_stack_fusion(input_source, output_path=None, block_size=block_size, kernel_size=kernel_size, **self._classical_kwargs(kwargs))

    def _fuse_dtcwt(self, input_source, img_resize=None, N: int = 4, **kwargs) -> np.ndarray:
        from fusion_methods.dtcwt import _dtcwt_impl
        return _dtcwt_impl(input_source, img_resize, N, self.use_gpu, execution_plan=kwargs.get('execution_plan'),
                           **self._classical_kwargs(kwargs, with_gpu=False))

    def _fuse_stackmffv4(self, input_source, img_resize=None, model_path='weights/stackmff_v4_flash.onnx', mode='soft',
                         should_cancel=None, progress_callback=None, **kwargs) -> np.ndarray:
        from fusion_methods.stackmffv4 import DEFAULT_WEIGHTS, _stackmffv4_impl
        head, tail = self._neural_kwargs(model_path, DEFAULT_WEIGHTS, should_cancel, progress_callback, kwargs)
        return _stackmffv4_impl(input_source, img_resize, *head, mode=mode, focus_callback=kwargs.get('focus_callback'), **tail)

    def _fuse_stackmffv3(self, input_source, img_resize=None, model_path='weights/stackmff_v3_final.onnx', mode='soft',
                         should_cancel=None, progress_callback=None, *, inference_scale='single', **kwargs) -> np.ndarray:
        from fusion_methods.stackmffv3 import _stackmffv3_impl
        head, tail = self._neural_kwargs(model_path, 'weights/stackmff_v3_final.onnx', should_cancel, progress_callback, kwargs)
        return _stackmffv3_impl(input_source, img_resize, *head, mode=mode, inference_scale=inference_scale,
                                focus_callback=kwargs.get('focus_callback'), **tail)

    def _fuse_stackmff(self, input_source, img_resize=None, model_path=None, should_cancel=None, progress_callback=None, **kwargs):
        from fusion_methods.stackmff_v1 import DEFAULT_WEIGHTS, stackmff_impl
        head, tail = self._neural_kwargs(model_path, DEFAULT_WEIGHTS, should_cancel, progress_callback, kwargs)
        return stackmff_impl(input_source, img_resize, *head, **tail)

    def _fuse_stackmffv2(self, input_source, img_resize=None, model_path=None, should_cancel=None, progress_callback=None, **kwargs):
        from fusion_methods.stackmff_v2 import DEFAULT_WEIGHTS, stackmffv2_impl
        head, tail = self._neural_kwargs(model_path, DEFAULT_WEIGHTS, should_cancel, progress_callback, kwargs)
        return stackmffv2_impl(
            input_source, img_resize, *head, tile_size=kwargs.get('tile_size'),
            tile_overlap=kwargs.get('tile_overlap', self.tile_overlap),
            exposure_gains=kwargs.get('exposure_gains'), source_all_uint8=kwargs.get('source_all_uint8'),
            focus_callback=kwargs.get('focus_callback'), tile_grid_callback=self._record_tile_grid, **tail)

    
    def set_algorithm(self, algorithm: str):
        self._ensure_supported_algorithm(algorithm)
        self.algorithm, self._actual_device, self._fallback_reasons = algorithm, None, ()
        self.fusion_parameters = resolve_fusion_parameters(algorithm)
        self._validate_environment()

    def set_tile_mode(self, enabled: bool):
        self.tile_enabled = bool(enabled)

    def get_tile_mode(self) -> bool:
        return bool(self.tile_enabled)

    def set_tile_params(self, block_size: Optional[int] = None, overlap: Optional[int] = None, threshold: Optional[int] = None):
        if block_size is not None:
            self.tile_block_size = max(1, int(block_size))
        if overlap is not None:
            self.tile_overlap = max(0, int(overlap))
        if threshold is not None:
            self.tile_threshold = max(1, int(threshold))

    def get_tile_params(self) -> dict:
        return {'block_size': int(self.tile_block_size), 'overlap': int(self.tile_overlap), 'threshold': int(self.tile_threshold)}

    def _calculate_optimal_thread_count(self, h: int, w: int, channels: int, num_images: int,
                                        block_size: int, user_thread_count: int = None, itemsize: int = 1) -> int:
        plan = policy.plan_execution(
            policy.Workload(algorithm=self.algorithm, frames=max(1, int(num_images)), height=int(h), width=int(w),
                            channels=max(1, int(channels)), block_size=max(1, int(block_size)), itemsize=max(1, int(itemsize))),
            policy.probe_resources(), preference=self.resource_preference,
            user_threads=user_thread_count, ram_budget_override=memory_budget_bytes())
        for reason in plan.reasons:
            logger.info("resource plan: %s", reason)
        return max(1, int(plan.workers))

    @staticmethod
    def _axis_weight_ramp(length: int, start_o: int, end_o: int) -> np.ndarray:
        if length == 1:
            return np.ones((1,), dtype=np.float32)
        idx, w = np.arange(length, dtype=np.float32), np.ones((length,), dtype=np.float32)
        if start_o > 0:
            w = np.minimum(w, np.clip(idx / float(start_o), 0.0, 1.0))
        if end_o > 0:
            w = np.minimum(w, np.clip((length - 1 - idx) / float(end_o), 0.0, 1.0))
        return w

    def _compute_tile_weights(self, x0: int, y0: int, x1: int, y1: int,
                              fw: int, fh: int, w: int, h: int, overlap: int) -> np.ndarray:
        clamp = lambda flag, limit: min(overlap if flag else 0, limit - 1) if limit > 1 else 0
        wx = MultiFocusFusion._axis_weight_ramp(fw, clamp(x0 > 0, fw), clamp(x1 < w, fw))
        wy = MultiFocusFusion._axis_weight_ramp(fh, clamp(y0 > 0, fh), clamp(y1 < h, fh))
        return np.outer(wy, wx).astype(np.float32)

    def _resize_tile_sources(self, frames, target_size, should_cancel):
        import cv2
        from fusion_methods.dct import _ensure_color_image
        width, height = target_size = tuple(map(int, target_size))
        interpolation = getattr(cv2, f'INTER_{self.descriptor.resize_interpolation.upper()}')
        promote, staging_bytes, workspace, paths = self.descriptor.promotes_color, 0, 0, []
        for frame in frames:
            _check_cancel(should_cancel)
            channels = 3 if promote else (frame.shape[2] if frame.ndim == 3 else 1)
            out_bytes = width * height * channels * frame.dtype.itemsize
            staging_bytes += out_bytes
            workspace = max(workspace, source_frames.frame_resolution_bytes(frame) + frame.nbytes * 4 + out_bytes * 2)
            if isinstance(src := _root_source_frame(frame), source_frames.SourceFrame):
                paths.append(src.path)
        policy.require_memory(workspace + source_frames.source_cache_growth_bytes(frames), user_limit=memory_budget_bytes())
        resized = []
        with _fs.scratch_directory():
            _fs.select_scratch(staging_bytes, paths)
            for frame in frames:
                _check_cancel(should_cancel)
                image = source_frames.resolve_frame(frame, should_cancel=should_cancel)
                if self.algorithm == 'guided_filter':
                    image = np.ascontiguousarray(image)
                if promote:
                    image = _ensure_color_image(image)
                _check_cancel(should_cancel)
                resized.append(store_frame(cv2.resize(image, target_size, interpolation=interpolation), prefer_ram=False))
                _check_cancel(should_cancel)
                del image
        return resized

    def _record_tile_grid(self, block, overlap, count):
        if count > 1:
            self._tile_grid = (block, overlap, count)

    def _log_tile_grid_setup(self, algorithm, count, h, w, channels, block_size, overlap, tile_coords,
                             *, record_grid=True, log_extra=None, profile_extra=None, threads_key=None, threads_val=None):
        if record_grid:
            self._record_tile_grid(block_size, overlap, len(tile_coords))
        log_debug('fusion_tiling', method=algorithm, frames=count, shape=(h, w, channels), block_requested=self.tile_block_size,
                  block=block_size, overlap_requested=self.tile_overlap, overlap=overlap, tiles=len(tile_coords), **(log_extra or {}))
        profile = _profile()
        if profile.enabled:
            profile.tiling(height=h, width=w, coords=tile_coords, overlap_requested=self.tile_overlap, overlap_effective=overlap,
                           block_requested=self.tile_block_size, block_effective=block_size, **(profile_extra or {}))
            if threads_key:
                profile.set('threads', **{threads_key: threads_val})
        return profile

    @staticmethod
    def _inspect_tiled_source(input_source):
        if isinstance(input_source, list):
            if not input_source:
                raise ValueError("_fuse_tiled requires a non-empty list of numpy arrays as input_source")
            first = input_source[0]
            return input_source, None, None, first.shape[0], first.shape[1], min(first.shape[2] if first.ndim == 3 else 1, 3), first.dtype
        if isinstance(input_source, str):
            if not (files := _list_dir_images(input_source)):
                raise ValueError(f"No image files found in directory: {input_source}")
            first_path = os.path.join(input_source, files[0])
            image_loader.admit_image_decode(first_path, user_limit=memory_budget_bytes())
            if (first := image_loader.decode_image(first_path)) is None:
                raise RuntimeError(f"Unable to read image: {first_path}")
            h, w, channels, dtype = first.shape[0], first.shape[1], min(first.shape[2] if first.ndim == 3 else 1, 3), first.dtype
            del first
            return None, input_source, files, h, w, channels, dtype
        raise ValueError("_fuse_tiled input_source must be a list of arrays or a directory path string")

    @staticmethod
    def _alloc_tile_accumulators(h, w, channels, has_focus, hard_pick, should_cancel):
        acc, weight = create_frame((h, w, channels), np.float32), create_frame((h, w, 1), np.float32)
        focus = create_frame((h, w), np.float32) if has_focus else None
        for start in range(0, h, 128):
            _check_cancel(should_cancel)
            rows = slice(start, start + 128)
            acc[rows], weight[rows] = 0, (-1 if hard_pick else 0)
            if focus is not None:
                focus[rows] = 0
        return acc, weight, focus

    @staticmethod
    def _finalize_tile_accumulator(acc, weight, out_dtype, should_cancel, *, hard_pick=False, focus=None, native_tile=None, channels=3):
        h, nd, fused = acc.shape[0], (lambda a: a if type(a) is np.ndarray else a.view(np.ndarray)), create_frame(acc.shape, out_dtype)
        for start in range(0, h, 128):
            _check_cancel(should_cancel)
            rows = slice(start, min(h, start + 128))
            if focus is not None and not hard_pick:
                denom = weight[rows, :, 0]
                np.divide(focus[rows], denom, out=focus[rows], where=denom > 0)
            if native_tile is not None and not hard_pick and acc.dtype == np.float32 and weight.dtype == np.float32 and out_dtype in (np.uint8, np.float32):
                native_tile.of_tile_finalize(nd(acc), nd(weight), nd(fused), int(start), int(rows.stop))
            else:
                if not hard_pick:
                    row_weight = weight[rows]
                    row_weight[row_weight == 0] = 1.0
                    np.divide(acc[rows], row_weight, out=acc[rows])
                np.clip(acc[rows], 0, 255, out=acc[rows])
                if out_dtype is np.uint8:
                    np.rint(acc[rows], out=acc[rows])
                fused[rows] = acc[rows]
        return fused[:, :, 0] if channels == 1 else fused

    def _plan_tiled_workers(self, descriptor, algorithm, imgs, h, w, channels, num_images,
                            block_size, src_dtype, tile_coords, thread_count, kwargs):
        if imgs is None:
            return 1
        if descriptor.resource_estimator:
            fixed, per_worker = resolve_runner(descriptor.resource_estimator)(min(h, block_size), min(w, block_size), kwargs, num_images)
            cache_growth = 0
            if descriptor.streaming_sources and imgs is not None:
                per_worker += max(source_frames.frame_resolution_bytes(f) for f in imgs)
                cache_growth = source_frames.source_cache_growth_bytes(imgs)
            plan = policy.plan_execution(
                policy.Workload(algorithm=algorithm, frames=num_images, height=h, width=w, channels=channels, block_size=block_size,
                                itemsize=np.dtype(src_dtype).itemsize, fixed_bytes=cache_growth,
                                per_worker_bytes=fixed + per_worker, outer_tasks=len(tile_coords)),
                preference=self.resource_preference, user_threads=thread_count, ram_budget_override=memory_budget_bytes())
            optimal = max(1, min(int(plan.workers), len(tile_coords)))
        else:
            optimal = min(self._calculate_optimal_thread_count(
                h, w, channels, num_images, block_size, thread_count, itemsize=np.dtype(src_dtype).itemsize), len(tile_coords))
        if descriptor.streaming_sources and any(not source_frames.frame_has_mapped_pixels(f) for f in imgs):
            # Every concurrent tile re-decodes the lazy full-resolution sources;
            # keep two workers' worth of decode headroom apart.
            if decode_peak := max(source_frames.frame_resolution_bytes(f) for f in imgs):
                if budget := memory_budget_bytes():
                    optimal = max(1, min(optimal, budget // (2 * decode_peak)))
        return 2 if (self.use_gpu and descriptor.opencl and optimal > 2 and ensure_openfocus_gpu_available()) else optimal

    def _compute_tiled_b_depth(self, imgs, img_dir, h, w, channels, normalize_16bit, exposure_gains,
                               deferred_exposure, prepare_tile_frame, thread_count, should_cancel, kwargs):
        from fusion_methods.openfocus_ab import _collect_images
        from fusion_methods.openfocus_depth import depth_map
        policy.require_memory(h * w * channels * 8 + min(h, 128) * w * 256 + 4 * 1024 * 1024, user_limit=memory_budget_bytes())
        directory_depth = imgs is None
        if directory_depth:
            imgs = _collect_images(img_dir, normalize=False, should_cancel=should_cancel)
            normalize_16bit = any(f.dtype == np.uint16 for f in imgs)
        match_depth = exposure_gains is not None and (deferred_exposure or directory_depth)
        depth_images = [prepare_tile_frame(f, exposure_gains[i] if match_depth else None) for i, f in enumerate(imgs)] if (normalize_16bit or match_depth) else imgs
        depth_threads = policy.cpu_capacity(policy.probe_resources(), self.resource_preference)
        if thread_count is not None and thread_count > 0:
            depth_threads = min(depth_threads, thread_count)
        return imgs, depth_map(
            depth_images, None, 2 * kwargs.get('radius', 8) + 1, kwargs.get('smoothing', 4.) * .24 * (5.0 / 1.2),
            should_cancel, thread_count=depth_threads, half_resolution=True, preserve_detail=True,
            feather=kwargs.get('feather', 3), return_codes=True, use_gpu=self.use_gpu, device_callback=self._record_openfocus_device)

    @staticmethod
    def _update_tile_preview(live_preview, canvas, shape, h, w, x0, y0, fh, fw, tile_gray, done, total):
        import cv2
        if canvas is None:
            from core.fusion_live_preview import preview_shape
            shape = preview_shape(h, w)
            canvas = np.zeros(shape, dtype=np.uint8)
        ph, pw = shape
        py0, px0 = (y0 * ph) // h, (x0 * pw) // w
        py1, px1 = max(py0 + 1, min(ph, ((y0 + fh) * ph) // h)), max(px0 + 1, min(pw, ((x0 + fw) * pw) // w))
        canvas[py0:py1, px0:px1] = tile_gray if tile_gray.shape == (py1 - py0, px1 - px0) else cv2.resize(
            tile_gray, (px1 - px0, py1 - py0), interpolation=cv2.INTER_NEAREST)
        live_preview.show_tiles(canvas, done, total, sampled=True)
        return canvas, shape

    def _fuse_tiled(self, input_source: Union[List[np.ndarray], str], algorithm: str,
                    img_resize: Optional[Tuple[int, int]] = None, block_size: int = TILE_BLOCK_SIZE,
                    overlap: int = TILE_OVERLAP, thread_count: int = None, should_cancel=None,
                    progress_callback=None, exposure_gains=None, deferred_exposure=False,
                    source_all_uint8=None, algorithm_block_size=None, focus_callback=None,
                    live_preview=None, **kwargs) -> np.ndarray:
        imgs, img_dir, files, h, w, channels, src_dtype = self._inspect_tiled_source(input_source)
        descriptor = get_fusion(algorithm)
        if descriptor.promotes_color:
            channels = 3
        all_uint8 = (source_all_uint8 if source_all_uint8 is not None else
                     all(f.dtype == np.uint8 for f in imgs) if imgs is not None else src_dtype == np.uint8)
        out_dtype, num_images = (np.uint8 if all_uint8 else np.float32), (len(imgs) if imgs is not None else len(files))
        if algorithm_block_size is not None:
            kwargs['block_size'] = algorithm_block_size
        if descriptor.tile_on_memory_pressure:
            from core.algorithm_adapters import fit_spatial_tile
            overhead = (max(source_frames.frame_resolution_bytes(f) for f in imgs) + source_frames.source_cache_growth_bytes(imgs)) if descriptor.streaming_sources and imgs else 0
            minimum = min(max(h, w), algorithm_block_size or 1)
            block_size = max(minimum, fit_spatial_tile(
                resolve_runner(descriptor.resource_estimator), kwargs, num_images,
                max(minimum, min(int(block_size), h, w)), memory_budget_bytes() - overhead))
        else:
            block_size = max(1, min(int(block_size), h, w))
        overlap = _effective_tile_overlap(overlap, block_size)
        if descriptor.tile_runner and focus_callback is not None:
            kwargs['focus_callback'] = focus_callback
        if descriptor.tile_runner and live_preview is not None:
            kwargs['live_preview'] = live_preview
        tile_args = dict(thread_count=thread_count, should_cancel=should_cancel, progress_callback=progress_callback,
                         out_dtype=out_dtype, exposure_gains=exposure_gains, **kwargs)
        if descriptor.tile_runner in _NEURAL_TILE_RUNNERS:
            return resolve_runner(descriptor.tile_runner)(self, imgs, img_dir, h, w, channels, block_size, overlap, **tile_args)
        grid = 1
        if descriptor.roi and not descriptor.tile_runner:
            params = resolve_fusion_parameters(algorithm, {p.key: kwargs[p.key] for p in descriptor.parameters if p.key in kwargs})
            if algorithm_block_size is not None:
                params['block_size'] = algorithm_block_size
            _halo, grid = resolve_runner(descriptor.roi)(params, w, h)
            if algorithm_block_size is not None and block_size - grid < 2:
                overlap = 0
        tile_coords = [(x, y, min(x + block_size, w), min(y + block_size, h))
                       for y in _tile_axis_starts(h, min(h, block_size), overlap, grid)
                       for x in _tile_axis_starts(w, min(w, block_size), overlap, grid)]
        if descriptor.tile_runner:
            return resolve_runner(descriptor.tile_runner)(self, imgs, img_dir, tile_coords, h, w, channels, block_size, overlap, **tile_args)
        native_codes = algorithm in _OPENFOCUS_FAMILY
        has_active_gain = deferred_exposure and exposure_gains is not None and any(g != 1.0 for g in exposure_gains)
        native_u16_backend = native_codes or (algorithm in _NATIVE_U16_ALGOS and not has_active_gain
                                              and (imgs is None or all(f.dtype in (np.uint8, np.uint16, np.float32) for f in imgs)))
        if native_codes:
            from fusion_methods._openfocus_execution import _worker_native_limit, native_execution_scope, serial_execution_scope
        normalize_16bit = not native_u16_backend and (any(f.dtype == np.uint16 for f in imgs) if imgs is not None else src_dtype == np.uint16)
        def prepare_tile_frame(frame, gain=None):
            _check_cancel(should_cancel)
            prepared = _normalize_float_frame(frame, should_cancel)[0] if normalize_16bit else frame
            if gain is not None:
                prepared = apply_exposure_gain(prepared, gain)
            return frame if prepared is frame else store_frame(prepared)
        global_depth = None
        if algorithm == 'openfocus_b':
            imgs, global_depth = self._compute_tiled_b_depth(
                imgs, img_dir, h, w, channels, normalize_16bit, exposure_gains, deferred_exposure,
                prepare_tile_frame, thread_count, should_cancel, kwargs)
        optimal_threads = self._plan_tiled_workers(descriptor, algorithm, imgs, h, w, channels, num_images, block_size, src_dtype, tile_coords, thread_count, kwargs)
        acc, weight, focus_sum = self._alloc_tile_accumulators(h, w, channels, global_depth is None and focus_callback is not None, False, should_cancel)
        focus_complete = focus_sum is not None
        logger.debug("Tiled fusion: %d parallel workers (memory-optimized)", optimal_threads)
        if block_size < max(h, w):
            self._record_tile_grid(block_size, overlap, len(tile_coords))
        profile = self._log_tile_grid_setup(algorithm, num_images, h, w, channels, block_size, overlap, tile_coords,
                                            record_grid=False, log_extra={'workers': optimal_threads}, threads_key='tile_workers', threads_val=optimal_threads)
        def call_algo(crops, coords, capture_focus, tile_preview=None):
            algo_kwargs = {k: v for k, v in kwargs.items() if k not in ('should_cancel', 'progress_callback')}
            algo_kwargs.update(thread_count=1, should_cancel=should_cancel)
            if capture_focus is not None:
                algo_kwargs['focus_callback'] = capture_focus
            if tile_preview is not None:
                algo_kwargs['live_preview'] = tile_preview
            if global_depth is not None:
                x0, y0, x1, y1 = coords
                algo_kwargs.update(depth_override=global_depth[y0:y1, x0:x1], _depth_override_is_codes=True)
            if descriptor.ordered_plan:
                algo_kwargs['execution_plan'] = policy.ExecutionPlan(
                    workers=1, native_threads=1, max_in_flight=1, ram_budget=0, vram_budget=0, device_kind='CPU', reasons=('tiled child',))
            with (serial_execution_scope(should_cancel) if native_codes else nullcontext()):
                return resolve_runner(descriptor.runner)(self, crops, img_resize, **algo_kwargs)
        def _crop_frames(coords):
            x0, y0, x1, y1 = coords
            if imgs is None:
                crops = [prepare_tile_frame(c) for c in _crop_dir_frames(img_dir, files, coords, memory_budget_bytes(), should_cancel, exposure_gains, store_output=True)]
            elif descriptor.streaming_sources:
                crops = [source_frames.crop_frame(img, x0, y0, x1 - x0, y1 - y0, channels=3 if img.ndim == 3 and img.shape[2] == 4 else None, should_cancel=should_cancel) for img in imgs]
            else:
                crops = [prepare_tile_frame(img[y0:y1, x0:x1], exposure_gains[i] if deferred_exposure and exposure_gains is not None else None) for i, img in enumerate(imgs)]
            if crops and crops[0].ndim == 3 and crops[0].shape[2] == 4:
                import cv2
                for i, crop in enumerate(crops):
                    _check_cancel(should_cancel)
                    color = create_frame(crop.shape[:2] + (3,), crop.dtype)
                    cv2.cvtColor(crop, cv2.COLOR_BGRA2BGR, dst=color)
                    crops[i] = color
            return crops
        tile_preview_cls = None
        if live_preview is not None:
            from core.fusion_live_preview import TileLivePreview as tile_preview_cls
        def process_single_tile(coords):
            _check_cancel(should_cancel)
            x0, y0, x1, y1 = coords
            started = time.perf_counter()
            with profile.stage('tile.crop'):
                crops = _crop_frames(coords)
            tile_focus, tile_preview = [], (tile_preview_cls() if tile_preview_cls is not None else None)
            with profile.stage('tile.fuse'):
                capture = (lambda pos, scale: tile_focus.__setitem__(slice(None), [pos, scale])) if focus_sum is not None else None
                fused_tile = call_algo(crops, coords, capture, tile_preview=tile_preview)
            log_debug('fusion_tile', coords=coords, elapsed_ms=round((time.perf_counter() - started) * 1000, 3))
            _check_cancel(should_cancel)
            fused_tile = self._normalize_tile_output(fused_tile, (y1 - y0, x1 - x0))
            fh, fw = fused_tile.shape[:2]
            return x0, y0, fh, fw, fused_tile, self._compute_tile_weights(x0, y0, x1, y1, fw, fh, w, h, overlap), tile_focus, (tile_preview.latest_gray if tile_preview is not None else None)
        from collections import deque
        from core._native import load_native
        native_tile = load_native()
        if native_tile is not None and not (hasattr(native_tile, 'of_tile_accumulate') and hasattr(native_tile, 'of_tile_finalize')):
            native_tile = None
        tile_preview_canvas = tile_preview_shape = None
        completed_tiles, total_tiles = 0, len(tile_coords)
        def _reduce(result):
            nonlocal focus_complete, tile_preview_canvas, tile_preview_shape
            x0, y0, fh, fw, fused_tile, weight2d, tile_focus, tile_gray = result
            if focus_sum is not None:
                if tile_focus and tile_focus[0].shape == weight2d.shape and tile_focus[1] > 0:
                    focus_sum[y0:y0 + fh, x0:x0 + fw] += tile_focus[0] * (weight2d * ((num_images - 1) / tile_focus[1]))
                else:
                    focus_complete = False
            if live_preview is not None and tile_gray is not None:
                tile_preview_canvas, tile_preview_shape = self._update_tile_preview(
                    live_preview, tile_preview_canvas, tile_preview_shape, h, w, x0, y0, fh, fw, tile_gray, completed_tiles + 1, total_tiles)
            self._accumulate_tile_blend(
                acc, weight, x0, y0, fh, fw, fused_tile, weight2d, channels,
                native_tile=native_tile, threads=optimal_threads)
        window, scratch, next_to_submit, process_tile = deque(), capture_scratch(), 0, carry_warp_accelerator(process_single_tile)
        # A tiled lazy stack would otherwise retain one crop mapping per tile per
        # frame; past the retention ceiling, stream tiles and reuse only cached snapshots.
        reuse_lazy = (descriptor.streaming_sources and imgs is not None
                      and any(not source_frames.frame_has_mapped_pixels(f) for f in imgs)
                      and sum(f.nbytes for f in imgs) > _frc._retained_frame_limit())
        with (native_execution_scope() if native_codes else nullcontext()), \
                _reuse_only_ctx(reuse_lazy), \
                concurrent.futures.ThreadPoolExecutor(max_workers=optimal_threads, initializer=_worker_native_limit if native_codes else None) as executor:
            while next_to_submit < total_tiles or window:
                _check_cancel(should_cancel)
                while next_to_submit < total_tiles and len(window) < optimal_threads:
                    window.append(executor.submit(run_with_scratch, scratch, process_tile, tile_coords[next_to_submit]))
                    next_to_submit += 1
                with profile.stage('wait_for_tile'):
                    result = window.popleft().result()
                _check_cancel(should_cancel)
                with profile.stage('accumulate'):
                    _reduce(result)
                del result
                completed_tiles += 1
                if progress_callback is not None:
                    try:
                        progress_callback(completed_tiles, total_tiles)
                    except Exception:
                        pass
                _check_cancel(should_cancel)
        _check_cancel(should_cancel)
        with profile.stage('normalize'):
            fused = self._finalize_tile_accumulator(acc, weight, out_dtype, should_cancel,
                                                    focus=focus_sum if focus_complete else None, native_tile=native_tile, channels=channels)
        _check_cancel(should_cancel)
        if focus_callback is not None:
            if global_depth is not None:
                focus_callback(global_depth, (65535 // (num_images - 1)) * (num_images - 1))
            elif focus_complete:
                focus_callback(focus_sum, num_images - 1)
        return fused

    @staticmethod
    def _accumulate_tile_blend(acc, weight, x0, y0, fh, fw, fused_tile, weight2d, channels,
                               *, hard_pick=False, focus=None, tile_focus=None, native_tile=None, threads=1):
        y1, x1 = y0 + fh, x0 + fw
        if hard_pick:
            existing = weight[y0:y1, x0:x1, 0]
            selected = weight2d > existing
            np.copyto(acc[y0:y1, x0:x1, :channels], fused_tile, where=selected[:, :, None])
            if focus is not None and tile_focus is not None:
                np.copyto(focus[y0:y1, x0:x1], tile_focus, where=selected, casting='unsafe')
            np.maximum(existing, weight2d, out=existing)
            return
        if (native_tile is not None and acc.dtype == np.float32 and weight.dtype == np.float32
                and weight2d.dtype == np.float32 and fused_tile.dtype in (np.uint8, np.uint16, np.float32)):
            nd = lambda arr: arr if type(arr) is np.ndarray else arr.view(np.ndarray)
            native_tile.of_tile_accumulate(nd(acc), nd(weight), nd(fused_tile), nd(weight2d), int(x0), int(y0), max(1, min(4, threads)))
        else:
            acc[y0:y1, x0:x1, :channels] += fused_tile.astype(np.float32) * weight2d[:, :, np.newaxis]
            weight[y0:y1, x0:x1, 0] += weight2d
        if focus is not None and tile_focus is not None:
            if tile_focus.dtype == np.float32:
                np.multiply(tile_focus, weight2d, out=tile_focus)
                focus[y0:y1, x0:x1] += tile_focus
            else:
                focus[y0:y1, x0:x1] += tile_focus * weight2d

    def _fuse_tiled_neural(self, imgs, img_dir, h, w, channels, block_size, overlap, min_tile_edge=1, /, **kwargs):
        from fusion_methods.neural_runtime import NeuralTileMemoryError, start_inference_job
        requested_block = block_size
        while True:
            try:
                return self._run_neural_tile_grid(
                    imgs, img_dir, h, w, channels, block_size, overlap, min_tile_edge,
                    requested_block=requested_block, **kwargs)
            except NeuralTileMemoryError as exc:
                block_size = exc.block_size
                log_debug('neural_tile_retry', block=block_size, reason=str(exc))
            start_inference_job()

    @staticmethod
    def _next_tile_band(tile_coords, pos):
        band_y0, band_y1 = tile_coords[pos][1], tile_coords[pos][3]
        band_end, total = pos + 1, len(tile_coords)
        while band_end < total and tile_coords[band_end][1] == band_y0 and tile_coords[band_end][3] == band_y1:
            band_end += 1
        return band_y0, band_y1, band_end

    @staticmethod
    def _normalize_tile_output(fused_tile, target_hw=None):
        if fused_tile is None:
            raise RuntimeError("Fusion returned None for a tile")
        if fused_tile.ndim == 2:
            fused_tile = fused_tile[:, :, np.newaxis]
        if target_hw is not None and fused_tile.shape[:2] != target_hw:
            import cv2
            interp = cv2.INTER_NEAREST if fused_tile.shape[2] == 1 else cv2.INTER_LINEAR
            fused_tile = cv2.resize(fused_tile, (target_hw[1], target_hw[0]), interpolation=interp)
            if fused_tile.ndim == 2:
                fused_tile = fused_tile[:, :, np.newaxis]
        return fused_tile

    def _stage_direct_rgb_chunks(self, imgs, tile_coords, total, count, w, block_size, tile_plan,
                                 normalize_stack, exposure_gains, profile, should_cancel, consume_tile, consume_chunk):
        from fusion_methods.neural_common import StackMFFKernelUnavailable, load_stackmff_kernels, plan_rgb_staging
        from fusion_methods.neural_runtime import run_neural_tasks
        has_u16, has_u8 = any(f.dtype == np.uint16 for f in imgs), any(f.dtype == np.uint8 for f in imgs)
        row_tiles = next((i for i, c in enumerate(tile_coords) if c[1] != tile_coords[0][1]), total)
        io_workers, tile_pixels = min(max(1, int(tile_plan.native_threads or 1)), 4, count), block_size * block_size
        worker_bytes = block_size * w * 3 * (2 * has_u16 + has_u8) + (tile_pixels * 3 * 5 if not normalize_stack and exposure_gains is not None else 0)
        kernels, max_k = plan_rgb_staging(tile_plan, row_tiles, count * tile_pixels * 3 * (4 if normalize_stack else 1), io_workers * worker_bytes, _MAX_NEURAL_CHUNK_BYTES)
        if kernels is None:
            return 0
        max_tile_h = max(y1 - y0 for _, y0, _, y1 in tile_coords)
        worker_bufs = {dt: [np.empty((max_tile_h, w, 3), dtype=dt) if flag else None for _ in range(io_workers)] for dt, flag in ((np.uint16, has_u16), (np.uint8, has_u8))}
        pos = 0
        while pos < total and kernels is not None:
            _check_cancel(should_cancel)
            band_y0, band_y1, band_end = self._next_tile_band(tile_coords, pos)
            band_h = band_y1 - band_y0
            for chunk_start in range(pos, band_end, max_k):
                _check_cancel(should_cancel)
                chunk_end = min(band_end, chunk_start + max_k)
                if chunk_end == chunk_start + 1:
                    consume_tile(chunk_start, tile_coords[chunk_start])
                    pos = chunk_end
                    continue
                if load_stackmff_kernels() is None:
                    kernels = None
                    break
                chunk_coords = tile_coords[chunk_start:chunk_end]
                chunk_crops = [[None] * count for _ in chunk_coords]
                with profile.stage('resolve_region'):
                    def _stage_color_worker(wid):
                        for idx in range(wid, count, io_workers):
                            _check_cancel(should_cancel)
                            frame = imgs[idx]
                            gain = exposure_gains[idx] if exposure_gains is not None else 1.0
                            rgb_gain, is_u16 = isinstance(gain, tuple), frame.dtype == np.uint16
                            band = source_frames.read_rgb_tiff_rows(
                                frame, band_y0, band_y1, worker_bufs[np.uint16 if is_u16 else np.uint8][wid], should_cancel=should_cancel)
                            pack_f32 = kernels.pack_rgb_u16_to_bgr_f32 if is_u16 else kernels.pack_rgb_u8_to_bgr_f32
                            for k_i, (tx0, _, tx1, _) in enumerate(chunk_coords):
                                tw = tx1 - tx0
                                if is_u16 or normalize_stack:
                                    dst = np.empty((band_h, tw, 3), dtype=np.float32)
                                    pack_f32(band, 0, tx0, band_h, tw, dst, 1.0 if rgb_gain else gain)
                                    if rgb_gain:
                                        apply_exposure_gain(dst, gain, copy=False)
                                else:
                                    dst = np.empty((band_h, tw, 3), dtype=np.uint8)
                                    kernels.pack_rgb_u8_to_bgr_u8(band, 0, tx0, band_h, tw, dst)
                                    if gain != 1.0:
                                        dst = apply_exposure_gain(dst, gain)
                                chunk_crops[k_i][idx] = dst
                    try:
                        run_neural_tasks(io_workers, range(io_workers), _stage_color_worker) if io_workers > 1 else _stage_color_worker(0)
                    except StackMFFKernelUnavailable:
                        kernels = None
                if kernels is None:
                    del chunk_crops
                    break
                consume_chunk(chunk_start, chunk_coords, chunk_crops)
                pos = chunk_end
        return pos

    def _stage_borrowed_band_chunks(self, imgs, tile_coords, total, count, tile_plan, normalize_stack,
                                    exposure_gains, profile, should_cancel, consume_tile, consume_chunk):
        from fusion_methods.neural_common import copy_tile_colors
        pos, band_budget = 0, min(_MAX_NEURAL_CHUNK_BYTES, max(1, tile_plan.ram_budget // 2))
        while pos < total:
            _check_cancel(should_cancel)
            band_y0, band_y1, band_end = self._next_tile_band(tile_coords, pos)
            band_h, item_bytes = band_y1 - band_y0, (4 if normalize_stack else 1)
            chunk_end, chunk_x0, chunk_x1 = pos + 1, tile_coords[pos][0], tile_coords[pos][2]
            while chunk_end < band_end:
                tx0, _, tx1, _ = tile_coords[chunk_end]
                nx0, nx1 = min(chunk_x0, tx0), max(chunk_x1, tx1)
                if count * band_h * (nx1 - nx0) * 3 * item_bytes > band_budget:
                    break
                chunk_x0, chunk_x1, chunk_end = nx0, nx1, chunk_end + 1
            if chunk_end - pos <= 1:
                consume_tile(pos, tile_coords[pos])
                pos += 1
                continue
            chunk_coords = tile_coords[pos:chunk_end]
            chunk_crops, band_region, expected = [[None] * count for _ in chunk_coords], np.s_[band_y0:band_y1, chunk_x0:chunk_x1], (band_h, chunk_x1 - chunk_x0)
            with profile.stage('resolve_region'):
                for idx, frame in enumerate(imgs):
                    _check_cancel(should_cancel)
                    gain = exposure_gains[idx] if exposure_gains is not None else 1.0
                    with source_frames.borrow_frame_region(frame, band_region, should_cancel=should_cancel) as band_pixels:
                        if band_pixels.shape[:2] != expected:
                            raise ValueError('All frames must have the same dimensions')
                        for k_i, (tx0, _, tx1, _) in enumerate(chunk_coords):
                            chunk_crops[k_i][idx] = copy_tile_colors(band_pixels[:, tx0 - chunk_x0 : tx1 - chunk_x0], normalize_stack, gain)
            consume_chunk(pos, chunk_coords, chunk_crops)
            pos = chunk_end
        return pos

    def _run_neural_tile_grid(self, imgs, img_dir, h, w, channels, block_size, overlap, min_tile_edge=1,
                              /, *, label, requested_block, default_weights, mode_normalizer=None,
                              should_cancel=None, progress_callback=None, out_dtype=np.uint8,
                              exposure_gains=None, thread_count=None, focus_callback=None, **kwargs):
        from core.models.attention_workspace import v4_cuda_target_block
        from fusion_methods.neural_common import ATTENTION_PAD_ALIGN, copy_tile_colors, tile_sources
        from fusion_methods.neural_runtime import (apply_inference_budget, estimate_inference_bytes,
                                                   estimate_linear_device_bytes, estimate_linear_inference_bytes, resolve_job_device)
        from utils.weights import weights_path
        files = _list_dir_images(img_dir) if img_dir is not None else None
        count, profile, linear_layers = (len(imgs) if imgs is not None else len(files)), _profile(), self.algorithm == 'stackmffv4'
        model_path = kwargs.get('model_path') or weights_path(os.path.basename(default_weights))
        requested_device = resolve_job_device(self.use_gpu, linear_layers=linear_layers, model_path=model_path)
        if linear_layers:
            block_size = requested_block = v4_cuda_target_block(block_size, h, w, requested_device)
        if mode_normalizer is not None:
            kwargs['mode'] = mode_normalizer(kwargs.get('mode', self.fusion_parameters.get('mode', 'soft')))
        hard_pick = self.algorithm in ('stackmffv3', 'stackmffv4') and kwargs.get('mode') == 'hard'
        resident_output = h * w * (channels + 1 + (focus_callback is not None)) * 4
        remaining_output = h * w * channels * np.dtype(out_dtype).itemsize + min(h, 128) * w
        _check_cancel(should_cancel)
        policy.require_memory(resident_output + remaining_output)
        acc, weight, focus = self._alloc_tile_accumulators(h, w, channels, focus_callback is not None, hard_pick, should_cancel)
        source_resolution = max(map(source_frames.frame_resolution_bytes, imgs), default=0) if imgs is not None else 0
        source_cache = source_frames.source_cache_growth_bytes(imgs) if imgs is not None else 0
        streamed_crops = imgs is not None and source_resolution == 0
        _check_cancel(should_cancel)
        with profile.stage('plan_neural_tiles'):
            block_size, tile_plan = policy.plan_neural_tiles(
                count, h, w, channels, block_size, requested_device,
                estimate_linear_inference_bytes if linear_layers else estimate_inference_bytes, directory=imgs is None,
                itemsize=(max(f.dtype.itemsize for f in imgs) if imgs is not None else np.dtype(out_dtype).itemsize),
                source_resolution_bytes=source_resolution, source_cache_bytes=source_cache,
                output_bytes=remaining_output, resident_output_bytes=resident_output, streamed_crops=streamed_crops,
                estimate_device=estimate_linear_device_bytes if linear_layers else None,
                preference=self.resource_preference, user_threads=thread_count)
        minimum = min(requested_block, max(ATTENTION_PAD_ALIGN, min_tile_edge))
        apply_inference_budget(tile_plan, retry_block=(
            max(minimum, (block_size * 3 // 4 // ATTENTION_PAD_ALIGN) * ATTENTION_PAD_ALIGN) if block_size > minimum else None))
        planned_block, overlap = block_size, _planned_tile_overlap(overlap, requested_block, block_size)
        block_size, _, tile_coords = _ai_effective_tiling(count, block_size, h, w, overlap, self.ai_batch_size, min_tile_edge)
        overlap = _effective_tile_overlap(overlap, block_size)
        self._log_tile_grid_setup(
            self.algorithm, count, h, w, channels, block_size, overlap, tile_coords,
            log_extra={'block_after_image_clamp': requested_block, 'block_after_memory_plan': planned_block,
                       'native_threads': tile_plan.native_threads, 'device': tile_plan.device_kind},
            profile_extra={'block_after_image_clamp': requested_block, 'block_after_memory_plan': planned_block, 'pad_alignment': ATTENTION_PAD_ALIGN})
        if profile.enabled:
            profile.add('threads', 'plan_neural_tiles', tile_plan.native_threads)
            profile.add('threads', 'plan_attention_inference', tile_plan.native_threads)
        normalize_stack, tile_focus, total = (imgs is not None and any(f.dtype == np.uint16 for f in imgs)), None, len(tile_coords)
        def crop_frames(coords):
            _check_cancel(should_cancel)
            x0, y0, x1, y1 = coords
            if imgs is None:
                return normalize_fuse_input(_crop_dir_frames(img_dir, files, coords, tile_plan.ram_budget, should_cancel, exposure_gains))[0]
            crops, region = [], np.s_[y0:y1, x0:x1]
            for idx, frame in enumerate(imgs):
                _check_cancel(should_cancel)
                with source_frames.borrow_frame_region(frame, region, should_cancel=should_cancel) as pixels:
                    if pixels.shape[:2] != (y1 - y0, x1 - x0):
                        raise ValueError('All frames must have the same dimensions')
                    crops.append(copy_tile_colors(pixels, normalize_stack, exposure_gains[idx] if exposure_gains is not None else 1.0))
            return crops
        _check_cancel(should_cancel)
        def capture(positions, _scale):
            nonlocal tile_focus
            tile_focus = positions
        logger.info("%s tiled fusion: %d tiles, one per call (%s)", label, total, tile_plan.device_kind)
        if progress_callback is not None:
            progress_callback(0, total)
        def _consume_tile(tile_idx, coords, crops=None):
            nonlocal tile_focus
            tile_started, (x0, y0, x1, y1) = time.perf_counter(), coords
            with profile.tile(tile_idx, coords, count):
                if crops is None and streamed_crops:
                    crops = tile_sources(imgs, coords, exposure_gains=exposure_gains, should_cancel=should_cancel)
                elif crops is None:
                    with profile.stage('resolve_region'):
                        crops = crop_frames(coords)
                runner_params = dict(kwargs, model_path=model_path, should_cancel=should_cancel, tile_plan=tile_plan)
                if focus is not None:
                    runner_params['focus_callback'] = capture
                with profile.stage('runner'):
                    fused_tile = self._normalize_tile_output(resolve_runner(self.descriptor.runner)(self, crops, None, **runner_params))
                _check_cancel(should_cancel)
                fh, fw = fused_tile.shape[:2]
                with profile.stage('accumulate'):
                    weight2d = self._compute_tile_weights(x0, y0, x1, y1, fw, fh, w, h, overlap)
                    if focus is not None and (tile_focus is None or tile_focus.shape != (fh, fw)):
                        raise RuntimeError('Fusion returned no matching focus positions for a tile')
                    self._accumulate_tile_blend(acc, weight, x0, y0, fh, fw, fused_tile, weight2d, channels,
                                                hard_pick=hard_pick, focus=focus, tile_focus=tile_focus)
                tile_focus = None
            log_debug('fusion_tile', index=tile_idx, tiles=total, coords=coords, elapsed_ms=round((time.perf_counter() - tile_started) * 1000, 3))
            _check_cancel(should_cancel)
            if progress_callback is not None:
                progress_callback(tile_idx + 1, total)
            _check_cancel(should_cancel)
        def _consume_chunk(start_idx, chunk_coords, chunk_crops):
            for k_i, coords in enumerate(chunk_coords):
                _check_cancel(should_cancel)
                crops, chunk_crops[k_i] = chunk_crops[k_i], None
                _consume_tile(start_idx + k_i, coords, crops)
        pos = 0
        if (imgs is not None and total > 1
                and all(source_frames.is_direct_rgb_tiff(f) and f.ndim == 3 and f.shape[2] == 3 for f in imgs)
                and all(0 <= y0 < y1 <= h and 0 <= x0 < x1 <= w for x0, y0, x1, y1 in tile_coords)):
            if any(f.shape[:2] != (h, w) for f in imgs):
                raise ValueError('All frames must have the same dimensions')
            pos = self._stage_direct_rgb_chunks(imgs, tile_coords, total, count, w, block_size, tile_plan,
                                                  normalize_stack, exposure_gains, profile, should_cancel, _consume_tile, _consume_chunk)
        if (pos < total and imgs is not None and total - pos > 1 and _MAX_NEURAL_CHUNK_BYTES > 1
                and self.algorithm != 'stackmff' and any(not isinstance(f, np.ndarray) for f in imgs)):
            pos = self._stage_borrowed_band_chunks(imgs, tile_coords, total, count, tile_plan, normalize_stack,
                                                     exposure_gains, profile, should_cancel, _consume_tile, _consume_chunk)
        for index in range(pos, total):
            _check_cancel(should_cancel)
            _consume_tile(index, tile_coords[index])
        with profile.stage('normalize'):
            fused = self._finalize_tile_accumulator(acc, weight, out_dtype, should_cancel, hard_pick=hard_pick, focus=focus, channels=channels)
        _check_cancel(should_cancel)
        if focus is not None:
            focus_callback(focus, count - 1)
        return fused

    def _fuse_tiled_stackmffv4(self, imgs, img_dir, h, w, channels, block_size, overlap, **kwargs):
        from fusion_methods._stackmff_v4_sparse import fuse_tiled_stackmffv4_sparse
        return fuse_tiled_stackmffv4_sparse(self, imgs, img_dir, h, w, channels, block_size, overlap, **kwargs)

    def _fuse_tiled_ai_batched(self, imgs, img_dir, h, w, channels, block_size, overlap, **kwargs):
        from fusion_methods.stackmffv3 import normalize_mode
        return self._fuse_tiled_neural(imgs, img_dir, h, w, channels, block_size, overlap, label="StackMFF V3",
                                       default_weights=self.descriptor.weights or 'weights/stackmff_v3_final.onnx', mode_normalizer=normalize_mode, **kwargs)

    def _fuse_tiled_stackmff(self, imgs, img_dir, h, w, channels, block_size, overlap, **kwargs):
        return self._fuse_tiled_neural(imgs, img_dir, h, w, channels, block_size, overlap, 2, label="StackMFF",
                                       default_weights=self.descriptor.weights or 'weights/stackmff_final.onnx', **kwargs)

    def set_device(self, use_gpu: bool):
        self.use_gpu, self._actual_device = bool(use_gpu), None
        self._validate_environment()

    def get_info(self) -> dict:
        if self.descriptor.neural:
            from fusion_methods import neural_runtime
            device_name = self._actual_device or neural_runtime.display_name((neural_runtime.cached_device() if self.use_gpu else 'CPU') or 'N/A')
        else:
            device_name = self._actual_device or RenderDevice().display_name
        info = {'algorithm': self.algorithm, 'use_gpu': self.use_gpu, 'device': device_name}
        if self.descriptor.neural:
            info.update(mode=self.fusion_parameters.get('mode', 'soft'), fallback_reasons=self._fallback_reasons)
        return info

    def __repr__(self) -> str:
        return f"MultiFocusFusion(algorithm='{self.algorithm}', use_gpu={self.use_gpu})"


def fuse_images(input_source: Union[str, List[np.ndarray]], algorithm: str = FUSION_DEFAULT, use_gpu: bool = True,
                img_resize: Optional[Tuple[int, int]] = None, tile_enabled: Optional[bool] = None,
                tile_block_size: Optional[int] = None, tile_overlap: Optional[int] = None,
                tile_threshold: Optional[int] = None, ai_batch_size: Optional[int] = None,
                mode: str | None = None, **kwargs) -> np.ndarray:
    """One-shot multi-focus image fusion helper."""
    return MultiFocusFusion(
        algorithm=algorithm, use_gpu=use_gpu,
        tile_enabled=_DEFAULT_TILE_ENABLED if tile_enabled is None else bool(tile_enabled),
        tile_block_size=_DEFAULT_TILE_BLOCK_SIZE if tile_block_size is None else int(tile_block_size),
        tile_overlap=_DEFAULT_TILE_OVERLAP if tile_overlap is None else int(tile_overlap),
        tile_threshold=_DEFAULT_TILE_THRESHOLD if tile_threshold is None else int(tile_threshold),
        ai_batch_size=_DEFAULT_AI_BATCH_SIZE if ai_batch_size is None else int(ai_batch_size),
        fusion_parameters={'mode': mode} if mode is not None else None,
    ).fuse(input_source, img_resize=img_resize, **kwargs)