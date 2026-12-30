"""Focus-position estimates, returned as float32 normalized frame indices."""
from collections import deque
import concurrent.futures
import os
from typing import Callable, Optional, Sequence

import cv2
import numpy as np

from constants import TILE_BLOCK_SIZE, TILE_OVERLAP, RESOURCE_PREFERENCE_DEFAULT
from core.algorithms import get_fusion, resolve_fusion_parameters, resolve_runner
from core.frame_storage import create_frame, scratch_directory, store_frame
from utils.logging_setup import get_logger

logger = get_logger(__name__)

_U8_NORM_LUT = np.arange(256, dtype=np.float32) / np.float32(255.0)
_NEURAL_WHOLE_FRAME_PIXELS = 80 * 1024 * 1024


class DepthMapCancelled(Exception):
    """Raised when should_cancel returns True mid-computation."""


def _check(images: Sequence[np.ndarray], allow_grayscale=False, should_cancel=None) -> None:
    if len(images) < 2:
        raise ValueError("A focus index map needs at least 2 frames")
    from core.image_loader import _has_transparency
    from core.registration import RegistrationCancelled
    from core.source_frames import resolve_frame, without_source_cache_growth

    for image in images:
        if should_cancel is not None and should_cancel():
            raise RegistrationCancelled()
        if image.ndim == 3 and image.shape[2] == 4:
            with without_source_cache_growth():
                if _has_transparency(resolve_frame(image, should_cancel=should_cancel)):
                    raise ValueError("Depth maps of transparent images are unsupported")
    first = images[0]
    if not ((first.ndim == 3 and first.shape[2] >= 3) or
            (allow_grayscale and (first.ndim == 2 or (first.ndim == 3 and first.shape[2] == 1)))):
        raise ValueError("Depth map expects BGR images or supported grayscale images")
    if any(image.shape != first.shape for image in images):
        raise ValueError("Depth map frames must have matching shapes")
    if min(first.shape[:2]) <= 0:
        raise ValueError("Empty image dimensions")


def _native_depth_kernel(name: str):
    try:
        from core._native import load_native
    except (ImportError, OSError, RuntimeError, AttributeError):
        return None
    try:
        native = load_native()
    except (ImportError, OSError, RuntimeError, AttributeError):
        return None
    if native is None:
        return None
    return getattr(native, name, None)


def _norm_index(argmax_map: np.ndarray, n: int) -> np.ndarray:
    result = create_frame(argmax_map.shape, np.float32)
    if n <= 1:
        result[...] = 0
        return result
    if (isinstance(result, np.ndarray) and result.dtype == np.float32
            and result.flags.c_contiguous and argmax_map.dtype == np.int32):
        fn = _native_depth_kernel("of_depth_norm_index_f32")
        if fn is not None:
            fn(np.ascontiguousarray(argmax_map, dtype=np.int32).view(np.ndarray),
               int(n), result.view(np.ndarray))
            return result
    for start in range(0, result.shape[0], 128):
        rows = slice(start, min(result.shape[0], start + 128))
        result[rows] = (argmax_map[rows].astype(np.float32) / (n - 1)).clip(0.0, 1.0)
    return result


def _tick(progress: Optional[Callable], i: int, n: int,
          should_cancel: Optional[Callable[[], bool]]) -> None:
    if should_cancel is not None and should_cancel():
        raise DepthMapCancelled()
    if progress is not None:
        try:
            progress(i, n)
        except Exception:
            logger.debug("Depth-map progress callback failed", exc_info=True)


def _worker_count(thread_count, count):
    if thread_count is None:
        return 1
    try:
        return max(1, min(int(thread_count), int(count)))
    except (TypeError, ValueError):
        return 1


def _resolve_depth_gray(frame, promote_f32, should_cancel, *, scale_01=False, padding=(0, 0)):
    """Preserve color normalization, padding and grayscale order in bounded bands."""
    from core.source_frames import resolve_frame, without_source_cache_growth
    with without_source_cache_growth():
        raw = resolve_frame(frame, should_cancel=should_cancel)
    if should_cancel is not None and should_cancel():
        raise DepthMapCancelled()
    dtype, (pad_rows, pad_cols) = raw.dtype, padding
    gray_dtype = np.float32 if promote_f32 or dtype in (np.uint16, np.float64) else dtype
    if dtype != gray_dtype or pad_rows or pad_cols:
        h, w = raw.shape[:2]
        gray = np.empty((h + pad_rows, w + pad_cols), gray_dtype)
        for y0 in range(0, h, 128):
            if y0 and should_cancel is not None and should_cancel():
                raise DepthMapCancelled()
            y1 = min(h, y0 + 128)
            band = raw[y0:y1].astype(gray_dtype, copy=False)
            if dtype == np.uint16:
                band *= np.float32(255.0 / 65535.0)
            bottom = pad_rows if y1 == h else 0
            if bottom or pad_cols:
                band = cv2.copyMakeBorder(band, 0, bottom, 0, pad_cols, cv2.BORDER_REPLICATE)
            cv2.cvtColor(band, cv2.COLOR_BGR2GRAY, dst=gray[y0:y1 + bottom])
    else:
        gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    if not scale_01:
        return gray
    if gray.dtype == np.uint8:
        return _U8_NORM_LUT[gray]
    gray = gray.astype(np.float32, copy=False)
    gray /= np.float32(255.0)
    return gray


def _ordered_frame_map(count, max_workers, worker_fn, consume_fn, progress, should_cancel):
    """Execute worker_fn over 0..count-1 with bounded concurrency and consume in order."""
    if max_workers <= 1:
        for idx in range(count):
            _tick(progress, idx, count, should_cancel)
            item = worker_fn(idx)
            consume_fn(idx, item)
            del item
        return
    from core.frame_storage import capture_scratch, run_with_scratch
    scratch = capture_scratch()
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        window, next_submit = deque(), 0
        try:
            while next_submit < count or window:
                _tick(None, next_submit, count, should_cancel)
                while next_submit < count and len(window) < max_workers:
                    window.append((next_submit, pool.submit(run_with_scratch, scratch, worker_fn, next_submit)))
                    next_submit += 1
                for _, pending in window:
                    if pending.done() and pending.exception() is not None:
                        pending.result()
                idx, future = window[0]
                if not future.done():
                    concurrent.futures.wait((future,), timeout=0.05)
                    continue
                window.popleft()
                item = future.result()
                del future
                _tick(progress, idx, count, should_cancel)
                consume_fn(idx, item)
                del item
        except BaseException:
            for _, future in window:
                future.cancel()
            pool.shutdown(wait=True, cancel_futures=True)
            raise


def _measure_dct(images, progress, should_cancel, kernel_size=7, block_size=8, thread_count=None):
    from utils.ndimage import median_filter_nearest
    from fusion_methods import dct as dct_mod

    if kernel_size % 2 == 0:
        kernel_size += 1
    block_size = max(2, int(block_size))
    h, w = images[0].shape[:2]
    h_trim = ((h + block_size - 1) // block_size) * block_size
    w_trim = ((w + block_size - 1) // block_size) * block_size
    map_h, map_w = h_trim // block_size, w_trim // block_size
    if map_h == 0 or map_w == 0:
        raise ValueError("Block size too large for the image")
    n = len(images)
    max_workers = _worker_count(thread_count, n)
    promote_f32 = any(image.dtype == np.uint16 for image in images)
    kernels = (dct_mod._load_kernels()
               if block_size <= 16 and all(image.dtype == np.uint8 for image in images) else None)
    if kernels is not None and max_workers > 1:
        kernels.block_variance_u8(np.zeros((1, 1), dtype=np.uint8), 1, 1, block_size,
                                  np.empty((1, 1), dtype=np.float32))
    max_var = np.full((map_h, map_w), -1.0, np.float32)
    best = np.zeros((map_h, map_w), np.int32)
    padding = (0, 0) if kernels is not None else (h_trim - h, w_trim - w)

    def worker_fn(idx):
        gray = _resolve_depth_gray(images[idx], promote_f32, should_cancel, padding=padding)
        if kernels is not None:
            var_map = np.empty((map_h, map_w), dtype=np.float32)
            kernels.block_variance_u8(gray, h, w, block_size, var_map)
            return var_map
        gray_f32 = gray.astype(np.float32, copy=False)
        del gray
        mean_val = cv2.resize(gray_f32, (map_w, map_h), interpolation=cv2.INTER_AREA)
        np.square(mean_val, out=mean_val)
        np.square(gray_f32, out=gray_f32)
        mean_sq = cv2.resize(gray_f32, (map_w, map_h), interpolation=cv2.INTER_AREA)
        mean_sq -= mean_val
        return mean_sq

    def consume_fn(idx, var_map):
        if kernels is not None:
            kernels.argmax_update_blocks(var_map, max_var, best, idx)
        else:
            mask = var_map > max_var
            max_var[mask] = var_map[mask]
            best[mask] = idx

    _ordered_frame_map(n, max_workers, worker_fn, consume_fn, progress, should_cancel)
    best = median_filter_nearest(median_filter_nearest(best, kernel_size), kernel_size)
    out = create_frame((h, w), np.int32)
    col_idx = np.arange(w, dtype=np.intp) // block_size
    for y0 in range(0, h, 128):
        _tick(None, n, n, should_cancel)
        y1 = min(h, y0 + 128)
        out[y0:y1] = best[(np.arange(y0, y1, dtype=np.intp) // block_size)[:, None], col_idx[None, :]]
    return out


def _measure_gfgfgf(images, progress, should_cancel, kernel_size=7, thread_count=None):
    from core.registration import RegistrationCancelled
    from fusion_methods import gfg_fgf
    if kernel_size % 2 == 0:
        kernel_size += 1
    try:
        return gfg_fgf.gfgfgf_impl(
            images, kernel_size=kernel_size, thread_count=thread_count,
            should_cancel=should_cancel, progress_callback=progress, _focus_only=True)
    except RegistrationCancelled as exc:
        raise DepthMapCancelled() from exc


def _measure_dtcwt(images, progress, should_cancel, nlevels=4, thread_count=None):
    """DTCWT high-pass energy per frame matching fusion's decomposition depth."""
    from fusion_methods.dtcwt import dtcwt as dtcwt_lib
    if dtcwt_lib is None:  # pragma: no cover - env dependent
        raise RuntimeError("DTCWT depth maps require fusion_methods._dtcwt_transform")
    n = len(images)
    h, w = images[0].shape[:2]
    max_workers = _worker_count(thread_count, n)
    promote_f32 = any(image.dtype == np.uint16 for image in images)

    def worker_fn(idx):
        gray = _resolve_depth_gray(images[idx], promote_f32, should_cancel, scale_01=True)
        coeffs = dtcwt_lib.Transform2d().forward(gray, nlevels=nlevels)
        del gray
        acc = create_frame((h, w), np.float32)
        acc[...] = 0
        lvl = None
        upsample_fn = _native_depth_kernel("of_dtcwt_highpass_energy_upsample_add_f32")
        for level_yh in coeffs.highpasses:
            _tick(None, idx, n, should_cancel)
            if (upsample_fn is not None and level_yh.dtype == np.complex64
                    and isinstance(acc, np.ndarray) and acc.dtype == np.float32
                    and acc.flags.c_contiguous):
                hp_view = np.ascontiguousarray(level_yh).view(np.float32).reshape(*level_yh.shape, 2)
                upsample_fn(hp_view, acc.view(np.ndarray))
                continue
            if lvl is None:
                lvl = np.empty((h, w), np.float32)
            magnitude = np.abs(level_yh)
            np.square(magnitude, out=magnitude)
            mag2 = magnitude.sum(axis=2).astype(np.float32, copy=False)
            del magnitude
            cv2.resize(mag2, (w, h), interpolation=cv2.INTER_LINEAR, dst=lvl)
            acc += lvl
        del lvl
        return acc

    best_val = best_idx = None

    def consume_fn(idx, acc):
        nonlocal best_val, best_idx
        if best_val is None:
            best_val = acc
            best_idx = create_frame(acc.shape, np.int32)
            best_idx[...] = 0
        else:
            hit = acc > best_val
            best_val[hit] = acc[hit]
            best_idx[hit] = idx

    _ordered_frame_map(n, max_workers, worker_fn, consume_fn, progress, should_cancel)
    return best_idx


def _tile_weight(x0, y0, x1, y1, fw, fh, W, H, overlap):
    """Linear ramp over the overlap band, clamped to tile size."""
    wgt = np.ones((fh, fw), np.float32)
    oy, ox = min(max(0, overlap), fh), min(max(0, overlap), fw)
    if oy > 0:
        ry = np.linspace(0.0, 1.0, oy, dtype=np.float32)
        if y0 > 0:
            wgt[:oy, :] *= ry[:, None]
        if y1 < H:
            wgt[fh - oy:, :] *= ry[::-1][:, None]
    if ox > 0:
        rx = np.linspace(0.0, 1.0, ox, dtype=np.float32)
        if x0 > 0:
            wgt[:, :ox] *= rx[None, :]
        if x1 < W:
            wgt[:, fw - ox:] *= rx[::-1][None, :]
    return wgt


def _neural_depth_tiles(images, tile_size):
    h, w = images[0].shape[:2]
    if ((max(h, w) + 63) // 64) * 64 <= ((tile_size + 63) // 64) * 64:
        return 0, [(0, 0, w, h)]
    from core.multi_focus_fusion import _ai_effective_tiling, _effective_tile_overlap
    block, _batch, coords = _ai_effective_tiling(len(images), tile_size, h, w, TILE_OVERLAP, 1)
    return _effective_tile_overlap(TILE_OVERLAP, block), coords


def _plan_depth_tiles(images, use_gpu, thread_count, resource_preference, *,
                      linear_layers=False, model_path=None):
    from dataclasses import replace
    from core.resource_policy import plan_neural_tiles
    from fusion_methods.neural_runtime import (
        estimate_inference_bytes, estimate_linear_device_bytes,
        estimate_linear_inference_bytes, resolve_job_device,
    )
    h, w = images[0].shape[:2]
    channels = images[0].shape[2] if images[0].ndim == 3 else 1
    requested = max(h, w) if len(images) * h * w <= _NEURAL_WHOLE_FRAME_PIXELS else TILE_BLOCK_SIZE
    estimator = estimate_linear_inference_bytes if linear_layers else estimate_inference_bytes
    device = resolve_job_device(use_gpu, linear_layers=linear_layers, model_path=model_path)
    tile_size, plan = plan_neural_tiles(
        len(images), h, w, channels, requested, device, estimator,
        itemsize=max(image.dtype.itemsize for image in images),
        estimate_device=estimate_linear_device_bytes if linear_layers else None,
        preference=resource_preference, user_threads=thread_count)
    return replace(plan, tile_size=tile_size)


def _plan_stackmffv4_depth(images, model_path, use_gpu, thread_count, resource_preference):
    from fusion_methods.stackmffv4 import DEFAULT_WEIGHTS
    from utils import resource_path
    if model_path is None:
        model_path = resource_path("weights", os.path.basename(DEFAULT_WEIGHTS))
    return _plan_depth_tiles(images, use_gpu, thread_count, resource_preference,
                             linear_layers=True, model_path=model_path), model_path


def _plan_neural_depth(images, model_path, use_gpu, thread_count, resource_preference):
    if model_path is None:
        from utils import resource_path
        model_path = resource_path("weights", "stackmff_v3_final.onnx")
    return _plan_depth_tiles(images, use_gpu, thread_count, resource_preference), model_path


def _plan_stackmffv2_depth(images, model_path, use_gpu, thread_count, resource_preference):
    """Admit the V2 network for one depth-map pass."""
    from fusion_methods.stackmff_v2 import DEFAULT_WEIGHTS
    from utils.weights import weights_path
    if model_path is None:
        model_path = weights_path(os.path.basename(DEFAULT_WEIGHTS))
    return _plan_depth_tiles(images, use_gpu, thread_count, resource_preference), model_path


def _measure_stackmffv2(images, progress, should_cancel, model_path=None, use_gpu=True,
                        execution_plan=None, thread_count=None, resource_preference=RESOURCE_PREFERENCE_DEFAULT,
                        smoothing=0.0):
    """Sampled focal layer from the V2 network."""
    from fusion_methods.stackmff_v2 import DEFAULT_WEIGHTS, depth_positions
    from utils.weights import weights_path
    if model_path is None:
        model_path = weights_path(os.path.basename(DEFAULT_WEIGHTS))
    n = len(images)
    tile_size = getattr(execution_plan, 'tile_size', None)
    overlap = min(TILE_OVERLAP, tile_size // 2) if tile_size is not None else 0
    result = depth_positions(
        images, model_path, use_gpu, should_cancel=should_cancel, execution_plan=execution_plan,
        thread_count=thread_count, resource_preference=resource_preference,
        tile_size=tile_size, tile_overlap=overlap,
        progress_callback=lambda done, total: _tick(progress, done, total, should_cancel),
        smoothing=smoothing)
    return np.clip(result, 0, n - 1).astype(np.float32)


def _measure_neural_tiled(images, progress, should_cancel, execution_plan, mode,
                          normalize_mode, soft_sigma, model_probs_fn, *, smoothing=0.0, **extra):
    from fusion_methods._stackmff_focus_cache import smooth_focus_map

    mode = normalize_mode(mode)
    h, w = images[0].shape[:2]
    n = len(images)
    tile_size = getattr(execution_plan, 'tile_size', None) or max(h, w)
    overlap, coords = _neural_depth_tiles(images, tile_size)
    indices = np.arange(n, dtype=np.float32)[:, None, None]
    extra_sigma = max(0.0, float(smoothing or 0.0))
    sigma = 0.0 if mode == "hard" else soft_sigma

    def measure(crops):
        probabilities = model_probs_fn(
            crops, sigma=sigma, should_cancel=should_cancel, execution_plan=execution_plan, **extra)
        if mode == "hard":
            return probabilities.argmax(0).astype(np.float32)
        return (probabilities * indices).sum(0).astype(np.float32)

    _tick(progress, 0, len(coords), should_cancel)
    if len(coords) == 1:
        result = measure(images)
        if extra_sigma > 0.0:
            result = smooth_focus_map(result, extra_sigma, normalized=False, n_frames=n)
        _tick(progress, 1, 1, should_cancel)
        return np.clip(result, 0, n - 1).astype(np.float32)
    acc, wsum = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    for done, (x0, y0, x1, y1) in enumerate(coords):
        _tick(None, done, len(coords), should_cancel)
        fmap = measure([img[y0:y1, x0:x1] for img in images])
        weight = _tile_weight(x0, y0, x1, y1, x1 - x0, y1 - y0, w, h, overlap)
        acc[y0:y1, x0:x1] += fmap * weight
        wsum[y0:y1, x0:x1] += weight
        _tick(progress, done + 1, len(coords), should_cancel)
    wsum[wsum == 0] = 1.0
    result = np.clip(acc / wsum, 0, n - 1).astype(np.float32)
    if extra_sigma > 0.0:
        result = smooth_focus_map(result, extra_sigma, normalized=False, n_frames=n)
    _tick(None, len(coords), len(coords), should_cancel)
    return result


def _measure_stackmffv4(images, progress, should_cancel, model_path=None, use_gpu=True,
                        execution_plan=None, mode="soft", smoothing=0.0):
    """Soft: expected frame position. Hard: per-pixel most probable frame."""
    from fusion_methods.stackmffv4 import SOFT_SIGMA, model_probabilities, normalize_mode
    return _measure_neural_tiled(
        images, progress, should_cancel, execution_plan, mode, normalize_mode, SOFT_SIGMA,
        lambda crops, **kw: model_probabilities(crops, model_path, use_gpu, **kw),
        smoothing=smoothing)


def _measure_stackmffv3(images, progress, should_cancel, model_path=None, use_gpu=True,
                        execution_plan=None, mode="soft", inference_scale="single", smoothing=0.0):
    """Soft: expected frame position. Hard: per-pixel most probable frame."""
    from fusion_methods.stackmffv3 import SOFT_SIGMA, model_probabilities, normalize_mode
    return _measure_neural_tiled(
        images, progress, should_cancel, execution_plan, mode, normalize_mode, SOFT_SIGMA,
        lambda crops, **kw: model_probabilities(crops, model_path, use_gpu, inference_scale=inference_scale, **kw),
        smoothing=smoothing)


def compute_focus_index(images: Sequence[np.ndarray], method: str, parameters=None, *,
                        model_path=None, use_gpu=True, progress_callback=None,
                        should_cancel=None, thread_count=None,
                        resource_preference=RESOURCE_PREFERENCE_DEFAULT, **legacy_parameters):
    """Return normalized focus positions using the descriptor's depth runner."""
    from contextlib import nullcontext
    from core.registration import RegistrationCancelled
    from core.resource_policy import Workload, heavy_job, plan_execution
    from utils.image_utils import normalize_fuse_input

    spec = get_fusion(method)
    values = resolve_fusion_parameters(method, parameters, depth=True)
    declared_keys = {parameter.key for parameter in spec.depth.parameters}
    for key, value in legacy_parameters.items():
        target = {'nlevels': 'N', 'ai_mode': 'mode'}.get(key, key)
        if target not in declared_keys:
            if key == 'block_size' and method == 'dct':
                continue
            raise ValueError(f'Unknown depth parameter: {key}')
        if value is not None:
            values[target] = value
    values = resolve_fusion_parameters(method, values, depth=True)
    depth_block = legacy_parameters.get('block_size')
    inference = nullcontext()
    if spec.neural:
        from fusion_methods.neural_runtime import inference_job
        inference = inference_job()
    try:
        with heavy_job(should_cancel), inference, scratch_directory():
            if not spec.depth.streaming_sources:
                from core.source_frames import materialize_frames
                images = materialize_frames(images, should_cancel, thread_count=thread_count,
                                            resource_preference=resource_preference)
            _check(images, allow_grayscale=method in ('openfocus_b', 'openfocus_c'),
                   should_cancel=should_cancel)
            n = len(images)
            h, w = images[0].shape[:2]
            channels = images[0].shape[2] if images[0].ndim == 3 else 1
            itemsize = max(image.dtype.itemsize for image in images)
            if spec.depth_planner:
                plan, model_path = resolve_runner(spec.depth_planner)(
                    images, model_path, use_gpu, thread_count, resource_preference)
                runner_threads = plan.native_threads
            elif method in ('dct', 'gfgfgf', 'dtcwt'):
                pixels = h * w
                fixed_mult = {'dct': 8, 'gfgfgf': 16, 'dtcwt': 12}[method]
                worker_mult = {'dct': 16, 'gfgfgf': 32, 'dtcwt': 96}[method]
                plan = plan_execution(
                    Workload(algorithm=method, frames=n, height=h, width=w, channels=channels,
                             itemsize=itemsize, fixed_bytes=pixels * fixed_mult + 4 * 1024 * 1024,
                             per_worker_bytes=pixels * channels * itemsize + pixels * worker_mult + min(h, 128) * w * 16,
                             outer_tasks=min(n, 4), parallel_layer='outer'),
                    preference=resource_preference, user_threads=thread_count)
                runner_threads = plan.workers
            else:
                plan = plan_execution(
                    Workload(algorithm=method, frames=n, height=h, width=w,
                             channels=channels, itemsize=itemsize, parallel_layer='native'),
                    preference=resource_preference, user_threads=thread_count)
                runner_threads = plan.native_threads
            _tick(None, 0, n, should_cancel)
            if not spec.depth.streaming_sources and not spec.neural:
                if any(image.dtype == np.uint16 for image in images):
                    images = list(images)
                    for idx in range(len(images)):
                        _tick(None, 0, n, should_cancel)
                        image = images[idx]
                        converted = normalize_fuse_input([image])[0][0]
                        if converted.dtype != np.float32:
                            converted = converted.astype(np.float32)
                        images[idx] = image if converted is image else store_frame(converted)
                        del image, converted
            runtime = {'progress_callback': progress_callback, 'should_cancel': should_cancel,
                       'thread_count': runner_threads, 'use_gpu': use_gpu,
                       'model_path': model_path, 'execution_plan': plan}
            if depth_block is not None:
                runtime['block_size'] = depth_block
            idx = resolve_runner(spec.depth.runner)(images, **runtime, **values)
            _tick(None, n, n, should_cancel)
            result = _norm_index(idx, n)
            _tick(None, n, n, should_cancel)
            return result
    except RegistrationCancelled as exc:
        raise DepthMapCancelled() from exc


def smooth_index_map(
    index01: np.ndarray,
    strength: int = 0,
    *,
    smoothing: Optional[float] = None,
    despike: bool = False,
    confidence: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Edge-aware smoothing for display; returns float32 in [0, 1]."""
    if smoothing is not None or despike or confidence is not None:
        from core._surface_smooth import smooth_height_field
        out = smooth_height_field(
            index01,
            smoothing=0.0 if smoothing is None else float(smoothing),
            despike=bool(despike),
            confidence=confidence,
        )
        if np.isinf(out).any():
            valid = np.isfinite(out)
            out[valid] = np.clip(out[valid], 0.0, 1.0)
        else:
            np.clip(out, 0.0, 1.0, out=out)
        return out
    m = index01.astype(np.float32)
    if strength <= 0:
        return m
    k = min(2 * int(strength) + 1, 15)
    from utils.ndimage import median_filter_nearest
    m = median_filter_nearest(m, k)
    if strength >= 3:
        m = cv2.bilateralFilter(m, 9, 0.15, 9)
    return np.clip(m, 0.0, 1.0)
