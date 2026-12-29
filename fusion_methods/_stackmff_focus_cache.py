"""Bounded 2D focus-map cache, surface smoothing, and fast RGB reconstruction for StackMFF V2-V4.

When a user adjusts ``smoothing`` (or toggles output mode on a smoothed focus map)
on the same focal stack, alignment, and model, this module reuses the cached raw
2D focus surface ``F_raw(y, x)`` instead of re-running neural inference:

* ``smoothing == 0`` on V3/V4 soft mode keeps exact full probability weighting.
* ``smoothing > 0`` smooths the 2D focus surface ``F_raw`` with a global Gaussian
  filter (``BORDER_REPLICATE``) and reconstructs RGB directly from source frames:
  * ``hard`` mode (and V2): nearest layer ``round(F_smooth)`` via native C++
    strip scatter kernels.
  * ``soft`` mode (V3/V4): adjacent-layer linear interpolation between
    ``floor(F_smooth)`` and ``ceil(F_smooth)`` using sparse strip-indexed frame
    reads (bounded RAM, zero distant-layer double-exposure ghosting).
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from functools import partial
import hashlib
import os
import threading
from typing import Optional

import cv2
import numpy as np

from fusion_methods import neural_common as common
from utils.image_utils import apply_exposure_gain, fuse_output_dtype
from utils.logging_setup import get_logger, log_action

_LOG = get_logger(__name__)

_LOCK = threading.Lock()
_MAX_ENTRIES = 2
_MAX_CACHE_BYTES = 96 * 1024 * 1024
_STRIP_ROWS = 128


@dataclass(frozen=True)
class CachedFocusMap:
    raw_focus: np.ndarray
    normalized: bool
    n_frames: int
    device_kind: Optional[str]
    tile_grid: Optional[tuple]


_CACHE: OrderedDict[tuple, CachedFocusMap] = OrderedDict()
_CACHE_BYTES = 0


def clear_focus_cache() -> None:
    """Release all cached StackMFF raw focus maps."""
    global _CACHE_BYTES
    with _LOCK:
        _CACHE.clear()
        _CACHE_BYTES = 0


def lookup_focus_map(key: Optional[tuple]) -> Optional[CachedFocusMap]:
    if key is None:
        return None
    with _LOCK:
        entry = _CACHE.get(key)
        if entry is not None:
            _CACHE.move_to_end(key)
        return entry


def store_focus_map(key: Optional[tuple], entry: CachedFocusMap) -> None:
    global _CACHE_BYTES
    if key is None or entry.raw_focus is None:
        return
    nbytes = int(entry.raw_focus.nbytes)
    if nbytes <= 0 or nbytes > _MAX_CACHE_BYTES:
        return
    with _LOCK:
        prev = _CACHE.pop(key, None)
        if prev is not None:
            _CACHE_BYTES -= int(prev.raw_focus.nbytes)
        while _CACHE and (len(_CACHE) >= _MAX_ENTRIES or _CACHE_BYTES + nbytes > _MAX_CACHE_BYTES):
            _, evicted = _CACHE.popitem(last=False)
            _CACHE_BYTES -= int(evicted.raw_focus.nbytes)
        _CACHE[key] = entry
        _CACHE_BYTES += nbytes


def _hash_ndarray(arr: np.ndarray) -> tuple:
    h = hashlib.sha256()
    if arr.nbytes <= 32768:
        h.update(np.ascontiguousarray(arr).tobytes())
    else:
        rows, cols = arr.shape[0], arr.shape[1]
        sy = max(1, rows // 16)
        sx = max(1, cols // 16)
        h.update(np.ascontiguousarray(arr[::sy, ::sx]).tobytes())
        h.update(np.ascontiguousarray(arr[0]).tobytes())
        h.update(np.ascontiguousarray(arr[-1]).tobytes())
        h.update(np.ascontiguousarray(arr[rows // 2]).tobytes())
        cy0, cy1 = max(0, rows // 2 - 4), min(rows, rows // 2 + 4)
        cx0, cx1 = max(0, cols // 2 - 4), min(cols, cols // 2 + 4)
        h.update(np.ascontiguousarray(arr[cy0:cy1, cx0:cx1]).tobytes())
    return ('nd', arr.shape, arr.dtype.str, h.digest())


def _arg_key(val):
    if isinstance(val, (type(None), bool, int, float, str, bytes)):
        return val
    if isinstance(val, tuple):
        return tuple(_arg_key(x) for x in val)
    if isinstance(val, np.ndarray):
        return _hash_ndarray(val)
    return ('obj', id(val))


def _processor_key(proc):
    if isinstance(proc, partial):
        return (
            'partial',
            proc.func,
            tuple(_arg_key(a) for a in proc.args),
            tuple((k, _arg_key(v)) for k, v in sorted(proc.keywords.items())),
        )
    return ('proc', id(proc))


def _frame_key(frame):
    from core.source_frames import PreparedFrame, ProcessedFrame, SourceFrame

    if isinstance(frame, np.ndarray):
        return _hash_ndarray(frame)
    if isinstance(frame, SourceFrame):
        return ('src', frame._source_cache_key(), frame.shape, frame.dtype.str, frame.fingerprint)
    if isinstance(frame, PreparedFrame):
        origin = frame.original if frame.original is not None else frame.source
        return ('prep', frame.shape, frame.dtype.str, _frame_key(origin))
    if isinstance(frame, ProcessedFrame):
        return (
            type(frame).__name__,
            _processor_key(frame.processor),
            frame.shape,
            frame.dtype.str,
            _frame_key(frame.source),
        )
    return ('other', id(frame), getattr(frame, 'shape', None))


def _normalize_gains_key(exposure_gains):
    if exposure_gains is None:
        return None
    out = []
    for g in exposure_gains:
        if isinstance(g, tuple):
            out.append(tuple(round(float(c), 7) for c in g))
        else:
            out.append(round(float(g), 7))
    return tuple(out)


def _model_stat_key(model_path: str) -> tuple:
    abspath = os.path.abspath(model_path)
    try:
        st = os.stat(abspath)
        return (abspath, st.st_mtime_ns, st.st_size)
    except OSError:
        return (abspath, None, None)


def build_focus_cache_key(
    fusion,
    spec,
    frames,
    *,
    model_path: Optional[str],
    mode: Optional[str],
    inference_scale: Optional[str],
    img_resize,
    exposure_gains,
    tiling: bool,
) -> Optional[tuple]:
    if not isinstance(frames, (list, tuple)) or len(frames) < 2:
        return None
    from core.algorithms import resolve_runner
    from fusion_methods import neural_runtime
    from utils.weights import weights_path

    resolved_model = model_path or weights_path(os.path.basename(spec.weights))
    try:
        stack_sig = tuple(_frame_key(f) for f in frames)
    except (AttributeError, OSError, TypeError, ValueError):
        _LOG.debug('Skipping StackMFF focus cache key for unsupported frame type', exc_info=True)
        return None
    tiling_sig = (
        bool(tiling),
        int(fusion.tile_block_size),
        int(fusion.tile_overlap),
        int(fusion.tile_threshold),
    )
    runtime_sig = (
        neural_runtime.runtime_state().generation,
        id(neural_runtime.logits),
        id(neural_runtime.probabilities),
        id(resolve_runner(spec.runner)),
    )
    return (
        fusion.algorithm,
        _model_stat_key(resolved_model),
        None if spec.order_sensitive else str(mode or 'soft'),
        inference_scale,
        bool(fusion.use_gpu),
        tuple(img_resize) if img_resize else None,
        tiling_sig,
        _normalize_gains_key(exposure_gains),
        stack_sig,
        runtime_sig,
    )


def smooth_focus_map(
    raw_focus: np.ndarray,
    smoothing: float,
    *,
    normalized: bool = False,
    n_frames: Optional[int] = None,
) -> np.ndarray:
    """Spatially smooth a 2D focus-index map with a replicated-border Gaussian."""
    arr = np.asarray(raw_focus, dtype=np.float32)
    sigma = max(0.0, float(smoothing or 0.0))
    if sigma <= 0.0:
        out = arr.copy()
    else:
        k = int(3.0 * sigma + 0.5) * 2 + 1
        out = cv2.GaussianBlur(arr, (k, k), sigma, borderType=cv2.BORDER_REPLICATE)
    if normalized:
        np.clip(out, 0.0, 1.0, out=out)
    elif n_frames is not None:
        np.clip(out, 0.0, float(max(0, n_frames - 1)), out=out)
    return out


def _convert_active_pixels(pixels, gain, normalize_stack):
    if gain != 1.0:
        if normalize_stack or pixels.dtype == np.uint16:
            pixels = common.working_frame(pixels, True)
        pixels = apply_exposure_gain(pixels[None], gain)[0]
    elif pixels.dtype == np.uint16:
        pixels = common.working_frame(pixels, True)
    return pixels.astype(np.float32, copy=False)


def _build_strip_buckets(lo, hi, y0, y1, count, should_cancel):
    """Bucket flat strip pixel indices by layer in O(H*W) to avoid O(N*H*W) scans."""
    lo_buckets = []
    hi_buckets = []
    active_strips = [[] for _ in range(count)]
    for start in range(y0, y1, _STRIP_ROWS):
        common.cancel(should_cancel)
        stop = min(y1, start + _STRIP_ROWS)
        lf = lo[start:stop].ravel()
        hf = hi[start:stop].ravel()
        if count <= 8:
            lo_parts = []
            cl = np.empty(count, dtype=np.int64)
            for layer in range(count):
                part = np.flatnonzero(lf == layer).astype(np.int32, copy=False)
                lo_parts.append(part)
                cl[layer] = part.size
            ol = np.concatenate(lo_parts) if count > 1 else lo_parts[0]
            offl = np.empty(count + 1, dtype=np.int64)
            offl[0] = 0
            np.cumsum(cl, out=offl[1:])
            diff_idx = np.flatnonzero(hf != lf).astype(np.int32, copy=False)
            hi_parts = []
            ch = np.empty(count, dtype=np.int64)
            if diff_idx.size:
                hd = hf[diff_idx]
                for layer in range(count):
                    part = diff_idx[hd == layer].astype(np.int32, copy=False)
                    hi_parts.append(part)
                    ch[layer] = part.size
            else:
                empty = np.empty(0, dtype=np.int32)
                for layer in range(count):
                    hi_parts.append(empty)
                    ch[layer] = 0
            oh = np.concatenate(hi_parts) if count > 1 else hi_parts[0]
            offh = np.empty(count + 1, dtype=np.int64)
            offh[0] = 0
            np.cumsum(ch, out=offh[1:])
        else:
            cl = np.bincount(lf, minlength=count)
            ol = np.argsort(lf, kind='mergesort').astype(np.int32, copy=False)
            offl = np.empty(count + 1, dtype=np.int64)
            offl[0] = 0
            np.cumsum(cl, out=offl[1:])
            diff_idx = np.flatnonzero(hf != lf).astype(np.int32, copy=False)
            if diff_idx.size:
                hd = hf[diff_idx]
                ch = np.bincount(hd, minlength=count)
                oh = diff_idx[np.argsort(hd, kind='mergesort')]
                offh = np.empty(count + 1, dtype=np.int64)
                offh[0] = 0
                np.cumsum(ch, out=offh[1:])
            else:
                ch = np.zeros(count, dtype=np.int64)
                oh = diff_idx
                offh = np.zeros(count + 1, dtype=np.int64)
        sid = len(lo_buckets)
        lo_buckets.append((start, stop, ol, offl))
        hi_buckets.append((oh, offh))
        for layer in np.flatnonzero(cl + ch):
            active_strips[layer].append(sid)
    return lo_buckets, hi_buckets, active_strips


def _accum_bucket_pixels(pixels_flat, acc_flat, idx, weights_flat, gain, normalize_stack, channels, swap_rgb=False,
                          accumulate=True):
    pix = np.take(pixels_flat, idx, axis=0)
    if swap_rgb:
        pix = pix[:, ::-1].copy()
    elif pix.ndim == 1:
        pix = pix[:, None]
    elif channels == 3 and pix.shape[1] == 1:
        pix = np.repeat(pix, 3, axis=1)
    weights = np.take(weights_flat, idx)
    if pixels_flat.dtype == np.uint8 and gain == 1.0 and not normalize_stack:
        contribution = pix * weights[:, None]
    else:
        pix_f = _convert_active_pixels(pix, gain, normalize_stack)
        contribution = pix_f * weights[:, None]
    if accumulate:
        acc_flat[idx] += contribution
    else:
        acc_flat[idx] = contribution


def _blend_soft_from_focus_map(
    frames,
    focus_map: np.ndarray,
    *,
    out_dtype,
    exposure_gains=None,
    normalize_stack: bool = False,
    should_cancel=None,
    output_float32: bool = False,
):
    """Linearly interpolate adjacent source frames ``floor(F)`` and ``ceil(F)``."""
    from core.frame_storage import create_frame, frame_region
    from core.source_frames import (
        is_direct_rgb_tiff, read_rgb_tiff_rows, resolve_frame, validate_frame_source,
    )

    count = len(frames)
    first_shape = frames[0].shape
    h, w = first_shape[:2]
    is_2d = len(first_shape) == 2
    channels = 1 if is_2d else first_shape[2]

    pos = np.clip(np.asarray(focus_map, dtype=np.float32), 0.0, float(count - 1))
    lo = np.floor(pos).astype(np.int32)
    hi = np.minimum(lo + 1, count - 1)
    w_hi = (pos - lo).astype(np.float32)
    w_lo = np.float32(1.0) - w_hi

    acc = create_frame((h, w, channels), np.float32)
    acc_view = np.asarray(acc)
    for start in range(0, h, _STRIP_ROWS):
        common.cancel(should_cancel)
        acc_view[start:min(h, start + _STRIP_ROWS)] = 0.0

    # Cap per-chunk bucket index memory (~16 MiB) for bounded RAM even on 8K stacks.
    chunk_rows = max(_STRIP_ROWS, ((4 * 1024 * 1024) // max(1, w) // _STRIP_ROWS) * _STRIP_ROWS)
    rgb_scratch = {}
    for chunk_y0 in range(0, h, chunk_rows):
        chunk_y1 = min(h, chunk_y0 + chunk_rows)
        lo_buckets, hi_buckets, active_strips = _build_strip_buckets(
            lo, hi, chunk_y0, chunk_y1, count, should_cancel)
        for layer, frame in enumerate(frames):
            common.cancel(should_cancel)
            if frame.shape[:2] != (h, w):
                raise ValueError('All frames must have the same dimensions')
            if not active_strips[layer]:
                validate_frame_source(frame)
                continue
            gain = exposure_gains[layer] if exposure_gains is not None else 1.0

            if channels == 3 and frame.ndim == 3 and frame.shape[2] == 3 and is_direct_rgb_tiff(frame):
                scratch = rgb_scratch.get(frame.dtype)
                if scratch is None:
                    scratch = np.empty((min(_STRIP_ROWS, h), w, 3), dtype=frame.dtype)
                    rgb_scratch[frame.dtype] = scratch
                for sid in active_strips[layer]:
                    common.cancel(should_cancel)
                    start, stop, ol, offl = lo_buckets[sid]
                    oh, offh = hi_buckets[sid]
                    rgb_band = read_rgb_tiff_rows(frame, start, stop, scratch, should_cancel=should_cancel)
                    pf = rgb_band.reshape(-1, 3)
                    af = acc_view[start:stop].reshape(-1, 3)
                    a, b = int(offl[layer]), int(offl[layer + 1])
                    if b > a:
                        _accum_bucket_pixels(pf, af, ol[a:b], w_lo[start:stop].ravel(), gain, normalize_stack, 3, True,
                                             accumulate=False)
                    a, b = int(offh[layer]), int(offh[layer + 1])
                    if b > a:
                        _accum_bucket_pixels(pf, af, oh[a:b], w_hi[start:stop].ravel(), gain, normalize_stack, 3, True)
                continue

            image = resolve_frame(frame, should_cancel=should_cancel)
            for sid in active_strips[layer]:
                common.cancel(should_cancel)
                start, stop, ol, offl = lo_buckets[sid]
                oh, offh = hi_buckets[sid]
                rows = slice(start, stop)
                with frame_region(image, rows) as pixels:
                    pf = pixels.reshape(-1) if pixels.ndim == 2 else pixels.reshape(-1, pixels.shape[2])
                    af = acc_view[rows].reshape(-1, channels)
                    a, b = int(offl[layer]), int(offl[layer + 1])
                    if b > a:
                        _accum_bucket_pixels(pf, af, ol[a:b], w_lo[rows].ravel(), gain, normalize_stack, channels,
                                             accumulate=False)
                    a, b = int(offh[layer]), int(offh[layer + 1])
                    if b > a:
                        _accum_bucket_pixels(pf, af, oh[a:b], w_hi[rows].ravel(), gain, normalize_stack, channels)
            del image

    common.cancel(should_cancel)
    if output_float32:
        for start in range(0, h, _STRIP_ROWS):
            common.cancel(should_cancel)
            strip = acc_view[start:min(h, start + _STRIP_ROWS)]
            np.clip(strip, 0.0, 255.0, out=strip)
        return acc, pos

    if out_dtype is np.uint8:
        out_shape = (h, w) if is_2d else (h, w, channels)
        out = create_frame(out_shape, np.uint8)
        out_view = np.asarray(out)
        for start in range(0, h, _STRIP_ROWS):
            common.cancel(should_cancel)
            stop = min(h, start + _STRIP_ROWS)
            strip = acc_view[start:stop]
            np.clip(strip, 0.0, 255.0, out=strip)
            np.rint(strip, out=strip)
            out_view[start:stop] = strip[:, :, 0] if is_2d else strip
        return out, pos

    for start in range(0, h, _STRIP_ROWS):
        common.cancel(should_cancel)
        strip = acc_view[start:min(h, start + _STRIP_ROWS)]
        np.clip(strip, 0.0, 255.0, out=strip)
    return (acc[:, :, 0] if is_2d else acc), pos


def reconstruct_from_focus_map(
    frames,
    focus_map: np.ndarray,
    mode: str = 'soft',
    *,
    normalized: bool = False,
    exposure_gains=None,
    source_all_uint8: Optional[bool] = None,
    img_resize=None,
    should_cancel=None,
    output_float32: bool = False,
    preserve_grayscale: bool = True,
):
    """Reconstruct fused RGB/grayscale pixels from a 2D focus-index map."""
    from fusion_methods import stackmff_v2

    if img_resize is not None:
        frames = common.read_stack(frames, img_resize, should_cancel, preserve_grayscale=preserve_grayscale)
    count = len(frames)
    normalize_stack = any(f.dtype == np.uint16 for f in frames)
    if output_float32 or normalize_stack:
        out_dtype = np.float32
    elif source_all_uint8 is not None:
        out_dtype = np.uint8 if source_all_uint8 else np.float32
    else:
        out_dtype = fuse_output_dtype(frames)

    if normalized or str(mode).lower() == 'hard':
        pos = np.asarray(focus_map, dtype=np.float32) * float(count - 1) if normalized else np.asarray(focus_map, dtype=np.float32)
        index = np.clip(np.rint(pos), 0, count - 1).astype(np.int64)
        fused = stackmff_v2._sample(
            frames, index, should_cancel,
            dtype=out_dtype, round_uint8=(out_dtype is np.uint8),
            gains=exposure_gains, normalize_for_exposure=normalize_stack,
        )
        if output_float32 and fused.ndim == 2:
            fused = fused[:, :, None]
        return fused, index

    return _blend_soft_from_focus_map(
        frames, focus_map,
        out_dtype=out_dtype,
        exposure_gains=exposure_gains,
        normalize_stack=normalize_stack,
        should_cancel=should_cancel,
        output_float32=output_float32,
    )


def _restore_cached_device(device_kind: Optional[str]) -> None:
    if not device_kind:
        return
    from fusion_methods import neural_runtime
    state = neural_runtime.runtime_state()
    state.actual_device = device_kind
    if device_kind not in state.job_devices:
        state.job_devices.append(device_kind)


def dispatch_stackmff_with_focus_cache(
    fusion,
    spec,
    *,
    tile_source,
    tile_resize,
    input_source,
    img_resize,
    tiling: bool,
    exposure_gains,
    deferred_exposure: bool,
    source_all_uint8: bool,
    first,
    h: int,
    w: int,
    count: int,
    mask_regions,
    reuse_only: bool,
    streaming_sources: bool,
    should_cancel,
    progress_callback,
    live_preview,
    kwargs: dict,
):
    """Run StackMFF V2/V3/V4 with instant cached 2D focus-surface smoothing."""
    from fusion_methods import neural_runtime

    smoothing = max(0.0, float(kwargs.get('smoothing', 0.0) or 0.0))
    normalized = bool(spec.order_sensitive)
    mode = 'hard' if normalized else str(kwargs.get('mode', fusion.fusion_parameters.get('mode', 'soft'))).lower()
    inference_scale = kwargs.get('inference_scale')
    source_for_run = tile_source if tiling else input_source
    resize_for_run = tile_resize if tiling else img_resize
    gains_for_run = exposure_gains if (tiling and deferred_exposure) else None
    caller_focus_cb = kwargs.get('focus_callback')

    cache_key = build_focus_cache_key(
        fusion, spec, source_for_run,
        model_path=kwargs.get('model_path'),
        mode=mode,
        inference_scale=inference_scale,
        img_resize=resize_for_run,
        exposure_gains=gains_for_run,
        tiling=tiling,
    )
    cached = lookup_focus_map(cache_key)
    can_use_cache = cached is not None and (smoothing > 0.0 or normalized or mode == 'hard')
    if can_use_cache:
        if progress_callback is not None:
            progress_callback(0, 1)
        smoothed = smooth_focus_map(
            cached.raw_focus, smoothing,
            normalized=cached.normalized,
            n_frames=count,
        )
        result, out_focus = reconstruct_from_focus_map(
            source_for_run, smoothed, mode,
            normalized=cached.normalized,
            exposure_gains=gains_for_run,
            source_all_uint8=source_all_uint8,
            img_resize=resize_for_run,
            should_cancel=should_cancel,
            preserve_grayscale=not spec.promotes_color,
        )
        if caller_focus_cb is not None:
            caller_focus_cb(out_focus, count - 1)
        _restore_cached_device(cached.device_kind)
        fusion._tile_grid = cached.tile_grid
        if progress_callback is not None:
            progress_callback(1, 1)
        log_action('stackmff_focus_cache_hit', algorithm=fusion.algorithm, smoothing=smoothing, mode=mode)
        return result

    captured_raw: list[np.ndarray] = []

    def _capture_v2_raw(raw_depth: np.ndarray) -> None:
        captured_raw[:] = [np.array(raw_depth, dtype=np.float32, copy=True)]

    def _capture_neural_focus(positions, scale) -> None:
        captured_raw[:] = [np.array(positions, dtype=np.float32, copy=True)]
        if smoothing <= 0.0 and caller_focus_cb is not None:
            caller_focus_cb(positions, scale)

    run_kwargs = dict(kwargs)
    if normalized:
        run_kwargs['_raw_focus_callback'] = _capture_v2_raw
    else:
        run_kwargs['smoothing'] = 0.0
        run_kwargs['focus_callback'] = _capture_neural_focus
        if not tiling and smoothing > 0.0:
            run_kwargs['_focus_only'] = True

    if normalized and tiling:
        result = fusion._fuse_stackmffv2(
            tile_source, tile_resize, should_cancel=should_cancel, progress_callback=progress_callback,
            tile_size=fusion.tile_block_size, tile_overlap=fusion.tile_overlap,
            exposure_gains=gains_for_run, source_all_uint8=source_all_uint8, **run_kwargs)
    elif tiling:
        from utils.performance_profile import current as _profile
        kws = dict(run_kwargs)
        with _profile().stage('tiled'):
            result = fusion._fuse_tiled(
                tile_source, algorithm=fusion.algorithm, img_resize=tile_resize, block_size=fusion.tile_block_size,
                overlap=fusion.tile_overlap, should_cancel=should_cancel, progress_callback=progress_callback,
                exposure_gains=gains_for_run, deferred_exposure=deferred_exposure,
                algorithm_block_size=None, source_all_uint8=source_all_uint8,
                live_preview=live_preview if spec.supports_live_preview else None, **kws)
    else:
        result = fusion._run_full_frame_with_plan(
            spec, input_source, img_resize, first, h, w, count, mask_regions,
            reuse_only, streaming_sources, should_cancel, progress_callback, live_preview, run_kwargs)

    if captured_raw:
        raw_focus = captured_raw[0]
        store_focus_map(cache_key, CachedFocusMap(
            raw_focus=raw_focus,
            normalized=normalized,
            n_frames=count,
            device_kind=neural_runtime.actual_device(),
            tile_grid=fusion._tile_grid,
        ))
        if not normalized and smoothing > 0.0:
            smoothed = smooth_focus_map(raw_focus, smoothing, normalized=False, n_frames=count)
            result, out_focus = reconstruct_from_focus_map(
                source_for_run, smoothed, mode,
                normalized=False,
                exposure_gains=gains_for_run,
                source_all_uint8=source_all_uint8,
                img_resize=resize_for_run,
                should_cancel=should_cancel,
                preserve_grayscale=not spec.promotes_color,
            )
            if caller_focus_cb is not None:
                caller_focus_cb(out_focus, count - 1)
    return result
