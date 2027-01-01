"""Interactive real-time color live preview engine for OpenFocus A, B, and C.

Builds a compact, aligned proxy stack once (reusing existing previews and
cached alignment transforms whenever available) and caches method-specific
intermediates so parameter scrubbing refreshes in tens of milliseconds.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import nullcontext
from dataclasses import dataclass
import gc
import math
import os
import threading
import time
from typing import Any

import cv2
import numpy as np
from constants import ALIGN_DEFAULT
from core import _live_preview_helpers
from core._live_preview_constants import (
    DEFAULT_PREVIEW_SIZE, LIVE_PREVIEW_CLASSIC_METHODS, LIVE_PREVIEW_METHODS, PREVIEW_SIZES,
)
from core._live_preview_helpers import (
    session_get_source_frame as session_get_source_frame,
    session_proxy_size as session_proxy_size,
    session_render as session_render,
    unpack_render_result as unpack_render_result,
)
from core._live_preview_helpers import (
    approx_array_bytes, chunk_ranges, lru_get, lru_put, normalize_cached_transforms, normalize_hist_counts,
    adaptive_proxy_edge, decode_jpeg_reduced, decode_lane_workers, default_preview_cache_bytes,
    prepare_slot_cost, resolve_target_edge, scale_matrix, transform_to_3x3, translation_3x3,
    uniform_depth_histogram, valid_crop_from_matrices, weber_laplacian_response,
)
from utils.logging_setup import get_logger

__all__ = [
    "PREVIEW_SIZES", "DEFAULT_PREVIEW_SIZE", "LIVE_PREVIEW_METHODS", "LivePreviewCancelled",
    "LivePreviewRequest", "LivePreviewResult", "LivePreviewSession", "extract_cached_transforms",
]

_logger = get_logger(__name__)

_MAX_IO_WORKERS = 12
_MAX_COMPUTE_WORKERS = 32
_ALIGN_EST_EDGE = 240
_DEFAULT_MAX_CACHE_BYTES = 155 * 1024 * 1024
_SNAP_LUTS: dict[int, np.ndarray] = {}


def _supported_live_preview_methods() -> tuple[str, ...]:
    from core.algorithms import live_preview_fusion_ids
    return live_preview_fusion_ids()


def _resolve_fast_live_preview_engine(method: str) -> str | None:
    if method in LIVE_PREVIEW_METHODS:
        return method
    from core.algorithms import get_fusion
    spec = get_fusion(method)
    return next((b for b in LIVE_PREVIEW_METHODS if spec.runner == get_fusion(b).runner), None)


_LP_KERNEL_NAMES = ('update_max', 'merge_max', 'argmax_u8_chunk',
                    'gather_indexed_band', 'gather_continuous_band',
                    'gather_normalized_detail_band', 'detail_top2_u16',
                    'weber_contrast_f32', 'accumulate_max_f32',
                    'pyramid_weight_u8')
_NATIVE_KERNEL_NAMES = tuple(f'of_lp_{name}' for name in _LP_KERNEL_NAMES)
_NATIVE_LOCK = threading.Lock()
_NATIVE_STATE = 0  # 0 untried, 1 available, 2 unavailable
_HAS_NATIVE = False
_LP_KERNELS: dict[str, Callable] = {}


def _ensure_native() -> bool:
    """Bind the native C++17 preview kernels on first use."""
    global _HAS_NATIVE, _NATIVE_STATE
    if _NATIVE_STATE:
        return _HAS_NATIVE
    with _NATIVE_LOCK:
        if not _NATIVE_STATE:
            from core import _native
            ok = _bind_native_kernels(_native.load_native())
            _NATIVE_STATE, _HAS_NATIVE = (1, True) if ok else (2, False)
    return _HAS_NATIVE


def _bind_native_kernels(mod) -> bool:
    """Bind the seven native ``of_lp_*`` preview kernels when all seven exist."""
    fns = [getattr(mod, n, None) for n in _NATIVE_KERNEL_NAMES]
    if not all(fns):
        return False
    def argmax_chunk(w_sub, c_s, c_e):
        lh, lw = w_sub.shape[1:3]
        best = np.empty((lh, lw), dtype=np.uint8)
        win = np.empty((lh, lw), dtype=np.int16)
        fns[2](w_sub, c_s, c_e, best, win)
        return best, win

    _LP_KERNELS.update(zip(_LP_KERNEL_NAMES, (fns[0], fns[1], argmax_chunk, *fns[3:])))
    return True


class LivePreviewCancelled(InterruptedError):
    """Raised when cooperative cancellation stops proxy preparation or fusion."""


@dataclass(frozen=True)
class LivePreviewRequest:
    """Parameters for one real-time color preview fusion pass."""
    method: str = "openfocus_b"
    radius: int | None = None
    smoothing: float | None = None
    feather: int | None = None
    substack_range: tuple[int, int] | None = None
    use_gpu: bool = False
    draft: bool = False
    parameters: dict[str, Any] | None = None
    sensor_denoise: bool = False
    base_frame: str = "none"
    sort_mode: str = "asc"
    exposure_match: bool = True

    def __post_init__(self) -> None:
        from core.algorithms import get_fusion, resolve_fusion_parameters
        supported = _supported_live_preview_methods()
        if self.method not in supported:
            raise ValueError(f"Unsupported live preview method {self.method!r}; expected one of {supported}")
        spec_by_key = {p.key: p for p in get_fusion(self.method).parameters}
        supplied = dict(self.parameters) if self.parameters is not None else {}
        legacy_specs = (("radius", 1, 50, True, 8), ("smoothing", 1.0, 34.0, False, 4.0), ("feather", 0, 10, True, 3))
        for key, lo, hi, is_int, _ in legacy_specs:
            if (explicit := getattr(self, key)) is None:
                continue
            if key in spec_by_key:
                supplied.setdefault(key, explicit)
            elif is_int and not (lo <= int(explicit) <= hi):
                raise ValueError(f"{key} must be in [{lo}, {hi}], got {explicit!r}")
            elif not is_int and (not math.isfinite(float(explicit)) or not (lo <= float(explicit) <= hi)):
                raise ValueError(f"{key} must be finite in [{lo}, {hi}], got {explicit!r}")
        resolved = resolve_fusion_parameters(self.method, supplied)
        for key, _, _, is_int, default in legacy_specs:
            val = resolved[key] if key in resolved else (getattr(self, key) if getattr(self, key) is not None else default)
            if not isinstance(val, bool) and isinstance(val, (int, float, np.integer, np.floating)):
                val = int(val) if (is_int and isinstance(val, (int, np.integer))) else (val if is_int else float(val))
            object.__setattr__(self, key, val)
        object.__setattr__(self, "parameters", dict(resolved))
        object.__setattr__(self, "draft", bool(self.draft))
        object.__setattr__(self, "sensor_denoise", bool(self.sensor_denoise))
        if self.substack_range is not None:
            if len(self.substack_range) != 2:
                raise ValueError("substack_range must be a (start_idx, end_idx) 2-tuple")
            s, e = int(self.substack_range[0]), int(self.substack_range[1])
            if s < 0 or e < s:
                raise ValueError(f"Invalid substack_range {(s, e)}: require 0 <= start_idx <= end_idx")
            object.__setattr__(self, "substack_range", (s, e))


@dataclass(frozen=True)
class LivePreviewResult:
    """Output of one real-time color preview fusion pass."""
    image_bgr: np.ndarray
    depth_histogram: np.ndarray
    elapsed_ms: float
    method: str
    proxy_size: tuple[int, int]
    used_cached_alignment: bool
    substack_range: tuple[int, int]
    is_draft: bool = False

    @property
    def image_rgb(self) -> np.ndarray:
        return np.ascontiguousarray(self.image_bgr[:, :, ::-1])


def _check_cancel(cancel_check: Callable[[], bool] | None) -> None:
    if cancel_check is not None and cancel_check():
        raise LivePreviewCancelled("Live preview operation cancelled")



def _to_bgr_u8(image: np.ndarray, *, scale_unit_float: bool = True) -> np.ndarray:
    arr = np.asarray(image)
    if arr.dtype == np.uint8:
        out = arr
    elif arr.dtype == np.uint16:
        out = (arr >> 8).astype(np.uint8)
    elif np.issubdtype(arr.dtype, np.floating):
        scale = (255.0 if (float(np.nanmax(arr)) if arr.size else 0.0) <= 1.05 else 1.0) if scale_unit_float else 1.0
        out = np.clip(np.rint(arr * scale) if scale_unit_float else arr, 0.0, 255.0).astype(np.uint8)
    else:
        out = np.clip(arr, 0, 255).astype(np.uint8)
    if out.ndim == 2:
        out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
    elif out.ndim == 3:
        ch = out.shape[2]
        if ch == 1:
            out = cv2.cvtColor(out[:, :, 0], cv2.COLOR_GRAY2BGR)
        elif ch == 4:
            out = cv2.cvtColor(out, cv2.COLOR_BGRA2BGR) if scale_unit_float else out[:, :, :3]
        elif ch > 4:
            out = out[:, :, :3]
    return np.ascontiguousarray(out)


def _resize_to_edge(image: np.ndarray, target_edge: int) -> np.ndarray:
    h, w = image.shape[:2]
    long_edge = max(h, w)
    if long_edge <= target_edge:
        return np.ascontiguousarray(image)
    s = target_edge / float(long_edge)
    return np.ascontiguousarray(cv2.resize(image, (max(1, int(round(w * s))), max(1, int(round(h * s)))), interpolation=cv2.INTER_AREA))


def _unwrap_source_descriptor(frame: Any) -> Any:
    from core.source_frames import ProcessedFrame, SourceFrame
    current = frame
    while isinstance(current, ProcessedFrame):
        current = current.source
    return current if isinstance(current, SourceFrame) else frame


def _inspect_processed_frame(frame: Any) -> tuple[Any, list[tuple[str, Any]], list[Any], bool]:
    from functools import partial
    from core.openfocus_alignment import apply_alignment
    from core.registration import PerspectiveWarp
    from core.source_frames import ProcessedFrame, _ExposureGain, _crop_pixels
    if not isinstance(frame, ProcessedFrame):
        return frame, [], [], True
    outer_chain, cursor = [], frame
    while isinstance(cursor, ProcessedFrame):
        proc = cursor.processor
        if isinstance(proc, (PerspectiveWarp, _ExposureGain)) or (isinstance(proc, partial) and proc.func in (apply_alignment, _crop_pixels)):
            outer_chain.append(proc)
            cursor = cursor.source
        else:
            break
    stages, exposures = [], []
    for proc in reversed(outer_chain):
        if isinstance(proc, PerspectiveWarp):
            stages.append(("perspective", proc))
        elif isinstance(proc, partial) and proc.func is apply_alignment:
            stages.append(("alignment", proc.keywords.get("transform")))
        elif isinstance(proc, partial) and proc.func is _crop_pixels:
            stages.append(("crop", dict(proc.keywords)))
        elif isinstance(proc, _ExposureGain):
            exposures.append(proc)
    return cursor, stages, exposures, True


def _apply_proxy_exposure(image: np.ndarray, exposure_proc: Any, *, is_linear: bool) -> np.ndarray:
    if exposure_proc is None:
        return image
    gain, target = getattr(exposure_proc, "gain", None), getattr(exposure_proc, "target", None)
    if gain is None and target is not None:
        from utils.image_utils import _exposure_gain_for_means, _exposure_mean
        sample = np.power(image.astype(np.float32) * np.float32(1.0 / 255.0), 2.2) if is_linear and image.dtype == np.uint8 else image
        gain = _exposure_gain_for_means(
            _exposure_mean(sample, None, normalize_uint16=(sample.dtype == np.uint16), match_rgb=isinstance(target, tuple)), target
        )
    if gain is None or gain == 1.0:
        return image
    if not isinstance(gain, (int, float, tuple)):
        gain = tuple(float(v) for v in gain)
    if target is not None:
        from core.source_frames import _matched_strip
        return _matched_strip(image, gain)
    from utils.image_utils import apply_exposure_gain
    return apply_exposure_gain(image, gain)


def _load_single_proxy(item: Any, target_edge: int, *, cancel_check: Callable[[], bool] | None = None,
                       unwrap_processed: bool = False, decode_lock: Any = None, exposure_procs: Sequence[Any] = ()) -> tuple[np.ndarray, tuple[int, int]]:
    _check_cancel(cancel_check)
    from core.source_frames import (PreviewPixels, ProcessedFrame, SourceFrame, ensure_display_preview,
                                    resolve_frame, scan_source, source_tiff_workers, without_source_cache_growth)
    if unwrap_processed and isinstance(item, ProcessedFrame):
        item, _, _, _ = _inspect_processed_frame(item)
    base = _unwrap_source_descriptor(item)
    linear_meta = getattr(base, "linear_metadata", None) if isinstance(base, SourceFrame) else None

    def finalize_proxy(pixels: np.ndarray, *, is_display: bool, meta: Any) -> np.ndarray:
        small = _resize_to_edge(pixels, target_edge)
        for proc in exposure_procs:
            small = _apply_proxy_exposure(small, proc, is_linear=(meta is not None))
        if meta is not None and not is_display:
            from utils.linear_dng import develop_linear
            small = develop_linear(small, meta, should_cancel=cancel_check)
        return _to_bgr_u8(small)
    if isinstance(item, np.ndarray):
        return finalize_proxy(item, is_display=(linear_meta is None), meta=linear_meta), item.shape[:2]
    if isinstance(item, (str, os.PathLike)):
        item = scan_source(item, page_index=0, should_cancel=cancel_check)[0]
    if isinstance(item, SourceFrame):
        if item.preview is not None and item.preview_is_available and max(item.preview.shape[:2]) >= target_edge:
            preview = item.preview.get() if isinstance(item.preview, PreviewPixels) else item.preview
            return finalize_proxy(preview, is_display=bool(item.preview_is_display), meta=item.linear_metadata), item.shape[:2]
        if (decoded := decode_jpeg_reduced(item, target_edge)) is not None:
            return finalize_proxy(decoded, is_display=True, meta=None), item.shape[:2]
    with decode_lock if decode_lock is not None else nullcontext():
        _check_cancel(cancel_check)
        if isinstance(item, SourceFrame):
            preview = ensure_display_preview(item, should_cancel=cancel_check)
            if item.preview_is_available:
                return finalize_proxy(preview, is_display=bool(item.preview_is_display), meta=item.linear_metadata), item.shape[:2]
        with without_source_cache_growth(), source_tiff_workers(1):
            resolved = resolve_frame(item, should_cancel=cancel_check)
        return finalize_proxy(resolved, is_display=(linear_meta is None), meta=linear_meta), resolved.shape[:2]



def extract_cached_transforms(aligned_frames: Sequence[Any] | None) -> Any:
    """Extract reusable full-resolution transforms from ``aligned_frames`` if present."""
    if not aligned_frames:
        return None
    from core.openfocus_alignment import AlignmentPlan, TranslationPlan
    from core.registration import PerspectiveAlignmentPlan, PerspectiveStage
    from core.source_frames import ProcessedFrame
    if isinstance(aligned_frames, (PerspectiveAlignmentPlan, PerspectiveStage, AlignmentPlan, TranslationPlan)):
        return aligned_frames
    if not isinstance(aligned_frames, Sequence):
        return None
    matrices, exposure_gains = [], []
    src_shape = dst_size = None
    pre_cropped = found_alignment = False
    for frame in aligned_frames:
        if not isinstance(frame, ProcessedFrame):
            return None
        base, stages, exposures, supported = _inspect_processed_frame(frame)
        if not supported:
            return None
        total, frame_dst, frame_pre_cropped = np.eye(3, dtype=np.float64), None, False
        for kind, payload in stages:
            if kind == "perspective":
                found_alignment = frame_pre_cropped = True
                total = np.asarray(payload.matrix, dtype=np.float64).reshape(3, 3) @ total
                src_shape = src_shape or (int(payload.source.shape[0]), int(payload.source.shape[1]))
                frame_dst = (int(payload.dsize[0]), int(payload.dsize[1]))
            elif kind == "alignment":
                found_alignment = True
                total = transform_to_3x3(payload) @ total
                if src_shape is None and getattr(payload, "source", None) is not None:
                    src_shape = (int(payload.source.shape[0]), int(payload.source.shape[1]))
            elif kind == "crop":
                x, y = float(payload.get("x", 0)), float(payload.get("y", 0))
                if x or y:
                    total = translation_3x3(-x, -y) @ total
                frame_dst, frame_pre_cropped = (int(payload["width"]), int(payload["height"])), True
        if src_shape is None and hasattr(base, "shape"):
            src_shape = (int(base.shape[0]), int(base.shape[1]))
        dst_size = frame_dst if frame_dst is not None else dst_size
        pre_cropped = pre_cropped or frame_pre_cropped
        matrices.append(total)
        exposure_gains.append(tuple(exposures))
    if not found_alignment or not matrices or src_shape is None:
        return None
    return _live_preview_helpers.NormalizedTransforms(tuple(matrices), src_shape, dst_size, pre_cropped, tuple(exposure_gains) if any(exposure_gains) else None)


def _estimate_adjacent_pair(prev_f32: np.ndarray, curr_f32: np.ndarray, hann: np.ndarray, *, motion_type: int, max_shift_px: float) -> np.ndarray:
    try:
        (dx_pc, dy_pc), resp = cv2.phaseCorrelate(curr_f32, prev_f32, hann)
        if not (math.isfinite(dx_pc) and math.isfinite(dy_pc)) or abs(dx_pc) > max_shift_px or abs(dy_pc) > max_shift_px or resp < 0.04:
            dx_pc = dy_pc = 0.0
    except Exception:
        dx_pc = dy_pc = 0.0
    warp = np.array([[1.0, 0.0, -dx_pc], [0.0, 1.0, -dy_pc]], dtype=np.float32)
    try:
        cc, _ = cv2.findTransformECC(prev_f32, curr_f32, warp, motion_type, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 5e-4), None, 3)
        mat_inv = np.eye(3, dtype=np.float64)
        mat_inv[:2, :] = warp.astype(np.float64)
        if not math.isfinite(cc) or cc < 0.45 or not np.all(np.isfinite(mat_inv)):
            raise ValueError("Low ECC correlation")
        s_max, s_min = map(float, np.linalg.svd(mat_inv[:2, :2], compute_uv=False))
        if (s_min < 0.965 or s_max > 1.035 or (s_max / max(s_min, 1e-6)) > 1.02
                or abs(math.atan2(float(mat_inv[1, 0]), float(mat_inv[0, 0]))) > math.radians(5.0)
                or abs(mat_inv[0, 2]) > max_shift_px * 1.25 or abs(mat_inv[1, 2]) > max_shift_px * 1.25):
            raise ValueError("ECC transform outside per-step sanity bounds")
        return np.linalg.inv(mat_inv)
    except Exception:
        _logger.debug('ECC alignment failed; using translation', exc_info=True)
        return translation_3x3(dx_pc, dy_pc)


def _estimate_proxy_alignment(proxy_bgr: np.ndarray, align_method: str, *, workers: int,
                              cancel_check: Callable[[], bool] | None, progress_cb: Callable[[int, int, str], None] | None) -> list[np.ndarray]:
    if (n := len(proxy_bgr)) <= 1:
        return [np.eye(3, dtype=np.float64) for _ in range(n)]
    h_p, w_p = proxy_bgr[0].shape[:2]
    est_scale = min(1.0, _ALIGN_EST_EDGE / float(max(h_p, w_p)))
    est_w, est_h = max(32, int(round(w_p * est_scale))), max(32, int(round(h_p * est_scale)))
    max_shift, hann = max(8.0, 0.18 * max(est_w, est_h)), cv2.createHanningWindow((est_w, est_h), cv2.CV_32F)
    motion_type = cv2.MOTION_TRANSLATION if align_method == "translation" else cv2.MOTION_AFFINE

    def _prep_est(img: np.ndarray) -> np.ndarray:
        _check_cancel(cancel_check)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if gray.shape != (est_h, est_w):
            gray = cv2.resize(gray, (est_w, est_h), interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(gray.astype(np.float32) * np.float32(1.0 / 255.0), (0, 0), 1.0)

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="live-align") as pool:
        est_frames = list(pool.map(_prep_est, proxy_bgr))
        _check_cancel(cancel_check)
        def _pair_worker(i: int, frames: list[np.ndarray] = est_frames) -> tuple[int, np.ndarray]:
            _check_cancel(cancel_check)
            return i - 1, _estimate_adjacent_pair(frames[i - 1], frames[i], hann, motion_type=motion_type, max_shift_px=max_shift)
        pair_mats: list[np.ndarray] = [np.empty(0)] * (n - 1)
        for completed, (pair_idx, mat) in enumerate(pool.map(_pair_worker, range(1, n)), start=1):
            pair_mats[pair_idx] = mat
            if progress_cb is not None and (completed == n - 1 or completed % 4 == 0):
                progress_cb(completed, n - 1, "align")
    del est_frames
    _check_cancel(cancel_check)
    ref, to_ref = n // 2, [np.eye(3, dtype=np.float64) for _ in range(n)]
    for i in range(ref + 1, n):
        to_ref[i] = to_ref[i - 1] @ pair_mats[i - 1]
    for i in range(ref - 1, -1, -1):
        to_ref[i] = to_ref[i + 1] @ np.linalg.inv(pair_mats[i])
    return [scale_matrix(m, (est_h, est_w), (h_p, w_p)) for m in to_ref]


def _pyramid_levels(height: int, width: int) -> list[tuple[int, int]]:
    levels = [(height, width)]
    while True:
        nxt = ((height + 1) // 2, (width + 1) // 2)
        if min(nxt) < 16 and (len(levels) > 1 or nxt == levels[-1]):
            return levels
        levels.append(nxt)
        height, width = nxt


def _down2_mean_u8(gray: np.ndarray) -> np.ndarray:
    h, w = gray.shape
    oh, ow = (h + 1) // 2, (w + 1) // 2
    if h % 2 == 0 and w % 2 == 0:
        g16 = gray.reshape(oh, 2, ow, 2).astype(np.uint16)
        return ((g16[:, 0, :, 0] + g16[:, 0, :, 1] + g16[:, 1, :, 0] + g16[:, 1, :, 1]) >> 2).astype(np.uint8)
    return cv2.resize(gray, (ow, oh), interpolation=cv2.INTER_AREA)


def _snap_fractional_depth(depth: np.ndarray, feather: int) -> np.ndarray:
    if feather >= 10:
        return depth
    f_key = int(feather)
    if (lut := _SNAP_LUTS.get(f_key)) is None:
        exp = (13.0 - float(f_key)) / 3.0
        t = np.linspace(0.0, 1.0, 257, dtype=np.float32)
        lut = np.where(t <= 0.5, 0.5 * np.power(np.clip(t * 2.0, 0.0, 1.0), exp),
                       1.0 - 0.5 * np.power(np.clip((1.0 - t) * 2.0, 0.0, 1.0), exp)).astype(np.float32)
        _SNAP_LUTS[f_key] = lut
    base = np.floor(depth)
    return base + lut[np.clip(np.rint((depth - base) * np.float32(256.0)).astype(np.int32), 0, 256)]


def _bgr_sum_u16(bgr: np.ndarray) -> np.ndarray:
    acc = bgr[:, :, 0].astype(np.uint16)
    acc += bgr[:, :, 1]
    acc += bgr[:, :, 2]
    return acc


def _bgr_mean_gray_u8(bgr: np.ndarray) -> np.ndarray:
    return ((_bgr_sum_u16(bgr).astype(np.uint32) * np.uint32(21846) + np.uint32(32768)) >> np.uint32(16)).astype(np.uint8)



def _histogram_from_indices(indices: np.ndarray, n_total: int, start: int, end: int) -> np.ndarray:
    span = end - start + 1
    if span <= 0 or indices.size == 0:
        return np.zeros(n_total, dtype=np.float32)
    return normalize_hist_counts(np.bincount(indices.ravel(), minlength=span)[:span], n_total, start, end)


def _histogram_from_continuous_depth(depth: np.ndarray, n_total: int, start: int, end: int) -> np.ndarray:
    span = end - start + 1
    if span <= 0 or depth.size == 0:
        return np.zeros(n_total, dtype=np.float32)
    if span == 1:
        hist = np.zeros(n_total, dtype=np.float32)
        hist[start] = 1.0
        return hist
    flat = np.clip(depth.ravel(), 0.0, float(span - 1))
    i0 = np.floor(flat).astype(np.int32)
    w1 = (flat - i0).astype(np.float32)
    counts = np.bincount(i0, weights=np.float32(1.0) - w1, minlength=span)[:span]
    counts = counts + np.bincount(np.minimum(i0 + 1, span - 1), weights=w1, minlength=span)[:span]
    return normalize_hist_counts(counts, n_total, start, end)



def _run_row_bands(fn: Callable[[tuple[int, int]], None], h: int, w: int,
                   pool: ThreadPoolExecutor | None, workers: int, min_pixels: int) -> None:
    if pool is not None and workers > 1 and h * w >= min_pixels and h >= workers:
        list(pool.map(fn, chunk_ranges(h, workers)))
    else:
        fn((0, h))


def _update_max_plane(cur: np.ndarray, best: np.ndarray, win: np.ndarray, idx: int, mask_u8: np.ndarray, mask_bool: np.ndarray) -> None:
    if _ensure_native():
        _LP_KERNELS['update_max'](cur, best, win, idx)
    else:
        cv2.compare(cur, best, cv2.CMP_GT, dst=mask_u8)
        np.copyto(best, cur, where=mask_bool)
        np.copyto(win, idx, where=mask_bool)


def _merge_max_chunks(chunks: Sequence[tuple[np.ndarray, ...]]) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    best_v, best_i = chunks[0][0], chunks[0][1]
    sum_acc = chunks[0][2] if len(chunks[0]) > 2 else None
    if len(chunks) == 1:
        return best_v, best_i, sum_acc
    native = _ensure_native()
    merge_mask = None if native else np.empty(best_v.shape, dtype=np.uint8)
    merge_bool = None if merge_mask is None else merge_mask.view(bool)
    for part in chunks[1:]:
        if sum_acc is not None:
            sum_acc += part[2]
        if native:
            _LP_KERNELS['merge_max'](part[0], part[1], best_v, best_i)
        else:
            assert merge_mask is not None and merge_bool is not None
            cv2.compare(part[0], best_v, cv2.CMP_GT, dst=merge_mask)
            np.copyto(best_v, part[0], where=merge_bool)
            np.copyto(best_i, part[1], where=merge_bool)
    return best_v, best_i, sum_acc


def _gather_color_indexed(stack_bgr: np.ndarray, indices: np.ndarray, pix_indices: np.ndarray | None = None,
                          *, pool: ThreadPoolExecutor | None = None, workers: int = 1) -> np.ndarray:
    m, h, w, c = stack_bgr.shape
    if _ensure_native() and c == 3:
        out = np.empty((h, w, 3), dtype=np.uint8)
        kernel = _LP_KERNELS['gather_indexed_band']
        _run_row_bands(lambda r: kernel(stack_bgr, indices, out, r[0], r[1]), h, w, pool, workers, 16384)
        return out
    hw = h * w
    pix = np.arange(hw, dtype=np.int32) if pix_indices is None else pix_indices
    return np.ascontiguousarray(stack_bgr.reshape(m * hw, c)[np.clip(indices.ravel().astype(np.int32), 0, m - 1) * hw + pix].reshape(h, w, c))


def _gather_color_continuous(stack_bgr: np.ndarray, depth: np.ndarray, pix_indices: np.ndarray | None = None,
                             *, pool: ThreadPoolExecutor | None = None, workers: int = 1) -> np.ndarray:
    m, h, w, c = stack_bgr.shape
    if m == 1:
        return np.ascontiguousarray(stack_bgr[0])
    if _ensure_native() and c == 3:
        out = np.empty((h, w, 3), dtype=np.uint8)
        kernel = _LP_KERNELS['gather_continuous_band']
        depth_f32 = depth if depth.dtype == np.float32 else depth.astype(np.float32)
        _run_row_bands(lambda r: kernel(stack_bgr, depth_f32, out, r[0], r[1]), h, w, pool, workers, 16384)
        return out
    hw = h * w
    flat_stack = stack_bgr.reshape(m * hw, c)
    pix = np.arange(hw, dtype=np.int32) if pix_indices is None else pix_indices
    d_flat = np.clip(depth.ravel(), 0.0, float(m - 1))
    i0 = np.floor(d_flat).astype(np.int32)
    w1 = np.rint((d_flat - i0) * np.float32(256.0)).astype(np.uint16)[:, None]
    c0 = flat_stack[i0 * hw + pix].astype(np.uint16) * (np.uint16(256) - w1) + flat_stack[np.minimum(i0 + 1, m - 1) * hw + pix].astype(np.uint16) * w1 + np.uint16(128)
    return np.ascontiguousarray((c0 >> np.uint16(8)).astype(np.uint8).reshape(h, w, c))


def _gather_normalized_detail_parallel(fine_stack: np.ndarray, coarse_stack: np.ndarray, winner: np.ndarray,
                                       target_hw: tuple[int, int], *, pool: ThreadPoolExecutor | None = None, workers: int = 1) -> np.ndarray:
    m, ch, cw, channels = coarse_stack.shape
    th, tw = target_hw
    sx = (np.arange(tw, dtype=np.float32) + np.float32(0.5)) * np.float32(cw / float(tw)) - np.float32(0.5)
    sy = (np.arange(th, dtype=np.float32) + np.float32(0.5)) * np.float32(ch / float(th)) - np.float32(0.5)
    x0_r, y0_r = np.floor(sx).astype(np.int32), np.floor(sy).astype(np.int32)
    fx, fy = np.clip(sx - x0_r, 0.0, 1.0).astype(np.float32), np.clip(sy - y0_r, 0.0, 1.0).astype(np.float32)
    x1, y1, x0, y0 = np.clip(x0_r + 1, 0, cw - 1), np.clip(y0_r + 1, 0, ch - 1), np.clip(x0_r, 0, cw - 1), np.clip(y0_r, 0, ch - 1)
    detail_out = np.empty((th, tw, channels), dtype=np.float32)
    if _ensure_native() and channels == 3:
        kernel = _LP_KERNELS['gather_normalized_detail_band']
        _run_row_bands(lambda r: kernel(
            fine_stack, coarse_stack, winner, x0, x1, fx, y0, y1, fy, detail_out, r[0], r[1]), th, tw, pool, workers, 16384)
        return detail_out
    gx_row, fx_row, gy = (np.float32(1.0) - fx)[None, :], fx[None, :], np.float32(1.0) - fy
    x0_row, x1_row, xx_fine, inv255 = x0[None, :], x1[None, :], np.arange(tw, dtype=np.int32)[None, :], np.float32(1.0 / 255.0)

    def _band(rng: tuple[int, int]) -> None:
        rs, re = rng
        sw = np.clip(winner[rs:re].astype(np.int32, copy=False), 0, m - 1)
        ry0, ry1, rgy, rfy = y0[rs:re, None], y1[rs:re, None], gy[rs:re, None], fy[rs:re, None]
        up = (coarse_stack[sw, ry0, x0_row].astype(np.float32) * (rgy * gx_row)[:, :, None]
              + coarse_stack[sw, ry0, x1_row].astype(np.float32) * (rgy * fx_row)[:, :, None]
              + coarse_stack[sw, ry1, x0_row].astype(np.float32) * (rfy * gx_row)[:, :, None]
              + coarse_stack[sw, ry1, x1_row].astype(np.float32) * (rfy * fx_row)[:, :, None]) * inv255
        fine = fine_stack[sw, np.arange(rs, re, dtype=np.int32)[:, None], xx_fine].astype(np.float32) * inv255
        np.divide(fine - up, up + np.float32(0.1), out=detail_out[rs:re])
    _run_row_bands(_band, th, tw, pool, workers, 16384)
    return detail_out


def _detail_energy_half(gray_u8: np.ndarray) -> np.ndarray:
    h, w = gray_u8.shape
    hh, hw = max(1, h // 2), max(1, w // 2)
    y0, x0 = np.arange(hh) * 2, np.arange(hw) * 2
    y1, x1 = np.minimum(y0 + 1, h - 1), np.minimum(x0 + 1, w - 1)
    try:
        from core._native import load_native
        native = getattr(load_native(), "of_lp_detail_energy_half", None) if type(gray_u8) is np.ndarray and gray_u8.size and gray_u8.dtype == np.uint8 and gray_u8.dtype.isnative else None
        energy = np.empty((hh, hw), dtype=np.float32) if native is not None else None
        if native is not None:
            native(gray_u8, energy)
    except (ImportError, OSError, RuntimeError, AttributeError, ValueError, TypeError):
        energy = None
    if energy is None:
        g = gray_u8.astype(np.float32)
        samples = (g[y0[:, None], x0[None, :]], g[y0[:, None], x1[None, :]], g[y1[:, None], x0[None, :]], g[y1[:, None], x1[None, :]])
        mean = sum(samples) * np.float32(0.25)
        energy = sum(np.abs(v - mean) / (np.maximum(v, mean) + np.float32(25.5)) for v in samples) * np.float32(0.25)
    return np.clip(cv2.blur(energy, (5, 5), borderType=cv2.BORDER_REFLECT_101) * np.float32(65535.0), 0.0, 65535.0).astype(np.uint16)


def _fast_blur_f32(src: np.ndarray, sigma: float, dst: np.ndarray, tmp: np.ndarray) -> np.ndarray:
    if sigma <= 3.0:
        cv2.GaussianBlur(src, (0, 0), sigma, dst=dst, borderType=cv2.BORDER_REFLECT_101)
        return dst
    k = max(3, int(round(sigma * 2.4494897)) | 1)
    cv2.boxFilter(src, -1, (k, k), dst=tmp, borderType=cv2.BORDER_REFLECT_101)
    cv2.boxFilter(tmp, -1, (k, k), dst=dst, borderType=cv2.BORDER_REFLECT_101)
    return dst


def _b_guided_smooth(raw_depth: np.ndarray, guide: np.ndarray, smoothing: float, *, lo_min: float = 1.2) -> np.ndarray:
    if float(smoothing) <= 0.0:
        return raw_depth.copy()
    extent = float(max(raw_depth.shape))
    scale_r = extent * (float(smoothing) * 0.75 * 0.03125) / 100.0
    sigma_hi, sigma_lo = max(0.3, scale_r * 0.65), min(extent * 0.45, max(lo_min, scale_r * 64.0 * 0.35))
    w_conf = np.maximum(guide * guide, np.float32(0.02))
    d = raw_depth.astype(np.float32, copy=True)
    d_hi, num, den, tmp = (np.empty_like(d) for _ in range(4))
    _fast_blur_f32(w_conf, sigma_lo, den, tmp)
    inv_den, inv_guide = np.float32(1.0) / (den + np.float32(1e-6)), np.float32(1.0) - guide
    for _ in range(2):
        _fast_blur_f32(d, sigma_hi, d_hi, tmp)
        _fast_blur_f32(d * w_conf, sigma_lo, num, tmp)
        d = guide * d_hi + inv_guide * (num * inv_den)
    return d


class LivePreviewSession:
    """Aligned compact proxy stack + lazy method caches for real-time color preview."""

    def __init__(self, sources: Sequence[Any], *, size: str | int = DEFAULT_PREVIEW_SIZE, align_method: str = ALIGN_DEFAULT,
                 cached_transforms: Any = None, aligned_frames: Sequence[Any] | None = None,
                 cancel_check: Callable[[], bool] | None = None, progress_cb: Callable[[int, int, str], None] | None = None,
                 max_workers: int | None = None, max_cache_bytes: int | None = None) -> None:
        if not sources or len(sources) < 2:
            raise ValueError("LivePreviewSession requires at least 2 source frames")
        self._lock = threading.RLock()
        self._closed = self._used_cached_alignment = False
        self._size_name, self._target_edge = resolve_target_edge(size)
        self._align_method = (align_method or "none").lower().strip()
        cpu = os.cpu_count() or 4
        self._io_workers = max(1, min(_MAX_IO_WORKERS, max_workers or cpu))
        self._compute_workers = max(1, min(_MAX_COMPUTE_WORKERS, max_workers or cpu))
        self._max_cache_bytes = _DEFAULT_MAX_CACHE_BYTES if max_cache_bytes is None else max(16 * 1024 * 1024, int(max_cache_bytes))
        self._pool: ThreadPoolExecutor | None = ThreadPoolExecutor(max_workers=self._compute_workers, thread_name_prefix="live-preview-fuse")
        self._proxy_bgr = self._draft_bgr = self._pix_indices = None
        self._source_shape: tuple[int, int] = (0, 0)
        from core.focus_order import source_paths
        self._source_files, self._far_last_by_range = source_paths(sources), {}
        self._method_cache_lru: list[str] = []
        self._a_burt_levels: list[np.ndarray] | None = None
        self._a_bg_mean_cache: OrderedDict[tuple[int, int, bool], np.ndarray] = OrderedDict()
        self._b_gray_half = self._b_detail_half = self._b_background = None
        self._b_detail_top2_cache: OrderedDict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = OrderedDict()
        self._b_activity_cache: OrderedDict[tuple[int, int, int], tuple[Any, ...]] = OrderedDict()
        self._b_draft_activity_cache: OrderedDict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]] = OrderedDict()
        self._b_smooth_cache: OrderedDict[tuple[int, float, int, int], np.ndarray] = OrderedDict()
        self._c_gauss_levels = self._c_weight_levels = self._c_level_shapes = None
        from core.registration import RegistrationCancelled
        from core.resource_policy import frame_ram_budget, heavy_job, probe_memory
        try:
            _check_cancel(cancel_check)
            with heavy_job(cancel_check):
                snapshot = probe_memory()
                if max_cache_bytes is None:
                    self._max_cache_bytes = default_preview_cache_bytes(frame_ram_budget(snapshot), _DEFAULT_MAX_CACHE_BYTES)
                if snapshot.ram_known:
                    self._max_cache_bytes = min(self._max_cache_bytes, frame_ram_budget(snapshot))
                self._prepare(sources=sources, cached_transforms=cached_transforms, aligned_frames=aligned_frames,
                              cancel_check=cancel_check, progress_cb=progress_cb, snapshot=snapshot)
        except (RegistrationCancelled, InterruptedError) as exc:
            self.close()
            if cancel_check is not None and cancel_check():
                raise LivePreviewCancelled("Live preview operation cancelled") from exc
            raise
        except BaseException:
            self.close()
            raise

    @property
    def frame_count(self) -> int:
        return 0 if self._proxy_bgr is None else int(self._proxy_bgr.shape[0])

    @property
    def proxy_shape(self) -> tuple[int, int, int]:
        return (0, 0, 0) if self._proxy_bgr is None else tuple(int(v) for v in self._proxy_bgr.shape[1:4])  # type: ignore[return-value]

    @property
    def proxy_size(self) -> tuple[int, int]:
        return (0, 0) if self._proxy_bgr is None else (int(self._proxy_bgr.shape[2]), int(self._proxy_bgr.shape[1]))

    @property
    def source_shape(self) -> tuple[int, int]:
        return self._source_shape

    @property
    def used_cached_alignment(self) -> bool:
        return self._used_cached_alignment

    @property
    def align_method(self) -> str:
        return self._align_method

    @property
    def size_name(self) -> str:
        return self._size_name

    @property
    def is_closed(self) -> bool:
        return self._closed

    @property
    def max_cache_bytes(self) -> int:
        return self._max_cache_bytes

    def _approx_memory_bytes_unlocked(self) -> int:
        caches = (self._b_detail_top2_cache, self._b_activity_cache, self._b_draft_activity_cache)
        return approx_array_bytes((
            self._proxy_bgr, self._draft_bgr, self._pix_indices, self._b_gray_half, self._b_detail_half,
            *(self._a_burt_levels or ()), *(self._c_gauss_levels or ()), *(self._c_weight_levels or ()),
            *self._a_bg_mean_cache.values(), *self._b_smooth_cache.values(), *(self._b_background.arrays if self._b_background else ()),
            *(arr for cache in caches for entry in cache.values() for arr in entry),
        ))

    @property
    def approx_memory_bytes(self) -> int:
        with self._lock:
            return self._approx_memory_bytes_unlocked()

    def _touch_method_cache(self, method: str) -> None:
        if method in self._method_cache_lru:
            self._method_cache_lru.remove(method)
        self._method_cache_lru.append(method)

    def _evict_method_cache(self, method: str) -> None:
        if method in self._method_cache_lru:
            self._method_cache_lru.remove(method)
        if method == "openfocus_a":
            self._a_burt_levels = None
            self._a_bg_mean_cache.clear()
        elif method == "openfocus_b":
            self._b_gray_half = self._b_detail_half = self._b_background = None
            for cache in (self._b_detail_top2_cache, self._b_activity_cache, self._b_draft_activity_cache, self._b_smooth_cache):
                cache.clear()
        elif method == "openfocus_c":
            self._c_gauss_levels = self._c_weight_levels = self._c_level_shapes = None

    def _enforce_memory_budget(self, incoming_method: str, incoming_bytes: int) -> None:
        # No gc.collect() here: refcounting already frees evicted NumPy arrays;
        # a full GC pass would stall slider scrubbing on every cache trim.
        while self._method_cache_lru and self._approx_memory_bytes_unlocked() + incoming_bytes > self._max_cache_bytes:
            victim = next((m for m in self._method_cache_lru if m != incoming_method), None)
            if victim is None:
                break
            self._evict_method_cache(victim)
        if self._draft_bgr is not None and incoming_method != "openfocus_c" and self._approx_memory_bytes_unlocked() + incoming_bytes > self._max_cache_bytes:
            self._draft_bgr = None

    def _trim_render_caches(self, method: str) -> None:
        self._enforce_memory_budget(method, 0)
        current = self._approx_memory_bytes_unlocked()
        if current <= self._max_cache_bytes:
            return
        for cache in (self._a_bg_mean_cache, self._b_smooth_cache, self._b_activity_cache,
                      self._b_draft_activity_cache, self._b_detail_top2_cache):
            while cache and current > self._max_cache_bytes:
                _, evicted = cache.popitem(last=False)
                current -= int(evicted.nbytes) if isinstance(evicted, np.ndarray) else sum(int(a.nbytes) for a in evicted if isinstance(a, np.ndarray))

    def _pool_map(self, fn: Callable[[Any], Any], items: Iterable[Any]) -> Iterator[Any]:
        with self._lock:
            pool = self._pool
        if pool is None or self._closed:
            raise RuntimeError("LivePreviewSession has been closed")
        futures = [pool.submit(fn, item) for item in items]
        try:
            for f in futures:
                yield f.result()
        finally:
            for f in futures:
                f.cancel()
            if pending := [f for f in futures if not f.done()]:
                wait(pending)

    def _ensure_draft_bgr(self, cancel_check: Callable[[], bool] | None) -> np.ndarray:
        if self._draft_bgr is not None:
            return self._draft_bgr
        if self._c_gauss_levels:
            self._draft_bgr = self._c_gauss_levels[0]
            return self._draft_bgr
        proxy_bgr = self._proxy_bgr
        assert proxy_bgr is not None
        n, h, w, _ = proxy_bgr.shape
        dh, dw = max(1, (h + 1) // 2), max(1, (w + 1) // 2)
        self._enforce_memory_budget(self._method_cache_lru[-1] if self._method_cache_lru else "", n * dh * dw * 3)
        draft = np.empty((n, dh, dw, 3), dtype=np.uint8)
        def _down_chunk(rng: tuple[int, int]) -> None:
            for i in range(rng[0], rng[1]):
                _check_cancel(cancel_check)
                cv2.resize(proxy_bgr[i], (dw, dh), dst=draft[i], interpolation=cv2.INTER_AREA)
            _check_cancel(cancel_check)
        list(self._pool_map(_down_chunk, chunk_ranges(n, self._compute_workers)))
        _check_cancel(cancel_check)
        self._draft_bgr = draft
        return draft

    def get_source_frame(self, index: int) -> np.ndarray:
        if (proxy := self._proxy_bgr) is None:
            raise RuntimeError("LivePreviewSession has been closed")
        if not 0 <= index < len(proxy):
            raise IndexError(f"Source frame index {index} out of range [0, {len(proxy) - 1}]")
        return proxy[index]

    def get_source_frame_rgb(self, index: int) -> np.ndarray:
        return np.ascontiguousarray(self.get_source_frame(index)[:, :, ::-1])

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            pool, self._pool = self._pool, None
            self._proxy_bgr = self._draft_bgr = self._pix_indices = None
            for method in LIVE_PREVIEW_METHODS:
                self._evict_method_cache(method)
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
        gc.collect()

    def __enter__(self) -> LivePreviewSession:
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.close()

    def _ensure_open(self) -> None:
        if self._closed or self._proxy_bgr is None:
            raise RuntimeError("LivePreviewSession has been closed")

    def _compute_proxy_edge(self, height: int, width: int, bytes_per_pixel: int, *, target_edge: int | None = None) -> tuple[int, int]:
        max_edge = max(height, width)
        cap = min(self._target_edge if target_edge is None else target_edge, max_edge)
        scale = min(cap / max_edge, math.sqrt((self._max_cache_bytes // bytes_per_pixel) / (height * width)))
        min_edge = min(32, self._target_edge, max_edge)
        edge = max(min(cap, max(1, int(max_edge * scale))), min_edge)
        while True:
            working_bytes = max(1, round(height * edge / max_edge)) * max(1, round(width * edge / max_edge)) * bytes_per_pixel
            if working_bytes <= self._max_cache_bytes or edge == min_edge:
                return edge, working_bytes
            edge -= 1

    def _prepare(self, *, sources: Sequence[Any], cached_transforms: Any, aligned_frames: Sequence[Any] | None,
                 cancel_check: Callable[[], bool] | None, progress_cb: Callable[[int, int, str], None] | None, snapshot) -> None:
        n = len(sources)
        _check_cancel(cancel_check)
        extracted = extract_cached_transforms(aligned_frames) if (cached_transforms is None and aligned_frames is not None and len(aligned_frames) == n) else None
        if cached_transforms is None and extracted is None:
            extracted = extract_cached_transforms(sources)
        use_already_aligned = cached_transforms is None and extracted is None and aligned_frames is not None and len(aligned_frames) == n
        load_items = aligned_frames if use_already_aligned else sources
        unwrap_processed = cached_transforms is not None or extracted is not None
        exposure_gains: tuple[tuple[Any, ...], ...] | None = None
        if isinstance(extracted, _live_preview_helpers.NormalizedTransforms) and extracted.exposure_gains is not None:
            exposure_gains = extracted.exposure_gains
        else:
            from core.source_frames import ProcessedFrame
            if any(isinstance(item, ProcessedFrame) for item in load_items):
                inspected = [_inspect_processed_frame(item) for item in load_items]
                if unwrap_processed or (any(base is not itm for itm, (base, _, _, _) in zip(load_items, inspected))
                                        and all(ok and not stg for _, stg, _, ok in inspected)):
                    unwrap_processed = True
                    exposure_gains = tuple(tuple(exp) for _, _, exp, _ in inspected)
        from core.resource_policy import available_decode_budget, require_memory
        from core.source_frames import scan_source
        first_item = load_items[0]
        if isinstance(first_item, (str, os.PathLike)):
            first_item = scan_source(first_item, header_only=True, page_index=0, should_cancel=cancel_check)[0]
        first = _unwrap_source_descriptor(first_item) if unwrap_processed else first_item
        bytes_per_pixel = 3 * n + min(4 * n, 256) + 8
        adaptive = adaptive_proxy_edge(n, min(self._target_edge, max(first.shape[:2])),
                                       self._max_cache_bytes, available_decode_budget(snapshot), first.shape[0] * first.shape[1], src_shape=first.shape[:2])
        edge, working_bytes = self._compute_proxy_edge(first.shape[0], first.shape[1], bytes_per_pixel, target_edge=adaptive)
        require_memory(working_bytes, snapshot=snapshot, user_limit=self._max_cache_bytes)
        decode_lock = threading.Lock()
        first_proxy, self._source_shape = _load_single_proxy(
            first_item, edge, cancel_check=cancel_check, unwrap_processed=unwrap_processed,
            exposure_procs=exposure_gains[0] if exposure_gains else ())
        if progress_cb is not None:
            progress_cb(1, n, "load")
        base_h, base_w = first_proxy.shape[:2]
        require_memory(base_h * base_w * bytes_per_pixel, snapshot=snapshot, user_limit=self._max_cache_bytes)
        proxy_stack = np.empty((n, base_h, base_w, 3), dtype=np.uint8)
        proxy_stack[0] = first_proxy
        del first_proxy

        def _load_one(idx: int, stack: np.ndarray = proxy_stack) -> None:
            img, _ = _load_single_proxy(load_items[idx], edge, cancel_check=cancel_check, unwrap_processed=unwrap_processed,
                                        decode_lock=decode_lock, exposure_procs=exposure_gains[idx] if exposure_gains else ())
            if img.shape[:2] == (base_h, base_w):
                stack[idx] = img
            else:
                cv2.resize(img, (base_w, base_h), dst=stack[idx], interpolation=cv2.INTER_AREA)
        io_workers = self._io_workers
        try:
            slot_costs = [prepare_slot_cost(item, edge) for item in load_items[:8]]
            slot_cost = max((c for c in slot_costs if c is not None and c > 0), default=0)
            if slot_cost > 0:
                io_workers = decode_lane_workers(n, slot_cost, available_decode_budget(snapshot), self._io_workers)
        except Exception:
            io_workers = self._io_workers
        with ThreadPoolExecutor(max_workers=io_workers, thread_name_prefix="live-load") as io_pool:
            for done, _ in enumerate(io_pool.map(_load_one, range(1, n)), start=2):
                if progress_cb is not None and (done == n or done % 2 == 0 or n <= 16):
                    progress_cb(done, n, "load")
        _check_cancel(cancel_check)
        normalized_cached = normalize_cached_transforms(
            cached_transforms if cached_transforms is not None else extracted, count=n, fallback_src_shape=self._source_shape)
        if use_already_aligned or (normalized_cached is None and self._align_method == "none"):
            self._used_cached_alignment, aligned_stack = use_already_aligned, proxy_stack
        elif normalized_cached is not None:
            self._used_cached_alignment = True
            aligned_stack = self._apply_cached_transforms(proxy_stack, normalized_cached, cancel_check=cancel_check, progress_cb=progress_cb)
        else:
            self._used_cached_alignment = False
            matrices = _estimate_proxy_alignment(proxy_stack, self._align_method, workers=self._compute_workers,
                                                 cancel_check=cancel_check, progress_cb=progress_cb)
            aligned_stack = self._warp_proxy_stack(proxy_stack, matrices, dst_size=None, pre_cropped=False,
                                                   cancel_check=cancel_check, progress_cb=progress_cb)
        del proxy_stack
        _check_cancel(cancel_check)
        self._proxy_bgr = aligned_stack
        # _pix_indices stays None: native gather kernels ignore it; the pure-NumPy fallback materializes it lazily.

    def _apply_cached_transforms(self, proxy_list: np.ndarray, cached: _live_preview_helpers.NormalizedTransforms, *,
                                 cancel_check: Callable[[], bool] | None, progress_cb: Callable[[int, int, str], None] | None) -> np.ndarray:
        (h_p, w_p), (h_src, w_src) = proxy_list[0].shape[:2], cached.src_shape
        pre = bool(cached.pre_cropped and cached.dst_size is not None)
        if pre:
            assert cached.dst_size is not None
            w_df, h_df = cached.dst_size
            dst_w_p, dst_h_p = max(1, int(round(w_df * (w_p / max(float(w_src), 1.0))))), max(1, int(round(h_df * (h_p / max(float(h_src), 1.0)))))
            dst_from, dst_to, dst_size = (h_df, w_df), (dst_h_p, dst_w_p), (dst_w_p, dst_h_p)
        else:
            dst_from = dst_to = dst_size = None
        return self._warp_proxy_stack(proxy_list, [scale_matrix(m, (h_src, w_src), (h_p, w_p), dst_from, dst_to) for m in cached.matrices],
                                      dst_size=dst_size, pre_cropped=pre, cancel_check=cancel_check, progress_cb=progress_cb)

    def _warp_proxy_stack(self, proxy_list: np.ndarray, matrices: Sequence[np.ndarray], *, dst_size: tuple[int, int] | None,
                          pre_cropped: bool, cancel_check: Callable[[], bool] | None, progress_cb: Callable[[int, int, str], None] | None) -> np.ndarray:
        n, (h_p, w_p) = len(proxy_list), proxy_list[0].shape[:2]
        if pre_cropped and dst_size is not None:
            out_w, out_h, final_mats = dst_size[0], dst_size[1], list(matrices)
        else:
            top, bottom, left, right = valid_crop_from_matrices(matrices, (h_p, w_p), margin=1)
            out_w, out_h = right - left, bottom - top
            final_mats = [translation_3x3(-left, -top) @ m for m in matrices] if (left or top) else list(matrices)
        from core.resource_policy import require_memory
        out_pixels = out_h * out_w
        eye3 = np.eye(3, dtype=np.float64)
        in_place = out_h <= h_p and out_w <= w_p and proxy_list.flags.c_contiguous and proxy_list.flags.writeable
        if in_place:
            scratch_bytes = min(n, max(1, self._compute_workers)) * out_pixels * 3
            require_memory(max((3 * n + min(4 * n, 256) + 8) * out_pixels, proxy_list.nbytes + scratch_bytes),
                           user_limit=self._max_cache_bytes)

            def _warp_in_place(idx: int) -> int:
                _check_cancel(cancel_check)
                mat, src = final_mats[idx], proxy_list[idx]
                if out_h == h_p and out_w == w_p and np.allclose(mat, eye3, atol=1e-4):
                    return idx
                if abs(mat[2, 0]) < 1e-9 and abs(mat[2, 1]) < 1e-9 and abs(mat[2, 2] - 1.0) < 1e-6:
                    warped = cv2.warpAffine(src, mat[:2, :], (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                else:
                    warped = cv2.warpPerspective(src, mat, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                proxy_list[idx, :out_h, :out_w] = warped
                return idx

            for done, _ in enumerate(self._pool_map(_warp_in_place, range(n)), start=1):
                if progress_cb is not None and (done == n or done % 8 == 0):
                    progress_cb(done, n, "warp")
            if out_h == h_p and out_w == w_p:
                return proxy_list
            # Compact cropped frames sequentially in-place into a C-contiguous view
            # (dst offset idx*out_frame <= src offset idx*in_frame, zero extra stack RAM).
            out_bytes = out_h * out_w * 3
            flat = proxy_list.reshape(-1)
            scratch = np.empty((out_h, out_w, 3), dtype=np.uint8)
            for idx in range(n):
                _check_cancel(cancel_check)
                np.copyto(scratch, proxy_list[idx, :out_h, :out_w])
                flat[idx * out_bytes : (idx + 1) * out_bytes] = scratch.reshape(-1)
            return flat[: n * out_bytes].reshape((n, out_h, out_w, 3))

        require_memory(max((3 * n + min(4 * n, 256) + 8) * out_pixels, proxy_list.nbytes + n * out_pixels * 3), user_limit=self._max_cache_bytes)
        out = np.empty((n, out_h, out_w, 3), dtype=np.uint8)

        def _warp_one(idx: int) -> int:
            _check_cancel(cancel_check)
            mat, src = final_mats[idx], proxy_list[idx]
            if out_h == h_p and out_w == w_p and np.allclose(mat, eye3, atol=1e-4):
                out[idx] = src
            elif abs(mat[2, 0]) < 1e-9 and abs(mat[2, 1]) < 1e-9 and abs(mat[2, 2] - 1.0) < 1e-6:
                cv2.warpAffine(src, mat[:2, :], (out_w, out_h), dst=out[idx], flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            else:
                cv2.warpPerspective(src, mat, (out_w, out_h), dst=out[idx], flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            return idx
        for done, _ in enumerate(self._pool_map(_warp_one, range(n)), start=1):
            if progress_cb is not None and (done == n or done % 8 == 0):
                progress_cb(done, n, "warp")
        return out

    def render(self, request: LivePreviewRequest | None = None, *, cancel_check: Callable[[], bool] | None = None) -> LivePreviewResult:
        req = LivePreviewRequest() if request is None else request
        t0 = time.perf_counter()
        with self._lock:
            self._ensure_open()
            _check_cancel(cancel_check)
            n = self.frame_count
            start, end = self._resolve_substack_range(req.substack_range, n)
            use_draft = bool(req.draft) and min(self.proxy_size) >= 64
            if start == end:
                stack = self._ensure_draft_bgr(cancel_check) if use_draft else self._proxy_bgr
                assert stack is not None
                img_bgr = np.ascontiguousarray(stack[start].copy())
                hist = np.zeros(n, dtype=np.float32)
                hist[start] = 1.0
            else:
                fast_key = self._resolve_fast_engine(req.method)
                if fast_key == "openfocus_a":
                    img_bgr, hist = self._fuse_openfocus_a(req.radius, req.smoothing, start, end, draft=use_draft, cancel_check=cancel_check)
                elif fast_key == "openfocus_b":
                    img_bgr, hist = self._fuse_openfocus_b(req.radius, req.smoothing, req.feather, start, end, draft=use_draft, cancel_check=cancel_check,
                                                           softer=bool((req.parameters or {}).get("smooth_background")))
                elif fast_key == "openfocus_c":
                    img_bgr, hist = self._fuse_openfocus_c(req.smoothing, start, end, draft=use_draft, cancel_check=cancel_check)
                else:
                    img_bgr, hist = self._fuse_registered_method(req, start, end, draft=use_draft, cancel_check=cancel_check)
                self._trim_render_caches(fast_key or req.method)
            if req.sensor_denoise:
                from utils.sensor_cleanup import cleanup_sensor_image
                img_bgr = cleanup_sensor_image(img_bgr, sensor_denoise=True, cancel_callback=cancel_check)
            return LivePreviewResult(img_bgr, hist, (time.perf_counter() - t0) * 1000.0, req.method,
                                     self.proxy_size, self._used_cached_alignment, (start, end), use_draft)

    @staticmethod
    def _resolve_fast_engine(method: str) -> str | None:
        return _resolve_fast_live_preview_engine(method)

    def _histogram_from_focus(self, positions: np.ndarray, scale: float, start: int, end: int) -> np.ndarray:
        sub_n, pos = max(1, end - start + 1), np.asarray(positions, dtype=np.float32)
        if not np.any(finite := np.isfinite(pos)):
            return np.zeros(0, dtype=np.float32)
        denom = float(scale)
        norm = np.clip(pos[finite] / np.float32(denom) if (denom > 0.0 and math.isfinite(denom)) else pos[finite], 0.0, 1.0)
        if sub_n == 1:
            hist = np.zeros(self.frame_count, dtype=np.float32)
            hist[start] = 1.0
            return hist
        counts = np.bincount(np.clip(np.rint(norm * (sub_n - 1)).astype(np.int64), 0, sub_n - 1), minlength=sub_n).astype(np.float64)
        return normalize_hist_counts(counts, self.frame_count, start, end) if counts.sum() > 0.0 else np.zeros(0, dtype=np.float32)

    def _fuse_registered_method(self, req: LivePreviewRequest, start: int, end: int, *,
                                draft: bool, cancel_check: Callable[[], bool] | None) -> tuple[np.ndarray, np.ndarray]:
        from core.algorithms import get_fusion
        from core.multi_focus_fusion import MultiFocusFusion
        assert self._proxy_bgr is not None
        stack = self._ensure_draft_bgr(cancel_check) if draft else self._proxy_bgr
        spec = get_fusion(req.method)
        captured_focus, fuse_kwargs = None, {}
        if spec.depth is not None and spec.depth.render_attached:
            def _capture_focus(positions, scale) -> None:
                nonlocal captured_focus
                captured_focus = (np.asarray(positions), float(scale))
            fuse_kwargs["focus_callback"] = _capture_focus
        fused = MultiFocusFusion(algorithm=req.method, fusion_parameters=dict(req.parameters or {}),
                                 use_gpu=bool(req.use_gpu), tile_enabled=False, base_frame=req.base_frame,
                                 sort_mode=req.sort_mode, exposure_match=bool(req.exposure_match)).fuse(
            [np.ascontiguousarray(stack[i]) for i in range(start, end + 1)], thread_count=self._compute_workers,
            should_cancel=cancel_check, **fuse_kwargs)
        if captured_focus is not None:
            hist = self._histogram_from_focus(captured_focus[0], captured_focus[1], start, end)
        elif req.method in LIVE_PREVIEW_CLASSIC_METHODS:
            hist = uniform_depth_histogram(self.frame_count, start, end)
        else:
            hist = np.zeros(0, dtype=np.float32)
        return _to_bgr_u8(fused, scale_unit_float=False), hist

    def _resolve_substack_range(self, substack_range: tuple[int, int] | None, n: int) -> tuple[int, int]:
        if substack_range is None:
            return 0, n - 1
        s, e = int(substack_range[0]), int(substack_range[1])
        if s < 0 or e >= n or s > e:
            raise ValueError(f"substack_range {(s, e)} out of bounds for {n} frames")
        return s, e

    def _run_cache_build(self, method: str, incoming_bytes: int, n: int, chunk_fn: Callable[[tuple[int, int]], None],
                         cancel_check: Callable[[], bool] | None, on_error: Callable[[], None]) -> None:
        self._enforce_memory_budget(method, incoming_bytes)
        try:
            list(self._pool_map(chunk_fn, chunk_ranges(n, self._compute_workers)))
            _check_cancel(cancel_check)
        except BaseException:
            on_error()
            raise
        self._touch_method_cache(method)

    def _ensure_a_cache(self, cancel_check: Callable[[], bool] | None) -> list[np.ndarray]:
        if self._a_burt_levels is not None:
            self._touch_method_cache("openfocus_a")
            return self._a_burt_levels
        proxy_bgr = self._proxy_bgr
        assert proxy_bgr is not None
        n, h, w, _ = proxy_bgr.shape
        shapes = [(h, w)]
        for _ in range(6):
            ch, cw = (shapes[-1][0] + 1) // 2, (shapes[-1][1] + 1) // 2
            shapes.append((ch, cw))
            if min(ch, cw) <= 2:
                break
        levels = [np.empty((n, lh, lw), dtype=np.uint8) for lh, lw in shapes]

        def _build_chunk(rng: tuple[int, int]) -> None:
            for i in range(rng[0], rng[1]):
                _check_cancel(cancel_check)
                cur = _bgr_mean_gray_u8(proxy_bgr[i])
                for lvl, (lh, lw) in enumerate(shapes):
                    red = _down2_mean_u8(cur)
                    levels[lvl][i] = weber_laplacian_response(cur, cv2.resize(red, (lw, lh), interpolation=cv2.INTER_LINEAR))
                    cur = red
            _check_cancel(cancel_check)
        self._run_cache_build("openfocus_a", sum(n * lh * lw for lh, lw in shapes), n, _build_chunk, cancel_check, levels.clear)
        self._a_burt_levels = levels
        return levels

    def _get_a_bg_mean(self, bgr_sub: np.ndarray, start: int, end: int, draft: bool) -> np.ndarray:
        key = (start, end, draft)
        if (cached := lru_get(self._a_bg_mean_cache, key)) is not None:
            return cached
        return lru_put(self._a_bg_mean_cache, key, np.rint(bgr_sub[::max(1, bgr_sub.shape[0] // 16)].mean(axis=0, dtype=np.float32)).astype(np.uint8), 4)

    def _fuse_openfocus_a(self, radius: int, smoothing: float, start: int, end: int, *, draft: bool = False,
                          cancel_check: Callable[[], bool] | None) -> tuple[np.ndarray, np.ndarray]:
        levels = self._ensure_a_cache(cancel_check)
        assert self._proxy_bgr is not None
        has_coarse = len(levels) > 1
        use_draft = bool(draft) and has_coarse
        bgr_sub = (self._ensure_draft_bgr(cancel_check) if use_draft else self._proxy_bgr)[start : end + 1]
        m, h, w, _ = bgr_sub.shape
        h1, w1 = (levels[1].shape[1], levels[1].shape[2]) if has_coarse else (h, w)
        out_h, out_w = (h1, w1) if use_draft else (h, w)
        max_lvl = len(levels)
        levels_f = min(float(max_lvl), math.log2(max(1.0, float(radius))) + 2.0)
        n_full, frac_q8 = int(math.floor(levels_f)), int(round((levels_f - int(math.floor(levels_f))) * 256.0))
        pool_k = max(1, int(round(1.0 + radius * 0.45 + max(0.0, float(smoothing or 0.0)))) | 1)

        def _eval_chunk(rng: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
            best_val, best_idx = np.zeros((out_h, out_w), dtype=np.uint16), np.zeros((out_h, out_w), dtype=np.int16)
            coarse, coarse_tmp, coarse_blur = np.empty((h1, w1), dtype=np.uint16), np.empty((h1, w1), dtype=np.uint8), np.empty((h1, w1), dtype=np.uint16)
            resp_full = None if use_draft else np.empty((h, w), dtype=np.uint16)
            mask_u8 = np.empty((out_h, out_w), dtype=np.uint8)
            mask_bool = mask_u8.view(bool)
            for local_i in range(rng[0], rng[1]):
                _check_cancel(cancel_check)
                gi = start + local_i
                if has_coarse:
                    coarse[...] = levels[1][gi]
                    for lvl in range(2, min(n_full, max_lvl)):
                        cv2.resize(levels[lvl][gi], (w1, h1), dst=coarse_tmp, interpolation=cv2.INTER_LINEAR)
                        cv2.add(coarse, coarse_tmp, dst=coarse, dtype=cv2.CV_16U)
                    if 2 <= n_full < max_lvl and frac_q8 > 0:
                        cv2.resize(levels[n_full][gi], (w1, h1), dst=coarse_tmp, interpolation=cv2.INTER_LINEAR)
                        coarse += (coarse_tmp.astype(np.uint16) * np.uint16(frac_q8)) >> np.uint16(8)
                    src_c = coarse
                    if pool_k > 1:
                        cv2.boxFilter(coarse, -1, (pool_k, pool_k), dst=coarse_blur, borderType=cv2.BORDER_REFLECT_101)
                        src_c = coarse_blur
                    if use_draft:
                        resp = src_c
                    else:
                        assert resp_full is not None
                        cv2.resize(src_c, (w, h), dst=resp_full, interpolation=cv2.INTER_LINEAR)
                        cv2.add(resp_full, levels[0][gi], dst=resp_full, dtype=cv2.CV_16U)
                        resp = resp_full
                else:
                    assert resp_full is not None
                    resp_full[...] = levels[0][gi]
                    resp = resp_full
                if local_i == rng[0]:
                    best_val[...], _ = resp, best_idx.fill(local_i)
                else:
                    _update_max_plane(resp, best_val, best_idx, local_i, mask_u8, mask_bool)
            return best_val, best_idx
        best_val, best_idx, _ = _merge_max_chunks(list(self._pool_map(_eval_chunk, chunk_ranges(m, self._compute_workers))))
        _check_cancel(cancel_check)
        if use_draft and (h1, w1) != (h, w):
            best_idx = cv2.resize(best_idx, (w, h), interpolation=cv2.INTER_NEAREST)
            best_val = cv2.resize(best_val, (w, h), interpolation=cv2.INTER_LINEAR)
        winner_bgr = _gather_color_indexed(bgr_sub, best_idx, None if use_draft else self._pix_indices, pool=self._pool, workers=self._compute_workers)
        bg_mean = self._get_a_bg_mean(bgr_sub, start, end, use_draft)
        low_t, high_t = (4, 22) if use_draft else (6, 28)
        alpha_q8 = np.clip(((best_val.astype(np.int32) - low_t) * 256) // max(1, high_t - low_t), 0, 256).astype(np.uint16)[:, :, None]
        out_bgr = ((winner_bgr.astype(np.uint16) * alpha_q8 + bg_mean.astype(np.uint16) * (np.uint16(256) - alpha_q8) + np.uint16(128)) >> np.uint16(8)).astype(np.uint8)
        return np.ascontiguousarray(out_bgr), _histogram_from_indices(best_idx, self.frame_count, start, end)

    def _ensure_b_cache(self, cancel_check: Callable[[], bool] | None) -> tuple[np.ndarray, np.ndarray]:
        if self._b_gray_half is not None and self._b_detail_half is not None:
            self._touch_method_cache("openfocus_b")
            return self._b_gray_half, self._b_detail_half
        proxy_bgr = self._proxy_bgr
        assert proxy_bgr is not None
        n, h, w, _ = proxy_bgr.shape
        hh, hw = max(1, h // 2), max(1, w // 2)
        gray_half, detail_half = np.empty((n, hh, hw), dtype=np.float32), np.empty((n, hh, hw), dtype=np.uint16)
        from fusion_methods._openfocus_background import BackgroundPick
        if (background := BackgroundPick.for_preview(n, (hh, hw), self._source_shape)) is not None:
            background.begin()

        def _build_chunk(rng: tuple[int, int]) -> None:
            for i in range(rng[0], rng[1]):
                _check_cancel(cancel_check)
                g_f = _bgr_sum_u16(proxy_bgr[i]).astype(np.float32) * np.float32(1.0 / 3.0)
                gray_half[i] = cv2.resize(g_f, (hw, hh), interpolation=cv2.INTER_AREA)
                detail_half[i] = _detail_energy_half(np.clip(g_f, 0.0, 255.0).astype(np.uint8))
                if background is not None:
                    background.measure(i, gray_half[i] * np.float32(257))
            _check_cancel(cancel_check)
        self._run_cache_build("openfocus_b", n * hh * hw * 6 + (background.nbytes if background is not None else 0), n, _build_chunk, cancel_check, lambda: None)
        self._b_gray_half, self._b_detail_half, self._b_background = gray_half, detail_half, background
        return gray_half, detail_half

    def _b_detail_top2(self, start: int, end: int, detail_half: np.ndarray, *, cancel_check: Callable[[], bool] | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        key = (start, end)
        if (cached := lru_get(self._b_detail_top2_cache, key)) is not None:
            return cached
        d_sub = detail_half[start : end + 1]
        m, hh, hw = d_sub.shape
        if _ensure_native() and d_sub.dtype == np.uint16 and d_sub.dtype.isnative:
            det_best, det_second = np.empty((hh, hw), dtype=np.uint16), np.empty((hh, hw), dtype=np.uint16)
            det_winner = np.empty((hh, hw), dtype=np.int16)
            _check_cancel(cancel_check)
            _LP_KERNELS['detail_top2_u16'](d_sub, det_best, det_second, det_winner, self._compute_workers)
            _check_cancel(cancel_check)
        else:
            def _eval_det_chunk(rng: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                det_best, det_second = np.zeros((hh, hw), dtype=np.uint16), np.zeros((hh, hw), dtype=np.uint16)
                det_winner = np.zeros((hh, hw), dtype=np.int16)
                mask1, mask2 = np.empty((hh, hw), dtype=np.uint8), np.empty((hh, hw), dtype=np.uint8)
                m1_b, m2_b = mask1.view(bool), mask2.view(bool)
                for local_i in range(rng[0], rng[1]):
                    _check_cancel(cancel_check)
                    det = d_sub[local_i]
                    cv2.compare(det, det_best, cv2.CMP_GT, dst=mask1)
                    cv2.compare(det, det_second, cv2.CMP_GT, dst=mask2)
                    np.copyto(det_second, det, where=m2_b & ~m1_b)
                    np.copyto(det_second, det_best, where=m1_b)
                    np.copyto(det_best, det, where=m1_b)
                    np.copyto(det_winner, local_i, where=m1_b)
                return det_best, det_second, det_winner
            chunks = list(self._pool_map(_eval_det_chunk, chunk_ranges(m, self._compute_workers)))
            _check_cancel(cancel_check)
            det_best, det_second, det_winner = chunks[0]
            for db, ds, dw in chunks[1:]:
                take_d1 = db > det_best
                det_second = np.where(take_d1, np.maximum(det_best, ds), np.maximum(det_second, db))
                det_best, det_winner = np.where(take_d1, db, det_best), np.where(take_d1, dw, det_winner)
        return lru_put(self._b_detail_top2_cache, key, (det_best.astype(np.float32), det_second.astype(np.float32), det_winner.astype(np.float32)), 3)

    def _b_compute_activity(self, g_sub: np.ndarray, radius: int, cancel_check: Callable[[], bool] | None,
                            *, subsample_conf: bool, contiguous_slice: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        m, hh, hw = g_sub.shape
        param, extent = float(radius) * 0.075, float(max(hh, hw))
        fine_sigma, coarse_sigma = max(0.35, extent * (param * 0.5) / 100.0 * 0.65), max(0.55, extent * (param * 2.0) / 100.0 * 0.65)

        kernels = _LP_KERNELS if _ensure_native() else {}
        weber_kernel = kernels.get("weber_contrast_f32")
        accumulate_kernel = kernels.get("accumulate_max_f32")
        use_native = weber_kernel is not None and accumulate_kernel is not None

        def _eval_chunk(rng: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            best_act, best_idx, sum_act = np.full((hh, hw), -1.0, dtype=np.float32), np.zeros((hh, hw), dtype=np.int16), np.zeros((hh, hw), dtype=np.float32)
            if use_native:
                fine, diff, act, tmp_blur = (np.empty((hh, hw), dtype=np.float32) for _ in range(4))
            else:
                fine, diff, denom, act, tmp_blur = (np.empty((hh, hw), dtype=np.float32) for _ in range(5))
                mask_u8 = np.empty((hh, hw), dtype=np.uint8)
                mask_bool = mask_u8.view(bool)
            for local_i in range(rng[0], rng[1]):
                _check_cancel(cancel_check)
                g = np.ascontiguousarray(g_sub[local_i]) if contiguous_slice else g_sub[local_i]
                _fast_blur_f32(g, fine_sigma, fine, tmp_blur)
                if use_native:
                    weber_kernel(g, fine, diff, num_threads=1)
                else:
                    np.subtract(g, fine, out=diff)
                    np.abs(diff, out=diff)
                    np.maximum(g, fine, out=denom)
                    denom += np.float32(25.5)
                    np.divide(diff, denom, out=diff)
                _fast_blur_f32(diff, coarse_sigma, act, tmp_blur)
                if use_native:
                    accumulate_kernel(act, sum_act, best_act, best_idx, local_i, num_threads=1)
                else:
                    sum_act += act
                    _update_max_plane(act, best_act, best_idx, local_i, mask_u8, mask_bool)
            return best_act, best_idx, sum_act
        best_act, best_idx, sum_act = _merge_max_chunks(list(self._pool_map(_eval_chunk, chunk_ranges(m, self._compute_workers))))
        _check_cancel(cancel_check)
        assert sum_act is not None
        conf = np.abs(best_act - sum_act * np.float32(1.0 / max(1, m)))
        lo, hi = np.percentile(conf[::2, ::2] if (subsample_conf and min(hh, hw) >= 64) else conf, (1.0, 99.0))
        guide = np.sqrt(np.clip((conf - np.float32(lo)) * np.float32(1.0 / max(float(hi - lo), 1e-6)), 0.0, 1.0)).astype(np.float32)
        return best_act, best_idx, guide

    def _b_stage1_activity(self, radius: int, start: int, end: int, *, cancel_check: Callable[[], bool] | None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        key = (radius, start, end)
        if (cached := lru_get(self._b_activity_cache, key)) is not None:
            return cached
        gray_half, detail_half = self._ensure_b_cache(cancel_check)
        det_best_f, det_second_f, det_winner_f = self._b_detail_top2(start, end, detail_half, cancel_check=cancel_check)
        best_act, best_idx, guide = self._b_compute_activity(gray_half[start : end + 1], radius, cancel_check, subsample_conf=True, contiguous_slice=False)
        detail_mask = (det_best_f >= 128.0) & (det_best_f > 4.0 * (best_act * np.float32(65535.0) + 1.0)) & (2.0 * (det_best_f - det_second_f) > det_best_f)
        return lru_put(self._b_activity_cache, key, (best_idx.astype(np.float32), guide, detail_mask, det_winner_f), 3)

    def _b_stage2_smooth(self, radius: int, smoothing: float, start: int, end: int, raw_depth: np.ndarray, guide: np.ndarray) -> np.ndarray:
        s_key = round(float(smoothing), 4)
        key = (radius, s_key, start, end)
        if (cached := lru_get(self._b_smooth_cache, key)) is not None:
            return cached
        return lru_put(self._b_smooth_cache, key, _b_guided_smooth(raw_depth, guide, s_key, lo_min=1.2), 4)

    def _b_stage1_activity_draft(self, radius: int, start: int, end: int, *, cancel_check: Callable[[], bool] | None) -> tuple[np.ndarray, np.ndarray]:
        key = (radius, start, end)
        if (cached := lru_get(self._b_draft_activity_cache, key)) is not None:
            return cached
        gray_half, _ = self._ensure_b_cache(cancel_check)
        _, best_idx, guide = self._b_compute_activity(gray_half[start : end + 1, ::2, ::2], radius, cancel_check, subsample_conf=False, contiguous_slice=True)
        return lru_put(self._b_draft_activity_cache, key, (best_idx.astype(np.float32), guide), 3)

    def _far_last(self, start: int, end: int, cancel_check: Callable[[], bool] | None) -> bool | None:
        """Whether photo ``end`` has the farthest focus from ``start`` on; the files are read once, when a setting first needs it."""
        if (start, end) not in self._far_last_by_range:
            from core.focus_order import FocusProbeCancelled, files_near_last
            try:
                near_last = files_near_last(self._source_files[start:end + 1], cancelled=cancel_check)
            except FocusProbeCancelled as exc:
                raise LivePreviewCancelled("Live preview operation cancelled") from exc
            self._far_last_by_range[start, end] = None if near_last is None else not near_last
        return self._far_last_by_range[start, end]

    def _b_gather_output(self, depth: np.ndarray, start: int, end: int, draft: bool, cancel_check: Callable[[], bool] | None,
                         softer: bool = False) -> tuple[np.ndarray, np.ndarray]:
        assert self._proxy_bgr is not None
        if self._b_background is not None and end - start >= 2:
            if softer:
                self._b_background.far_last = self._far_last(start, end, cancel_check)
            depth = self._b_background.adjust(depth, start, end + 1, lambda: _check_cancel(cancel_check), softer)
        hist = _histogram_from_continuous_depth(depth, self.frame_count, start, end)
        bgr_sub = (self._ensure_draft_bgr(cancel_check) if draft else self._proxy_bgr)[start : end + 1]
        _, oh, ow, _ = bgr_sub.shape
        depth_out = depth if depth.shape == (oh, ow) else cv2.resize(depth, (ow, oh), interpolation=cv2.INTER_LINEAR)
        return _gather_color_continuous(bgr_sub, depth_out, None if draft else self._pix_indices, pool=self._pool, workers=self._compute_workers), hist

    def _fuse_openfocus_b(self, radius: int, smoothing: float, feather: int, start: int, end: int,
                          *, draft: bool = False, cancel_check: Callable[[], bool] | None,
                          softer: bool = False) -> tuple[np.ndarray, np.ndarray]:
        assert self._proxy_bgr is not None
        m = end - start + 1
        if draft and (radius, start, end) not in self._b_activity_cache and min(self._proxy_bgr.shape[1:3]) >= 128:
            raw_q, guide_q = self._b_stage1_activity_draft(radius, start, end, cancel_check=cancel_check)
            _check_cancel(cancel_check)
            return self._b_gather_output(_snap_fractional_depth(np.clip(_b_guided_smooth(raw_q, guide_q, smoothing, lo_min=1.0), 0.0, float(m - 1)), feather),
                                         start, end, True, cancel_check, softer)
        raw_depth, guide, detail_mask, det_winner = self._b_stage1_activity(radius, start, end, cancel_check=cancel_check)
        _check_cancel(cancel_check)
        smoothed = self._b_stage2_smooth(radius, smoothing, start, end, raw_depth, guide)
        _check_cancel(cancel_check)
        depth_half = _snap_fractional_depth(np.clip(smoothed, 0.0, float(m - 1)), feather)
        if np.any(detail_mask):
            depth_half = np.clip(np.where(detail_mask, det_winner, depth_half), 0.0, float(m - 1))
        return self._b_gather_output(depth_half, start, end, draft, cancel_check, softer)

    def _ensure_c_cache(self, cancel_check: Callable[[], bool] | None) -> tuple[list[tuple[int, int]], list[np.ndarray], list[np.ndarray]]:
        if self._c_level_shapes is not None and self._c_gauss_levels is not None and self._c_weight_levels is not None:
            self._touch_method_cache("openfocus_c")
            return self._c_level_shapes, self._c_gauss_levels, self._c_weight_levels
        proxy_bgr = self._proxy_bgr
        assert proxy_bgr is not None
        n, h, w, _ = proxy_bgr.shape
        level_shapes = _pyramid_levels(h, w)
        num_detail = len(level_shapes) - 1
        reuse_draft = self._draft_bgr is not None and num_detail >= 1 and self._draft_bgr.shape == (n, level_shapes[1][0], level_shapes[1][1], 3)
        gauss_bytes = sum(0 if (i == 0 and reuse_draft) else n * lh * lw * 3 for i, (lh, lw) in enumerate(level_shapes[1:]))
        self._enforce_memory_budget("openfocus_c", gauss_bytes + sum(n * lh * lw for lh, lw in level_shapes[:-1]))
        reuse_draft = self._draft_bgr is not None and num_detail >= 1 and self._draft_bgr.shape == (n, level_shapes[1][0], level_shapes[1][1], 3)
        gauss_levels = [self._draft_bgr if (i == 0 and reuse_draft and self._draft_bgr is not None) else np.empty((n, lh, lw, 3), dtype=np.uint8)
                        for i, (lh, lw) in enumerate(level_shapes[1:])]
        weight_levels = [np.empty((n, lh, lw), dtype=np.uint8) for lh, lw in level_shapes[:-1]]
        sqrt_scale = np.float32(255.0 / math.sqrt(3.0))

        def _build_chunk(rng: tuple[int, int]) -> None:
            up_bufs = [np.empty((lh, lw, 3), dtype=np.uint8) for lh, lw in level_shapes[:-1]]
            weight_kernel = _LP_KERNELS.get('pyramid_weight_u8') if _ensure_native() else None
            if weight_kernel is None:
                diff_bufs = [np.empty((lh, lw, 3), dtype=np.uint8) for lh, lw in level_shapes[:-1]]
                sum_bufs = [np.empty((lh, lw), dtype=np.float32) for lh, lw in level_shapes[:-1]]
                den_bufs = [np.empty((lh, lw), dtype=np.float32) for lh, lw in level_shapes[:-1]]
            for i in range(rng[0], rng[1]):
                _check_cancel(cancel_check)
                fine_u8 = proxy_bgr[i]
                for lvl in range(num_detail):
                    lh, lw = level_shapes[lvl]
                    ch, cw = level_shapes[lvl + 1]
                    coarse_u8 = gauss_levels[lvl][i]
                    if not (lvl == 0 and reuse_draft):
                        cv2.resize(fine_u8, (cw, ch), dst=coarse_u8, interpolation=cv2.INTER_AREA)
                    up_u8 = up_bufs[lvl]
                    cv2.resize(coarse_u8, (lw, lh), dst=up_u8, interpolation=cv2.INTER_LINEAR)
                    w_u8 = weight_levels[lvl][i]
                    if weight_kernel is not None:
                        weight_kernel(fine_u8, up_u8, w_u8, num_threads=1)
                    else:
                        diff_u8, sum_f, den_f = diff_bufs[lvl], sum_bufs[lvl], den_bufs[lvl]
                        cv2.absdiff(fine_u8, up_u8, dst=diff_u8)
                        np.add(diff_u8[:, :, 0], diff_u8[:, :, 1], out=sum_f, casting="unsafe")
                        sum_f += diff_u8[:, :, 2]
                        np.add(up_u8[:, :, 0], up_u8[:, :, 1], out=den_f, casting="unsafe")
                        den_f += up_u8[:, :, 2]
                        den_f *= np.float32(1.0 / 3.0)
                        den_f += np.float32(25.5)
                        np.divide(sum_f, den_f, out=sum_f)
                        np.sqrt(sum_f, out=sum_f)
                        sum_f *= sqrt_scale
                        np.clip(sum_f, 0.0, 255.0, out=sum_f)
                        w_u8[...] = sum_f.astype(np.uint8)
                        if lh > 2:
                            w_u8[0, :] = w_u8[-1, :] = 0
                        if lw > 2:
                            w_u8[:, 0] = w_u8[:, -1] = 0
                    fine_u8 = coarse_u8
            _check_cancel(cancel_check)
        try:
            list(self._pool_map(_build_chunk, chunk_ranges(n, self._compute_workers)))
            _check_cancel(cancel_check)
        except BaseException:
            gauss_levels.clear()
            weight_levels.clear()
            raise
        self._c_level_shapes, self._c_gauss_levels, self._c_weight_levels = level_shapes, gauss_levels, weight_levels
        if num_detail >= 1 and self._draft_bgr is None:
            self._draft_bgr = gauss_levels[0]
        self._touch_method_cache("openfocus_c")
        return level_shapes, gauss_levels, weight_levels

    def _select_c_level_winner(self, w_sub: np.ndarray, lh: int, lw: int, ksize: int, lvl_workers: int,
                               cancel_check: Callable[[], bool] | None) -> np.ndarray:
        m = w_sub.shape[0]
        if ksize == 1:
            if _ensure_native():
                argmax = _LP_KERNELS['argmax_u8_chunk']
                return _merge_max_chunks(list(self._pool_map(
                    lambda r: argmax(w_sub, r[0], r[1]), chunk_ranges(m, lvl_workers))))[1] if lvl_workers > 1 else argmax(w_sub, 0, m)[1]
            if lvl_workers > 1 and lh >= lvl_workers:
                winner = np.empty((lh, lw), dtype=np.int16)
                list(self._pool_map(lambda r: (_check_cancel(cancel_check), winner.__setitem__(slice(r[0], r[1]), np.argmax(w_sub[:, r[0]:r[1], :], axis=0))),
                                    chunk_ranges(lh, lvl_workers)))
                return winner
            return np.argmax(w_sub, axis=0).astype(np.int16)

        def _select_chunk(rng: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
            best_w, win = np.zeros((lh, lw), dtype=np.uint8), np.zeros((lh, lw), dtype=np.int16)
            buf1, buf2 = np.empty((lh, lw), dtype=np.uint8), (np.empty((lh, lw), dtype=np.uint8) if ksize <= 7 else None)
            mask_u8 = np.empty((lh, lw), dtype=np.uint8)
            mask_bool = mask_u8.view(bool)
            for local_i in range(rng[0], rng[1]):
                _check_cancel(cancel_check)
                cv2.boxFilter(w_sub[local_i], -1, (ksize, ksize), dst=buf1, borderType=cv2.BORDER_REFLECT_101)
                if buf2 is not None:
                    cv2.boxFilter(buf1, -1, (ksize, ksize), dst=buf2, borderType=cv2.BORDER_REFLECT_101)
                    cur = buf2
                else:
                    cur = buf1
                if local_i == rng[0]:
                    best_w[...], _ = cur, win.fill(local_i)
                else:
                    _update_max_plane(cur, best_w, win, local_i, mask_u8, mask_bool)
            return best_w, win
        return _merge_max_chunks(list(self._pool_map(_select_chunk, chunk_ranges(m, lvl_workers))))[1] if lvl_workers > 1 else _select_chunk((0, m))[1]

    def _fuse_openfocus_c(self, smoothing: float, start: int, end: int, *, draft: bool = False,
                          cancel_check: Callable[[], bool] | None) -> tuple[np.ndarray, np.ndarray]:
        level_shapes, gauss_levels, weight_levels = self._ensure_c_cache(cancel_check)
        assert self._proxy_bgr is not None
        num_detail = len(level_shapes) - 1
        parameter = max(0.0, (float(smoothing) - 1.0) / 5.0)
        start_lvl = 1 if (draft and num_detail >= 2) else 0
        fused_details, finest_winner = {}, None
        for lvl in range(start_lvl, num_detail):
            _check_cancel(cancel_check)
            lh, lw = level_shapes[lvl]
            blur_r = max(lh, lw) * parameter / 100.0
            ksize = int(round(blur_r * 2.0)) | 1 if blur_r >= 0.5 else 1
            lvl_workers = self._compute_workers if lh * lw >= 16384 else 1
            winner = self._select_c_level_winner(weight_levels[lvl][start : end + 1], lh, lw, ksize, lvl_workers, cancel_check)
            if lvl == start_lvl:
                finest_winner = winner
            fused_details[lvl] = _gather_normalized_detail_parallel(
                (self._proxy_bgr if lvl == 0 else gauss_levels[lvl - 1])[start : end + 1],
                gauss_levels[lvl][start : end + 1], winner, (lh, lw), pool=self._pool, workers=lvl_workers)
        _check_cancel(cancel_check)
        if num_detail == 0:
            current = self._proxy_bgr[start].astype(np.float32) * np.float32(1.0 / 255.0)
            finest_winner = np.zeros(level_shapes[0], dtype=np.int16)
        else:
            current = gauss_levels[-1][start : end + 1].mean(axis=0, dtype=np.float32) * np.float32(1.0 / 255.0)
            for lvl in range(num_detail - 1, start_lvl - 1, -1):
                lh, lw = level_shapes[lvl]
                up = cv2.resize(current, (lw, lh), interpolation=cv2.INTER_LINEAR)
                current = np.clip(fused_details[lvl] * (up + np.float32(0.1)) + up, 0.0, 1.0)
        out_bgr = np.clip(np.rint(current * np.float32(255.0)), 0.0, 255.0).astype(np.uint8)
        assert finest_winner is not None
        return np.ascontiguousarray(out_bgr), _histogram_from_indices(finest_winner, self.frame_count, start, end)
