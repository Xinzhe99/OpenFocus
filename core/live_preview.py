"""Interactive real-time color live preview engine for OpenFocus A, B, and C.

Builds a compact, aligned proxy stack once (reusing existing previews and
cached alignment transforms whenever available) and caches method-specific
intermediates so dragging ``radius``, ``smoothing``, ``feather``, or
``substack_range`` or switching between ``openfocus_a``, ``openfocus_b``, and
``openfocus_c`` refreshes the color preview in tens of milliseconds with minimal
memory overhead.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
import gc
import math
import os
import threading
import time
from typing import Any

import cv2
import numpy as np

__all__ = [
    "PREVIEW_SIZES",
    "DEFAULT_PREVIEW_SIZE",
    "LIVE_PREVIEW_METHODS",
    "LivePreviewCancelled",
    "LivePreviewRequest",
    "LivePreviewResult",
    "LivePreviewSession",
    "extract_cached_transforms",
]

PREVIEW_SIZES: dict[str, int] = {
    "small": 480,
    "medium": 720,
    "large": 1024,
}
DEFAULT_PREVIEW_SIZE: str = "medium"
LIVE_PREVIEW_METHODS: tuple[str, ...] = (
    "openfocus_a",
    "openfocus_b",
    "openfocus_c",
)


def _supported_live_preview_methods() -> tuple[str, ...]:
    from core.algorithms import live_preview_fusion_ids
    return live_preview_fusion_ids()


def _resolve_fast_live_preview_engine(method: str) -> str | None:
    if method in LIVE_PREVIEW_METHODS:
        return method
    from core.algorithms import get_fusion
    spec = get_fusion(method)
    for builtin in LIVE_PREVIEW_METHODS:
        if spec.runner == get_fusion(builtin).runner:
            return builtin
    return None

_MAX_IO_WORKERS = 8
_MAX_COMPUTE_WORKERS = 8
_ALIGN_EST_EDGE = 240
_DEFAULT_MAX_CACHE_BYTES = 155 * 1024 * 1024  # proxy and retained fusion caches

# Optional lightweight Numba C-loop accelerators (nogil=True, dispatched on our own
# ThreadPoolExecutor so there is zero OpenMP/TBB thread contention with Qt/OpenCV).
_HAS_NUMBA = False
try:
    from numba import njit as _numba_njit

    def _opt_njit(fn):
        try:
            return _numba_njit(nogil=True, cache=True, fastmath=False)(fn)
        except Exception:
            return _numba_njit(nogil=True, cache=False, fastmath=False)(fn)

    @_opt_njit
    def _nb_update_max_u8(cur: np.ndarray, best: np.ndarray, win: np.ndarray, idx: int) -> None:
        h, w = cur.shape
        for y in range(h):
            for x in range(w):
                v = cur[y, x]
                if v > best[y, x]:
                    best[y, x] = v
                    win[y, x] = idx

    @_opt_njit
    def _nb_update_max_u16(cur: np.ndarray, best: np.ndarray, win: np.ndarray, idx: int) -> None:
        h, w = cur.shape
        for y in range(h):
            for x in range(w):
                v = cur[y, x]
                if v > best[y, x]:
                    best[y, x] = v
                    win[y, x] = idx

    @_opt_njit
    def _nb_update_max_f32(cur: np.ndarray, best: np.ndarray, win: np.ndarray, idx: int) -> None:
        h, w = cur.shape
        for y in range(h):
            for x in range(w):
                v = cur[y, x]
                if v > best[y, x]:
                    best[y, x] = v
                    win[y, x] = idx

    @_opt_njit
    def _nb_merge_max_u8(src_v: np.ndarray, src_i: np.ndarray, dst_v: np.ndarray, dst_i: np.ndarray) -> None:
        h, w = src_v.shape
        for y in range(h):
            for x in range(w):
                v = src_v[y, x]
                if v > dst_v[y, x]:
                    dst_v[y, x] = v
                    dst_i[y, x] = src_i[y, x]

    @_opt_njit
    def _nb_merge_max_u16(src_v: np.ndarray, src_i: np.ndarray, dst_v: np.ndarray, dst_i: np.ndarray) -> None:
        h, w = src_v.shape
        for y in range(h):
            for x in range(w):
                v = src_v[y, x]
                if v > dst_v[y, x]:
                    dst_v[y, x] = v
                    dst_i[y, x] = src_i[y, x]

    @_opt_njit
    def _nb_merge_max_f32(src_v: np.ndarray, src_i: np.ndarray, dst_v: np.ndarray, dst_i: np.ndarray) -> None:
        h, w = src_v.shape
        for y in range(h):
            for x in range(w):
                v = src_v[y, x]
                if v > dst_v[y, x]:
                    dst_v[y, x] = v
                    dst_i[y, x] = src_i[y, x]

    @_opt_njit
    def _nb_argmax_u8_chunk(w_sub: np.ndarray, c_s: int, c_e: int) -> tuple[np.ndarray, np.ndarray]:
        lh, lw = w_sub.shape[1], w_sub.shape[2]
        best = w_sub[c_s].copy()
        win = np.full((lh, lw), c_s, dtype=np.int16)
        for i in range(c_s + 1, c_e):
            plane = w_sub[i]
            for y in range(lh):
                for x in range(lw):
                    v = plane[y, x]
                    if v > best[y, x]:
                        best[y, x] = v
                        win[y, x] = i
        return best, win

    @_opt_njit
    def _nb_gather_indexed_band(
        stack_bgr: np.ndarray,
        indices: np.ndarray,
        out: np.ndarray,
        rs: int,
        re: int,
    ) -> None:
        m = stack_bgr.shape[0]
        w = stack_bgr.shape[2]
        for y in range(rs, re):
            for x in range(w):
                idx = int(indices[y, x])
                if idx < 0:
                    idx = 0
                elif idx >= m:
                    idx = m - 1
                out[y, x, 0] = stack_bgr[idx, y, x, 0]
                out[y, x, 1] = stack_bgr[idx, y, x, 1]
                out[y, x, 2] = stack_bgr[idx, y, x, 2]

    @_opt_njit
    def _nb_gather_continuous_band(
        stack_bgr: np.ndarray,
        depth: np.ndarray,
        out: np.ndarray,
        rs: int,
        re: int,
    ) -> None:
        m = stack_bgr.shape[0]
        w = stack_bgr.shape[2]
        max_f = np.float32(m - 1)
        for y in range(rs, re):
            for x in range(w):
                d = depth[y, x]
                if d <= 0.0:
                    i0 = 0
                    i1 = 0
                    w1 = 0
                elif d >= max_f:
                    i0 = m - 1
                    i1 = m - 1
                    w1 = 0
                else:
                    i0 = int(d)
                    i1 = i0 + 1
                    w1 = int((d - i0) * 256.0 + 0.5)
                w0 = 256 - w1
                out[y, x, 0] = (int(stack_bgr[i0, y, x, 0]) * w0 + int(stack_bgr[i1, y, x, 0]) * w1 + 128) >> 8
                out[y, x, 1] = (int(stack_bgr[i0, y, x, 1]) * w0 + int(stack_bgr[i1, y, x, 1]) * w1 + 128) >> 8
                out[y, x, 2] = (int(stack_bgr[i0, y, x, 2]) * w0 + int(stack_bgr[i1, y, x, 2]) * w1 + 128) >> 8

    @_opt_njit
    def _nb_gather_normalized_detail_band(
        fine_stack: np.ndarray,
        coarse_stack: np.ndarray,
        winner: np.ndarray,
        x0_arr: np.ndarray,
        x1_arr: np.ndarray,
        fx_arr: np.ndarray,
        y0_arr: np.ndarray,
        y1_arr: np.ndarray,
        fy_arr: np.ndarray,
        detail_out: np.ndarray,
        rs: int,
        re: int,
    ) -> None:
        m = coarse_stack.shape[0]
        tw = fine_stack.shape[2]
        inv255 = np.float32(1.0 / 255.0)
        eps01 = np.float32(0.1)
        for y in range(rs, re):
            y0 = y0_arr[y]
            y1 = y1_arr[y]
            fy = fy_arr[y]
            gy = np.float32(1.0) - fy
            for x in range(tw):
                idx = int(winner[y, x])
                if idx < 0:
                    idx = 0
                elif idx >= m:
                    idx = m - 1
                x0 = x0_arr[x]
                x1 = x1_arr[x]
                fx = fx_arr[x]
                gx = np.float32(1.0) - fx
                w00 = gy * gx
                w01 = gy * fx
                w10 = fy * gx
                w11 = fy * fx
                for c in range(3):
                    up = (
                        np.float32(coarse_stack[idx, y0, x0, c]) * w00
                        + np.float32(coarse_stack[idx, y0, x1, c]) * w01
                        + np.float32(coarse_stack[idx, y1, x0, c]) * w10
                        + np.float32(coarse_stack[idx, y1, x1, c]) * w11
                    ) * inv255
                    fine = np.float32(fine_stack[idx, y, x, c]) * inv255
                    detail_out[y, x, c] = (fine - up) / (up + eps01)

    _HAS_NUMBA = True
except Exception:
    _HAS_NUMBA = False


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

    def __post_init__(self) -> None:
        from core.algorithms import get_fusion, resolve_fusion_parameters

        supported = _supported_live_preview_methods()
        if self.method not in supported:
            raise ValueError(
                f"Unsupported live preview method {self.method!r}; "
                f"expected one of {supported}"
            )
        spec = get_fusion(self.method)
        spec_by_key = {p.key: p for p in spec.parameters}
        supplied: dict[str, Any] = dict(self.parameters) if self.parameters is not None else {}

        legacy_checks = (
            ("radius", self.radius, 1, 50, True),
            ("smoothing", self.smoothing, 0.0, 34.0, False),
            ("feather", self.feather, 0, 10, True),
        )
        for key, explicit_val, lo, hi, is_int in legacy_checks:
            if explicit_val is None:
                continue
            if key in spec_by_key:
                supplied.setdefault(key, explicit_val)
            else:
                if is_int:
                    iv = int(explicit_val)
                    if iv < lo or iv > hi:
                        raise ValueError(f"{key} must be in [{lo}, {hi}], got {explicit_val!r}")
                else:
                    fv = float(explicit_val)
                    if not math.isfinite(fv) or fv < lo or fv > hi:
                        raise ValueError(f"{key} must be finite in [{lo}, {hi}], got {explicit_val!r}")

        resolved = resolve_fusion_parameters(self.method, supplied)

        def _fallback_val(key: str, default: Any) -> Any:
            if key in resolved:
                return resolved[key]
            explicit = getattr(self, key)
            return explicit if explicit is not None else default

        r_val = _fallback_val("radius", 8)
        s_val = _fallback_val("smoothing", 4.0)
        f_val = _fallback_val("feather", 3)

        def _is_real_number(val: Any) -> bool:
            return isinstance(val, (int, float, np.integer, np.floating)) and not isinstance(val, bool)

        object.__setattr__(
            self,
            "radius",
            int(r_val) if isinstance(r_val, (int, np.integer)) and not isinstance(r_val, bool) else r_val,
        )
        object.__setattr__(
            self,
            "smoothing",
            float(s_val) if _is_real_number(s_val) else s_val,
        )
        object.__setattr__(
            self,
            "feather",
            int(f_val) if isinstance(f_val, (int, np.integer)) and not isinstance(f_val, bool) else f_val,
        )
        object.__setattr__(self, "parameters", dict(resolved))
        object.__setattr__(self, "draft", bool(self.draft))
        if self.substack_range is not None:
            if len(self.substack_range) != 2:
                raise ValueError("substack_range must be a (start_idx, end_idx) 2-tuple")
            start_idx, end_idx = int(self.substack_range[0]), int(self.substack_range[1])
            if start_idx < 0 or end_idx < start_idx:
                raise ValueError(
                    f"Invalid substack_range {(start_idx, end_idx)}: "
                    "require 0 <= start_idx <= end_idx"
                )
            object.__setattr__(self, "substack_range", (start_idx, end_idx))


@dataclass(frozen=True)
class LivePreviewResult:
    """Output of one real-time color preview fusion pass."""

    image_bgr: np.ndarray
    depth_histogram: np.ndarray
    elapsed_ms: float
    method: str
    proxy_size: tuple[int, int]  # (width, height)
    used_cached_alignment: bool
    substack_range: tuple[int, int]
    is_draft: bool = False

    @property
    def image_rgb(self) -> np.ndarray:
        """Contiguous uint8 RGB view of the fused preview image."""
        return np.ascontiguousarray(self.image_bgr[:, :, ::-1])


@dataclass(frozen=True)
class _NormalizedTransforms:
    """Internal representation of scaled or full-res cached alignment transforms."""

    matrices: tuple[np.ndarray, ...]  # 3x3 float64 forward matrices (src -> dst)
    src_shape: tuple[int, int]  # (H, W) in the matrix source domain
    dst_size: tuple[int, int] | None = None  # (W, H) in the matrix destination domain, if pre-cropped
    pre_cropped: bool = False
    exposure_gains: tuple[Any, ...] | None = None


def _check_cancel(cancel_check: Callable[[], bool] | None) -> None:
    if cancel_check is not None and cancel_check():
        raise LivePreviewCancelled("Live preview operation cancelled")


def _resolve_target_edge(size: str | int) -> tuple[str, int]:
    if isinstance(size, str):
        key = size.lower().strip()
        if key not in PREVIEW_SIZES:
            raise ValueError(
                f"Unknown preview size {size!r}; expected one of {tuple(PREVIEW_SIZES)}"
            )
        return key, PREVIEW_SIZES[key]
    if isinstance(size, (int, np.integer)) and not isinstance(size, bool):
        edge = int(size)
        if edge < 32 or edge > 4096:
            raise ValueError(f"Preview size edge must be in [32, 4096], got {edge}")
        return f"{edge}px", edge
    raise ValueError(f"Invalid preview size specification: {size!r}")


def _to_bgr_u8(image: np.ndarray) -> np.ndarray:
    """Convert any 2D/3D uint8/uint16/float image to contiguous 3-channel uint8 BGR."""
    arr = np.asarray(image)
    if arr.dtype == np.uint8:
        out = arr
    elif arr.dtype == np.uint16:
        out = (arr >> 8).astype(np.uint8)
    elif np.issubdtype(arr.dtype, np.floating):
        peak = float(np.nanmax(arr)) if arr.size else 0.0
        scale = 255.0 if peak <= 1.05 else 1.0
        out = np.clip(np.rint(arr * scale), 0.0, 255.0).astype(np.uint8)
    else:
        out = np.clip(arr, 0, 255).astype(np.uint8)

    if out.ndim == 2:
        out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
    elif out.ndim == 3:
        channels = out.shape[2]
        if channels == 1:
            out = cv2.cvtColor(out[:, :, 0], cv2.COLOR_GRAY2BGR)
        elif channels == 4:
            out = cv2.cvtColor(out, cv2.COLOR_BGRA2BGR)
        elif channels > 4:
            out = out[:, :, :3]
    return np.ascontiguousarray(out)


def _resize_to_edge(image: np.ndarray, target_edge: int) -> np.ndarray:
    h, w = image.shape[:2]
    long_edge = max(h, w)
    if long_edge <= target_edge:
        return np.ascontiguousarray(image)
    scale = target_edge / float(long_edge)
    dst_w = max(1, int(round(w * scale)))
    dst_h = max(1, int(round(h * scale)))
    return np.ascontiguousarray(cv2.resize(image, (dst_w, dst_h), interpolation=cv2.INTER_AREA))


def _unwrap_source_descriptor(frame: Any) -> Any:
    """Peel ProcessedFrame wrappers to find an underlying SourceFrame if present."""
    from core.source_frames import ProcessedFrame, SourceFrame

    current = frame
    while isinstance(current, ProcessedFrame):
        current = current.source
    return current if isinstance(current, SourceFrame) else frame


def _is_passthrough_proxy_processor(proc: Any) -> bool:
    """Return True for sensor/channel wrappers that preserve proxy geometry."""
    mod = getattr(proc, "__module__", "") or ""
    if mod in ("utils.sensor_cleanup", "core.fusion_color", "core.multi_focus_fusion"):
        return True
    name = getattr(proc, "__name__", "") or ""
    if name in ("clean", "cleanup_image", "repair", "validate_alpha", "<lambda>"):
        # Lambdas from cli/workers flat-field or BGRA->BGR conversion.
        if mod in ("core.cli", "core.workers", "core.registration", "core.watch_folder"):
            return True
    func = getattr(proc, "func", None)
    if func is not None:
        f_mod = getattr(func, "__module__", "") or ""
        if f_mod in ("utils.sensor_cleanup", "core.fusion_color"):
            return True
    return False


def _inspect_processed_frame(frame: Any) -> tuple[Any, list[tuple[str, Any]], list[Any], bool]:
    """Walk a ProcessedFrame chain (innermost-first stages) and check proxy safety."""
    from functools import partial
    from core.openfocus_alignment import apply_alignment
    from core.registration import PerspectiveWarp
    from core.source_frames import ProcessedFrame, _ExposureGain, _crop_pixels

    if not isinstance(frame, ProcessedFrame):
        return frame, [], [], True

    stages: list[tuple[str, Any]] = []
    exposures: list[Any] = []
    chain: list[Any] = []
    cursor: Any = frame
    while isinstance(cursor, ProcessedFrame):
        chain.append(cursor.processor)
        cursor = cursor.source

    for proc in reversed(chain):
        if isinstance(proc, PerspectiveWarp):
            stages.append(("perspective", proc))
        elif isinstance(proc, partial) and proc.func is apply_alignment:
            stages.append(("alignment", proc.keywords.get("transform")))
        elif isinstance(proc, partial) and proc.func is _crop_pixels:
            stages.append(("crop", dict(proc.keywords)))
        elif isinstance(proc, _ExposureGain):
            exposures.append(proc)
        elif _is_passthrough_proxy_processor(proc):
            continue
        else:
            return frame, [], [], False

    return cursor, stages, exposures, True


def _apply_proxy_exposure(image: np.ndarray, exposure_proc: Any, *, is_linear: bool) -> np.ndarray:
    """Apply an _ExposureGain descriptor directly at proxy resolution."""
    if exposure_proc is None:
        return image
    gain = getattr(exposure_proc, "gain", None)
    target = getattr(exposure_proc, "target", None)
    if gain is None and target is not None:
        from utils.image_utils import _exposure_gain_for_means, _exposure_mean

        sample = image
        if is_linear and image.dtype == np.uint8:
            # Estimate linear domain mean when the preview is already sRGB uint8.
            sample = np.power(image.astype(np.float32) * np.float32(1.0 / 255.0), 2.2)
        mean = _exposure_mean(sample, None, normalize_uint16=(sample.dtype == np.uint16),
                              match_rgb=isinstance(target, tuple))
        gain = _exposure_gain_for_means(mean, target)
    if gain is None or gain == 1.0:
        return image
    from utils.image_utils import apply_exposure_gain

    if image.dtype == np.uint16:
        arr = image.astype(np.float32) * np.float32(gain)
        if not isinstance(gain, (int, float)):
            pass
        np.clip(arr, 0.0, 65535.0, out=arr)
        return np.rint(arr).astype(np.uint16)
    return apply_exposure_gain(image, gain)


def _load_single_proxy(
    item: Any,
    target_edge: int,
    *,
    cancel_check: Callable[[], bool] | None = None,
    unwrap_processed: bool = False,
    decode_lock: Any = None,
    exposure_procs: Sequence[Any] = (),
) -> tuple[np.ndarray, tuple[int, int]]:
    """Acquire a compact uint8 BGR proxy and full-resolution (H, W) shape for one source."""
    _check_cancel(cancel_check)
    from contextlib import nullcontext
    from core.source_frames import (PreviewPixels, ProcessedFrame, SourceFrame, ensure_display_preview,
                                    resolve_frame, scan_source, source_tiff_workers,
                                    without_source_cache_growth)

    base = _unwrap_source_descriptor(item)
    linear_meta = getattr(base, "linear_metadata", None) if isinstance(base, SourceFrame) else None

    if unwrap_processed and isinstance(item, ProcessedFrame):
        item = base

    def apply_exposures(img: np.ndarray, *, linear_domain: bool) -> np.ndarray:
        out = img
        for proc in exposure_procs:
            out = _apply_proxy_exposure(out, proc, is_linear=linear_domain)
        return out

    def compact(image: np.ndarray, *, already_resized: bool = False) -> np.ndarray:
        # Downscale native 16-bit pixels before converting them, avoiding a
        # full-size uint8 copy in addition to the decoded original.
        if not already_resized:
            image = _resize_to_edge(image, target_edge)
        return _to_bgr_u8(image)

    def finalize_proxy(
        pixels: np.ndarray,
        *,
        is_display: bool,
        meta: Any,
    ) -> np.ndarray:
        small = _resize_to_edge(pixels, target_edge)
        if meta is not None and not is_display:
            if exposure_procs:
                small = apply_exposures(small, linear_domain=True)
            from utils.linear_dng import develop_linear

            small = develop_linear(small, meta, should_cancel=cancel_check)
        elif exposure_procs:
            small = apply_exposures(small, linear_domain=(meta is not None))
        return compact(small, already_resized=True)

    if isinstance(item, np.ndarray):
        return finalize_proxy(item, is_display=(linear_meta is None), meta=linear_meta), item.shape[:2]

    if isinstance(item, SourceFrame) and item.preview is not None and item.preview_is_available:
        preview = item.preview.get() if isinstance(item.preview, PreviewPixels) else item.preview
        return finalize_proxy(
            preview,
            is_display=bool(item.preview_is_display),
            meta=item.linear_metadata,
        ), item.shape[:2]

    # Native decoding (including a missing preview) runs one frame at a time.
    with decode_lock if decode_lock is not None else nullcontext():
        _check_cancel(cancel_check)
        if isinstance(item, (str, os.PathLike)):
            item = scan_source(item, page_index=0, should_cancel=cancel_check)[0]
        if isinstance(item, SourceFrame):
            preview = ensure_display_preview(item, should_cancel=cancel_check)
            if item.preview_is_available:
                return finalize_proxy(
                    preview,
                    is_display=bool(item.preview_is_display),
                    meta=item.linear_metadata,
                ), item.shape[:2]
        with without_source_cache_growth(), source_tiff_workers(1):
            resolved = resolve_frame(item, should_cancel=cancel_check)
        # If unwrap_processed was False, resolve_frame already applied exposures on ProcessedFrame.
        if unwrap_processed:
            out = finalize_proxy(resolved, is_display=(linear_meta is None), meta=linear_meta)
        else:
            small = _resize_to_edge(resolved, target_edge)
            if linear_meta is not None:
                from utils.linear_dng import develop_linear

                small = develop_linear(small, linear_meta, should_cancel=cancel_check)
            out = compact(small, already_resized=True)
        return out, resolved.shape[:2]


def _as_matrix_3x3(mat: Any) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float64)
    if arr.shape == (9,):
        arr = arr.reshape(3, 3)
    elif arr.shape == (2, 3):
        out = np.eye(3, dtype=np.float64)
        out[:2, :] = arr
        return out
    if arr.shape != (3, 3) or not np.all(np.isfinite(arr)):
        raise ValueError(f"Expected finite 3x3 or 2x3 transform matrix, got shape {arr.shape}")
    return arr.copy()


def extract_cached_transforms(aligned_frames: Sequence[Any] | None) -> Any:
    """Extract reusable full-resolution transforms from ``aligned_frames`` if present.

    Recognizes OpenFocus ``ProcessedFrame`` chains backed by ``PerspectiveWarp``
    (including multi-stage Homography + ECC), ``openfocus_alignment``
    ``apply_alignment`` / ``_crop_pixels`` wrappers, and chains containing
    ``_ExposureGain`` or sensor cleanup wrappers, as well as ``AlignmentPlan`` /
    ``PerspectiveAlignmentPlan`` / ``TranslationPlan`` objects. Returns ``None``
    if the sequence does not expose extractable transform descriptors.
    """
    if not aligned_frames:
        return None
    from core.openfocus_alignment import AlignmentPlan, TranslationPlan, TranslationTransform
    from core.registration import PerspectiveAlignmentPlan, PerspectiveStage
    from core.source_frames import ProcessedFrame

    if isinstance(aligned_frames, (PerspectiveAlignmentPlan, PerspectiveStage, AlignmentPlan, TranslationPlan)):
        return aligned_frames

    if not isinstance(aligned_frames, Sequence):
        return None

    matrices: list[np.ndarray] = []
    exposure_gains: list[tuple[Any, ...]] = []
    src_shape: tuple[int, int] | None = None
    dst_size: tuple[int, int] | None = None
    pre_cropped = False
    found_alignment = False

    for frame in aligned_frames:
        if not isinstance(frame, ProcessedFrame):
            return None
        base, stages, exposures, supported = _inspect_processed_frame(frame)
        if not supported:
            return None
        total = np.eye(3, dtype=np.float64)
        frame_dst: tuple[int, int] | None = None
        frame_pre_cropped = False
        for kind, payload in stages:
            if kind == "perspective":
                found_alignment = True
                warp = payload
                total = np.asarray(warp.matrix, dtype=np.float64).reshape(3, 3) @ total
                if src_shape is None:
                    src_shape = (int(warp.source.shape[0]), int(warp.source.shape[1]))
                frame_dst = (int(warp.dsize[0]), int(warp.dsize[1]))
                frame_pre_cropped = True
            elif kind == "alignment":
                found_alignment = True
                tr = payload
                if isinstance(tr, TranslationTransform):
                    mat = np.array(
                        [[1.0, 0.0, float(tr.dx)], [0.0, 1.0, float(tr.dy)], [0.0, 0.0, 1.0]],
                        dtype=np.float64,
                    )
                else:
                    mat = np.linalg.inv(np.asarray(tr.inverse_matrix, dtype=np.float64))
                total = mat @ total
                if src_shape is None and getattr(tr, "source", None) is not None:
                    src_shape = (int(tr.source.shape[0]), int(tr.source.shape[1]))
            elif kind == "crop":
                x = float(payload.get("x", 0))
                y = float(payload.get("y", 0))
                width = int(payload["width"])
                height = int(payload["height"])
                if x != 0.0 or y != 0.0:
                    crop_shift = np.array(
                        [[1.0, 0.0, -x], [0.0, 1.0, -y], [0.0, 0.0, 1.0]],
                        dtype=np.float64,
                    )
                    total = crop_shift @ total
                frame_dst = (width, height)
                frame_pre_cropped = True
        if src_shape is None and hasattr(base, "shape"):
            src_shape = (int(base.shape[0]), int(base.shape[1]))
        if frame_dst is not None:
            dst_size = frame_dst
        pre_cropped = pre_cropped or frame_pre_cropped
        matrices.append(total)
        exposure_gains.append(tuple(exposures))

    if not found_alignment or not matrices or src_shape is None:
        return None
    return _NormalizedTransforms(
        matrices=tuple(matrices),
        src_shape=src_shape,
        dst_size=dst_size,
        pre_cropped=pre_cropped,
        exposure_gains=tuple(exposure_gains) if any(exposure_gains) else None,
    )


def _normalize_cached_transforms(
    cached_transforms: Any,
    count: int,
    fallback_src_shape: tuple[int, int],
) -> _NormalizedTransforms | None:
    """Normalize any OpenFocus cached alignment plan or matrix list into 3x3 forward matrices."""
    if cached_transforms is None:
        return None
    if isinstance(cached_transforms, _NormalizedTransforms):
        if len(cached_transforms.matrices) != count:
            return None
        return cached_transforms

    from core.openfocus_alignment import AlignmentPlan, TranslationPlan
    from core.registration import PerspectiveAlignmentPlan, PerspectiveStage

    if isinstance(cached_transforms, PerspectiveAlignmentPlan):
        stages = cached_transforms.stages
        if not stages or len(stages[0].sources) != count:
            return None
        src_shape = (int(stages[0].sources[0].shape[0]), int(stages[0].sources[0].shape[1]))
        dst_size = (int(stages[-1].dsize[0]), int(stages[-1].dsize[1]))
        matrices = []
        for idx in range(count):
            total = np.eye(3, dtype=np.float64)
            for stage in stages:
                mat = np.asarray(stage.matrices[idx], dtype=np.float64).reshape(3, 3)
                total = mat @ total
            matrices.append(total)
        return _NormalizedTransforms(tuple(matrices), src_shape, dst_size, pre_cropped=True)

    if isinstance(cached_transforms, PerspectiveStage):
        if len(cached_transforms.sources) != count:
            return None
        src_shape = (int(cached_transforms.sources[0].shape[0]), int(cached_transforms.sources[0].shape[1]))
        dst_size = (int(cached_transforms.dsize[0]), int(cached_transforms.dsize[1]))
        matrices = tuple(
            np.asarray(mat, dtype=np.float64).reshape(3, 3)
            for mat in cached_transforms.matrices
        )
        return _NormalizedTransforms(matrices, src_shape, dst_size, pre_cropped=True)

    if isinstance(cached_transforms, AlignmentPlan):
        if len(cached_transforms.transforms) != count:
            return None
        src_shape = (
            int(cached_transforms.reference.shape[0]),
            int(cached_transforms.reference.shape[1]),
        )
        matrices = []
        for tr in cached_transforms.transforms:
            inv_m = np.asarray(tr.inverse_matrix, dtype=np.float64)
            fwd_m = np.linalg.inv(inv_m)
            matrices.append(fwd_m)
        return _NormalizedTransforms(tuple(matrices), src_shape, dst_size=None, pre_cropped=False)

    if isinstance(cached_transforms, TranslationPlan):
        if len(cached_transforms.transforms) != count:
            return None
        src_shape = (
            int(cached_transforms.reference.shape[0]),
            int(cached_transforms.reference.shape[1]),
        )
        matrices = []
        for tr in cached_transforms.transforms:
            mat = np.array(
                [[1.0, 0.0, float(tr.dx)], [0.0, 1.0, float(tr.dy)], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
            matrices.append(mat)
        return _NormalizedTransforms(tuple(matrices), src_shape, dst_size=None, pre_cropped=False)

    # Sequence of ProcessedFrame objects passed directly as cached_transforms.
    extracted = extract_cached_transforms(cached_transforms)
    if isinstance(extracted, _NormalizedTransforms) and len(extracted.matrices) == count:
        return extracted

    # Plain sequence of 3x3 or 2x3 matrices (or dict with matrices + source_shape).
    src_shape = fallback_src_shape
    raw_list = cached_transforms
    if isinstance(cached_transforms, dict) and "matrices" in cached_transforms:
        raw_list = cached_transforms["matrices"]
        if "source_shape" in cached_transforms and cached_transforms["source_shape"] is not None:
            sh = cached_transforms["source_shape"]
            src_shape = (int(sh[0]), int(sh[1]))

    if isinstance(raw_list, Sequence) and len(raw_list) == count:
        matrices = tuple(_as_matrix_3x3(m) for m in raw_list)
        return _NormalizedTransforms(matrices, src_shape, dst_size=None, pre_cropped=False)

    return None


def _scale_matrix(
    matrix: np.ndarray,
    src_from: tuple[int, int],
    src_to: tuple[int, int],
    dst_from: tuple[int, int] | None = None,
    dst_to: tuple[int, int] | None = None,
) -> np.ndarray:
    """Scale a 3x3 forward transform M from ``src_from->dst_from`` to ``src_to->dst_to``."""
    h_sf, w_sf = src_from
    h_st, w_st = src_to
    h_df, w_df = src_from if dst_from is None else dst_from
    h_dt, w_dt = src_to if dst_to is None else dst_to
    s_src_inv = np.diag([w_sf / max(float(w_st), 1.0), h_sf / max(float(h_st), 1.0), 1.0])
    s_dst = np.diag([w_dt / max(float(w_df), 1.0), h_dt / max(float(h_df), 1.0), 1.0])
    return s_dst @ matrix @ s_src_inv


def _valid_crop_from_matrices(
    matrices: Sequence[np.ndarray],
    shape_hw: tuple[int, int],
    margin: int = 1,
) -> tuple[int, int, int, int]:
    """Compute common axis-aligned valid rectangle (top, bottom, left, right)."""
    h, w = shape_hw
    corners = np.array(
        [[0.0, float(w), float(w), 0.0], [0.0, 0.0, float(h), float(h)], [1.0, 1.0, 1.0, 1.0]],
        dtype=np.float64,
    )
    top, bottom, left, right = 0.0, float(h), 0.0, float(w)
    for mat in matrices:
        transformed = mat @ corners
        denom = transformed[2:3, :]
        if not np.all(np.isfinite(transformed)) or np.any(np.abs(denom) < 1e-8):
            continue
        pts = transformed[:2, :] / denom
        xs, ys = pts[0], pts[1]
        top = max(top, float(max(ys[0], ys[1])))
        bottom = min(bottom, float(min(ys[2], ys[3])))
        left = max(left, float(max(xs[0], xs[3])))
        right = min(right, float(min(xs[1], xs[2])))

    t_i = max(0, int(math.ceil(top)) + (margin if top > 0.0 else 0))
    b_i = min(h, int(math.floor(bottom)) - (margin if bottom < h else 0))
    l_i = max(0, int(math.ceil(left)) + (margin if left > 0.0 else 0))
    r_i = min(w, int(math.floor(right)) - (margin if right < w else 0))
    if b_i - t_i < max(16, h // 3) or r_i - l_i < max(16, w // 3):
        return 0, h, 0, w
    return t_i, b_i, l_i, r_i


def _estimate_adjacent_pair(
    prev_f32: np.ndarray,
    curr_f32: np.ndarray,
    hann: np.ndarray,
    *,
    motion_type: int,
    max_shift_px: float,
) -> np.ndarray:
    """Estimate 3x3 forward transform mapping ``curr`` onto ``prev`` at estimation scale."""
    # Step 1: Ultra-fast phase correlation for initial translation estimate.
    try:
        (dx_pc, dy_pc), response = cv2.phaseCorrelate(curr_f32, prev_f32, hann)
        if not (math.isfinite(dx_pc) and math.isfinite(dy_pc)):
            dx_pc, dy_pc = 0.0, 0.0
        elif abs(dx_pc) > max_shift_px or abs(dy_pc) > max_shift_px or response < 0.04:
            dx_pc, dy_pc = 0.0, 0.0
    except Exception:
        dx_pc, dy_pc = 0.0, 0.0

    # OpenCV findTransformECC(template=prev, input=curr, warp) returns warp mapping
    # template(prev) -> input(curr) when used with WARP_INVERSE_MAP.
    warp = np.array([[1.0, 0.0, -dx_pc], [0.0, 1.0, -dy_pc]], dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 5e-4)
    try:
        cc, _ = cv2.findTransformECC(prev_f32, curr_f32, warp, motion_type, criteria, None, 3)
        mat_inv = np.eye(3, dtype=np.float64)
        mat_inv[:2, :] = warp.astype(np.float64)
        if not math.isfinite(cc) or cc < 0.45 or not np.all(np.isfinite(mat_inv)):
            raise ValueError("Low ECC correlation")
        lin = mat_inv[:2, :2]
        # Per-step focus-breathing sanity bounds: modest isotropic scale (<=3.5%),
        # negligible shear (<=2%), small rotation (<=5 deg), bounded shift.
        singular = np.linalg.svd(lin, compute_uv=False)
        s_max, s_min = float(singular[0]), float(singular[1])
        rot_rad = abs(math.atan2(float(lin[1, 0]), float(lin[0, 0])))
        if (
            s_min < 0.965
            or s_max > 1.035
            or (s_max / max(s_min, 1e-6)) > 1.02
            or rot_rad > math.radians(5.0)
            or abs(mat_inv[0, 2]) > max_shift_px * 1.25
            or abs(mat_inv[1, 2]) > max_shift_px * 1.25
        ):
            raise ValueError("ECC transform outside per-step sanity bounds")
        return np.linalg.inv(mat_inv)
    except Exception:
        # Clean translation-only fallback from phase correlation.
        return np.array([[1.0, 0.0, dx_pc], [0.0, 1.0, dy_pc], [0.0, 0.0, 1.0]], dtype=np.float64)


def _estimate_proxy_alignment(
    proxy_bgr: np.ndarray,
    align_method: str,
    *,
    workers: int,
    cancel_check: Callable[[], bool] | None,
    progress_cb: Callable[[int, int, str], None] | None,
) -> list[np.ndarray]:
    """Estimate proxy-resolution 3x3 forward alignment matrices anchored to the middle frame."""
    n = len(proxy_bgr)
    if n <= 1:
        return [np.eye(3, dtype=np.float64) for _ in range(n)]

    h_p, w_p = proxy_bgr[0].shape[:2]
    est_scale = min(1.0, _ALIGN_EST_EDGE / float(max(h_p, w_p)))
    est_w = max(32, int(round(w_p * est_scale)))
    est_h = max(32, int(round(h_p * est_scale)))
    max_shift = max(8.0, 0.18 * max(est_w, est_h))
    hann = cv2.createHanningWindow((est_w, est_h), cv2.CV_32F)

    # Prepare downscaled blurred float32 luminance planes for alignment estimation.
    def _prep_est(img: np.ndarray) -> np.ndarray:
        _check_cancel(cancel_check)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if gray.shape != (est_h, est_w):
            gray = cv2.resize(gray, (est_w, est_h), interpolation=cv2.INTER_AREA)
        f32 = gray.astype(np.float32) * np.float32(1.0 / 255.0)
        return cv2.GaussianBlur(f32, (0, 0), 1.0)

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="live-align") as pool:
        est_frames = list(pool.map(_prep_est, proxy_bgr))
        _check_cancel(cancel_check)

        motion_type = cv2.MOTION_AFFINE
        if align_method == "translation":
            motion_type = cv2.MOTION_TRANSLATION

        pair_total = n - 1
        pair_mats: list[np.ndarray | None] = [None] * pair_total

        def _solve_pair(idx: int) -> tuple[int, np.ndarray]:
            _check_cancel(cancel_check)
            mat = _estimate_adjacent_pair(
                est_frames[idx - 1],
                est_frames[idx],
                hann,
                motion_type=motion_type,
                max_shift_px=max_shift,
            )
            return idx - 1, mat

        completed = 0
        for pair_idx, mat in pool.map(_solve_pair, range(1, n)):
            pair_mats[pair_idx] = mat
            completed += 1
            if progress_cb is not None and (completed == pair_total or completed % 4 == 0):
                progress_cb(completed, pair_total, "align")

    _check_cancel(cancel_check)
    # Chain onto the middle frame to halve cumulative drift across deep stacks.
    ref = n // 2
    to_ref_est: list[np.ndarray] = [np.eye(3, dtype=np.float64) for _ in range(n)]
    for i in range(ref + 1, n):
        # pair_mats[i - 1] maps frame i -> frame i-1
        to_ref_est[i] = to_ref_est[i - 1] @ pair_mats[i - 1]
    for i in range(ref - 1, -1, -1):
        # inv(pair_mats[i]) maps frame i -> frame i+1
        to_ref_est[i] = to_ref_est[i + 1] @ np.linalg.inv(pair_mats[i])

    # Scale from estimation coordinates to proxy coordinates.
    return [
        _scale_matrix(m, (est_h, est_w), (h_p, w_p))
        for m in to_ref_est
    ]


def _pyramid_levels(height: int, width: int) -> list[tuple[int, int]]:
    """Pyramid level dimensions matching OpenFocus C (``openfocus_bc._pyramid_levels``)."""
    levels = [(height, width)]
    while True:
        next_level = ((height + 1) // 2, (width + 1) // 2)
        if min(next_level) < 16 and (len(levels) > 1 or next_level == levels[-1]):
            return levels
        levels.append(next_level)
        height, width = next_level


def _down2_mean_u8(gray: np.ndarray) -> np.ndarray:
    """Fast 2x2 area downsample with odd edge replication."""
    h, w = gray.shape
    oh, ow = (h + 1) // 2, (w + 1) // 2
    if h % 2 == 0 and w % 2 == 0:
        g16 = gray.reshape(oh, 2, ow, 2).astype(np.uint16)
        return ((g16[:, 0, :, 0] + g16[:, 0, :, 1] + g16[:, 1, :, 0] + g16[:, 1, :, 1]) >> 2).astype(np.uint8)
    return cv2.resize(gray, (ow, oh), interpolation=cv2.INTER_AREA)


_SNAP_LUTS: dict[int, np.ndarray] = {}


def _get_snap_lut(feather: int) -> np.ndarray:
    """Cached 257-entry LUT for OpenFocus B feather snapping (eliminates per-pixel pow())."""
    lut = _SNAP_LUTS.get(feather)
    if lut is not None:
        return lut
    exponent = (13.0 - float(feather)) / 3.0
    t = np.linspace(0.0, 1.0, 257, dtype=np.float32)
    lower = t <= 0.5
    out = np.empty_like(t)
    out[lower] = 0.5 * np.power(np.clip(t[lower] * 2.0, 0.0, 1.0), exponent)
    out[~lower] = 1.0 - 0.5 * np.power(np.clip((1.0 - t[~lower]) * 2.0, 0.0, 1.0), exponent)
    _SNAP_LUTS[feather] = out
    return out


def _snap_fractional_depth(depth: np.ndarray, feather: int) -> np.ndarray:
    """Apply OpenFocus B feather snapping to continuous frame indices via cached LUT."""
    if feather >= 10:
        return depth
    lut = _get_snap_lut(int(feather))
    base = np.floor(depth)
    idx = np.clip(np.rint((depth - base) * np.float32(256.0)).astype(np.int32), 0, 256)
    return base + lut[idx]


def _bgr_mean_gray_u8(bgr: np.ndarray) -> np.ndarray:
    """Fast equal-channel uint8 grayscale ``(B + G + R) // 3`` matching OpenFocus."""
    acc = bgr[:, :, 0].astype(np.uint16)
    acc += bgr[:, :, 1]
    acc += bgr[:, :, 2]
    # Exact rounded divide by 3 using fixed-point multiply: ((acc * 21846) + 32768) >> 16
    return ((acc.astype(np.uint32) * np.uint32(21846) + np.uint32(32768)) >> np.uint32(16)).astype(np.uint8)


def _bgr_mean_gray_f32(bgr: np.ndarray) -> np.ndarray:
    """Fast equal-channel float32 grayscale ``(B + G + R) / 3.0`` matching OpenFocus."""
    acc = bgr[:, :, 0].astype(np.uint16)
    acc += bgr[:, :, 1]
    acc += bgr[:, :, 2]
    return acc.astype(np.float32) * np.float32(1.0 / 3.0)


def _histogram_from_indices(indices: np.ndarray, n_total: int, start: int, end: int) -> np.ndarray:
    """Build length-N normalized float32 depth histogram aligned to full stack indices."""
    hist = np.zeros(n_total, dtype=np.float32)
    span = end - start + 1
    if span <= 0 or indices.size == 0:
        return hist
    counts = np.bincount(indices.ravel(), minlength=span)[:span].astype(np.float32)
    total = float(counts.sum())
    if total > 0.0:
        hist[start : end + 1] = counts / np.float32(total)
    return hist


def _histogram_from_continuous_depth(depth: np.ndarray, n_total: int, start: int, end: int) -> np.ndarray:
    """Build length-N normalized float32 depth histogram from fractional depth map."""
    hist = np.zeros(n_total, dtype=np.float32)
    span = end - start + 1
    if span <= 0 or depth.size == 0:
        return hist
    if span == 1:
        hist[start] = 1.0
        return hist
    flat = np.clip(depth.ravel(), 0.0, float(span - 1))
    i0 = np.floor(flat).astype(np.int32)
    i1 = np.minimum(i0 + 1, span - 1)
    w1 = (flat - i0).astype(np.float32)
    w0 = np.float32(1.0) - w1
    c0 = np.bincount(i0, weights=w0, minlength=span)[:span]
    c1 = np.bincount(i1, weights=w1, minlength=span)[:span]
    counts = (c0 + c1).astype(np.float32)
    total = float(counts.sum())
    if total > 0.0:
        hist[start : end + 1] = counts / np.float32(total)
    return hist


def _gather_color_indexed(
    stack_bgr: np.ndarray,
    indices: np.ndarray,
    pix_indices: np.ndarray | None = None,
    *,
    pool: ThreadPoolExecutor | None = None,
    workers: int = 1,
) -> np.ndarray:
    """Gather (H, W, 3) uint8 pixels from ``stack_bgr[indices, y, x]`` in parallel row bands."""
    m, h, w, c = stack_bgr.shape
    if _HAS_NUMBA and c == 3:
        out = np.empty((h, w, 3), dtype=np.uint8)
        if pool is not None and workers > 1 and h * w >= 16384 and h >= workers:
            list(pool.map(lambda r: _nb_gather_indexed_band(stack_bgr, indices, out, r[0], r[1]), _chunk_ranges(h, workers)))
        else:
            _nb_gather_indexed_band(stack_bgr, indices, out, 0, h)
        return out

    if pool is not None and workers > 1 and h * w >= 32768 and h >= workers:
        out = np.empty((h, w, c), dtype=np.uint8)
        xx = np.arange(w, dtype=np.int32)[None, :]

        def _band(rng: tuple[int, int]) -> None:
            rs, re = rng
            sub_idx = np.clip(indices[rs:re].astype(np.int32, copy=False), 0, m - 1)
            yy = np.arange(rs, re, dtype=np.int32)[:, None]
            out[rs:re] = stack_bgr[sub_idx, yy, xx]

        list(pool.map(_band, _chunk_ranges(h, workers)))
        return out

    hw = h * w
    flat_stack = stack_bgr.reshape(m * hw, c)
    pix = np.arange(hw, dtype=np.int32) if pix_indices is None else pix_indices
    idx = np.clip(indices.ravel().astype(np.int32), 0, m - 1)
    idx *= hw
    idx += pix
    return np.ascontiguousarray(flat_stack[idx].reshape(h, w, c))


def _gather_color_continuous(
    stack_bgr: np.ndarray,
    depth: np.ndarray,
    pix_indices: np.ndarray | None = None,
    *,
    pool: ThreadPoolExecutor | None = None,
    workers: int = 1,
) -> np.ndarray:
    """Linearly blend adjacent slices from ``stack_bgr`` according to continuous ``depth``."""
    m, h, w, c = stack_bgr.shape
    if m == 1:
        return np.ascontiguousarray(stack_bgr[0])

    if _HAS_NUMBA and c == 3:
        out = np.empty((h, w, 3), dtype=np.uint8)
        depth_f32 = depth if depth.dtype == np.float32 else depth.astype(np.float32)
        if pool is not None and workers > 1 and h * w >= 16384 and h >= workers:
            list(pool.map(lambda r: _nb_gather_continuous_band(stack_bgr, depth_f32, out, r[0], r[1]), _chunk_ranges(h, workers)))
        else:
            _nb_gather_continuous_band(stack_bgr, depth_f32, out, 0, h)
        return out

    if pool is not None and workers > 1 and h * w >= 32768 and h >= workers:
        out = np.empty((h, w, c), dtype=np.uint8)
        xx = np.arange(w, dtype=np.int32)[None, :]
        max_f = np.float32(m - 1)

        def _band(rng: tuple[int, int]) -> None:
            rs, re = rng
            d_band = np.clip(depth[rs:re], np.float32(0.0), max_f)
            i0 = np.floor(d_band).astype(np.int32)
            i1 = np.minimum(i0 + 1, m - 1)
            w1 = np.rint((d_band - i0) * np.float32(256.0)).astype(np.uint16)[:, :, None]
            w0 = np.uint16(256) - w1
            yy = np.arange(rs, re, dtype=np.int32)[:, None]
            c0 = stack_bgr[i0, yy, xx].astype(np.uint16)
            c1 = stack_bgr[i1, yy, xx].astype(np.uint16)
            c0 *= w0
            c1 *= w1
            c0 += c1
            c0 += np.uint16(128)
            c0 >>= np.uint16(8)
            out[rs:re] = c0.astype(np.uint8)

        list(pool.map(_band, _chunk_ranges(h, workers)))
        return out

    hw = h * w
    flat_stack = stack_bgr.reshape(m * hw, c)
    pix = np.arange(hw, dtype=np.int32) if pix_indices is None else pix_indices
    d_flat = np.clip(depth.ravel(), 0.0, float(m - 1))
    i0 = np.floor(d_flat).astype(np.int32)
    i1 = np.minimum(i0 + 1, m - 1)
    w1 = np.rint((d_flat - i0) * np.float32(256.0)).astype(np.uint16)[:, None]
    w0 = np.uint16(256) - w1
    i0 *= hw
    i0 += pix
    i1 *= hw
    i1 += pix
    c0 = flat_stack[i0].astype(np.uint16)
    c1 = flat_stack[i1].astype(np.uint16)
    c0 *= w0
    c1 *= w1
    c0 += c1
    c0 += np.uint16(128)
    c0 >>= np.uint16(8)
    return np.ascontiguousarray(c0.astype(np.uint8).reshape(h, w, c))


def _gather_normalized_detail_parallel(
    fine_stack: np.ndarray,
    coarse_stack: np.ndarray,
    winner: np.ndarray,
    target_hw: tuple[int, int],
    *,
    pool: ThreadPoolExecutor | None = None,
    workers: int = 1,
) -> np.ndarray:
    """Fused parallel row-band gather + bilinear coarse upsample + normalized detail.

    Computes ``(fine_win - up_win) / (up_win + 0.1)`` in small L2-resident row
    strips, eliminating full-frame intermediate allocations and cutting cache
    misses on deep stacks.
    """
    m, ch, cw, channels = coarse_stack.shape
    th, tw = target_hw

    sx = (np.arange(tw, dtype=np.float32) + np.float32(0.5)) * np.float32(cw / float(tw)) - np.float32(0.5)
    sy = (np.arange(th, dtype=np.float32) + np.float32(0.5)) * np.float32(ch / float(th)) - np.float32(0.5)
    x0 = np.floor(sx).astype(np.int32)
    y0 = np.floor(sy).astype(np.int32)
    fx = np.clip(sx - x0, 0.0, 1.0).astype(np.float32)
    fy = np.clip(sy - y0, 0.0, 1.0).astype(np.float32)
    x1 = np.clip(x0 + 1, 0, cw - 1)
    y1 = np.clip(y0 + 1, 0, ch - 1)
    x0 = np.clip(x0, 0, cw - 1)
    y0 = np.clip(y0, 0, ch - 1)

    detail_out = np.empty((th, tw, channels), dtype=np.float32)

    if _HAS_NUMBA and channels == 3:
        if pool is not None and workers > 1 and th * tw >= 16384 and th >= workers:
            list(
                pool.map(
                    lambda r: _nb_gather_normalized_detail_band(
                        fine_stack, coarse_stack, winner, x0, x1, fx, y0, y1, fy, detail_out, r[0], r[1]
                    ),
                    _chunk_ranges(th, workers),
                )
            )
        else:
            _nb_gather_normalized_detail_band(
                fine_stack, coarse_stack, winner, x0, x1, fx, y0, y1, fy, detail_out, 0, th
            )
        return detail_out

    gx = np.float32(1.0) - fx
    gy = np.float32(1.0) - fy
    x0_row = x0[None, :]
    x1_row = x1[None, :]
    fx_row = fx[None, :]
    gx_row = gx[None, :]
    xx_fine = np.arange(tw, dtype=np.int32)[None, :]
    inv255 = np.float32(1.0 / 255.0)
    eps_01 = np.float32(0.1)

    def _band(rng: tuple[int, int]) -> None:
        rs, re = rng
        sw = np.clip(winner[rs:re].astype(np.int32, copy=False), 0, m - 1)
        ry0 = y0[rs:re, None]
        ry1 = y1[rs:re, None]
        rgy = gy[rs:re, None]
        rfy = fy[rs:re, None]

        w00 = (rgy * gx_row)[:, :, None]
        w01 = (rgy * fx_row)[:, :, None]
        w10 = (rfy * gx_row)[:, :, None]
        w11 = (rfy * fx_row)[:, :, None]

        up = coarse_stack[sw, ry0, x0_row].astype(np.float32)
        up *= w00
        tmp = coarse_stack[sw, ry0, x1_row].astype(np.float32)
        tmp *= w01
        up += tmp
        tmp = coarse_stack[sw, ry1, x0_row].astype(np.float32)
        tmp *= w10
        up += tmp
        tmp = coarse_stack[sw, ry1, x1_row].astype(np.float32)
        tmp *= w11
        up += tmp
        up *= inv255

        yy_fine = np.arange(rs, re, dtype=np.int32)[:, None]
        fine = fine_stack[sw, yy_fine, xx_fine].astype(np.float32)
        fine *= inv255
        fine -= up
        up += eps_01
        np.divide(fine, up, out=detail_out[rs:re])

    if pool is not None and workers > 1 and th * tw >= 16384 and th >= workers:
        list(pool.map(_band, _chunk_ranges(th, workers)))
    else:
        _band((0, th))
    return detail_out


def _detail_energy_half(gray_u8: np.ndarray) -> np.ndarray:
    """Compute OpenFocus B high-frequency 2x2 detail energy pooled onto (H/2, W/2)."""
    h, w = gray_u8.shape
    hh, hw = max(1, h // 2), max(1, w // 2)
    y0 = np.arange(hh) * 2
    y1 = np.minimum(y0 + 1, h - 1)
    x0 = np.arange(hw) * 2
    x1 = np.minimum(x0 + 1, w - 1)

    g = gray_u8.astype(np.float32)
    a = g[y0[:, None], x0[None, :]]
    b = g[y0[:, None], x1[None, :]]
    c = g[y1[:, None], x0[None, :]]
    d = g[y1[:, None], x1[None, :]]
    mean = (a + b + c + d) * np.float32(0.25)

    def _norm_diff(v: np.ndarray) -> np.ndarray:
        denom = np.maximum(v, mean) + np.float32(25.5)
        return np.abs(v - mean) / denom

    energy = (_norm_diff(a) + _norm_diff(b) + _norm_diff(c) + _norm_diff(d)) * np.float32(0.25)
    smoothed = cv2.blur(energy, (5, 5), borderType=cv2.BORDER_REFLECT_101)
    return np.clip(smoothed * np.float32(65535.0), 0.0, 65535.0).astype(np.uint16)


def _fast_blur_f32(src: np.ndarray, sigma: float, dst: np.ndarray, tmp: np.ndarray) -> np.ndarray:
    """Fast separable blur: exact Gaussian for small sigma, O(1) 2-pass boxFilter for large sigma."""
    if sigma <= 3.0:
        cv2.GaussianBlur(src, (0, 0), sigma, dst=dst, borderType=cv2.BORDER_REFLECT_101)
        return dst
    # 2-pass box filter with ksize ≈ round(sqrt(6) * sigma) | 1 matches Gaussian variance in O(1) time.
    k = max(3, int(round(sigma * 2.4494897)) | 1)
    cv2.boxFilter(src, -1, (k, k), dst=tmp, borderType=cv2.BORDER_REFLECT_101)
    cv2.boxFilter(tmp, -1, (k, k), dst=dst, borderType=cv2.BORDER_REFLECT_101)
    return dst


def _chunk_ranges(total: int, chunks: int) -> list[tuple[int, int]]:
    chunks = max(1, min(chunks, total))
    step = (total + chunks - 1) // chunks
    return [(i, min(total, i + step)) for i in range(0, total, step)]


class LivePreviewSession:
    """Aligned compact proxy stack + lazy method caches for real-time color preview.

    Parameters
    ----------
    sources:
        Sequence of ``SourceFrame``, ``ProcessedFrame``, file paths, or ``np.ndarray`` frames.
    size:
        Preview size preset (``"small"`` = 480px, ``"medium"`` = 720px, ``"large"`` = 1024px)
        or an explicit integer long edge.
    align_method:
        Alignment strategy when no cached transforms are provided (``"none"``, ``"ecc"``,
        ``"homography"``, ``"openfocus"``, ``"both"``, ``"translation"``).
    cached_transforms:
        Optional cached alignment plan or sequence of 3x3 / 2x3 matrices in full-resolution
        coordinates. Scaled mathematically to proxy coordinates without re-running registration.
    aligned_frames:
        Optional sequence of already-aligned frames (e.g. ``window.aligned_images``). If they
        carry ``PerspectiveWarp`` transforms, those transforms are extracted and scaled to proxy
        coordinates; otherwise pixel frames are downscaled directly.
    cancel_check:
        Optional zero-arg callable returning ``True`` when cancellation is requested.
    progress_cb:
        Optional callback ``(done: int, total: int, stage: str) -> None`` invoked during
        proxy loading (``"load"``), alignment (``"align"``), and warping (``"warp"``).
    max_workers:
        Optional thread-pool cap for parallel proxy loading, alignment, and fusion.
    """

    def __init__(
        self,
        sources: Sequence[Any],
        *,
        size: str | int = DEFAULT_PREVIEW_SIZE,
        align_method: str = "ecc",
        cached_transforms: Any = None,
        aligned_frames: Sequence[Any] | None = None,
        cancel_check: Callable[[], bool] | None = None,
        progress_cb: Callable[[int, int, str], None] | None = None,
        max_workers: int | None = None,
        max_cache_bytes: int | None = None,
    ) -> None:
        if not sources or len(sources) < 2:
            raise ValueError("LivePreviewSession requires at least 2 source frames")

        self._lock = threading.RLock()
        self._closed = False
        self._size_name, self._target_edge = _resolve_target_edge(size)
        self._align_method = (align_method or "none").lower().strip()
        cpu_count = os.cpu_count() or 4
        self._io_workers = max(1, min(_MAX_IO_WORKERS, max_workers or cpu_count))
        self._compute_workers = max(1, min(_MAX_COMPUTE_WORKERS, max_workers or cpu_count))
        self._max_cache_bytes = (
            _DEFAULT_MAX_CACHE_BYTES
            if max_cache_bytes is None
            else max(16 * 1024 * 1024, int(max_cache_bytes))
        )
        self._pool: ThreadPoolExecutor | None = ThreadPoolExecutor(
            max_workers=self._compute_workers,
            thread_name_prefix="live-preview-fuse",
        )

        # Core proxy buffers (populated below). No persistent float32 grayscale stack —
        # grayscale is derived on the fly per active method to save ~113 MB on 92 frames.
        self._proxy_bgr: np.ndarray | None = None  # [N, H, W, 3] uint8
        self._draft_bgr: np.ndarray | None = None  # [N, ceil(H/2), ceil(W/2), 3] uint8 (lazy / shared with C L1)
        self._pix_indices: np.ndarray | None = None  # [H*W] int32 cached gather offsets
        self._source_shape: tuple[int, int] = (0, 0)
        self._used_cached_alignment: bool = False

        # Lazy per-method caches with LRU eviction across methods.
        self._method_cache_lru: list[str] = []
        self._a_burt_levels: list[np.ndarray] | None = None  # list of [N, H_k, W_k] uint8
        self._a_bg_mean_cache: OrderedDict[tuple[int, int, bool], np.ndarray] = OrderedDict()
        self._b_gray_half: np.ndarray | None = None  # [N, H/2, W/2] float32
        self._b_detail_half: np.ndarray | None = None  # [N, H/2, W/2] uint16
        self._b_detail_top2_cache: OrderedDict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = OrderedDict()
        self._b_activity_cache: OrderedDict[tuple[int, int, int], tuple[Any, ...]] = OrderedDict()
        self._b_draft_activity_cache: OrderedDict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]] = OrderedDict()
        self._b_smooth_cache: OrderedDict[tuple[int, float, int, int], np.ndarray] = OrderedDict()
        self._c_gauss_levels: list[np.ndarray] | None = None  # [1..L] uint8 [N, H_l, W_l, 3]
        self._c_weight_levels: list[np.ndarray] | None = None  # [0..L-1] uint8 [N, H_l, W_l]
        self._c_level_shapes: list[tuple[int, int]] | None = None

        from core.registration import RegistrationCancelled
        from core.resource_policy import frame_ram_budget, heavy_job, probe_memory

        try:
            _check_cancel(cancel_check)

            with heavy_job(cancel_check):
                snapshot = probe_memory()
                self._max_cache_bytes = min(self._max_cache_bytes, frame_ram_budget(snapshot))
                self._prepare(
                    sources=sources,
                    cached_transforms=cached_transforms,
                    aligned_frames=aligned_frames,
                    cancel_check=cancel_check,
                    progress_cb=progress_cb,
                    snapshot=snapshot,
                )
        except (RegistrationCancelled, InterruptedError) as exc:
            self.close()
            if cancel_check is not None and cancel_check():
                raise LivePreviewCancelled("Live preview operation cancelled") from exc
            raise
        except BaseException:
            self.close()
            raise

    # ------------------------------------------------------------------
    # Public properties & lifecycle
    # ------------------------------------------------------------------

    @property
    def frame_count(self) -> int:
        return 0 if self._proxy_bgr is None else int(self._proxy_bgr.shape[0])

    @property
    def proxy_shape(self) -> tuple[int, int, int]:
        """Proxy frame shape as ``(height, width, channels)``."""
        if self._proxy_bgr is None:
            return (0, 0, 0)
        return (
            int(self._proxy_bgr.shape[1]),
            int(self._proxy_bgr.shape[2]),
            int(self._proxy_bgr.shape[3]),
        )

    @property
    def proxy_size(self) -> tuple[int, int]:
        """Proxy frame dimensions as ``(width, height)``."""
        if self._proxy_bgr is None:
            return (0, 0)
        return (int(self._proxy_bgr.shape[2]), int(self._proxy_bgr.shape[1]))

    @property
    def source_shape(self) -> tuple[int, int]:
        """Full-resolution source dimensions as ``(height, width)``."""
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

    @property
    def approx_memory_bytes(self) -> int:
        """Approximate memory currently held by proxy stacks and fusion caches."""
        with self._lock:
            seen: set[int] = set()
            total = 0

            def _add(arr: Any) -> None:
                nonlocal total
                if isinstance(arr, np.ndarray):
                    aid = id(arr)
                    if aid not in seen:
                        seen.add(aid)
                        total += int(arr.nbytes)

            for arr in (self._proxy_bgr, self._draft_bgr, self._pix_indices,
                        self._b_gray_half, self._b_detail_half):
                _add(arr)
            if self._a_burt_levels is not None:
                for a in self._a_burt_levels:
                    _add(a)
            for arr in self._a_bg_mean_cache.values():
                _add(arr)
            if self._c_gauss_levels is not None:
                for a in self._c_gauss_levels:
                    _add(a)
            if self._c_weight_levels is not None:
                for a in self._c_weight_levels:
                    _add(a)
            for cache in (self._b_detail_top2_cache, self._b_activity_cache,
                          self._b_draft_activity_cache):
                for entry in cache.values():
                    for arr in entry:
                        _add(arr)
            for arr in self._b_smooth_cache.values():
                _add(arr)
            return total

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
            self._b_gray_half = None
            self._b_detail_half = None
            self._b_detail_top2_cache.clear()
            self._b_activity_cache.clear()
            self._b_draft_activity_cache.clear()
            self._b_smooth_cache.clear()
        elif method == "openfocus_c":
            self._c_gauss_levels = None
            self._c_weight_levels = None
            self._c_level_shapes = None

    def _enforce_memory_budget(self, incoming_method: str, incoming_bytes: int) -> None:
        """Evict least-recently-used inactive method caches before exceeding budget."""
        evicted = False
        while (
            self._method_cache_lru
            and self.approx_memory_bytes + incoming_bytes > self._max_cache_bytes
        ):
            victim = next((m for m in self._method_cache_lru if m != incoming_method), None)
            if victim is None:
                break
            self._evict_method_cache(victim)
            evicted = True
        # If still over budget and a separate draft buffer isn't needed for incoming C, drop it.
        if (
            self._draft_bgr is not None
            and incoming_method != "openfocus_c"
            and self.approx_memory_bytes + incoming_bytes > self._max_cache_bytes
        ):
            self._draft_bgr = None
            evicted = True
        if evicted:
            gc.collect()

    def _trim_render_caches(self, method: str) -> None:
        self._enforce_memory_budget(method, 0)
        for cache in (self._a_bg_mean_cache, self._b_smooth_cache, self._b_activity_cache,
                      self._b_draft_activity_cache, self._b_detail_top2_cache):
            while cache and self.approx_memory_bytes > self._max_cache_bytes:
                cache.popitem(last=False)

    def _pool_map(self, fn: Callable[[Any], Any], items: Iterable[Any]) -> Iterator[Any]:
        """Yield ``fn(item)`` in order on the bounded pool, draining started tasks on abort."""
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
            pending = [f for f in futures if not f.done()]
            if pending:
                wait(pending)

    def _ensure_draft_bgr(self, cancel_check: Callable[[], bool] | None) -> np.ndarray:
        """Return compact 0.5x aligned uint8 BGR stack (reuses OpenFocus C L1 when warm)."""
        if self._draft_bgr is not None:
            return self._draft_bgr
        if self._c_gauss_levels is not None and len(self._c_gauss_levels) > 0:
            self._draft_bgr = self._c_gauss_levels[0]
            return self._draft_bgr
        proxy_bgr = self._proxy_bgr
        assert proxy_bgr is not None
        n, h, w, _ = proxy_bgr.shape
        dh, dw = max(1, (h + 1) // 2), max(1, (w + 1) // 2)
        draft_bytes = n * dh * dw * 3
        # Evict inactive method caches if adding draft stack would cross the budget.
        active = self._method_cache_lru[-1] if self._method_cache_lru else ""
        if self.approx_memory_bytes + draft_bytes > self._max_cache_bytes:
            for victim in list(self._method_cache_lru):
                if victim != active and self.approx_memory_bytes + draft_bytes > self._max_cache_bytes:
                    self._evict_method_cache(victim)

        draft = np.empty((n, dh, dw, 3), dtype=np.uint8)

        def _down_chunk(rng: tuple[int, int]) -> None:
            s_i, e_i = rng
            for i in range(s_i, e_i):
                _check_cancel(cancel_check)
                cv2.resize(
                    proxy_bgr[i],
                    (dw, dh),
                    dst=draft[i],
                    interpolation=cv2.INTER_AREA,
                )
            _check_cancel(cancel_check)

        list(self._pool_map(_down_chunk, _chunk_ranges(n, self._compute_workers)))
        _check_cancel(cancel_check)
        self._draft_bgr = draft
        return draft

    def get_source_frame(self, index: int) -> np.ndarray:
        """Return aligned uint8 BGR proxy slice at ``index`` in < 1 ms."""
        proxy = self._proxy_bgr
        if proxy is None:
            raise RuntimeError("LivePreviewSession has been closed")
        if not 0 <= index < len(proxy):
            raise IndexError(f"Source frame index {index} out of range [0, {len(proxy) - 1}]")
        return proxy[index]

    def get_source_frame_rgb(self, index: int) -> np.ndarray:
        """Return aligned uint8 RGB proxy slice at ``index``."""
        return np.ascontiguousarray(self.get_source_frame(index)[:, :, ::-1])

    def close(self) -> None:
        """Release all proxy stacks, caches, and worker threads immediately."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            pool = self._pool
            self._pool = None
            self._proxy_bgr = None
            self._draft_bgr = None
            self._pix_indices = None
            self._method_cache_lru.clear()
            self._a_burt_levels = None
            self._a_bg_mean_cache.clear()
            self._b_gray_half = None
            self._b_detail_half = None
            self._b_detail_top2_cache.clear()
            self._b_activity_cache.clear()
            self._b_draft_activity_cache.clear()
            self._b_smooth_cache.clear()
            self._c_gauss_levels = None
            self._c_weight_levels = None
            self._c_level_shapes = None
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

    # ------------------------------------------------------------------
    # Initialization: proxy acquisition + one-time alignment
    # ------------------------------------------------------------------

    def _prepare(
        self,
        *,
        sources: Sequence[Any],
        cached_transforms: Any,
        aligned_frames: Sequence[Any] | None,
        cancel_check: Callable[[], bool] | None,
        progress_cb: Callable[[int, int, str], None] | None,
        snapshot,
    ) -> None:
        n = len(sources)
        _check_cancel(cancel_check)

        # Inspect aligned_frames / sources for reusable transform descriptors first.
        extracted = None
        if cached_transforms is None and aligned_frames is not None and len(aligned_frames) == n:
            extracted = extract_cached_transforms(aligned_frames)
        if cached_transforms is None and extracted is None:
            extracted = extract_cached_transforms(sources)

        use_already_aligned_pixels = (
            cached_transforms is None
            and extracted is None
            and aligned_frames is not None
            and len(aligned_frames) == n
        )

        load_items = aligned_frames if use_already_aligned_pixels else sources
        unwrap_processed = (cached_transforms is not None or extracted is not None)
        exposure_gains: tuple[tuple[Any, ...], ...] | None = None
        if isinstance(extracted, _NormalizedTransforms) and extracted.exposure_gains is not None:
            exposure_gains = extracted.exposure_gains
        else:
            from core.source_frames import ProcessedFrame

            if any(isinstance(item, ProcessedFrame) for item in load_items):
                inspected = [_inspect_processed_frame(item) for item in load_items]
                if unwrap_processed:
                    exposure_gains = tuple(tuple(exp) for _, _, exp, _ in inspected)
                elif all(ok and not stg for _, stg, _, ok in inspected):
                    unwrap_processed = True
                    exposure_gains = tuple(tuple(exp) for _, _, exp, _ in inspected)

        from core.resource_policy import require_memory
        from core.source_frames import scan_source

        first_item = load_items[0]
        if isinstance(first_item, (str, os.PathLike)):
            first_item = scan_source(first_item, header_only=True, page_index=0, should_cancel=cancel_check)[0]
        first = _unwrap_source_descriptor(first_item) if unwrap_processed else first_item
        height, width = first.shape[:2]
        max_edge = max(height, width)
        edge = min(self._target_edge, max_edge)
        # Two color stacks during warping or color + float32 gray during
        # alignment, plus pixel offsets and the largest retained method cache.
        bytes_per_pixel = 7 * n + 4
        pixels = self._max_cache_bytes // bytes_per_pixel
        scale = min(edge / max_edge, math.sqrt(pixels / (height * width)))
        edge = min(edge, max(1, int(max_edge * scale)))
        min_edge = min(32, self._target_edge, max_edge)
        edge = max(edge, min_edge)
        while True:
            base_h = max(1, round(height * edge / max_edge))
            base_w = max(1, round(width * edge / max_edge))
            working_bytes = base_h * base_w * bytes_per_pixel
            if working_bytes <= self._max_cache_bytes or edge == min_edge:
                break
            edge -= 1
        require_memory(working_bytes, snapshot=snapshot, user_limit=self._max_cache_bytes)

        # Fill the final-sized proxy stack directly instead of retaining every
        # decoded proxy and then stacking all of them into a second buffer.
        decode_lock = threading.Lock()
        first_proxy, self._source_shape = _load_single_proxy(
            first_item,
            edge,
            cancel_check=cancel_check,
            unwrap_processed=unwrap_processed,
            exposure_procs=exposure_gains[0] if exposure_gains else (),
        )
        if progress_cb is not None:
            progress_cb(1, n, "load")
        base_h, base_w = first_proxy.shape[:2]
        require_memory(base_h * base_w * bytes_per_pixel, snapshot=snapshot,
                       user_limit=self._max_cache_bytes)
        proxy_stack = np.empty((n, base_h, base_w, 3), dtype=np.uint8)
        proxy_stack[0] = first_proxy
        del first_proxy

        def _load_one(idx: int) -> None:
            img, _ = _load_single_proxy(
                load_items[idx],
                edge,
                cancel_check=cancel_check,
                unwrap_processed=unwrap_processed,
                decode_lock=decode_lock,
                exposure_procs=exposure_gains[idx] if exposure_gains else (),
            )
            if img.shape[:2] == (base_h, base_w):
                proxy_stack[idx] = img
            else:
                cv2.resize(img, (base_w, base_h), dst=proxy_stack[idx], interpolation=cv2.INTER_AREA)

        with ThreadPoolExecutor(max_workers=self._io_workers, thread_name_prefix="live-load") as io_pool:
            for done, _ in enumerate(io_pool.map(_load_one, range(1, n)), start=2):
                if progress_cb is not None and (done == n or done % 2 == 0 or n <= 16):
                    progress_cb(done, n, "load")
        _check_cancel(cancel_check)

        # 2. One-time proxy alignment (reuse cached transforms or align at proxy resolution).
        normalized_cached = _normalize_cached_transforms(
            cached_transforms if cached_transforms is not None else extracted,
            count=n,
            fallback_src_shape=self._source_shape,
        )

        if use_already_aligned_pixels:
            self._used_cached_alignment = True
            aligned_stack = proxy_stack
        elif normalized_cached is not None:
            self._used_cached_alignment = True
            aligned_stack = self._apply_cached_transforms(
                proxy_stack,
                normalized_cached,
                cancel_check=cancel_check,
                progress_cb=progress_cb,
            )
        elif self._align_method == "none":
            self._used_cached_alignment = False
            aligned_stack = proxy_stack
        else:
            self._used_cached_alignment = False
            matrices = _estimate_proxy_alignment(
                proxy_stack,
                self._align_method,
                workers=self._compute_workers,
                cancel_check=cancel_check,
                progress_cb=progress_cb,
            )
            aligned_stack = self._warp_proxy_stack(
                proxy_stack,
                matrices,
                dst_size=None,
                pre_cropped=False,
                cancel_check=cancel_check,
                progress_cb=progress_cb,
            )

        del proxy_stack
        _check_cancel(cancel_check)
        self._proxy_bgr = aligned_stack

        _n_f, h_f, w_f, _ = self._proxy_bgr.shape
        self._pix_indices = np.arange(h_f * w_f, dtype=np.int32)

    def _apply_cached_transforms(
        self,
        proxy_list: np.ndarray,
        cached: _NormalizedTransforms,
        *,
        cancel_check: Callable[[], bool] | None,
        progress_cb: Callable[[int, int, str], None] | None,
    ) -> np.ndarray:
        h_p, w_p = proxy_list[0].shape[:2]
        h_src, w_src = cached.src_shape
        if cached.pre_cropped and cached.dst_size is not None:
            w_dst_full, h_dst_full = cached.dst_size
            sx = w_p / max(float(w_src), 1.0)
            sy = h_p / max(float(h_src), 1.0)
            dst_w_p = max(1, int(round(w_dst_full * sx)))
            dst_h_p = max(1, int(round(h_dst_full * sy)))
            scaled_mats = [
                _scale_matrix(
                    m,
                    src_from=(h_src, w_src),
                    src_to=(h_p, w_p),
                    dst_from=(h_dst_full, w_dst_full),
                    dst_to=(dst_h_p, dst_w_p),
                )
                for m in cached.matrices
            ]
            return self._warp_proxy_stack(
                proxy_list,
                scaled_mats,
                dst_size=(dst_w_p, dst_h_p),
                pre_cropped=True,
                cancel_check=cancel_check,
                progress_cb=progress_cb,
            )

        scaled_mats = [
            _scale_matrix(m, src_from=(h_src, w_src), src_to=(h_p, w_p))
            for m in cached.matrices
        ]
        return self._warp_proxy_stack(
            proxy_list,
            scaled_mats,
            dst_size=None,
            pre_cropped=False,
            cancel_check=cancel_check,
            progress_cb=progress_cb,
        )

    def _warp_proxy_stack(
        self,
        proxy_list: np.ndarray,
        matrices: Sequence[np.ndarray],
        *,
        dst_size: tuple[int, int] | None,
        pre_cropped: bool,
        cancel_check: Callable[[], bool] | None,
        progress_cb: Callable[[int, int, str], None] | None,
    ) -> np.ndarray:
        n = len(proxy_list)
        h_p, w_p = proxy_list[0].shape[:2]

        if pre_cropped and dst_size is not None:
            out_w, out_h = dst_size
            final_mats = list(matrices)
        else:
            top, bottom, left, right = _valid_crop_from_matrices(matrices, (h_p, w_p), margin=1)
            out_w, out_h = right - left, bottom - top
            if left != 0 or top != 0:
                crop_shift = np.array(
                    [[1.0, 0.0, float(-left)], [0.0, 1.0, float(-top)], [0.0, 0.0, 1.0]],
                    dtype=np.float64,
                )
                final_mats = [crop_shift @ m for m in matrices]
            else:
                final_mats = list(matrices)

        from core.resource_policy import require_memory

        out_pixels = out_h * out_w
        required = max((7 * n + 4) * out_pixels, proxy_list.nbytes + n * out_pixels * 3)
        require_memory(required, user_limit=self._max_cache_bytes)
        out = np.empty((n, out_h, out_w, 3), dtype=np.uint8)
        eye3 = np.eye(3, dtype=np.float64)

        def _warp_one(idx: int) -> int:
            _check_cancel(cancel_check)
            mat = final_mats[idx]
            src = proxy_list[idx]
            if out_h == h_p and out_w == w_p and np.allclose(mat, eye3, atol=1e-4):
                out[idx] = src
            elif abs(mat[2, 0]) < 1e-9 and abs(mat[2, 1]) < 1e-9 and abs(mat[2, 2] - 1.0) < 1e-6:
                cv2.warpAffine(
                    src,
                    mat[:2, :],
                    (out_w, out_h),
                    dst=out[idx],
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE,
                )
            else:
                cv2.warpPerspective(
                    src,
                    mat,
                    (out_w, out_h),
                    dst=out[idx],
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE,
                )
            return idx

        done = 0
        for _ in self._pool_map(_warp_one, range(n)):
            done += 1
            if progress_cb is not None and (done == n or done % 8 == 0):
                progress_cb(done, n, "warp")
        return out

    # ------------------------------------------------------------------
    # Public real-time fusion entry point
    # ------------------------------------------------------------------

    def render(
        self,
        request: LivePreviewRequest | None = None,
        *,
        cancel_check: Callable[[], bool] | None = None,
    ) -> LivePreviewResult:
        """Fuse the aligned proxy stack with the requested method and parameters."""
        req = LivePreviewRequest() if request is None else request
        t0 = time.perf_counter()

        with self._lock:
            self._ensure_open()
            _check_cancel(cancel_check)
            n = self.frame_count
            start, end = self._resolve_substack_range(req.substack_range, n)
            # Only use draft scale when the proxy has enough resolution to downsample cleanly.
            use_draft = bool(req.draft) and min(self.proxy_size) >= 64

            # Fast path for a single-frame substack.
            if start == end:
                assert self._proxy_bgr is not None
                if use_draft:
                    draft_bgr = self._ensure_draft_bgr(cancel_check)
                    img = np.ascontiguousarray(draft_bgr[start].copy())
                else:
                    img = np.ascontiguousarray(self._proxy_bgr[start].copy())
                hist = np.zeros(n, dtype=np.float32)
                hist[start] = 1.0
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return LivePreviewResult(
                    image_bgr=img,
                    depth_histogram=hist,
                    elapsed_ms=elapsed_ms,
                    method=req.method,
                    proxy_size=self.proxy_size,
                    used_cached_alignment=self._used_cached_alignment,
                    substack_range=(start, end),
                    is_draft=use_draft,
                )

            fast_key = self._resolve_fast_engine(req.method)
            if fast_key == "openfocus_a":
                img_bgr, hist = self._fuse_openfocus_a(
                    req.radius, start, end, draft=use_draft, cancel_check=cancel_check
                )
            elif fast_key == "openfocus_b":
                img_bgr, hist = self._fuse_openfocus_b(
                    req.radius,
                    req.smoothing,
                    req.feather,
                    start,
                    end,
                    draft=use_draft,
                    cancel_check=cancel_check,
                )
            elif fast_key == "openfocus_c":
                img_bgr, hist = self._fuse_openfocus_c(
                    req.smoothing, start, end, draft=use_draft, cancel_check=cancel_check
                )
            else:
                img_bgr, hist = self._fuse_registered_method(
                    req, start, end, draft=use_draft, cancel_check=cancel_check
                )

            self._trim_render_caches(fast_key or req.method)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return LivePreviewResult(
                image_bgr=img_bgr,
                depth_histogram=hist,
                elapsed_ms=elapsed_ms,
                method=req.method,
                proxy_size=self.proxy_size,
                used_cached_alignment=self._used_cached_alignment,
                substack_range=(start, end),
                is_draft=use_draft,
            )

    @staticmethod
    def _resolve_fast_engine(method: str) -> str | None:
        return _resolve_fast_live_preview_engine(method)

    def _histogram_from_focus(
        self,
        positions: np.ndarray,
        scale: float,
        start: int,
        end: int,
    ) -> np.ndarray:
        sub_n = max(1, end - start + 1)
        pos = np.asarray(positions, dtype=np.float32)
        finite = np.isfinite(pos)
        if not np.any(finite):
            return np.zeros(0, dtype=np.float32)
        denom = float(scale)
        if denom > 0.0 and math.isfinite(denom):
            norm = np.clip(pos[finite] / np.float32(denom), 0.0, 1.0)
        else:
            norm = np.clip(pos[finite], 0.0, 1.0)
        hist = np.zeros(self.frame_count, dtype=np.float32)
        if sub_n == 1:
            hist[start] = 1.0
            return hist
        local_idx = np.clip(np.rint(norm * (sub_n - 1)).astype(np.int64), 0, sub_n - 1)
        counts = np.bincount(local_idx, minlength=sub_n).astype(np.float64)
        total = float(counts.sum())
        if total <= 0.0:
            return np.zeros(0, dtype=np.float32)
        hist[start : end + 1] = (counts / total).astype(np.float32)
        return hist

    def _fuse_registered_method(
        self,
        req: LivePreviewRequest,
        start: int,
        end: int,
        *,
        draft: bool,
        cancel_check: Callable[[], bool] | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        from core.algorithms import get_fusion
        from core.multi_focus_fusion import MultiFocusFusion

        assert self._proxy_bgr is not None
        stack = self._ensure_draft_bgr(cancel_check) if draft else self._proxy_bgr
        frames = [np.ascontiguousarray(stack[i]) for i in range(start, end + 1)]
        spec = get_fusion(req.method)
        params = dict(req.parameters or {})
        captured_focus: tuple[np.ndarray, float] | None = None
        fuse_kwargs: dict[str, Any] = {}
        if spec.depth is not None and spec.depth.render_attached:
            def _capture_focus(positions, scale) -> None:
                nonlocal captured_focus
                captured_focus = (np.asarray(positions), float(scale))
            fuse_kwargs["focus_callback"] = _capture_focus

        fused = MultiFocusFusion(
            algorithm=req.method,
            fusion_parameters=params,
            use_gpu=bool(req.use_gpu),
            tile_enabled=False,
        ).fuse(frames, should_cancel=cancel_check, **fuse_kwargs)
        arr = np.asarray(fused)
        if arr.ndim == 2:
            arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        elif arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[:, :, :3]
        if arr.dtype == np.uint16:
            arr = (arr >> 8).astype(np.uint8)
        elif np.issubdtype(arr.dtype, np.floating):
            arr = np.clip(arr, 0.0, 255.0).astype(np.uint8)
        elif arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        img_bgr = np.ascontiguousarray(arr)
        if captured_focus is not None:
            hist = self._histogram_from_focus(
                captured_focus[0], captured_focus[1], start, end
            )
        else:
            hist = np.zeros(0, dtype=np.float32)
        return img_bgr, hist

    def _resolve_substack_range(
        self,
        substack_range: tuple[int, int] | None,
        n: int,
    ) -> tuple[int, int]:
        if substack_range is None:
            return 0, n - 1
        start, end = int(substack_range[0]), int(substack_range[1])
        if start < 0 or end >= n or start > end:
            raise ValueError(
                f"substack_range {(start, end)} out of bounds for {n} frames"
            )
        return start, end

    # ------------------------------------------------------------------
    # OpenFocus A: Burt pyramid energy + low-detail background blend
    # ------------------------------------------------------------------

    def _ensure_a_cache(self, cancel_check: Callable[[], bool] | None) -> list[np.ndarray]:
        if self._a_burt_levels is not None:
            self._touch_method_cache("openfocus_a")
            return self._a_burt_levels
        proxy_bgr = self._proxy_bgr
        assert proxy_bgr is not None
        n, h, w, _ = proxy_bgr.shape

        # Compute up to 7 Burt levels (sufficient for radius 1..50).
        shapes = [(h, w)]
        for _ in range(6):
            ch, cw = (shapes[-1][0] + 1) // 2, (shapes[-1][1] + 1) // 2
            shapes.append((ch, cw))
            if min(ch, cw) <= 2:
                break
        num_levels = len(shapes)
        incoming_bytes = sum(n * lh * lw for lh, lw in shapes)
        self._enforce_memory_budget("openfocus_a", incoming_bytes)
        levels = [np.empty((n, lh, lw), dtype=np.uint8) for lh, lw in shapes]

        def _build_chunk(rng: tuple[int, int]) -> None:
            s_i, e_i = rng
            for i in range(s_i, e_i):
                _check_cancel(cancel_check)
                cur = _bgr_mean_gray_u8(proxy_bgr[i])
                for lvl in range(num_levels):
                    lh, lw = shapes[lvl]
                    red = _down2_mean_u8(cur)
                    exp = cv2.resize(red, (lw, lh), interpolation=cv2.INTER_LINEAR)
                    # Absolute Burt Laplacian scaled to uint8 (boosted 2x to keep fine texture detail).
                    diff = cv2.absdiff(cur, exp)
                    levels[lvl][i] = cv2.convertScaleAbs(diff, alpha=2.0)
                    cur = red
            _check_cancel(cancel_check)

        try:
            list(self._pool_map(_build_chunk, _chunk_ranges(n, self._compute_workers)))
            _check_cancel(cancel_check)
        except BaseException:
            levels.clear()
            raise
        self._a_burt_levels = levels
        self._touch_method_cache("openfocus_a")
        return levels

    def _get_a_bg_mean(self, bgr_sub: np.ndarray, start: int, end: int, draft: bool) -> np.ndarray:
        key = (start, end, draft)
        cached = self._a_bg_mean_cache.get(key)
        if cached is not None:
            self._a_bg_mean_cache.move_to_end(key)
            return cached
        m = bgr_sub.shape[0]
        sample_step = max(1, m // 16)
        bg_mean = np.rint(bgr_sub[::sample_step].mean(axis=0, dtype=np.float32)).astype(np.uint8)
        self._a_bg_mean_cache[key] = bg_mean
        while len(self._a_bg_mean_cache) > 4:
            self._a_bg_mean_cache.popitem(last=False)
        return bg_mean

    def _fuse_openfocus_a(
        self,
        radius: int,
        start: int,
        end: int,
        *,
        draft: bool = False,
        cancel_check: Callable[[], bool] | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        levels = self._ensure_a_cache(cancel_check)
        assert self._proxy_bgr is not None and self._pool is not None
        n_total = self.frame_count
        has_coarse = len(levels) > 1
        use_draft = bool(draft) and has_coarse

        if use_draft:
            draft_bgr = self._ensure_draft_bgr(cancel_check)
            bgr_sub = draft_bgr[start : end + 1]
            m, h, w, _ = bgr_sub.shape
            h1, w1 = levels[1].shape[1], levels[1].shape[2]
        else:
            bgr_sub = self._proxy_bgr[start : end + 1]
            m, h, w, _ = bgr_sub.shape
            h1, w1 = (levels[1].shape[1], levels[1].shape[2]) if has_coarse else (h, w)

        # Continuous octave depth driven by radius (1..50), plus mild spatial pooling
        # so every radius change produces a smooth, responsive preview update.
        max_lvl = len(levels)
        levels_f = min(float(max_lvl), math.log2(max(1.0, float(radius))) + 2.0)
        n_full = int(math.floor(levels_f))
        frac_q8 = int(round((levels_f - n_full) * 256.0))
        pool_k = max(1, int(round(1.0 + radius * 0.45)) | 1)

        if use_draft:
            # Draft mode operates purely on levels[1..] at 0.5x resolution (4x fewer pixels!).
            def _eval_draft_chunk(rng: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
                c_s, c_e = rng
                best_val = np.zeros((h1, w1), dtype=np.uint16)
                best_idx = np.zeros((h1, w1), dtype=np.int16)
                coarse = np.empty((h1, w1), dtype=np.uint16)
                coarse_tmp = np.empty((h1, w1), dtype=np.uint8)
                coarse_blur = np.empty((h1, w1), dtype=np.uint16)
                mask_u8 = np.empty((h1, w1), dtype=np.uint8)
                mask_bool = mask_u8.view(bool)
                first = True
                for local_i in range(c_s, c_e):
                    _check_cancel(cancel_check)
                    gi = start + local_i
                    coarse[...] = levels[1][gi]
                    for lvl in range(2, min(n_full, max_lvl)):
                        cv2.resize(levels[lvl][gi], (w1, h1), dst=coarse_tmp, interpolation=cv2.INTER_LINEAR)
                        cv2.add(coarse, coarse_tmp, dst=coarse, dtype=cv2.CV_16U)
                    if 2 <= n_full < max_lvl and frac_q8 > 0:
                        cv2.resize(levels[n_full][gi], (w1, h1), dst=coarse_tmp, interpolation=cv2.INTER_LINEAR)
                        coarse += (coarse_tmp.astype(np.uint16) * np.uint16(frac_q8)) >> np.uint16(8)
                    if pool_k > 1:
                        cv2.boxFilter(
                            coarse, -1, (pool_k, pool_k), dst=coarse_blur,
                            borderType=cv2.BORDER_REFLECT_101,
                        )
                        resp = coarse_blur
                    else:
                        resp = coarse
                    if first:
                        best_val[...] = resp
                        best_idx.fill(local_i)
                        first = False
                    elif _HAS_NUMBA:
                        _nb_update_max_u16(resp, best_val, best_idx, local_i)
                    else:
                        cv2.compare(resp, best_val, cv2.CMP_GT, dst=mask_u8)
                        np.copyto(best_val, resp, where=mask_bool)
                        np.copyto(best_idx, local_i, where=mask_bool)
                return best_val, best_idx

            chunk_results = list(self._pool_map(_eval_draft_chunk, _chunk_ranges(m, self._compute_workers)))
            _check_cancel(cancel_check)
            best_val, best_idx = chunk_results[0]
            if _HAS_NUMBA:
                for cv_val, cv_idx in chunk_results[1:]:
                    _nb_merge_max_u16(cv_val, cv_idx, best_val, best_idx)
            else:
                merge_mask = np.empty((h1, w1), dtype=np.uint8)
                merge_bool = merge_mask.view(bool)
                for cv_val, cv_idx in chunk_results[1:]:
                    cv2.compare(cv_val, best_val, cv2.CMP_GT, dst=merge_mask)
                    np.copyto(best_val, cv_val, where=merge_bool)
                    np.copyto(best_idx, cv_idx, where=merge_bool)
            if (h1, w1) != (h, w):
                best_idx = cv2.resize(best_idx, (w, h), interpolation=cv2.INTER_NEAREST)
                best_val = cv2.resize(best_val, (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            # All intermediate math stays in uint16 (max sum <= 7*255 = 1785 << 65535)
            # with preallocated per-chunk buffers to eliminate per-frame heap churn.
            def _eval_chunk(rng: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
                c_s, c_e = rng
                best_val = np.zeros((h, w), dtype=np.uint16)
                best_idx = np.zeros((h, w), dtype=np.int16)
                coarse = np.empty((h1, w1), dtype=np.uint16)
                coarse_tmp = np.empty((h1, w1), dtype=np.uint8)
                coarse_blur = np.empty((h1, w1), dtype=np.uint16)
                resp = np.empty((h, w), dtype=np.uint16)
                mask_u8 = np.empty((h, w), dtype=np.uint8)
                mask_bool = mask_u8.view(bool)
                first = True

                for local_i in range(c_s, c_e):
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
                        if pool_k > 1:
                            cv2.boxFilter(
                                coarse, -1, (pool_k, pool_k), dst=coarse_blur,
                                borderType=cv2.BORDER_REFLECT_101,
                            )
                            cv2.resize(coarse_blur, (w, h), dst=resp, interpolation=cv2.INTER_LINEAR)
                        else:
                            cv2.resize(coarse, (w, h), dst=resp, interpolation=cv2.INTER_LINEAR)
                        cv2.add(resp, levels[0][gi], dst=resp, dtype=cv2.CV_16U)
                    else:
                        resp[...] = levels[0][gi]

                    if first:
                        best_val[...] = resp
                        best_idx.fill(local_i)
                        first = False
                    elif _HAS_NUMBA:
                        _nb_update_max_u16(resp, best_val, best_idx, local_i)
                    else:
                        cv2.compare(resp, best_val, cv2.CMP_GT, dst=mask_u8)
                        np.copyto(best_val, resp, where=mask_bool)
                        np.copyto(best_idx, local_i, where=mask_bool)
                return best_val, best_idx

            chunk_results = list(self._pool_map(_eval_chunk, _chunk_ranges(m, self._compute_workers)))
            _check_cancel(cancel_check)

            best_val, best_idx = chunk_results[0]
            if _HAS_NUMBA:
                for cv_val, cv_idx in chunk_results[1:]:
                    _nb_merge_max_u16(cv_val, cv_idx, best_val, best_idx)
            else:
                merge_mask = np.empty((h, w), dtype=np.uint8)
                merge_bool = merge_mask.view(bool)
                for cv_val, cv_idx in chunk_results[1:]:
                    cv2.compare(cv_val, best_val, cv2.CMP_GT, dst=merge_mask)
                    np.copyto(best_val, cv_val, where=merge_bool)
                    np.copyto(best_idx, cv_idx, where=merge_bool)

        winner_bgr = _gather_color_indexed(
            bgr_sub,
            best_idx,
            None if use_draft else self._pix_indices,
            pool=self._pool,
            workers=self._compute_workers,
        )

        # Low-response background blending using cached bg_mean + fixed-point uint16 blend.
        bg_mean = self._get_a_bg_mean(bgr_sub, start, end, use_draft)
        low_t = 4 if use_draft else 6
        high_t = 22 if use_draft else 28
        span = max(1, high_t - low_t)
        alpha_q8 = np.clip(
            ((best_val.astype(np.int32) - low_t) * 256) // span,
            0,
            256,
        ).astype(np.uint16)[:, :, None]
        inv_q8 = np.uint16(256) - alpha_q8
        blended = winner_bgr.astype(np.uint16) * alpha_q8
        blended += bg_mean.astype(np.uint16) * inv_q8
        blended += np.uint16(128)
        blended >>= np.uint16(8)
        out_bgr = blended.astype(np.uint8)
        hist = _histogram_from_indices(best_idx, n_total, start, end)
        return np.ascontiguousarray(out_bgr), hist

    # ------------------------------------------------------------------
    # OpenFocus B: Confidence-guided depth map + feather snap + merge
    # ------------------------------------------------------------------

    def _ensure_b_cache(self, cancel_check: Callable[[], bool] | None) -> tuple[np.ndarray, np.ndarray]:
        if self._b_gray_half is not None and self._b_detail_half is not None:
            self._touch_method_cache("openfocus_b")
            return self._b_gray_half, self._b_detail_half
        proxy_bgr = self._proxy_bgr
        assert proxy_bgr is not None
        n, h, w, _ = proxy_bgr.shape
        hh, hw = max(1, h // 2), max(1, w // 2)
        incoming_bytes = n * hh * hw * (4 + 2)
        self._enforce_memory_budget("openfocus_b", incoming_bytes)
        gray_half = np.empty((n, hh, hw), dtype=np.float32)
        detail_half = np.empty((n, hh, hw), dtype=np.uint16)

        def _build_chunk(rng: tuple[int, int]) -> None:
            s_i, e_i = rng
            for i in range(s_i, e_i):
                _check_cancel(cancel_check)
                bgr = proxy_bgr[i]
                g_f = _bgr_mean_gray_f32(bgr)
                gray_half[i] = cv2.resize(g_f, (hw, hh), interpolation=cv2.INTER_AREA)
                detail_half[i] = _detail_energy_half(np.clip(g_f, 0.0, 255.0).astype(np.uint8))
            _check_cancel(cancel_check)

        try:
            list(self._pool_map(_build_chunk, _chunk_ranges(n, self._compute_workers)))
            _check_cancel(cancel_check)
        except BaseException:
            del gray_half, detail_half
            raise
        self._b_gray_half = gray_half
        self._b_detail_half = detail_half
        self._touch_method_cache("openfocus_b")
        return gray_half, detail_half

    def _b_detail_top2(
        self,
        start: int,
        end: int,
        detail_half: np.ndarray,
        *,
        cancel_check: Callable[[], bool] | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Cache radius-independent top-2 high-frequency detail winners per substack."""
        key = (start, end)
        cached = self._b_detail_top2_cache.get(key)
        if cached is not None:
            self._b_detail_top2_cache.move_to_end(key)
            return cached

        assert self._pool is not None
        d_sub = detail_half[start : end + 1]
        m, hh, hw = d_sub.shape

        def _eval_det_chunk(rng: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            c_s, c_e = rng
            det_best = np.zeros((hh, hw), dtype=np.uint16)
            det_second = np.zeros((hh, hw), dtype=np.uint16)
            det_winner = np.zeros((hh, hw), dtype=np.int16)
            mask1 = np.empty((hh, hw), dtype=np.uint8)
            mask2 = np.empty((hh, hw), dtype=np.uint8)
            m1_b = mask1.view(bool)
            m2_b = mask2.view(bool)
            for local_i in range(c_s, c_e):
                _check_cancel(cancel_check)
                det = d_sub[local_i]
                cv2.compare(det, det_best, cv2.CMP_GT, dst=mask1)
                cv2.compare(det, det_second, cv2.CMP_GT, dst=mask2)
                np.copyto(det_second, det, where=m2_b & ~m1_b)
                np.copyto(det_second, det_best, where=m1_b)
                np.copyto(det_best, det, where=m1_b)
                np.copyto(det_winner, local_i, where=m1_b)
            return det_best, det_second, det_winner

        chunks = list(self._pool_map(_eval_det_chunk, _chunk_ranges(m, self._compute_workers)))
        _check_cancel(cancel_check)
        det_best, det_second, det_winner = chunks[0]
        for db, ds, dw in chunks[1:]:
            take_d1 = db > det_best
            det_second = np.where(
                take_d1,
                np.maximum(det_best, ds),
                np.maximum(det_second, db),
            )
            det_best = np.where(take_d1, db, det_best)
            det_winner = np.where(take_d1, dw, det_winner)

        result = (det_best.astype(np.float32), det_second.astype(np.float32), det_winner.astype(np.float32))
        self._b_detail_top2_cache[key] = result
        while len(self._b_detail_top2_cache) > 3:
            self._b_detail_top2_cache.popitem(last=False)
        return result

    def _b_stage1_activity(
        self,
        radius: int,
        start: int,
        end: int,
        *,
        cancel_check: Callable[[], bool] | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        key = (radius, start, end)
        cached = self._b_activity_cache.get(key)
        if cached is not None:
            self._b_activity_cache.move_to_end(key)
            return cached

        gray_half, detail_half = self._ensure_b_cache(cancel_check)
        assert self._pool is not None
        g_sub = gray_half[start : end + 1]
        m, hh, hw = g_sub.shape
        extent = float(max(hh, hw))

        # Match OpenFocus B's resolution-independent percentage radii (openfocus_depth.py).
        param = float(radius) * 0.075
        fine_r = extent * (param * 0.5) / 100.0
        coarse_r = extent * (param * 2.0) / 100.0
        fine_sigma = max(0.35, fine_r * 0.65)
        coarse_sigma = max(0.55, coarse_r * 0.65)

        det_best_f, det_second_f, det_winner_f = self._b_detail_top2(
            start, end, detail_half, cancel_check=cancel_check
        )

        def _eval_chunk(rng: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            c_s, c_e = rng
            best_act = np.full((hh, hw), -1.0, dtype=np.float32)
            best_idx = np.zeros((hh, hw), dtype=np.int16)
            sum_act = np.zeros((hh, hw), dtype=np.float32)
            fine = np.empty((hh, hw), dtype=np.float32)
            diff = np.empty((hh, hw), dtype=np.float32)
            denom = np.empty((hh, hw), dtype=np.float32)
            act = np.empty((hh, hw), dtype=np.float32)
            tmp_blur = np.empty((hh, hw), dtype=np.float32)
            mask_u8 = np.empty((hh, hw), dtype=np.uint8)
            mask_bool = mask_u8.view(bool)

            for local_i in range(c_s, c_e):
                _check_cancel(cancel_check)
                g = g_sub[local_i]
                _fast_blur_f32(g, fine_sigma, fine, tmp_blur)
                np.subtract(g, fine, out=diff)
                np.abs(diff, out=diff)
                np.maximum(g, fine, out=denom)
                denom += np.float32(25.5)
                np.divide(diff, denom, out=diff)
                _fast_blur_f32(diff, coarse_sigma, act, tmp_blur)
                sum_act += act
                if _HAS_NUMBA:
                    _nb_update_max_f32(act, best_act, best_idx, local_i)
                else:
                    cv2.compare(act, best_act, cv2.CMP_GT, dst=mask_u8)
                    np.copyto(best_act, act, where=mask_bool)
                    np.copyto(best_idx, local_i, where=mask_bool)

            return best_act, best_idx, sum_act

        chunks = list(self._pool_map(_eval_chunk, _chunk_ranges(m, self._compute_workers)))
        _check_cancel(cancel_check)

        best_act, best_idx, sum_act = chunks[0]
        if _HAS_NUMBA:
            for ba, bi, sa in chunks[1:]:
                sum_act += sa
                _nb_merge_max_f32(ba, bi, best_act, best_idx)
        else:
            merge_mask = np.empty((hh, hw), dtype=np.uint8)
            merge_bool = merge_mask.view(bool)
            for ba, bi, sa in chunks[1:]:
                sum_act += sa
                cv2.compare(ba, best_act, cv2.CMP_GT, dst=merge_mask)
                np.copyto(best_act, ba, where=merge_bool)
                np.copyto(best_idx, bi, where=merge_bool)

        # Confidence guide matching openfocus_depth.py: |best - mean|, 1%-99% stretch, sqrt.
        mean_act = sum_act * np.float32(1.0 / max(1, m))
        conf = np.abs(best_act - mean_act)
        # Fast strided percentile estimation (~16x fewer elements, identical 1%-99% bounds).
        conf_sample = conf[::2, ::2] if min(hh, hw) >= 64 else conf
        lo, hi = np.percentile(conf_sample, (1.0, 99.0))
        span = max(float(hi - lo), 1e-6)
        guide = np.sqrt(np.clip((conf - np.float32(lo)) * np.float32(1.0 / span), 0.0, 1.0)).astype(
            np.float32
        )

        # Detail preservation mask matching openfocus_depth._nb_detail_confidence_rows.
        coarse_scaled = best_act * np.float32(65535.0)
        detail_mask = (
            (det_best_f >= 128.0)
            & (det_best_f > 4.0 * (coarse_scaled + 1.0))
            & (2.0 * (det_best_f - det_second_f) > det_best_f)
        )

        raw_depth = best_idx.astype(np.float32)
        result = (raw_depth, guide, detail_mask, det_winner_f)
        self._b_activity_cache[key] = result
        while len(self._b_activity_cache) > 3:
            self._b_activity_cache.popitem(last=False)
        return result

    def _b_stage2_smooth(
        self,
        radius: int,
        smoothing: float,
        start: int,
        end: int,
        raw_depth: np.ndarray,
        guide: np.ndarray,
    ) -> np.ndarray:
        s_key = round(float(smoothing), 4)
        key = (radius, s_key, start, end)
        cached = self._b_smooth_cache.get(key)
        if cached is not None:
            self._b_smooth_cache.move_to_end(key)
            return cached

        if s_key <= 0.0:
            smoothed = raw_depth.copy()
        else:
            hh, hw = raw_depth.shape
            extent = float(max(hh, hw))
            # Match openfocus_depth.py: smooth = smoothing * 0.75 * 0.03125
            smooth_pct = float(smoothing) * 0.75 * 0.03125
            scale_r = extent * smooth_pct / 100.0
            low_r = scale_r * 64.0
            sigma_hi = max(0.3, scale_r * 0.65)
            sigma_lo = min(extent * 0.45, max(1.2, low_r * 0.35))

            # Confidence-weighted normalized convolution (2 passes):
            # High-confidence focus regions keep sharp boundaries; low-confidence regions
            # smoothly inherit depth from confident neighbors without halos.
            w_conf = np.maximum(guide * guide, np.float32(0.02))
            d = raw_depth.astype(np.float32, copy=True)
            d_hi = np.empty_like(d)
            num = np.empty_like(d)
            den = np.empty_like(d)
            tmp = np.empty_like(d)
            _fast_blur_f32(w_conf, sigma_lo, den, tmp)
            inv_den = np.float32(1.0) / (den + np.float32(1e-6))
            inv_guide = np.float32(1.0) - guide
            for _ in range(2):
                _fast_blur_f32(d, sigma_hi, d_hi, tmp)
                _fast_blur_f32(d * w_conf, sigma_lo, num, tmp)
                d = guide * d_hi + inv_guide * (num * inv_den)
            smoothed = d

        self._b_smooth_cache[key] = smoothed
        while len(self._b_smooth_cache) > 4:
            self._b_smooth_cache.popitem(last=False)
        return smoothed

    def _b_stage1_activity_draft(
        self,
        radius: int,
        start: int,
        end: int,
        *,
        cancel_check: Callable[[], bool] | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Ultra-fast quarter-res Stage 1 for interactive radius dragging (~8-12 ms on 92 frames)."""
        key = (radius, start, end)
        cached = self._b_draft_activity_cache.get(key)
        if cached is not None:
            self._b_draft_activity_cache.move_to_end(key)
            return cached

        gray_half, _detail_half = self._ensure_b_cache(cancel_check)
        assert self._pool is not None
        g_sub = gray_half[start : end + 1, ::2, ::2]
        m, qh, qw = g_sub.shape
        extent = float(max(qh, qw))

        param = float(radius) * 0.075
        fine_r = extent * (param * 0.5) / 100.0
        coarse_r = extent * (param * 2.0) / 100.0
        fine_sigma = max(0.35, fine_r * 0.65)
        coarse_sigma = max(0.55, coarse_r * 0.65)

        def _eval_chunk(rng: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            c_s, c_e = rng
            best_act = np.full((qh, qw), -1.0, dtype=np.float32)
            best_idx = np.zeros((qh, qw), dtype=np.int16)
            sum_act = np.zeros((qh, qw), dtype=np.float32)
            fine = np.empty((qh, qw), dtype=np.float32)
            diff = np.empty((qh, qw), dtype=np.float32)
            denom = np.empty((qh, qw), dtype=np.float32)
            act = np.empty((qh, qw), dtype=np.float32)
            tmp_blur = np.empty((qh, qw), dtype=np.float32)
            mask_u8 = np.empty((qh, qw), dtype=np.uint8)
            mask_bool = mask_u8.view(bool)
            for local_i in range(c_s, c_e):
                _check_cancel(cancel_check)
                g = np.ascontiguousarray(g_sub[local_i])
                _fast_blur_f32(g, fine_sigma, fine, tmp_blur)
                np.subtract(g, fine, out=diff)
                np.abs(diff, out=diff)
                np.maximum(g, fine, out=denom)
                denom += np.float32(25.5)
                np.divide(diff, denom, out=diff)
                _fast_blur_f32(diff, coarse_sigma, act, tmp_blur)
                sum_act += act
                if _HAS_NUMBA:
                    _nb_update_max_f32(act, best_act, best_idx, local_i)
                else:
                    cv2.compare(act, best_act, cv2.CMP_GT, dst=mask_u8)
                    np.copyto(best_act, act, where=mask_bool)
                    np.copyto(best_idx, local_i, where=mask_bool)
            return best_act, best_idx, sum_act

        chunks = list(self._pool_map(_eval_chunk, _chunk_ranges(m, self._compute_workers)))
        _check_cancel(cancel_check)
        best_act, best_idx, sum_act = chunks[0]
        if _HAS_NUMBA:
            for ba, bi, sa in chunks[1:]:
                sum_act += sa
                _nb_merge_max_f32(ba, bi, best_act, best_idx)
        else:
            merge_mask = np.empty((qh, qw), dtype=np.uint8)
            merge_bool = merge_mask.view(bool)
            for ba, bi, sa in chunks[1:]:
                sum_act += sa
                cv2.compare(ba, best_act, cv2.CMP_GT, dst=merge_mask)
                np.copyto(best_act, ba, where=merge_bool)
                np.copyto(best_idx, bi, where=merge_bool)

        mean_act = sum_act * np.float32(1.0 / max(1, m))
        conf = np.abs(best_act - mean_act)
        lo, hi = np.percentile(conf, (1.0, 99.0))
        span = max(float(hi - lo), 1e-6)
        guide = np.sqrt(np.clip((conf - np.float32(lo)) * np.float32(1.0 / span), 0.0, 1.0)).astype(
            np.float32
        )
        res = (best_idx.astype(np.float32), guide)
        self._b_draft_activity_cache[key] = res
        while len(self._b_draft_activity_cache) > 3:
            self._b_draft_activity_cache.popitem(last=False)
        return res

    def _fuse_openfocus_b(
        self,
        radius: int,
        smoothing: float,
        feather: int,
        start: int,
        end: int,
        *,
        draft: bool = False,
        cancel_check: Callable[[], bool] | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        assert self._proxy_bgr is not None and self._pool is not None
        n_total = self.frame_count
        m = end - start + 1

        # In draft mode, reuse warm Stage-1 activity if cached (instant smoothing/feather drag),
        # otherwise use quarter-res Stage 1 for 50-100 FPS interactive radius dragging.
        if draft and (radius, start, end) not in self._b_activity_cache and min(self._proxy_bgr.shape[1:3]) >= 128:
            raw_q, guide_q = self._b_stage1_activity_draft(radius, start, end, cancel_check=cancel_check)
            _check_cancel(cancel_check)
            if smoothing <= 0.0:
                smoothed_q = raw_q
            else:
                qh, qw = raw_q.shape
                extent = float(max(qh, qw))
                smooth_pct = float(smoothing) * 0.75 * 0.03125
                scale_r = extent * smooth_pct / 100.0
                sigma_hi = max(0.3, scale_r * 0.65)
                sigma_lo = min(extent * 0.45, max(1.0, scale_r * 64.0 * 0.35))
                w_conf = np.maximum(guide_q * guide_q, np.float32(0.02))
                d = raw_q.copy()
                d_hi = np.empty_like(d)
                num = np.empty_like(d)
                den = np.empty_like(d)
                tmp = np.empty_like(d)
                _fast_blur_f32(w_conf, sigma_lo, den, tmp)
                inv_den = np.float32(1.0) / (den + np.float32(1e-6))
                inv_guide = np.float32(1.0) - guide_q
                for _ in range(2):
                    _fast_blur_f32(d, sigma_hi, d_hi, tmp)
                    _fast_blur_f32(d * w_conf, sigma_lo, num, tmp)
                    d = guide_q * d_hi + inv_guide * (num * inv_den)
                smoothed_q = d
            depth_q = _snap_fractional_depth(np.clip(smoothed_q, 0.0, float(m - 1)), feather)
            hist = _histogram_from_continuous_depth(depth_q, n_total, start, end)
            draft_bgr = self._ensure_draft_bgr(cancel_check)
            bgr_sub = draft_bgr[start : end + 1]
            _, dh, dw, _ = bgr_sub.shape
            depth_out = cv2.resize(depth_q, (dw, dh), interpolation=cv2.INTER_LINEAR)
            out_bgr = _gather_color_continuous(
                bgr_sub, depth_out, None, pool=self._pool, workers=self._compute_workers
            )
            return out_bgr, hist

        raw_depth, guide, detail_mask, det_winner = self._b_stage1_activity(
            radius, start, end, cancel_check=cancel_check
        )
        _check_cancel(cancel_check)
        smoothed = self._b_stage2_smooth(radius, smoothing, start, end, raw_depth, guide)
        _check_cancel(cancel_check)

        depth_half = _snap_fractional_depth(np.clip(smoothed, 0.0, float(m - 1)), feather)
        if np.any(detail_mask):
            depth_half = np.where(detail_mask, det_winner, depth_half)
        depth_half = np.clip(depth_half, 0.0, float(m - 1))

        hist = _histogram_from_continuous_depth(depth_half, n_total, start, end)
        if draft:
            draft_bgr = self._ensure_draft_bgr(cancel_check)
            bgr_sub = draft_bgr[start : end + 1]
            _, dh, dw, _ = bgr_sub.shape
            depth_out = (
                depth_half
                if depth_half.shape == (dh, dw)
                else cv2.resize(depth_half, (dw, dh), interpolation=cv2.INTER_LINEAR)
            )
            out_bgr = _gather_color_continuous(
                bgr_sub, depth_out, None, pool=self._pool, workers=self._compute_workers
            )
            return out_bgr, hist

        bgr_sub = self._proxy_bgr[start : end + 1]
        _, h, w, _ = bgr_sub.shape
        depth_full = cv2.resize(depth_half, (w, h), interpolation=cv2.INTER_LINEAR)
        out_bgr = _gather_color_continuous(
            bgr_sub,
            depth_full,
            self._pix_indices,
            pool=self._pool,
            workers=self._compute_workers,
        )
        return out_bgr, hist

    # ------------------------------------------------------------------
    # OpenFocus C: Weighted normalized detail pyramid (winner-only gather)
    # ------------------------------------------------------------------

    def _ensure_c_cache(
        self, cancel_check: Callable[[], bool] | None
    ) -> tuple[list[tuple[int, int]], list[np.ndarray], list[np.ndarray]]:
        if (
            self._c_level_shapes is not None
            and self._c_gauss_levels is not None
            and self._c_weight_levels is not None
        ):
            self._touch_method_cache("openfocus_c")
            return self._c_level_shapes, self._c_gauss_levels, self._c_weight_levels

        proxy_bgr = self._proxy_bgr
        assert proxy_bgr is not None
        n, h, w, _ = proxy_bgr.shape
        level_shapes = _pyramid_levels(h, w)
        num_detail = len(level_shapes) - 1

        # Reuse existing _draft_bgr as Level-1 Gaussian pyramid if dimensions match!
        reuse_draft = (
            self._draft_bgr is not None
            and num_detail >= 1
            and self._draft_bgr.shape == (n, level_shapes[1][0], level_shapes[1][1], 3)
        )
        gauss_bytes = sum(
            0 if (idx == 0 and reuse_draft) else n * lh * lw * 3
            for idx, (lh, lw) in enumerate(level_shapes[1:])
        )
        weight_bytes = sum(n * lh * lw for lh, lw in level_shapes[:-1])  # compact uint8 weights!
        self._enforce_memory_budget("openfocus_c", gauss_bytes + weight_bytes)
        # Re-check in case _draft_bgr was untouched or cleared.
        reuse_draft = (
            self._draft_bgr is not None
            and num_detail >= 1
            and self._draft_bgr.shape == (n, level_shapes[1][0], level_shapes[1][1], 3)
        )

        # Level 0 pixels live directly in self._proxy_bgr (zero duplication).
        gauss_levels: list[np.ndarray] = []
        for idx, (lh, lw) in enumerate(level_shapes[1:]):
            if idx == 0 and reuse_draft and self._draft_bgr is not None:
                gauss_levels.append(self._draft_bgr)
            else:
                gauss_levels.append(np.empty((n, lh, lw, 3), dtype=np.uint8))
        weight_levels = [
            np.empty((n, lh, lw), dtype=np.uint8) for lh, lw in level_shapes[:-1]
        ]

        # Monotonic sqrt compression maps normalized detail energy [0..3] into uint8 [0..255],
        # preserving fine low-contrast detail while halving pyramid RAM and speeding boxFilter ~2x.
        sqrt_scale = np.float32(255.0 / math.sqrt(3.0))

        def _build_chunk(rng: tuple[int, int]) -> None:
            s_i, e_i = rng
            up_u8_bufs = [np.empty((lh, lw, 3), dtype=np.uint8) for lh, lw in level_shapes[:-1]]
            diff_u8_bufs = [np.empty((lh, lw, 3), dtype=np.uint8) for lh, lw in level_shapes[:-1]]
            sum_f32_bufs = [np.empty((lh, lw), dtype=np.float32) for lh, lw in level_shapes[:-1]]
            denom_f32_bufs = [np.empty((lh, lw), dtype=np.float32) for lh, lw in level_shapes[:-1]]
            for i in range(s_i, e_i):
                _check_cancel(cancel_check)
                fine_u8 = proxy_bgr[i]
                for lvl in range(num_detail):
                    lh, lw = level_shapes[lvl]
                    ch, cw = level_shapes[lvl + 1]
                    coarse_u8 = gauss_levels[lvl][i]
                    if not (lvl == 0 and reuse_draft):
                        cv2.resize(fine_u8, (cw, ch), dst=coarse_u8, interpolation=cv2.INTER_AREA)

                    up_u8 = up_u8_bufs[lvl]
                    diff_u8 = diff_u8_bufs[lvl]
                    cv2.resize(coarse_u8, (lw, lh), dst=up_u8, interpolation=cv2.INTER_LINEAR)
                    cv2.absdiff(fine_u8, up_u8, dst=diff_u8)

                    sum_f = sum_f32_bufs[lvl]
                    den_f = denom_f32_bufs[lvl]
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
                    w_u8 = weight_levels[lvl][i]
                    w_u8[...] = sum_f.astype(np.uint8)
                    if lh > 2:
                        w_u8[0, :] = 0
                        w_u8[-1, :] = 0
                    if lw > 2:
                        w_u8[:, 0] = 0
                        w_u8[:, -1] = 0
                    fine_u8 = coarse_u8
            _check_cancel(cancel_check)

        try:
            list(self._pool_map(_build_chunk, _chunk_ranges(n, self._compute_workers)))
            _check_cancel(cancel_check)
        except BaseException:
            gauss_levels.clear()
            weight_levels.clear()
            raise
        self._c_level_shapes = level_shapes
        self._c_gauss_levels = gauss_levels
        self._c_weight_levels = weight_levels
        if num_detail >= 1 and self._draft_bgr is None:
            self._draft_bgr = gauss_levels[0]
        self._touch_method_cache("openfocus_c")
        return level_shapes, gauss_levels, weight_levels

    def _fuse_openfocus_c(
        self,
        smoothing: float,
        start: int,
        end: int,
        *,
        draft: bool = False,
        cancel_check: Callable[[], bool] | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        level_shapes, gauss_levels, weight_levels = self._ensure_c_cache(cancel_check)
        assert self._proxy_bgr is not None and self._pool is not None
        n_total = self.frame_count
        m = end - start + 1
        num_detail = len(level_shapes) - 1

        # Match OpenFocus C smoothing formula (_openfocus_pyramid.py):
        # parameter = max(0, (smoothing - 1) / 5)
        parameter = max(0.0, (float(smoothing) - 1.0) / 5.0)
        start_lvl = 1 if (draft and num_detail >= 2) else 0

        fused_details: dict[int, np.ndarray] = {}
        finest_winner: np.ndarray | None = None

        for lvl in range(start_lvl, num_detail):
            _check_cancel(cancel_check)
            lh, lw = level_shapes[lvl]
            w_sub = weight_levels[lvl][start : end + 1]
            blur_r = max(lh, lw) * parameter / 100.0
            ksize = int(round(blur_r * 2.0)) | 1 if blur_r >= 0.5 else 1

            def _select_level_chunk(rng: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
                c_s, c_e = rng
                best_w = np.zeros((lh, lw), dtype=np.uint8)
                win = np.zeros((lh, lw), dtype=np.int16)
                buf1 = np.empty((lh, lw), dtype=np.uint8)
                # Fast single-pass boxFilter on uint8 weights (2-pass only for very small kernels).
                buf2 = np.empty((lh, lw), dtype=np.uint8) if ksize <= 7 else None
                mask_u8 = np.empty((lh, lw), dtype=np.uint8)
                mask_bool = mask_u8.view(bool)
                first = True
                for local_i in range(c_s, c_e):
                    _check_cancel(cancel_check)
                    cv2.boxFilter(
                        w_sub[local_i], -1, (ksize, ksize), dst=buf1,
                        borderType=cv2.BORDER_REFLECT_101,
                    )
                    if buf2 is not None:
                        cv2.boxFilter(
                            buf1, -1, (ksize, ksize), dst=buf2,
                            borderType=cv2.BORDER_REFLECT_101,
                        )
                        cur = buf2
                    else:
                        cur = buf1
                    if first:
                        best_w[...] = cur
                        win.fill(local_i)
                        first = False
                    elif _HAS_NUMBA:
                        _nb_update_max_u8(cur, best_w, win, local_i)
                    else:
                        cv2.compare(cur, best_w, cv2.CMP_GT, dst=mask_u8)
                        np.copyto(best_w, cur, where=mask_bool)
                        np.copyto(win, local_i, where=mask_bool)
                return best_w, win

            lvl_workers = self._compute_workers if lh * lw >= 16384 else 1
            if ksize == 1:
                if _HAS_NUMBA and lvl_workers > 1:
                    parts = list(
                        self._pool_map(
                            lambda rng: _nb_argmax_u8_chunk(w_sub, rng[0], rng[1]),
                            _chunk_ranges(m, lvl_workers),
                        )
                    )
                    best_w, winner = parts[0]
                    for pw, pwin in parts[1:]:
                        _nb_merge_max_u8(pw, pwin, best_w, winner)
                elif _HAS_NUMBA:
                    _bw, winner = _nb_argmax_u8_chunk(w_sub, 0, m)
                elif lvl_workers > 1 and lh >= lvl_workers:
                    winner = np.empty((lh, lw), dtype=np.int16)

                    def _argmax_band(rng: tuple[int, int]) -> None:
                        _check_cancel(cancel_check)
                        rs, re = rng
                        winner[rs:re] = np.argmax(w_sub[:, rs:re, :], axis=0)

                    list(self._pool_map(_argmax_band, _chunk_ranges(lh, lvl_workers)))
                else:
                    winner = np.argmax(w_sub, axis=0).astype(np.int16)
            elif lvl_workers > 1:
                parts = list(self._pool_map(_select_level_chunk, _chunk_ranges(m, lvl_workers)))
                best_w, winner = parts[0]
                if _HAS_NUMBA:
                    for pw, pwin in parts[1:]:
                        _nb_merge_max_u8(pw, pwin, best_w, winner)
                else:
                    merge_mask = np.empty((lh, lw), dtype=np.uint8)
                    merge_bool = merge_mask.view(bool)
                    for pw, pwin in parts[1:]:
                        cv2.compare(pw, best_w, cv2.CMP_GT, dst=merge_mask)
                        np.copyto(best_w, pw, where=merge_bool)
                        np.copyto(winner, pwin, where=merge_bool)
            else:
                _best_w, winner = _select_level_chunk((0, m))

            if lvl == start_lvl:
                finest_winner = winner

            # Fused parallel row-band gather + bilinear upsample + normalized detail.
            fine_stack = (
                self._proxy_bgr[start : end + 1]
                if lvl == 0
                else gauss_levels[lvl - 1][start : end + 1]
            )
            coarse_stack = gauss_levels[lvl][start : end + 1]
            fused_details[lvl] = _gather_normalized_detail_parallel(
                fine_stack,
                coarse_stack,
                winner,
                (lh, lw),
                pool=self._pool,
                workers=lvl_workers,
            )

        _check_cancel(cancel_check)
        # Reconstruct from coarsest Gaussian base upward to start_lvl (L0 full or L1 draft).
        if num_detail == 0:
            current = self._proxy_bgr[start].astype(np.float32) * np.float32(1.0 / 255.0)
            finest_winner = np.zeros(level_shapes[0], dtype=np.int16)
        else:
            coarsest_sub = gauss_levels[-1][start : end + 1]
            current = coarsest_sub.mean(axis=0, dtype=np.float32) * np.float32(1.0 / 255.0)
            for lvl in range(num_detail - 1, start_lvl - 1, -1):
                lh, lw = level_shapes[lvl]
                up = cv2.resize(current, (lw, lh), interpolation=cv2.INTER_LINEAR)
                current = np.clip(
                    fused_details[lvl] * (up + np.float32(0.1)) + up,
                    0.0,
                    1.0,
                )

        out_bgr = np.clip(np.rint(current * np.float32(255.0)), 0.0, 255.0).astype(np.uint8)
        assert finest_winner is not None
        hist = _histogram_from_indices(finest_winner, n_total, start, end)
        return np.ascontiguousarray(out_bgr), hist
