"""Headless native C++17 brush dab dispatch helpers for retouching.

Strictly UI-free (zero PyQt6 imports). Falls back cleanly when ``_openfocus_native``
is unavailable or when inputs require dtype conversion / custom transfer curves.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


def _is_row_contiguous(arr: np.ndarray) -> bool:
    if arr.flags.c_contiguous:
        return True
    item = arr.itemsize
    if arr.ndim == 2:
        h, w = arr.shape
        return (w <= 1 or arr.strides[1] == item) and (h <= 1 or arr.strides[0] >= w * item)
    if arr.ndim == 3:
        h, w, c = arr.shape
        return (
            (c <= 1 or arr.strides[2] == item)
            and (w <= 1 or arr.strides[1] == c * item)
            and (h <= 1 or arr.strides[0] >= w * c * item)
        )
    return False


def _supports_native_pair(target: np.ndarray, source) -> bool:
    if not isinstance(target, np.ndarray) or not isinstance(source, np.ndarray):
        return False
    if not target.flags.writeable or target.dtype not in (np.uint8, np.uint16):
        return False
    if source.dtype != target.dtype or source.ndim != target.ndim:
        return False
    if target.ndim == 3 and (target.shape[2] != source.shape[2] or target.shape[2] not in (1, 3, 4)):
        return False
    if target.ndim not in (2, 3):
        return False
    return _is_row_contiguous(target) and _is_row_contiguous(source)


NATIVE_FALLBACK = object()


def try_native_direct_dab(
    target: np.ndarray,
    source,
    rect: Tuple[int, int, int, int, int, int, int, int],
    x0: int,
    y0: int,
    diameter: int,
    hardness: float,
    opacity: float,
    source_valid: Optional[np.ndarray],
    history,
):
    """Composite an unmasked/valid-masked circular brush dab directly in C++17.

    Returns dirty rect (or ``None`` when no pixel changed), or ``NATIVE_FALLBACK``
    when the caller should execute the NumPy reference path.
    """
    from core.canvas_engine import composite_brush_dab, native_canvas_available

    if not native_canvas_available() or not _supports_native_pair(target, source):
        return NATIVE_FALLBACK
    op = float(np.clip(opacity, 0.0, 1.0))
    if op <= 0.0:
        return None
    tx0, ty0, tx1, ty1, nsx0, nsy0, nsx1, nsy1 = rect
    radius = diameter * 0.5
    eff_cx = x0 + (diameter - 1) * 0.5
    eff_cy = y0 + (diameter - 1) * 0.5
    nx = min(max(eff_cx, float(tx0)), float(tx1 - 1))
    ny = min(max(eff_cy, float(ty0)), float(ty1 - 1))
    if (nx - eff_cx) ** 2 + (ny - eff_cy) ** 2 > radius * radius:
        return None

    valid_sub = None
    if source_valid is not None:
        valid_sub = source_valid[nsy0:nsy1, nsx0:nsx1]
        if not valid_sub.any():
            return None
    if history is not None:
        history.remember(target, tx0, ty0, tx1, ty1)
    rx0, ry0, rx1, ry1 = composite_brush_dab(
        target[ty0:ty1, tx0:tx1],
        source[nsy0:nsy1, nsx0:nsx1],
        cx=eff_cx - tx0,
        cy=eff_cy - ty0,
        radius=radius,
        hardness=float(np.clip(hardness, 0.0, 1.0)),
        opacity=op,
        mask=valid_sub,
        offset=(0, 0),
        use_native=True,
    )
    if rx0 >= rx1 or ry0 >= ry1:
        return None
    return (tx0 + rx0, ty0 + ry0, tx0 + rx1, ty0 + ry1)


def try_native_masked_blend(
    target: np.ndarray,
    raw_src,
    tx0: int,
    ty0: int,
    tx1: int,
    ty1: int,
    blend: np.ndarray,
) -> bool:
    """Blend ``raw_src`` into ``target[ty0:ty1, tx0:tx1]`` using float32 ``blend`` in C++17."""
    from core.canvas_engine import composite_brush_dab, native_canvas_available

    if not native_canvas_available() or not _supports_native_pair(target, raw_src):
        return False
    bw, bh = tx1 - tx0, ty1 - ty0
    if bw <= 0 or bh <= 0:
        return True
    composite_brush_dab(
        target[ty0:ty1, tx0:tx1],
        raw_src,
        cx=bw * 0.5,
        cy=bh * 0.5,
        radius=float(bw + bh) + 2.0,
        hardness=1.0,
        opacity=1.0,
        mask=blend,
        offset=(0, 0),
        use_native=True,
    )
    return True


def _native_retouch_kernel(name: str):
    try:
        from core._native import load_native
        module = load_native()
        return None if module is None else getattr(module, name, None)
    except (ImportError, OSError, RuntimeError, AttributeError):
        return None


def try_native_adjust_tones(
    image: np.ndarray, maximum: float, exposure: float, contrast: float,
    highlights: float, shadows: float, saturation: float, temperature: float,
):
    if (
        isinstance(image, np.ndarray)
        and image.dtype in (np.uint8, np.uint16, np.float32)
        and (image.ndim == 2 or (image.ndim == 3 and image.shape[2] in (1, 3, 4)))
        and _is_row_contiguous(image)
        and (fn := _native_retouch_kernel("of_retouch_adjust_tones")) is not None
    ):
        result = np.empty_like(image)
        if fn(image, result, float(maximum), float(exposure), float(contrast),
              float(highlights), float(shadows), float(saturation), float(temperature), 0) == 0:
            return result
    return None


def try_native_brush_mask(diameter: int, hardness: float):
    if (fn := _native_retouch_kernel("of_retouch_brush_mask")) is not None:
        alpha = np.empty((diameter, diameter), dtype=np.float32)
        if fn(alpha, diameter, hardness, 0) == 0:
            return alpha
    return None


def try_native_color_similarity_mask(ref_255, patch: np.ndarray, dtype_max: float, tolerance: int):
    if (
        isinstance(patch, np.ndarray)
        and patch.dtype in (np.uint8, np.uint16, np.float32)
        and (patch.ndim == 2 or (patch.ndim == 3 and patch.shape[2] in (1, 3, 4)))
        and _is_row_contiguous(patch)
        and (fn := _native_retouch_kernel("of_retouch_color_similarity_mask")) is not None
    ):
        sim = np.empty(patch.shape[:2], dtype=np.float32)
        if fn(patch, sim, [float(v) for v in ref_255], float(dtype_max), int(tolerance), 0) == 0:
            return sim
    return None


def update_source_index_frame(
    src_small: np.ndarray, base_sub: np.ndarray, mask_u8: Optional[np.ndarray],
    region_best: np.ndarray, region_idx: np.ndarray, region_any: np.ndarray,
    frame_idx: int, native_fn=None,
) -> None:
    if (
        native_fn is not None and isinstance(src_small, np.ndarray) and isinstance(base_sub, np.ndarray)
        and src_small.dtype == base_sub.dtype == np.float32
        and src_small.ndim == 3 and src_small.shape[2] == 3 and base_sub.shape == src_small.shape
        and native_fn(src_small, base_sub, mask_u8, region_best, region_idx, region_any.view(np.uint8), frame_idx, 0) == 0
    ):
        return
    import cv2
    diff = cv2.GaussianBlur(np.mean(np.abs(src_small - base_sub), axis=2), (5, 5), 0)
    sharp = cv2.GaussianBlur(np.abs(cv2.Laplacian(cv2.cvtColor(src_small, cv2.COLOR_BGR2GRAY), cv2.CV_32F, ksize=3)), (5, 5), 0)
    score = diff - np.float32(1e-4) * sharp
    valid_local = (mask_u8 > 0) if mask_u8 is not None else np.ones(src_small.shape[:2], dtype=bool)
    take = valid_local & (score < region_best)
    region_best[take], region_idx[take] = score[take], frame_idx
    region_any |= valid_local
