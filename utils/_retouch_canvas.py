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
