"""Retouching core: copy pixels from a source frame into a fused result.

The user picks one frame of the render that produced the result and paints
it onto the result.  A stroke is a transaction: the source frame and brush
settings are locked when the pointer goes down, every dab contributes at
most once per pixel, and releasing the pointer commits one undo step.

The module is UI-free.  `RenderContext` owns the provenance; this module
owns the pixel math, the per-stroke coverage map and tile-based history.
"""
from __future__ import annotations

from collections import OrderedDict
import dataclasses
from contextlib import nullcontext
from functools import lru_cache
from math import isqrt, prod
import threading
from typing import Optional, Tuple

import cv2
import numpy as np

from constants import RETOUCH_UNDO_DEFAULT_MIB, RETOUCH_UNDO_DEFAULT_STROKES, RESOURCE_PREFERENCE_DEFAULT
from core.render_context import RenderContext, SourceFrame
from core.source_frames import ProcessedFrame, SourceFrame as LazySourceFrame, resolve_frame
from utils.image_utils import _as_bgr
from utils._retouch_detail import DEFAULT_STRENGTH, STRENGTH_RANGE, DetailSource, PhotoAreas
from utils._retouch_exposure import PhotoGains, stroke_gains
from utils._retouch_hidden import HiddenDetail, HiddenSource
from utils._retouch_sources import _LazyRegionSource as _LazyRegionSource
from utils._retouch_canvas import NATIVE_FALLBACK, _native_retouch_kernel, try_native_adjust_tones, try_native_brush_mask, try_native_color_similarity_mask, try_native_direct_dab, try_native_masked_blend

_FROM_SOURCES = object()


_NAVIGATION_PREVIEW_BYTES = 64 * 1024 * 1024
_STRIP_EDGE = 64
TILE = 128
DEFAULT_MAX_STROKES = RETOUCH_UNDO_DEFAULT_STROKES
DEFAULT_MAX_BYTES = RETOUCH_UNDO_DEFAULT_MIB * 1024 * 1024


def _preview_source(image):
    while isinstance(image, ProcessedFrame):
        image = image.source
    return image

def _navigation_edge(frames):
    from core.source_frames import PREVIEW_EDGE

    bytes_per_pixel = 0
    for frame in frames:
        image = frame.image
        source = _preview_source(image)
        capture = source.preview if isinstance(source, LazySourceFrame) else source
        if capture is not None:
            bytes_per_pixel += max(prod(image.shape[2:]), prod(capture.shape[2:]))
    return min(PREVIEW_EDGE, isqrt(_NAVIGATION_PREVIEW_BYTES // max(1, bytes_per_pixel)))


def _strip_fallback(image, edge=_STRIP_EDGE):
    from core.source_frames import _small, display_image
    source = _preview_source(image)
    is_display = bool(getattr(source, 'preview_is_display', False))
    if isinstance(source, LazySourceFrame):
        if source.preview is None:
            return None, is_display
        source = display_image(source)
    if source is None or not source.size:
        return None, is_display
    return _small(source, edge), is_display

def _display_capture(pixels, is_display, metadata):
    from utils.image_utils import to_display_uint8
    if not is_display and metadata is not None:
        from utils.linear_dng import develop_linear
        pixels = develop_linear(pixels, metadata)
    return to_display_uint8(pixels)
def retouch_filmstrip_preview(image, metadata, edge, *, cancelled=None):
    """Use the render's captured pixels for a larger visible strip thumbnail."""
    from core.aligned_previews import registered_preview
    from core.frame_storage import frame_region
    from utils.image_utils import thumbnail_bgr

    lease = frame_region(image) if isinstance(image, np.ndarray) else nullcontext(image)
    with lease as pixels:
        preview = registered_preview(pixels, captured_only=True, edge=edge, should_cancel=cancelled)
        captured, is_display = _strip_fallback(pixels, edge) if preview is None else preview
        if captured is None:
            return None
        display = thumbnail_bgr(_display_capture(captured, is_display, metadata), edge)
        source = _preview_source(pixels)
        if isinstance(source, np.ndarray) and np.shares_memory(display, source):
            display = display.copy()
        return display


def prepare_retouch_document(base_image, context, *, cancelled=None, restoring=False, undo_limits=None):
    """Prepare strip icons and frame-local navigation pixels on the pixel worker."""
    from core.aligned_previews import registered_preview
    from core.frame_storage import frame_region
    from core.source_frames import _small

    base = resolve_frame(base_image, should_cancel=cancelled)
    max_strokes, max_bytes = undo_limits if undo_limits is not None else (DEFAULT_MAX_STROKES, DEFAULT_MAX_BYTES)
    document = RetouchDocument(base, context, restoring=restoring, max_strokes=max_strokes, max_bytes=max_bytes)
    document.source_previews, document.source_navigation_previews = [], []
    edge, remaining = _navigation_edge(document.frames), _NAVIGATION_PREVIEW_BYTES
    for frame in document.frames:
        lease = frame_region(frame.image) if isinstance(frame.image, np.ndarray) else nullcontext(frame.image)
        with lease as pixels:
            preview = registered_preview(pixels, should_cancel=cancelled, captured_only=True,
                                         edge=max(edge, _STRIP_EDGE))
            navigation = None
            if preview is None:
                strip, is_display = _strip_fallback(pixels)
                if strip is not None:
                    strip = _display_capture(strip, is_display, context.linear_dng_metadata)
            else:
                image, is_display = preview
                image = _display_capture(image, is_display, context.linear_dng_metadata)
                source = _preview_source(pixels)
                if isinstance(source, np.ndarray) and np.shares_memory(image, source):
                    image = image.copy()
                strip = _small(image, _STRIP_EDGE)
                if edge:
                    candidate = _small(image, edge)
                    if candidate.nbytes <= remaining:
                        navigation = candidate
                        remaining -= candidate.nbytes
            document.source_previews.append(strip)
            document.source_navigation_previews.append(navigation)
    return document


def _dtype_max(dtype) -> float:
    return 65535.0 if dtype == np.uint16 else 255.0


def _to_dtype(patch: np.ndarray, dst_dtype) -> np.ndarray:
    scale = _dtype_max(dst_dtype) / _dtype_max(patch.dtype)
    out = patch.astype(np.float32)
    if scale != 1.0:
        out *= scale
    return out


def _prep_bgr_f32(arr: np.ndarray) -> np.ndarray:
    out = arr.astype(np.float32) * np.float32(255.0 / _dtype_max(arr.dtype))
    if out.ndim == 2:
        return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
    return out[..., :3] if out.shape[2] == 4 else out


def _intersect_shifted_rect(tx0: int, ty0: int, tx1: int, ty1: int, ox: int, oy: int, sw: int, sh: int):
    sx0, sy0 = tx0 - ox, ty0 - oy
    nsx0, nsy0 = max(0, sx0), max(0, sy0)
    nsx1, nsy1 = min(sw, tx1 - ox), min(sh, ty1 - oy)
    if nsx0 >= nsx1 or nsy0 >= nsy1:
        return None
    tx0 += nsx0 - sx0
    ty0 += nsy0 - sy0
    tx1, ty1 = tx0 + (nsx1 - nsx0), ty0 + (nsy1 - nsy0)
    return None if tx0 >= tx1 or ty0 >= ty1 else (tx0, ty0, tx1, ty1, nsx0, nsy0, nsx1, nsy1)


def _validate_tones(highlights: float, shadows: float, saturation: float, temperature: float) -> None:
    for value in (highlights, shadows, saturation, temperature):
        if not np.isfinite(value) or not -1 <= value <= 1:
            raise ValueError("Tone adjustment must be finite and between -1 and 1")


def adjust_tones(image: np.ndarray, exposure: float, contrast: float, *,
                 highlights: float = 0., shadows: float = 0.,
                 saturation: float = 0., temperature: float = 0.) -> np.ndarray:
    """Apply global tone and colour adjustments in the image's native range."""
    _validate_tones(highlights, shadows, saturation, temperature)
    maximum = _dtype_max(image.dtype)
    if (native_out := try_native_adjust_tones(image, maximum, exposure, contrast, highlights, shadows, saturation, temperature)) is not None:
        return native_out
    pixels = image.astype(np.float32)
    color = pixels[..., :3] if pixels.ndim == 3 and pixels.shape[2] == 4 else pixels
    color *= 2.0 ** exposure
    color -= maximum / 2.0
    color *= 2.0 ** contrast
    color += maximum / 2.0
    if highlights or shadows or saturation or temperature:
        rgb = color.ndim == 3 and color.shape[2] >= 3
        if highlights or shadows or (saturation and rgb):
            luma = (color[..., 0] * 0.114 + color[..., 1] * 0.587 + color[..., 2] * 0.299) if rgb else color
            level = np.clip(luma / maximum, 0, 1)
            if highlights or shadows:
                smooth = level * level * (3 - 2 * level)
                delta = maximum * (highlights * smooth * (1 - level) + shadows * (1 - smooth) * level)
                color += delta[..., None] if rgb else delta
            if saturation and rgb:
                luma = color[..., 0] * 0.114 + color[..., 1] * 0.587 + color[..., 2] * 0.299
                color -= luma[..., None]
                color *= 1 + saturation
                color += luma[..., None]
        if temperature and rgb:
            color[..., 0] *= 1 - 0.25 * temperature
            color[..., 2] *= 1 + 0.25 * temperature
    np.clip(color, 0, maximum, out=color)
    if np.issubdtype(image.dtype, np.integer):
        np.rint(color, out=color)
    result = pixels.astype(image.dtype)
    if image.ndim == 3 and image.shape[2] == 4:
        result[..., 3] = image[..., 3]
    return result


_F32_ZERO, _F32_ONE, _F32_EPS = np.float32(0.0), np.float32(1.0), np.float32(1e-6)
_COSINE_LUT_SIZE = 4096
_COSINE_FALLOFF_LUT = (0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, _COSINE_LUT_SIZE + 1, dtype=np.float32)))).astype(np.float32)
_COSINE_FALLOFF_LUT[0], _COSINE_FALLOFF_LUT[-1] = _F32_ONE, _F32_ZERO
_COSINE_FALLOFF_LUT.setflags(write=False)


def brush_mask(diameter: int, hardness: float) -> np.ndarray:
    """Circular brush alpha, `diameter` x `diameter` in [0, 1], independent writable array."""
    d, h = max(1, int(diameter)), float(np.clip(hardness, 0.0, 1.0))
    if d == 1:
        return np.ones((1, 1), np.float32)
    if (native_alpha := try_native_brush_mask(d, h)) is not None:
        return native_alpha
    radius = np.float32(d * 0.5)
    coords = np.arange(d, dtype=np.float32) - np.float32((d - 1) * 0.5)
    c2 = coords * coords
    dist_sq = c2[:, None] + c2[None, :]
    if h >= 1.0:
        return (dist_sq <= np.float32(radius * radius)).astype(np.float32)
    dist = np.sqrt(dist_sq, out=dist_sq)
    dist *= np.float32(1.0 / float(radius))
    t = np.clip((dist - np.float32(h)) * np.float32(1.0 / (1.0 - h)), _F32_ZERO, _F32_ONE)
    alpha = _COSINE_FALLOFF_LUT[np.rint(t * np.float32(_COSINE_LUT_SIZE)).astype(np.int32)]
    alpha[dist > _F32_ONE] = _F32_ZERO
    return alpha


def _readonly_brush_mask(diameter: int, hardness: float) -> np.ndarray:
    alpha = brush_mask(diameter, hardness)
    alpha.setflags(write=False)
    return alpha
_small_brush_mask = lru_cache(maxsize=32)(_readonly_brush_mask)
_large_brush_mask = lru_cache(maxsize=2)(_readonly_brush_mask)

class StrokeCoverage:
    """Per-pixel maximum brush coverage of one stroke, stored in tiles."""

    def __init__(self, height: int, width: int, tile: int = TILE):
        self.height, self.width, self.tile = int(height), int(width), int(tile)
        self._tiles: dict[tuple[int, int], np.ndarray] = {}

    def clear(self) -> None:
        self._tiles.clear()

    def _iter_intersections(self, x0: int, y0: int, x1: int, y1: int):
        t = self.tile
        for ty in range(y0 // t, (y1 - 1) // t + 1):
            tile_y0 = ty * t
            tile_h = min(t, self.height - tile_y0)
            iy0, iy1 = max(y0, tile_y0), min(y1, tile_y0 + tile_h)
            if iy0 >= iy1:
                continue
            ly0, ly1, ay0, ay1 = iy0 - tile_y0, iy1 - tile_y0, iy0 - y0, iy1 - y0
            for tx in range(x0 // t, (x1 - 1) // t + 1):
                tile_x0 = tx * t
                tile_w = min(t, self.width - tile_x0)
                ix0, ix1 = max(x0, tile_x0), min(x1, tile_x0 + tile_w)
                if ix0 < ix1:
                    yield (tx, ty, tile_h, tile_w, ly0, ly1,
                           ix0 - tile_x0, ix1 - tile_x0, ay0, ay1, ix0 - x0, ix1 - x0)

    def active_subrect(self, x0: int, y0: int, x1: int, y1: int,
                       alpha: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        """Tight local (rx0, ry0, rx1, ry1) where `alpha` can increase coverage."""
        min_x, min_y, max_x, max_y = x1 - x0, y1 - y0, 0, 0
        for tx, ty, _th, _tw, ly0, ly1, lx0, lx1, ay0, ay1, ax0, ax1 in self._iter_intersections(x0, y0, x1, y1):
            tile = self._tiles.get((tx, ty))
            a_sub = alpha[ay0:ay1, ax0:ax1]
            diff = (a_sub > _F32_ZERO) if tile is None else (a_sub > tile[ly0:ly1, lx0:lx1])
            if not diff.any():
                continue
            nz_y, nz_x = np.flatnonzero(diff.any(axis=1)), np.flatnonzero(diff.any(axis=0))
            min_x, max_x = min(min_x, ax0 + int(nz_x[0])), max(max_x, ax0 + int(nz_x[-1]) + 1)
            min_y, max_y = min(min_y, ay0 + int(nz_y[0])), max(max_y, ay0 + int(nz_y[-1]) + 1)
        return None if min_x >= max_x or min_y >= max_y else (min_x, min_y, max_x, max_y)

    def apply(self, x0: int, y0: int, x1: int, y1: int, alpha: np.ndarray) -> np.ndarray:
        out, tiles = np.zeros(alpha.shape, dtype=np.float32), self._tiles
        for tx, ty, tile_h, tile_w, ly0, ly1, lx0, lx1, ay0, ay1, ax0, ax1 in self._iter_intersections(x0, y0, x1, y1):
            a_sub, key = alpha[ay0:ay1, ax0:ax1], (tx, ty)
            tile = tiles.get(key)
            if tile is None:
                if not a_sub.any():
                    continue
                tile = tiles[key] = np.zeros((tile_h, tile_w), dtype=np.float32)
                tile[ly0:ly1, lx0:lx1] = a_sub
                out[ay0:ay1, ax0:ax1] = a_sub
                continue
            prev = tile[ly0:ly1, lx0:lx1]
            if not np.any(a_sub > prev):
                continue
            new = np.maximum(prev, a_sub)
            delta = new - prev
            denom = np.subtract(_F32_ONE, prev)
            np.maximum(denom, _F32_EPS, out=denom)
            delta /= denom
            if np.any(prev >= _F32_ONE):
                delta[prev >= _F32_ONE] = _F32_ZERO
            tile[ly0:ly1, lx0:lx1] = new
            out[ay0:ay1, ax0:ax1] = delta
        return out


def _stroke_original_patch(target: np.ndarray, history: Optional["TileHistory"],
                           x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    """Read target pixels as they stood at the start of the active stroke."""
    patch = target[y0:y1, x0:x1]
    if history is None or not history._current:
        return patch
    original = None
    for key in history._tile_keys(x0, y0, x1, y1):
        if (tile := history._current.get(key)) is None:
            continue
        if original is None:
            original = patch.copy()
        bx, by = key[0] * TILE, key[1] * TILE
        ix0, iy0 = max(x0, bx), max(y0, by)
        ix1, iy1 = min(x1, bx + tile.shape[1]), min(y1, by + tile.shape[0])
        if ix0 < ix1 and iy0 < iy1:
            original[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0] = tile[iy0 - by:iy1 - by, ix0 - bx:ix1 - bx]
    return patch if original is None else original


def _color_similarity_mask(ref_255: Tuple[float, ...], patch: np.ndarray,
                           dtype_max: float, tolerance: int) -> np.ndarray:
    if (native_sim := try_native_color_similarity_mask(ref_255, patch, dtype_max, tolerance)) is not None:
        return native_sim
    scale, needs_scale = np.float32(255.0 / dtype_max), dtype_max != 255.0
    if patch.ndim == 3 and patch.shape[2] >= 3 and len(ref_255) >= 3:
        ref_b, ref_g, ref_r = np.float32(ref_255[0]), np.float32(ref_255[1]), np.float32(ref_255[2])
        if needs_scale:
            r = np.multiply(patch[..., 2], scale, dtype=np.float32)
            g = np.multiply(patch[..., 1], scale, dtype=np.float32)
            b = np.multiply(patch[..., 0], scale, dtype=np.float32)
        else:
            r = patch[..., 2].astype(np.float32, copy=True)
            g = patch[..., 1].astype(np.float32, copy=True)
            b = patch[..., 0].astype(np.float32, copy=True)
        rm = np.add(r, ref_r)
        rm *= np.float32(0.5)
        r -= ref_r
        r *= r
        g -= ref_g
        g *= g
        b -= ref_b
        b *= b
        w_r = np.multiply(rm, np.float32(1.0 / 256.0))
        w_r += np.float32(2.0)
        r *= w_r
        g *= np.float32(4.0)
        r += g
        np.subtract(np.float32(255.0), rm, out=rm)
        rm *= np.float32(1.0 / 256.0)
        rm += np.float32(2.0)
        b *= rm
        r += b
        r *= np.float32(1.0 / 9.0)
        np.maximum(r, _F32_ZERO, out=r)
        dist = np.sqrt(r, out=r)
    else:
        ref_val = np.float32(ref_255[0] if ref_255 else 0.0)
        if patch.ndim == 3:
            dist = patch[..., 0].astype(np.float32, copy=True)
            dist *= np.float32(0.114 * float(scale))
            dist += np.multiply(patch[..., 1], np.float32(0.587 * float(scale)), dtype=np.float32)
            dist += np.multiply(patch[..., 2], np.float32(0.299 * float(scale)), dtype=np.float32)
        else:
            dist = np.multiply(patch, scale, dtype=np.float32) if needs_scale else patch.astype(np.float32, copy=True)
        dist -= ref_val
        np.abs(dist, out=dist)
    limit = float(max(1, min(100, int(tolerance)))) * 2.55
    inner = np.float32(limit * 0.65)
    outer = np.float32(max(float(inner) + 1.0, limit * 1.15))
    dist -= inner
    dist *= np.float32(1.0 / (float(outer) - float(inner)))
    np.clip(dist, _F32_ZERO, _F32_ONE, out=dist)
    sim = np.multiply(dist, np.float32(-2.0))
    sim += np.float32(3.0)
    sim *= dist
    sim *= dist
    np.subtract(_F32_ONE, sim, out=sim)
    return sim


def _reflect_coords(coords: np.ndarray, length: int) -> np.ndarray:
    if length <= 1:
        return np.zeros_like(coords)
    period = 2 * length - 2
    rem = np.mod(coords, period)
    return np.where(rem < length, rem, period - rem)


def apply_dab(
    target: np.ndarray, source: np.ndarray, cx: float, cy: float, diameter: int,
    hardness: float = 0.4, opacity: float = 1.0, coverage: Optional[StrokeCoverage] = None,
    history: Optional["TileHistory"] = None, source_valid: Optional[np.ndarray] = None,
    offset: Tuple[int, int] = (0, 0), exposure: Optional[float] = None,
    color_tolerance: int = 0, tolerance_ref: Optional[Tuple[float, ...]] = None,
    brightness_gain: float | Tuple[float, ...] = 1.0, source_from_history: bool = False,
    pattern_spec: Optional[dict] = None, photo_gain: float | Tuple[float, ...] = 1.0,
) -> Optional[Tuple[int, int, int, int]]:
    """Blend one brush dab from `source` into `target` in place; return dirty rect or None."""
    if exposure == 0:
        return None
    (th, tw), (sh, sw) = target.shape[:2], source.shape[:2]
    d, (ox, oy) = max(1, int(diameter)), (int(offset[0]), int(offset[1]))
    x0, y0 = int(np.floor(cx - d / 2.0 + 0.5)), int(np.floor(cy - d / 2.0 + 0.5))
    tx0, ty0, tx1, ty1 = max(0, x0), max(0, y0), min(tw, x0 + d), min(th, y0 + d)
    if tx0 >= tx1 or ty0 >= ty1:
        return None
    nsx0 = nsy0 = nsx1 = nsy1 = 0
    if pattern_spec is None:
        if (rect := _intersect_shifted_rect(tx0, ty0, tx1, ty1, ox, oy, sw, sh)) is None:
            return None
        tx0, ty0, tx1, ty1, nsx0, nsy0, nsx1, nsy1 = rect
        if (coverage is None and color_tolerance <= 0 and exposure is None and photo_gain == brightness_gain == 1.0 and not source_from_history
                and (native := try_native_direct_dab(target, source, rect, x0, y0, d, hardness, opacity, source_valid, history)) is not NATIVE_FALLBACK):
            return native

    def crop_sub(arr, rx0, ry0, rx1, ry1):
        nonlocal tx0, ty0, tx1, ty1, nsx0, nsy0, nsx1, nsy1
        if rx0 > 0 or ry0 > 0 or rx1 < (tx1 - tx0) or ry1 < (ty1 - ty0):
            arr = arr[ry0:ry1, rx0:rx1]
            tx0, ty0, tx1, ty1 = tx0 + rx0, ty0 + ry0, tx0 + rx1, ty0 + ry1
            if pattern_spec is None:
                nsx0, nsy0, nsx1, nsy1 = nsx0 + rx0, nsy0 + ry0, nsx0 + rx1, nsy0 + ry1
        return arr

    mask = (_small_brush_mask if d <= 512 else _large_brush_mask)(d, float(np.clip(hardness, 0.0, 1.0)))[ty0 - y0:ty1 - y0, tx0 - x0:tx1 - x0]
    op = np.float32(np.clip(opacity, 0.0, 1.0))
    alpha = mask if op >= _F32_ONE else mask * op
    if source_valid is not None and pattern_spec is None:
        valid = source_valid[nsy0:nsy1, nsx0:nsx1]
        if not valid.all():
            if not valid.any():
                return None
            if alpha is mask:
                alpha = alpha.copy()
            alpha[~valid] = _F32_ZERO
            if not alpha.any():
                return None
    if color_tolerance > 0 and tolerance_ref is not None:
        if coverage is not None:
            if (sub := coverage.active_subrect(tx0, ty0, tx1, ty1, alpha)) is None:
                return None
            alpha = crop_sub(alpha, *sub)
        orig_tgt = _stroke_original_patch(target, history, tx0, ty0, tx1, ty1)
        sim = _color_similarity_mask(tolerance_ref, orig_tgt, _dtype_max(target.dtype), color_tolerance)
        if alpha is mask:
            alpha = np.multiply(alpha, sim)
        else:
            alpha = alpha.copy() if not alpha.flags.writeable else alpha
            alpha *= sim
        if not alpha.any():
            return None
    blend = coverage.apply(tx0, ty0, tx1, ty1, alpha) if coverage is not None else alpha
    nz_y = np.flatnonzero(blend.any(axis=1))
    if nz_y.size == 0:
        return None
    ry0, ry1 = int(nz_y[0]), int(nz_y[-1]) + 1
    nz_x = np.flatnonzero(blend[ry0:ry1].any(axis=0))
    blend = crop_sub(blend, int(nz_x[0]), ry0, int(nz_x[-1]) + 1, ry1)
    if history is not None:
        history.remember(target, tx0, ty0, tx1, ty1)

    dmax = np.float32(_dtype_max(target.dtype))
    if pattern_spec is not None:
        px0, py0, tile_w, tile_h = pattern_spec["tile_rect"]
        tile = pattern_spec.get("tile")
        if tile is None:
            tile = _stroke_original_patch(target, history, px0, py0, px0 + tile_w, py0 + tile_h)
        lx, ly = int(round(pattern_spec["origin_x"])) - px0, int(round(pattern_spec["origin_y"])) - py0
        sx, sy = int(round(pattern_spec["start_x"])), int(round(pattern_spec["start_y"]))
        rx = _reflect_coords(np.arange(tx0, tx1, dtype=np.int32) - sx + lx, tile_w)
        ry = _reflect_coords(np.arange(ty0, ty1, dtype=np.int32) - sy + ly, tile_h)
        src = _to_dtype(_as_bgr(tile[ry[:, None], rx[None, :]]), target.dtype)
    elif exposure is None:
        raw_src = _stroke_original_patch(source, history, nsx0, nsy0, nsx1, nsy1) if source_from_history else source[nsy0:nsy1, nsx0:nsx1]
        if photo_gain == brightness_gain == 1.0 and try_native_masked_blend(target, raw_src, tx0, ty0, tx1, ty1, blend):
            return tx0, ty0, tx1, ty1
        src = _to_dtype(_as_bgr(raw_src), target.dtype)
        for gain in (gain for gain in (photo_gain, brightness_gain) if gain != 1.0):    # the merge clips its own step
            src *= np.asarray(gain, np.float32)
            np.clip(src, _F32_ZERO, dmax, out=src)
    else:
        src = _stroke_original_patch(target, history, tx0, ty0, tx1, ty1).astype(np.float32)
        src *= np.float32(2.0 ** exposure)
        np.clip(src, _F32_ZERO, dmax, out=src)
    try:
        from core._native import load_native
        dab_fn = getattr(load_native(), "of_retouch_apply_dab_gain", None)
    except (ImportError, OSError, RuntimeError, AttributeError, ValueError, TypeError):
        dab_fn = None
    if dab_fn is not None and target.dtype in (np.uint8, np.uint16, np.float32) and src.dtype in (np.uint8, np.uint16, np.float32):
        dst_view = target[ty0:ty1, tx0:tx1]
        dc, sc = (1 if dst_view.ndim == 2 else dst_view.shape[2]), (1 if src.ndim == 2 else src.shape[2])
        if dc in (1, 3) and sc in (1, 3) and not (dc == 1 and sc == 3):
            if dab_fn(dst_view, src, np.ascontiguousarray(blend, dtype=np.float32), dc, sc, 1.0, 0) == 0:
                return tx0, ty0, tx1, ty1
    cur = target[ty0:ty1, tx0:tx1].astype(np.float32)
    if cur.ndim == 2 and src.ndim == 3: src = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
    if cur.ndim == 3 and cur.shape[2] == 4 and src.shape[2] == 3: src = np.dstack([src, cur[..., 3:]])
    src -= cur; src *= blend[..., None] if cur.ndim == 3 else blend; cur += src
    if np.issubdtype(target.dtype, np.integer): np.rint(cur, out=cur); np.clip(cur, _F32_ZERO, dmax, out=cur)
    target[ty0:ty1, tx0:tx1] = cur.astype(target.dtype); return tx0, ty0, tx1, ty1


class _HistoryCapacityError(Exception):
    """An active history entry would exceed its commit budget."""


class TileHistory:
    """Stroke-level undo with exact 8/16-bit tiles and a hard byte budget."""

    def __init__(self, target: np.ndarray, base: np.ndarray,
                 max_strokes: int = DEFAULT_MAX_STROKES, max_bytes: int = DEFAULT_MAX_BYTES):
        if target.shape != base.shape or target.dtype != base.dtype:
            raise ValueError("target and base must share shape and dtype")
        self.target, self.base = target, base
        self.max_strokes, self.max_bytes = max(1, int(max_strokes)), max(1, int(max_bytes))
        self._undo: list[dict] = []
        self._redo: list[dict] = []
        self._current: Optional[dict] = None
        self._current_bytes = self._reserved_bytes = 0
        self._dirty: set[tuple[int, int]] = set()
        self.evicted = False

    def begin(self) -> None:
        if self._current is not None:
            raise RuntimeError("a stroke is already open")
        self._current, self._current_bytes = {}, 0

    def remember(self, target, x0: int, y0: int, x1: int, y1: int) -> None:
        if self._current is not None:
            for key in self._tile_keys(x0, y0, x1, y1):
                self._remember_tile(target, key)

    def remember_tile(self, key: tuple[int, int]) -> None:
        self._remember_tile(self.target, key)

    def _remember_tile(self, target, key):
        if self._current is None or key in self._current:
            return
        tile = target[self._tile_slice(key)]
        if self._current_bytes + tile.nbytes + self._reserved_bytes > self.max_bytes:
            raise _HistoryCapacityError()
        data = self._tile_copy(target, key)
        self._current[key] = data
        self._current_bytes += data.nbytes

    def _trim_entries(self, undo_entries, redo_entries, retained_bytes, *, allow_redo=True):
        evicted = self.evicted
        while len(undo_entries) + len(redo_entries) > self.max_strokes or retained_bytes + self._reserved_bytes > self.max_bytes:
            if undo_entries:
                retained_bytes -= self._entry_bytes(undo_entries.pop(0))
            elif allow_redo and redo_entries:
                retained_bytes -= self._entry_bytes(redo_entries.pop(0))
            else:
                break
            evicted = True
        return evicted

    def _update_dirty(self, dirty: set, key, tile_data=None) -> None:
        sl = self._tile_slice(key)
        cur = self.target[sl] if tile_data is None else tile_data
        dirty.discard(key) if np.array_equal(cur, self.base[sl]) else dirty.add(key)

    def end(self, cancelled=None) -> str:
        """Commit the open stroke, rolling back if it is too large or cancelled."""
        if self._current is None:
            return "idle"
        if self._current_bytes + self._reserved_bytes > self.max_bytes:
            self.abort()
            return "oversize"
        if not self._current:
            self._current, self._current_bytes = None, 0
            return "empty"
        dirty = set(self._dirty)
        for key in self._current:
            if cancelled is not None and cancelled():
                self.abort()
                return "cancelled"
            self._update_dirty(dirty, key)
        if cancelled is not None and cancelled():
            self.abort()
            return "cancelled"
        undo = self._undo + [self._current]
        retained_bytes = sum(self._entry_bytes(e) for e in self._undo) + self._current_bytes
        self.evicted = self._trim_entries(undo, [], retained_bytes, allow_redo=False)
        self._undo, self._redo, self._dirty = undo, [], dirty
        self._current, self._current_bytes = None, 0
        return "committed"

    def abort(self) -> bool:
        """Roll the open stroke back to its before pixels."""
        if self._current is None:
            return False
        for key, data in self._current.items():
            self._write_tile(self.target, key, data)
        self._current, self._current_bytes = None, 0
        return True

    def _prepare_swap(self, target, undo):
        if not (source := self._undo if undo else self._redo):
            return None
        entry = source[-1]
        back = {key: self._tile_copy(target, key) for key in entry}
        dirty = set(self._dirty)
        for key, data in entry.items():
            self._update_dirty(dirty, key, data)
        undo_entries = self._undo[:-1] if undo else self._undo + [back]
        redo_entries = self._redo + [back] if undo else self._redo[:-1]
        evicted = self._trim_entries(undo_entries, redo_entries, self._total_bytes())
        return entry, back, undo_entries, redo_entries, dirty, evicted

    def _commit_swap(self, target, plan):
        entry, back, undo_entries, redo_entries, dirty, evicted = plan
        keys, attempted = tuple(entry), 0
        try:
            for key in keys:
                attempted += 1
                self._write_tile(target, key, entry[key])
        except BaseException:
            try:
                while attempted:
                    attempted -= 1
                    key = keys[attempted]
                    self._write_tile(target, key, back[key])
            except BaseException:
                self._failed_swap = plan
                raise
            raise
        self._undo, self._redo, self._dirty, self.evicted = undo_entries, redo_entries, dirty, evicted

    def undo(self, target=None) -> bool:
        target = self.target if target is None else target
        if (plan := self._prepare_swap(target, True)) is None:
            return False
        self._commit_swap(target, plan)
        return True

    def redo(self, target=None) -> bool:
        target = self.target if target is None else target
        if (plan := self._prepare_swap(target, False)) is None:
            return False
        self._commit_swap(target, plan)
        return True

    def restore_all(self) -> bool:
        """Restore every dirty tile to the base as one undoable step."""
        if not (keys := list(self._dirty)):
            return False
        self.begin()
        try:
            for key in keys:
                self.remember_tile(key)
                self._write_tile(self.target, key, self.base[self._tile_slice(key)])
            return self.end() == "committed"
        except BaseException:
            self.abort()
            raise

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    @property
    def is_dirty(self) -> bool:
        return bool(self._dirty)

    def dirty_tiles(self) -> set[tuple[int, int]]:
        return set(self._dirty)

    def _tile_keys(self, x0, y0, x1, y1):
        for ty in range(y0 // TILE, (y1 - 1) // TILE + 1):
            for tx in range(x0 // TILE, (x1 - 1) // TILE + 1):
                yield tx, ty

    def _tile_slice(self, key):
        tx, ty = key
        return (slice(ty * TILE, ty * TILE + min(TILE, self.target.shape[0] - ty * TILE)),
                slice(tx * TILE, tx * TILE + min(TILE, self.target.shape[1] - tx * TILE)))

    def entry_rect(self, entry) -> Optional[Tuple[int, int, int, int]]:
        """Pixel bounds (x0, y0, x1, y1) covered by the tiles of one entry."""
        rect, (height, width) = None, self.target.shape[:2]
        for tx, ty in entry:
            rect = _union_rect(rect, (tx * TILE, ty * TILE, min(width, (tx + 1) * TILE), min(height, (ty + 1) * TILE)))
        return rect

    def _tile_copy(self, image, key):
        return np.ascontiguousarray(image[self._tile_slice(key)].copy())

    def _write_tile(self, image, key, data):
        image[self._tile_slice(key)] = data

    def _entry_bytes(self, entry: dict) -> int:
        return sum(data.nbytes for data in entry.values())

    def _total_bytes(self) -> int:
        return sum(self._entry_bytes(e) for e in self._undo) + sum(self._entry_bytes(e) for e in self._redo)


def _evict_lru(cache: OrderedDict, total_bytes: int, index: int, value, *, max_bytes: int, max_entries: int,
               size_fn) -> int:
    prev = cache.pop(index, None)
    if prev is not None:
        total_bytes -= size_fn(prev)
    cache[index] = value
    if value is not None:
        total_bytes += size_fn(value)
    while len(cache) > 1 and (total_bytes > max_bytes or len(cache) > max_entries):
        _, evicted = cache.popitem(last=False)
        if evicted is not None:
            total_bytes -= size_fn(evicted)
    return total_bytes


class RetouchDocument:
    """One retouch session: base image, source frames, brush and history."""

    TOOLS = ("source", "detail", "restore", "exposure", "clone")
    CLONE_MODES = ("area", "pattern")
    MAX_SOURCE_OFFSET = 200
    _MAX_MASK_CACHE_ENTRIES = 256

    def __init__(self, base_image: np.ndarray, context: RenderContext,
                 *, max_strokes: int = DEFAULT_MAX_STROKES, max_bytes: int = DEFAULT_MAX_BYTES, restoring=False):
        if base_image is None:
            raise ValueError("a base image is required")
        if base_image.shape[0] != context.height or base_image.shape[1] != context.width:
            raise ValueError("base image does not match the render context")
        from core.frame_storage import scratch_directory, storage_directory, store_frame
        from core.image_loader import _has_transparency, UnsupportedTransparency

        def transparent(image):
            if isinstance(image, (LazySourceFrame, ProcessedFrame)):
                return image.ndim == 3 and image.shape[2] == 4
            return _has_transparency(image)

        if transparent(base_image) or any(f.image is not None and transparent(f.image) for f in context.frames):
            raise UnsupportedTransparency("Retouching transparent images is unsupported")
        if restoring:
            base = working = base_image
        else:
            with scratch_directory(explicit_directory=storage_directory()):
                base = store_frame(base_image)
                working = store_frame(base)
        self._initialize(base, working, context, max_strokes, max_bytes, frame_index=0 if restoring else None)

    @classmethod
    def _for_replay(cls, document, *, max_strokes, max_bytes, snapshot=False):
        from core.frame_storage import create_transient_frame, scratch_directory, storage_directory, store_frame
        if not isinstance(document, RetouchDocument):
            raise TypeError("Replay requires a retouch document")
        with scratch_directory(explicit_directory=storage_directory()):
            working = (create_transient_frame(document.base.shape, document.base.dtype)
                       if snapshot else store_frame(document.base))
        replay = cls.__new__(cls)
        replay._initialize(document.base, working, document.context, max_strokes, max_bytes,
                           frame_index=document.frame_index)
        replay.frames = list(document.frames)
        return replay

    def _initialize(self, base, working, context, max_strokes, max_bytes, *, frame_index=None):
        self.base, self.working, self.context = base, working, context
        self.frames: list[SourceFrame] = list(context.frames)
        self._source_cache, self._source_cache_bytes = OrderedDict(), 0
        self._source_lock = threading.Lock()
        self.frame_index = self._first_usable_frame() if frame_index is None else frame_index
        self.tool, self.diameter, self.hardness, self.opacity, self.exposure = "source", 64, 0.4, 1.0, 0.5
        self.color_tolerance = self.brush_brightness = self.source_offset_x = self.source_offset_y = 0
        self.brush_auto_brightness, self.photo_gains = False, PhotoGains(context, self.frames)
        self.detail_strength, self.detail_step = DEFAULT_STRENGTH, 0
        self.photo_areas, self.hidden_detail = PhotoAreas(), HiddenDetail()
        self.clone_mode, self.clone_origin = "area", None
        self._source_index_map: Optional[np.ndarray] = None
        self._source_index_map_origin, self._source_index_map_scale = (0, 0), (1.0, 1.0)
        self._source_index_map_valid: Optional[np.ndarray] = None
        self.history = TileHistory(self.working, self.base, max_strokes=max_strokes, max_bytes=max_bytes)
        self._stroke = self._stroke_cache = self._coverage = self._stroke_failure = self._stroke_start_rect = None
        self._mask_cache: OrderedDict[int, Optional[np.ndarray]] = OrderedDict()
        self._mask_cache_bytes = 0
        self._checkpoint_lock = threading.Lock()
        self._provenance = self._checkpoint_background_states = self.stacked_image = None
        self._operations, self._cursor = [], 0
        self._point_count, self._record_overflow, self.last_status = 0, False, ""
        self._background_fills, self._background_analyses = {}, {}

    @property
    def checkpoint_ready(self):
        return self._provenance is not None

    def initialize_checkpoint(self, cancelled=None):
        from utils.retouch_checkpoint import provenance
        with self._checkpoint_lock:
            if self._provenance is not None:
                return
        self.resolve_all_sources(cancelled)
        initial = provenance(self, cancelled)
        with self._checkpoint_lock:
            if cancelled is not None and cancelled():
                raise ValueError("Retouch checkpoint initialization cancelled")
            self._provenance = initial

    @property
    def width(self) -> int:
        return int(self.working.shape[1])

    @property
    def height(self) -> int:
        return int(self.working.shape[0])

    @property
    def frame_count(self) -> int:
        return len(self.frames)

    @property
    def active_frame(self) -> SourceFrame:
        return self.frames[self.frame_index]

    def prepared_source(self, index):
        """Return recently prepared brush pixels and mask together, if resident."""
        frame = self.frames[index]
        if frame.aligned and index not in self._mask_cache:
            return None
        with self._source_lock:
            pixels = self._source_cache.get(index)
        if pixels is None:
            if not isinstance(frame.image, np.ndarray):
                return None
            pixels = frame.image
        return pixels, self._mask_cache.get(index)

    def retain_prepared_source(self, index, pixels, valid, *, mask_ready=True):
        """Publish a completed selection without replacing its lazy descriptor."""
        if pixels is not self.frames[index].image:
            with self._source_lock:
                self._remember_pixels(index, pixels)
        if mask_ready and self.frames[index].aligned:
            self._remember_mask(index, valid)

    def _remember_pixels(self, index, pixels):
        from constants import FRAME_RAM_BUDGET_BYTES
        from core.frame_storage import is_mapped_frame
        self._source_cache_bytes = _evict_lru(
            self._source_cache, self._source_cache_bytes, index, pixels,
            max_bytes=FRAME_RAM_BUDGET_BYTES, max_entries=max(4, min(16, len(self.frames))),
            size_fn=lambda p: 0 if is_mapped_frame(p) else int(p.nbytes))

    def source_pixels(self, index: int):
        """Resolve the selected captured frame, retaining recent frames within budget."""
        from core.frame_storage import is_mapped_frame, store_frame

        image = self.frames[index].image
        if not isinstance(image, (LazySourceFrame, ProcessedFrame)):
            return image
        with self._source_lock:
            if index in self._source_cache:
                self._source_cache.move_to_end(index)
                return self._source_cache[index]
        pixels = resolve_frame(image)
        from core.image_loader import _has_transparency, UnsupportedTransparency
        if _has_transparency(pixels):
            raise UnsupportedTransparency("Retouching transparent images is unsupported")
        if not is_mapped_frame(pixels) and int(pixels.nbytes) >= 4 * 1024 * 1024:
            pixels = store_frame(pixels)
        with self._source_lock:
            if index in self._source_cache:
                self._source_cache.move_to_end(index)
                return self._source_cache[index]
            self._remember_pixels(index, pixels)
            return pixels

    def _source_reader(self, index: int):
        image = self.frames[index].image
        if not isinstance(image, (LazySourceFrame, ProcessedFrame)):
            return image
        with self._source_lock:
            if (cached := self._source_cache.get(index)) is not None:
                self._source_cache.move_to_end(index)
                return cached
        return _LazyRegionSource(image, self, index)

    @property
    def stroke_active(self) -> bool:
        return self._stroke is not None

    @property
    def is_dirty(self) -> bool:
        return self.history.is_dirty

    @property
    def can_undo(self) -> bool:
        return self.history.can_undo

    @property
    def can_redo(self) -> bool:
        return self.history.can_redo

    def undo_usage(self) -> tuple[int, int, int]:
        """Undo steps, redo steps and retained tile/diagnostic bytes."""
        h = self.history
        return len(h._undo), len(h._redo), h._total_bytes() + sum(
            self._background_map_bytes(fill) for fill in self._background_fills.values())

    def _first_usable_frame(self) -> int:
        for index, frame in enumerate(self.frames):
            image = frame.image
            if image is not None and image.size and (isinstance(image, (LazySourceFrame, ProcessedFrame)) or np.any(image)):
                return index
        return 0

    def resolve_source(self, index: int, cancelled=None):
        return self.resolve_source_frame(self.frames[index], cancelled)

    @staticmethod
    def resolve_source_frame(frame, cancelled=None):
        """Resolve one captured frame, retaining its full-quality pixels."""
        from core.frame_storage import store_frame
        from core.image_loader import _has_transparency, UnsupportedTransparency
        from core.registration import RegistrationCancelled
        image = frame.image
        if isinstance(image, (LazySourceFrame, ProcessedFrame)):
            image = resolve_frame(image, should_cancel=cancelled)
            if cancelled is not None and cancelled():
                raise RegistrationCancelled()
            if _has_transparency(image):
                raise UnsupportedTransparency("Retouching transparent images is unsupported")
            image = store_frame(image)
            if cancelled is not None and cancelled():
                raise RegistrationCancelled()
            frame = dataclasses.replace(frame, image=image)
        return frame

    def resolve_all_sources(self, cancelled=None, progress=None):
        total = len(self.frames)
        for index in range(total):
            self.frames[index] = self.resolve_source(index, cancelled)
            if progress is not None:
                progress((index + 1) / total)
        self.context = dataclasses.replace(self.context, frames=tuple(self.frames))

    def result(self) -> np.ndarray:
        return self.working

    def _run_tile_transaction(self, tile_fn, operation, *, cancelled=None, fill=None,
                              reserved_bytes=0, progress=None):
        old_reserved, published = self.history._reserved_bytes, False
        self.history.begin()
        try:
            if reserved_bytes:
                self.history._reserved_bytes = reserved_bytes
            for key in self.history._tile_keys(0, 0, self.width, self.height):
                if cancelled is not None and cancelled():
                    self.history.abort()
                    return "cancelled"
                sl = self.history._tile_slice(key)
                tile = self.working[sl]
                new = tile_fn(sl, tile)
                if not np.array_equal(tile, new):
                    if reserved_bytes and self.history._current_bytes + tile.nbytes + reserved_bytes > self.history.max_bytes:
                        self.history.abort()
                        return "oversize"
                    self.history.remember_tile(key)
                    tile[...] = new
                if progress is not None and sl[1].stop == self.width:
                    progress(0.96 + 0.03 * sl[0].stop / self.height, 'saving the retouch')
            if cancelled is not None and cancelled():
                self.history.abort()
                return "cancelled"
            status = self._commit_stroke_operation(operation, cancelled=cancelled, fill=fill)
            published = status in ("committed", "empty")
            if published and progress is not None:
                progress(1., 'done')
            return status
        except _HistoryCapacityError:
            self.history.abort()
            return "oversize"
        except BaseException:
            self.history.abort()
            raise
        finally:
            if reserved_bytes and not published:
                self.history._reserved_bytes = old_reserved

    def adjust_tones(self, exposure: float, contrast: float, cancelled=None, *,
                     highlights: float = 0., shadows: float = 0.,
                     saturation: float = 0., temperature: float = 0.) -> str:
        """Apply a whole-image adjustment as one bounded history transaction."""
        if self.stroke_active:
            return "busy"
        _validate_tones(highlights, shadows, saturation, temperature)
        if not any((exposure, contrast, highlights, shadows, saturation, temperature)):
            return "empty"
        if self._cursor >= 100000:
            self.last_status = "record_limit"
            return "record_limit"
        if self.working.nbytes > self.history.max_bytes:
            return "oversize"
        operation = {
            "type": "tones", "exposure": float(exposure), "contrast": float(contrast),
            "highlights": float(highlights), "shadows": float(shadows),
            "saturation": float(saturation), "temperature": float(temperature),
        }
        return self._run_tile_transaction(
            lambda _sl, tile: adjust_tones(
                tile, exposure, contrast, highlights=highlights, shadows=shadows,
                saturation=saturation, temperature=temperature),
            operation, cancelled=cancelled,
        )

    def auto_background_supported(self) -> bool:
        """Every frame must cover the whole result (not an ROI paste)."""
        return len(self.frames) >= 2 and all(
            f.image is not None and f.offset_x == 0 and f.offset_y == 0
            and f.image.shape[:2] == (self.height, self.width) for f in self.frames)

    def auto_background(self, preset: str = "auto", clean: bool = True, cancelled=None, progress=None,
                        keep_soft_parts: bool = False, *, use_gpu: bool = True, near_end=_FROM_SOURCES,
                        thread_count: int = 1, resource_preference: str = RESOURCE_PREFERENCE_DEFAULT, resource_notice=None) -> str:
        """Replace the background of the current result with one source frame as one history transaction."""
        import os
        from core.background_fill import BackgroundFillCancelled, replace_background
        from core.focus_order import FocusProbeCancelled, focus_near_end
        from core.frame_resolution_cache import borrow_retained_frame
        from core.registration import RegistrationCancelled
        from core.resource_policy import heavy_job

        if self.stroke_active:
            return "busy"
        if self._cursor >= 100000:
            self.last_status = "record_limit"
            return "record_limit"
        if not self.auto_background_supported():
            return "unsupported"
        stacked = self.stacked_image
        if stacked is None or stacked.shape != self.working.shape:
            stacked = self.base
        try:
            if near_end is _FROM_SOURCES:
                paths = tuple(getattr(self.context, "source_paths", ()) or ())
                if len(paths) == len(self.frames) and all(paths) and all(
                    os.path.basename(p) == f.name for p, f in zip(paths, self.frames)
                ):
                    near_end = focus_near_end(paths, cancelled=cancelled)
                else:
                    near_end = None
            if progress is not None:
                progress(0., 'waiting for processing')
            with heavy_job(cancelled):
                analyse = (lambda frac, msg: progress(0.96 * frac, msg) if msg != 'done' else None) if progress is not None else None
                result = replace_background(
                    [borrow_retained_frame(f.image) for f in self.frames], stacked, preset=preset,
                    aligned=[f.aligned for f in self.frames], clean=clean, keep_soft_parts=keep_soft_parts,
                    near_end=near_end, composite_onto=None if stacked is self.base and not self.is_dirty else self.working,
                    cancelled=cancelled, progress=analyse, use_gpu=use_gpu, thread_count=thread_count,
                    resource_preference=resource_preference, resource_notice=resource_notice)
        except (BackgroundFillCancelled, FocusProbeCancelled, RegistrationCancelled):
            return "cancelled"
        if progress is not None:
            progress(0.96, 'saving the retouch')
        image = result.image
        map_bytes = sum(layer.nbytes for _, layer, _ in result.missing.layers())
        changed = not np.array_equal(image, self.working)
        before = self.background_fill if changed else (self._background_fill_at(self._cursor - 1) if self.can_undo else None)
        required_maps = 0 if self._checkpoint_background_states is not None else (map_bytes + self._background_map_bytes(before))
        minimum_entry = self.history._entry_bytes(self.history._undo[-1]) if not changed and self.can_undo else 0
        if required_maps + minimum_entry > self.history.max_bytes:
            return "oversize"
        operation = {"type": "auto_background", "preset": str(preset), "clean": bool(clean)}
        if keep_soft_parts:
            operation["keep_soft_parts"] = True
        if near_end is not None:
            operation["near_end"] = int(near_end)
        operation["from_stacked" if stacked is self.stacked_image else "from_base"] = True
        return self._run_tile_transaction(
            lambda sl, _tile: image[sl], operation, cancelled=cancelled,
            fill=dataclasses.replace(result, image=None), reserved_bytes=required_maps, progress=progress)

    def set_frame(self, index: int) -> bool:
        if self._stroke is not None or not 0 <= int(index) < len(self.frames):
            return False
        self.frame_index = int(index)
        return True

    def set_tool(self, tool: str) -> bool:
        if self._stroke is not None or tool not in self.TOOLS:
            return False
        self.tool = tool
        return True

    def set_brush(self, diameter=None, hardness=None, opacity=None) -> bool:
        if self._stroke is not None:
            return False
        if diameter is not None:
            self.diameter = max(1, min(2048, int(diameter)))
        if hardness is not None:
            self.hardness = float(np.clip(hardness, 0.0, 1.0))
        if opacity is not None:
            self.opacity = float(np.clip(opacity, 0.01, 1.0))
        return True

    def set_color_tolerance(self, value: int) -> bool:
        if self._stroke is not None:
            return False
        self.color_tolerance = max(0, min(100, int(value)))
        return True

    def set_brush_brightness(self, value: int) -> bool:
        if self._stroke is not None:
            return False
        self.brush_brightness = max(-50, min(50, int(value)))
        return True

    def set_brush_auto_brightness(self, enabled: bool) -> bool:
        if self._stroke is not None:
            return False
        self.brush_auto_brightness = bool(enabled)
        return True

    def set_detail_strength(self, percent: int) -> bool:
        if self._stroke is not None:
            return False
        self.detail_strength = max(STRENGTH_RANGE[0], min(STRENGTH_RANGE[1], int(percent)))
        return True

    def find_detail(self, x: float, y: float, cancelled=None, progress=None) -> Optional[Tuple[int, int]]:
        """The photo and the step a detail stroke from here should use, or None when the result lacks nothing."""
        from utils._retouch_hidden import find_detail
        return None if self._stroke is not None else find_detail(self, x, y, cancelled, progress)

    def recover_everywhere(self, cancelled=None, progress=None) -> str:
        """Add the detail that the automatic Detail Brush finds first, in the whole picture, as one step."""
        from utils._retouch_hidden import recover_everywhere
        return "blocked" if self._stroke is not None else recover_everywhere(self, cancelled, progress)

    def set_source_offset(self, dx: int, dy: int) -> bool:
        if self._stroke is not None:
            return False
        limit = self.MAX_SOURCE_OFFSET
        self.source_offset_x, self.source_offset_y = max(-limit, min(limit, int(dx))), max(-limit, min(limit, int(dy)))
        return True

    def reset_source_offset(self) -> bool:
        return self.set_source_offset(0, 0)

    def set_clone_mode(self, mode: str) -> bool:
        if self._stroke is not None or mode not in self.CLONE_MODES:
            return False
        self.clone_mode = mode
        return True

    def set_clone_origin(self, x: float, y: float) -> bool:
        if self._stroke is not None or not (0 <= x < self.width and 0 <= y < self.height):
            return False
        self.clone_origin = (float(x), float(y))
        return True

    def clear_clone_origin(self) -> bool:
        if self._stroke is not None:
            return False
        self.clone_origin = None
        return True

    def auto_align_patch(self, cx: float, cy: float, window_size: int = 128) -> Tuple[int, int, float]:
        """Estimate local residual X/Y shift between active source and output around (cx, cy)."""
        if self._stroke is not None or not self.frames:
            return self.source_offset_x, self.source_offset_y, 0.0
        frame, source = self.active_frame, self.source_pixels(self.frame_index)
        sh, sw = source.shape[:2]
        w = max(32, min(256, int(window_size), self.width, self.height, sw, sh))
        half = w // 2
        tx0 = max(0, max(frame.offset_x, min(self.width - w, frame.offset_x + sw - w, int(round(cx)) - half)))
        ty0 = max(0, max(frame.offset_y, min(self.height - w, frame.offset_y + sh - w, int(round(cy)) - half)))
        sx0, sy0 = tx0 - frame.offset_x, ty0 - frame.offset_y
        pw, ph = min(w, self.width - tx0, sw - sx0), min(w, self.height - ty0, sh - sy0)
        if pw < 16 or ph < 16:
            return self.source_offset_x, self.source_offset_y, 0.0

        def _to_gray_f32(patch):
            arr = (_to_dtype(_as_bgr(patch), np.uint8) if patch.ndim == 3
                   else patch.astype(np.float32) * np.float32(255.0 / _dtype_max(patch.dtype)))
            if arr.ndim == 3:
                arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
            arr = arr.astype(np.float32, copy=False)
            return arr - float(np.mean(arr))

        tgt_patch = _to_gray_f32(self.working[ty0:ty0 + ph, tx0:tx0 + pw])
        src_patch = _to_gray_f32(source[sy0:sy0 + ph, sx0:sx0 + pw])
        if float(np.std(tgt_patch)) < 1e-3 or float(np.std(src_patch)) < 1e-3:
            self.set_source_offset(0, 0)
            return 0, 0, 0.0
        hann = cv2.createHanningWindow((pw, ph), cv2.CV_32F)
        (shift_x, shift_y), response = cv2.phaseCorrelate(src_patch, tgt_patch, hann)
        if not (np.isfinite(shift_x) and np.isfinite(shift_y) and np.isfinite(response)):
            return self.source_offset_x, self.source_offset_y, 0.0
        max_shift = min(64, max(8, min(pw, ph) // 2))
        dx = int(np.clip(round(float(shift_x)), -max_shift, max_shift))
        dy = int(np.clip(round(float(shift_y)), -max_shift, max_shift))
        self.set_source_offset(dx, dy)
        return dx, dy, float(response)

    def _quantize_rendered_depth(self, max_side: Optional[int] = None) -> Optional[Tuple[np.ndarray, Tuple[int, int], Optional[np.ndarray]]]:
        depth, n = getattr(self.context, "rendered_depth", None), len(self.frames)
        if depth is None or n == 0:
            return None
        index01, valid_mask = depth.index, depth.valid_mask
        if max_side is not None and max_side > 0:
            dh, dw = index01.shape[:2]
            step = max(1, (max(dh, dw) + max_side - 1) // max_side)
            if step > 1:
                index01 = index01[::step, ::step]
                if valid_mask is not None:
                    valid_mask = valid_mask[::step, ::step]
        dtype = np.uint8 if n <= 256 else np.uint16
        if n == 1:
            idx = np.zeros(index01.shape, dtype=dtype)
        else:
            vals = np.clip(np.asarray(index01, dtype=np.float32), _F32_ZERO, _F32_ONE)
            vals *= np.float32(n - 1)
            vals += np.float32(0.5)
            idx = np.floor(vals, out=vals).astype(dtype)
            if depth.reverse_order:
                idx = np.asarray((n - 1) - idx, dtype=dtype)
        return idx, (self.frames[0].offset_x, self.frames[0].offset_y), valid_mask

    def overlay_depth_index(self, max_side: int = 1024) -> Optional[Tuple[np.ndarray, Tuple[int, int], Optional[np.ndarray]]]:
        """Return a bounded-resolution index map suitable for instant display overlays."""
        if (rendered := self._quantize_rendered_depth(max_side=max_side)) is not None:
            return rendered
        if self._source_index_map is not None:
            return self._source_index_map, self._source_index_map_origin, self._source_index_map_valid
        return None

    def _reference_base_image(self):
        return (self.stacked_image if self.stacked_image is not None
                and self.stacked_image.shape[:2] == (self.height, self.width) else self.base)

    def source_index_map(self, max_side: int = 512, cancelled=None) -> Tuple[np.ndarray, Tuple[int, int], Optional[np.ndarray]]:
        """Return a compact per-pixel contributing source frame index map."""
        if self._source_index_map is not None:
            return self._source_index_map, self._source_index_map_origin, self._source_index_map_valid
        if (rendered := self._quantize_rendered_depth()) is not None:
            self._source_index_map, self._source_index_map_origin, self._source_index_map_valid = rendered
            self._source_index_map_scale = (1.0, 1.0)
            return rendered
        n = len(self.frames)
        dtype = np.uint8 if n <= 256 else np.uint16
        if n <= 1:
            idx = np.zeros((self.height, self.width), dtype=dtype)
            self._source_index_map, self._source_index_map_origin = idx, (0, 0)
            self._source_index_map_scale, self._source_index_map_valid = (1.0, 1.0), None
            return idx, (0, 0), None

        base_img = self._reference_base_image()
        scale = min(1.0, float(max(64, int(max_side))) / float(max(self.height, self.width, 1)))
        mh, mw = max(1, int(round(self.height * scale))), max(1, int(round(self.width * scale)))

        def _prep_small(arr, tw, th):
            if arr.shape[1] != tw or arr.shape[0] != th:
                arr = cv2.resize(arr, (tw, th), interpolation=cv2.INTER_AREA)
            return _prep_bgr_f32(arr)

        base_small = _prep_small(base_img, mw, mh)
        best_score = np.full((mh, mw), np.inf, dtype=np.float32)
        best_idx = np.zeros((mh, mw), dtype=dtype)
        any_valid = np.zeros((mh, mw), dtype=bool)
        nav_previews = getattr(self, "source_navigation_previews", None)
        for i, frame in enumerate(self.frames):
            if cancelled is not None and cancelled():
                raise ValueError("Source index map cancelled")
            if isinstance(frame.image, np.ndarray):
                pixels = frame.image
            elif nav_previews is not None and i < len(nav_previews) and nav_previews[i] is not None:
                pixels = nav_previews[i]
            else:
                pixels = self.source_pixels(i)
            if pixels is None or pixels.size == 0:
                continue
            sx0, sy0 = max(0, int(round(frame.offset_x * scale))), max(0, int(round(frame.offset_y * scale)))
            sx1 = min(mw, sx0 + max(1, int(round(frame.width * scale))))
            sy1 = min(mh, sy0 + max(1, int(round(frame.height * scale))))
            if sx0 >= sx1 or sy0 >= sy1:
                continue
            sub_w, sub_h = sx1 - sx0, sy1 - sy0
            mask_u8 = (cv2.resize(mask.astype(np.uint8), (sub_w, sub_h), interpolation=cv2.INTER_NEAREST)
                       if frame.aligned and (mask := self.mask_for(i)) is not None else None)
            from utils._retouch_canvas import update_source_index_frame
            update_source_index_frame(
                _prep_small(pixels, sub_w, sub_h), base_small[sy0:sy1, sx0:sx1], mask_u8,
                best_score[sy0:sy1, sx0:sx1], best_idx[sy0:sy1, sx0:sx1], any_valid[sy0:sy1, sx0:sx1],
                i, _native_retouch_kernel("of_retouch_source_index_update"),
            )

        valid_mask = None if np.all(any_valid) else any_valid
        self._source_index_map, self._source_index_map_origin = best_idx, (0, 0)
        self._source_index_map_scale = (mw / float(self.width), mh / float(self.height))
        self._source_index_map_valid = valid_mask
        return best_idx, (0, 0), valid_mask

    def locate_contributing_frame(self, x: float, y: float) -> Optional[int]:
        """Return the 0-based contributing source frame index at result pixel (x, y)."""
        n = len(self.frames)
        if n == 0 or not (0 <= x < self.width and 0 <= y < self.height):
            return None
        if n == 1:
            return 0
        ix, iy = min(self.width - 1, max(0, int(round(x)))), min(self.height - 1, max(0, int(round(y))))
        if (depth := getattr(self.context, "rendered_depth", None)) is not None:
            lx, ly = ix - self.frames[0].offset_x, iy - self.frames[0].offset_y
            dh, dw = depth.index.shape[:2]
            if 0 <= lx < dw and 0 <= ly < dh and (depth.valid_mask is None or bool(depth.valid_mask[ly, lx])):
                if np.isfinite(val := float(depth.index[ly, lx])):
                    idx = int(np.floor(np.clip(val, 0.0, 1.0) * (n - 1) + 0.5))
                    return max(0, min(n - 1, (n - 1) - idx if depth.reverse_order else idx))
        if self._source_index_map is not None:
            ox, oy = self._source_index_map_origin
            sx, sy = self._source_index_map_scale
            mh, mw = self._source_index_map.shape[:2]
            mx, my = int(np.floor((ix - ox) * sx)), int(np.floor((iy - oy) * sy))
            if 0 <= mx < mw and 0 <= my < mh and (self._source_index_map_valid is None or bool(self._source_index_map_valid[my, mx])):
                return max(0, min(n - 1, int(self._source_index_map[my, mx])))

        r = 5
        tx0, ty0 = max(0, ix - r), max(0, iy - r)
        tx1, ty1 = min(self.width, ix + r + 1), min(self.height, iy + r + 1)
        base_patch = _prep_bgr_f32(self._reference_base_image()[ty0:ty1, tx0:tx1])
        nav_previews = getattr(self, "source_navigation_previews", None)
        best_index, best_cost = None, float("inf")
        for i, frame in enumerate(self.frames):
            if not frame.contains(ix, iy):
                continue
            is_array = isinstance(frame.image, np.ndarray)
            if not is_array and nav_previews is not None and i < len(nav_previews) and nav_previews[i] is not None:
                nav = nav_previews[i]
                nh, nw = nav.shape[:2]
                nx = min(nw - 1, max(0, int(round((ix - frame.offset_x) * nw / max(1, frame.width)))))
                ny = min(nh - 1, max(0, int(round((iy - frame.offset_y) * nh / max(1, frame.height)))))
                px_nav = nav[ny, nx].astype(np.float32)
                if px_nav.ndim == 0:
                    px_nav = np.array([px_nav, px_nav, px_nav], dtype=np.float32)
                cost = float(np.mean(np.abs(px_nav[:3] - base_patch[iy - ty0, ix - tx0])))
            else:
                pixels = frame.image if is_array else self.source_pixels(i)
                nsx0, nsy0 = max(0, tx0 - frame.offset_x), max(0, ty0 - frame.offset_y)
                nsx1, nsy1 = min(frame.width, tx1 - frame.offset_x), min(frame.height, ty1 - frame.offset_y)
                if nsx0 >= nsx1 or nsy0 >= nsy1:
                    continue
                if is_array and frame.aligned:
                    if (mask := self.mask_for(i)) is not None and not bool(mask[int(iy - frame.offset_y), int(ix - frame.offset_x)]):
                        continue
                bx0, by0 = nsx0 - (tx0 - frame.offset_x), nsy0 - (ty0 - frame.offset_y)
                src_patch = _prep_bgr_f32(pixels[nsy0:nsy1, nsx0:nsx1])
                cost = float(np.mean(np.abs(src_patch - base_patch[by0:by0 + (nsy1 - nsy0), bx0:bx0 + (nsx1 - nsx0)])))
                if is_array:
                    gray = cv2.cvtColor(src_patch, cv2.COLOR_BGR2GRAY)
                    cost -= 1e-4 * float(np.mean(np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))))
            if cost < best_cost:
                best_cost, best_index = cost, i
        return best_index

    def mask_for(self, index: int, *, cancelled=None) -> Optional[np.ndarray]:
        frame = self.frames[index]
        if not frame.aligned:
            return None
        if index in self._mask_cache:
            self._mask_cache.move_to_end(index)
            return self._mask_cache[index]
        if frame.coverage is not None:
            mask = frame.valid_mask(should_cancel=cancelled)
        else:
            from core.frame_storage import frame_region
            with frame_region(self.source_pixels(index)) as pixels:
                mask = dataclasses.replace(frame, image=pixels).valid_mask(should_cancel=cancelled)
        self._remember_mask(index, mask)
        return mask

    def _remember_mask(self, index, mask):
        from constants import FRAME_RAM_BUDGET_BYTES
        self._mask_cache_bytes = _evict_lru(
            self._mask_cache, self._mask_cache_bytes, index, mask,
            max_bytes=max(1, FRAME_RAM_BUDGET_BYTES // 3),
            max_entries=self._MAX_MASK_CACHE_ENTRIES, size_fn=lambda m: int(m.nbytes))

    def source_valid_at(self, x: float, y: float) -> bool:
        if not (0 <= x < self.width and 0 <= y < self.height):
            return False
        if self.tool in ("restore", "exposure") or (self.tool == "detail" and self.detail_step):
            return True
        if self.tool == "clone":
            return self.clone_origin is not None
        frame = self.active_frame
        shifted = self.tool == "source"
        sx, sy = x - self.source_offset_x * shifted, y - self.source_offset_y * shifted
        if not frame.contains(sx, sy):
            return False
        lx, ly = frame.local_point(sx, sy)
        if frame.coverage is not None:
            return frame.coverage.valid_at(int(lx), int(ly))
        mask = self.mask_for(self.frame_index)
        return True if mask is None else bool(mask[int(ly), int(lx)])

    def _sample_color_255(self, x: float, y: float) -> Tuple[float, ...]:
        ix = min(self.width - 1, max(0, int(round(x))))
        iy = min(self.height - 1, max(0, int(round(y))))
        pixel = self.working[iy, ix]
        scale = 255.0 / _dtype_max(self.working.dtype)
        if np.ndim(pixel) == 0:
            return (round(float(pixel) * scale, 4),)
        return tuple(round(float(value) * scale, 4) for value in pixel[:3])

    def _estimate_auto_brightness_gain(self, frame_index: int, x: float, y: float,
                                       offset: Tuple[int, int], diameter: int, photo_gain=1.0) -> float:
        source, valid = self._source_reader(frame_index), self.mask_for(frame_index)
        sh, sw = source.shape[:2]
        r = max(4, min(64, int(diameter) // 2))
        ix, iy = int(round(x)), int(round(y))
        if (rect := _intersect_shifted_rect(
            max(0, ix - r), max(0, iy - r), min(self.width, ix + r + 1), min(self.height, iy + r + 1),
            int(offset[0]), int(offset[1]), sw, sh,
        )) is None:
            return 1.0
        tx0, ty0, tx1, ty1, nsx0, nsy0, nsx1, nsy1 = rect
        tgt = self.working[ty0:ty1, tx0:tx1].astype(np.float32)
        src = np.minimum(_to_dtype(_as_bgr(source[nsy0:nsy1, nsx0:nsx1]), self.working.dtype) * np.asarray(photo_gain, np.float32), np.float32(_dtype_max(self.working.dtype)))
        if tgt.ndim == 2 and src.ndim == 3:
            src = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
        if tgt.ndim == 3 and tgt.shape[2] >= 3:
            w_b, w_g, w_r = np.float32(0.114), np.float32(0.587), np.float32(0.299)
            tgt_luma = tgt[..., 0] * w_b + tgt[..., 1] * w_g + tgt[..., 2] * w_r
            src_luma = src[..., 0] * w_b + src[..., 1] * w_g + src[..., 2] * w_r
        else:
            tgt_luma, src_luma = tgt, src
        if valid is not None:
            v = valid[nsy0:nsy1, nsx0:nsx1]
            if not np.any(v):
                return 1.0
            tgt_vals, src_vals = tgt_luma[v], src_luma[v]
        else:
            tgt_vals, src_vals = tgt_luma.ravel(), src_luma.ravel()
        floor = 1e-3 * _dtype_max(self.working.dtype)
        src_med, tgt_med = float(np.median(src_vals)), float(np.median(tgt_vals))
        return 1.0 if (src_med <= floor or tgt_med <= floor) else round(float(np.clip(tgt_med / src_med, 0.5, 2.0)), 4)

    def _build_stroke_cache(self, locked: dict) -> dict:
        color_tolerance, tolerance_ref, (photo_gain, brightness_gain) = 0, None, stroke_gains(locked)
        source_from_history, pattern_spec = False, None
        if locked["tool"] == "source":
            frame = self.frames[locked["frame"]]
            source = self._source_reader(locked["frame"])
            sox, soy = locked.get("source_offset", (0, 0))
            offset = (frame.offset_x + int(sox), frame.offset_y + int(soy))
            valid = self.mask_for(locked["frame"])
            color_tolerance = int(locked.get("color_tolerance", 0))
            if color_tolerance > 0 and "tolerance_ref" in locked:
                tolerance_ref = tuple(locked["tolerance_ref"])
        elif locked["tool"] == "detail":
            offset, valid = (0, 0), None
            source = (HiddenSource(self, locked["detail_step"], locked["detail_strength"]) if locked["detail_step"] else
                      DetailSource(self, locked["frame"], locked["detail_strength"], self.mask_for(locked["frame"])))
        elif locked["tool"] == "clone":
            source, valid = self.working, None
            origin, start = locked["clone_origin"], locked["points"][0]
            if locked.get("clone_mode") == "pattern":
                offset = (0, 0)
                tw, th = min(self.width, max(16, int(locked["diameter"]))), min(self.height, max(16, int(locked["diameter"])))
                ax, ay = float(origin[0]), float(origin[1])
                px0, py0 = max(0, min(self.width - tw, int(round(ax)) - tw // 2)), max(0, min(self.height - th, int(round(ay)) - th // 2))
                pattern_spec = {
                    "tile_rect": (px0, py0, tw, th), "origin_x": ax, "origin_y": ay,
                    "start_x": float(start[0]), "start_y": float(start[1]),
                    "tile": self.working[py0:py0 + th, px0:px0 + tw].copy(),
                }
            else:
                offset = (-int(round(origin[0] - start[0])), -int(round(origin[1] - start[1])))
                source_from_history = True
        else:
            source, offset, valid = self.base, (0, 0), None
        return {
            "source": source, "valid": valid, "offset": offset, "color_tolerance": color_tolerance,
            "tolerance_ref": tolerance_ref, "brightness_gain": brightness_gain, "photo_gain": photo_gain,
            "source_from_history": source_from_history, "pattern_spec": pattern_spec,
            "exposure": locked["exposure"] if locked["tool"] == "exposure" else None,
        }

    @property
    def stroke_start_rect(self):
        return self._stroke_start_rect

    def _clear_stroke_state(self, *, keep_stroke=False, failure=None):
        if not keep_stroke:
            self._stroke = None
        self._stroke_cache = self._coverage = self._stroke_start_rect = None
        self._stroke_failure = failure
        self._record_overflow = False

    def _fail_stroke(self, capacity=False):
        self.history.abort()
        self._clear_stroke_state(keep_stroke=capacity, failure="oversize" if capacity else None)

    def begin_stroke(self, x: float, y: float) -> bool:
        if self._stroke is not None:
            return False
        self.last_status = ""
        if self._cursor >= 100000 or self._point_count >= 250000:
            self.last_status = "record_limit"
            return False
        if not self.source_valid_at(x, y):
            return False
        stroke = {
            "frame": self.frame_index, "tool": self.tool, "diameter": self.diameter,
            "hardness": self.hardness, "opacity": self.opacity, "exposure": self.exposure,
            "last": (float(x), float(y)), "points": [(float(x), float(y))],
        }
        if self.tool == "source":
            if self.color_tolerance > 0:
                stroke["color_tolerance"] = int(self.color_tolerance)
                stroke["tolerance_ref"] = list(self._sample_color_255(x, y))
            if self.brush_brightness != 0:
                stroke["brightness"] = int(self.brush_brightness)
            if self.source_offset_x != 0 or self.source_offset_y != 0:
                stroke["source_offset"] = [int(self.source_offset_x), int(self.source_offset_y)]
            stroke.update(self.photo_gains.stroke_entry(self.frame_index))
            if self.brush_auto_brightness and "auto_brightness_gain" not in stroke:     # a replay has it already
                stroke["auto_brightness_gain"] = self._estimate_auto_brightness_gain(
                    self.frame_index, x, y, (self.active_frame.offset_x + self.source_offset_x, self.active_frame.offset_y + self.source_offset_y), self.diameter, stroke.get("photo_gain", 1.0))
        elif self.tool == "detail":
            stroke.update(detail_strength=int(self.detail_strength), detail_step=int(self.detail_step))
        elif self.tool == "clone":
            assert self.clone_origin is not None
            stroke["clone_mode"] = self.clone_mode
            stroke["clone_origin"] = [float(self.clone_origin[0]), float(self.clone_origin[1])]
        self._stroke = stroke
        try:
            self._stroke_cache = self._build_stroke_cache(stroke)
            self._coverage = StrokeCoverage(self.height, self.width)
            self.history.begin()
            self._stroke_start_rect = self._dab(x, y)
        except _HistoryCapacityError:
            self._fail_stroke(capacity=True)
        except BaseException:
            self._fail_stroke()
            raise
        return True

    def stroke_to(self, x: float, y: float) -> Optional[Tuple[int, int, int, int]]:
        if self._stroke is None or self._stroke_failure:
            return None
        try:
            last_x, last_y = self._stroke["last"]
            dx, dy = x - last_x, y - last_y
            dist = (dx * dx + dy * dy) ** 0.5
            if self._point_count + len(self._stroke["points"]) >= 250000:
                self._record_overflow = True
            else:
                self._stroke["points"].append((float(x), float(y)))
            if dist < 0.01:
                return None
            count = max(1, int(np.ceil(dist / max(1.0, self._stroke["diameter"] / 8.0))))
            dirty = None
            for i in range(1, count + 1):
                t = i / count
                if (rect := self._dab(last_x + dx * t, last_y + dy * t)) is not None:
                    dirty = _union_rect(dirty, rect)
            self._stroke["last"] = (float(x), float(y))
            return dirty
        except _HistoryCapacityError:
            self._fail_stroke(capacity=True)
            return None
        except BaseException:
            self._fail_stroke()
            raise

    def end_stroke(self, *, _preserve_empty: bool = False) -> str:
        if self._stroke is None:
            return "idle"
        try:
            if self._stroke_failure:
                status = self._stroke_failure
            elif self._record_overflow:
                self.history.abort()
                status = "record_limit"
            elif not _preserve_empty and all(
                    np.array_equal(self.working[self.history._tile_slice(key)], before)
                    for key, before in self.history._current.items()):
                self.history.abort()
                status = "empty"
                self.hidden_detail.added_nothing(self._stroke)
            else:
                operation = {k: v for k, v in self._stroke.items() if k != "last"}
                operation["type"] = "stroke"
                status = self._commit_stroke_operation(operation)
            self.last_status = status
            return status
        except BaseException:
            self.history.abort()
            raise
        finally:
            self._clear_stroke_state()

    def _clone_candidate(self):
        import copy
        candidate = copy.copy(self)
        candidate.history = copy.copy(self.history)
        candidate._operations = self._operations.copy()
        candidate._background_fills = self._background_fills.copy()
        candidate._background_analyses = self._background_analyses.copy()
        return candidate

    def _apply_candidate(self, candidate):
        self.history._undo, self.history._redo = candidate.history._undo, candidate.history._redo
        self.history._dirty, self.history.evicted = candidate.history._dirty, candidate.history.evicted
        self.history._reserved_bytes = candidate.history._reserved_bytes
        self._operations, self._cursor, self._point_count = candidate._operations, candidate._cursor, candidate._point_count
        self._background_fills, self._background_analyses = candidate._background_fills, candidate._background_analyses

    def _commit_stroke_operation(self, operation, cancelled=None, fill=None):
        candidate = self._clone_candidate()
        candidate.history._undo, candidate.history._redo = self.history._undo.copy(), self.history._redo.copy()
        status = candidate.history.end(cancelled=cancelled)
        if status not in ("committed", "empty") or (status == "empty" and fill is None):
            self.history._current, self.history._current_bytes = candidate.history._current, candidate.history._current_bytes
            return status
        if status == "committed":
            candidate._drop_operations_from(candidate._cursor)
            candidate._operations.append(operation)
            candidate._cursor += 1
            candidate._point_count += len(operation.get("points", ()))
            candidate._enforce_background_budget()
        else:
            candidate._background_analyses[candidate._cursor] = operation
        if fill is not None:
            candidate._background_fills[candidate._cursor] = fill
            candidate._enforce_background_budget()
        self._apply_candidate(candidate)
        self.history._current, self.history._current_bytes = None, 0
        return status

    def cancel_stroke(self) -> bool:
        if self._stroke is None:
            return False
        restored = self.history.abort()
        self._clear_stroke_state()
        self.last_status = "cancelled"
        return restored

    def _dab(self, x: float, y: float):
        assert self._stroke is not None
        locked = self._stroke
        if (cache := self._stroke_cache) is None:
            cache = self._stroke_cache = self._build_stroke_cache(locked)
        return apply_dab(
            self.working, cache["source"], x, y, diameter=locked["diameter"],
            hardness=locked["hardness"], opacity=locked["opacity"], coverage=self._coverage,
            history=self.history, source_valid=cache["valid"], offset=cache["offset"],
            exposure=cache["exposure"], color_tolerance=cache["color_tolerance"],
            tolerance_ref=cache["tolerance_ref"], brightness_gain=cache["brightness_gain"], photo_gain=cache["photo_gain"],
            source_from_history=cache["source_from_history"], pattern_spec=cache["pattern_spec"],
        )

    def _swap_history(self, undo, *, return_rect):
        if self._stroke is not None:
            self.end_stroke()
        if (plan := self.history._prepare_swap(self.working, undo)) is None:
            return False
        rect = self.history.entry_rect(plan[0]) if return_rect else None
        candidate = self._clone_candidate()
        candidate.history._undo, candidate.history._redo, candidate.history._dirty, candidate.history.evicted = plan[2:6]
        candidate._cursor = self._cursor + (-1 if undo else 1)
        candidate._drop_operations_from(candidate._cursor + len(candidate.history._redo))
        candidate._enforce_background_budget()
        self.history._commit_swap(self.working, (
            plan[0], plan[1], candidate.history._undo, candidate.history._redo,
            candidate.history._dirty, candidate.history.evicted))
        self._apply_candidate(candidate)
        return rect or True

    def undo(self, *, return_rect=False) -> bool | Tuple[int, int, int, int]:
        """Undo one step, optionally returning the changed pixel bounds."""
        return self._swap_history(True, return_rect=return_rect)

    def redo(self, *, return_rect=False) -> bool | Tuple[int, int, int, int]:
        """Redo one step, optionally returning the changed pixel bounds."""
        return self._swap_history(False, return_rect=return_rect)

    def restore_all(self) -> bool:
        if self._stroke is not None:
            self.end_stroke()
        if self._cursor >= 100000:
            self.last_status = "record_limit"
            return False
        if not (keys := list(self.history._dirty)):
            return False
        self.history.begin()
        try:
            for key in keys:
                self.history.remember_tile(key)
                self.history._write_tile(self.working, key, self.base[self.history._tile_slice(key)])
            return self._commit_stroke_operation({"type": "restore_all"}) == "committed"
        except _HistoryCapacityError:
            self.history.abort()
            self.last_status = "oversize"
            return False
        except BaseException:
            self.history.abort()
            raise

    @property
    def background_fill(self):
        """Diagnostics at the current reachable image state, including no-ops."""
        return self._background_fill_at(self._cursor)

    def _background_fill_at(self, cursor):
        earlier = [state for state in self._background_fills if state <= cursor]
        if not earlier:
            return None
        state = max(earlier)
        if any(op.get("type") == "restore_all" for op in self._operations[state:cursor]):
            return None
        return self._background_fills[state]

    def _drop_operations_from(self, start):
        self._point_count -= sum(len(op.get("points", ())) for op in self._operations[start:])
        del self._operations[start:]
        for states in (self._background_fills, self._background_analyses):
            for state in [s for s in states if s > start]:
                del states[state]

    def _prune_background_fills(self):
        if self._checkpoint_background_states is not None:
            for states in (self._background_fills, self._background_analyses):
                for state in list(states):
                    if state not in self._checkpoint_background_states:
                        del states[state]
            return
        first, last = self._cursor - len(self.history._undo), self._cursor + len(self.history._redo)
        older = [state for state in self._background_fills if state <= first]
        baseline = max(older) if older else None
        if baseline is not None and any(op.get("type") == "restore_all" for op in self._operations[baseline:first]):
            baseline = None
        for states in (self._background_fills, self._background_analyses):
            for state in list(states):
                if not first <= state <= last and state != baseline:
                    del states[state]

    @staticmethod
    def _background_map_bytes(fill):
        return 0 if fill is None else sum(layer.nbytes for _, layer, _ in fill.missing.layers())

    def _enforce_background_budget(self):
        self._prune_background_fills()
        if self._checkpoint_background_states is not None or not self._background_fills:
            self.history._reserved_bytes = 0
            return
        tile_bytes = self.history._total_bytes()
        while tile_bytes + sum(self._background_map_bytes(f) for f in self._background_fills.values()) > self.history.max_bytes:
            if self.history._undo:
                tile_bytes -= self.history._entry_bytes(self.history._undo.pop(0))
            elif self.history._redo:
                tile_bytes -= self.history._entry_bytes(self.history._redo.pop(0))
                self._drop_operations_from(self._cursor + len(self.history._redo))
            else:
                raise RuntimeError("Background diagnostics exceed the history budget")
            self.history.evicted = True
            self._prune_background_fills()
        self.history._reserved_bytes = self._background_map_bytes(self.background_fill)

    def save_checkpoint(self, path, cancelled=None):
        from utils.retouch_checkpoint import save_checkpoint
        return save_checkpoint(self, path, cancelled)

    def load_checkpoint(self, path, cancelled=None, *, approved=None):
        from utils.retouch_checkpoint import load_checkpoint
        return load_checkpoint(self, path, cancelled, approved=approved)


def _union_rect(first, second):
    if first is None:
        return second
    if second is None:
        return first
    return (min(first[0], second[0]), min(first[1], second[1]),
            max(first[2], second[2]), max(first[3], second[3]))
