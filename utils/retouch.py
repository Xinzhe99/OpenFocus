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

from constants import RETOUCH_UNDO_DEFAULT_MIB, RETOUCH_UNDO_DEFAULT_STROKES
from core.render_context import RenderContext, SourceFrame
from utils.logging_setup import get_logger

_logger = get_logger(__name__)

# auto_background(): read the focus direction from the source files.
_FROM_SOURCES = object()


_NAVIGATION_PREVIEW_BYTES = 64 * 1024 * 1024
_STRIP_EDGE = 64


def _preview_source(image):
    from core.source_frames import ProcessedFrame
    while isinstance(image, ProcessedFrame):
        image = image.source
    return image


def _navigation_edge(frames):
    from core.source_frames import PREVIEW_EDGE, SourceFrame as LazySourceFrame

    # The capture can have a different layout from the native frame (e.g. a
    # three-channel display thumbnail for a grayscale source). Allow for both.
    bytes_per_pixel = 0
    for frame in frames:
        image = frame.image
        source = _preview_source(image)
        capture = source.preview if isinstance(source, LazySourceFrame) else source
        if capture is not None:
            bytes_per_pixel += max(prod(image.shape[2:]), prod(capture.shape[2:]))  # display uint8
    return min(PREVIEW_EDGE, isqrt(_NAVIGATION_PREVIEW_BYTES // max(1, bytes_per_pixel)))


def _strip_fallback(image, edge=_STRIP_EDGE):
    """Keep a source-identifying strip icon even for unsupported transforms."""
    from core.source_frames import SourceFrame as LazySourceFrame, _small, display_image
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


def prepare_retouch_document(base_image, context, *, cancelled=None, restoring=False,
                             undo_limits=None):
    """Prepare strip icons and frame-local navigation pixels on the pixel worker."""
    from core.aligned_previews import registered_preview
    from core.frame_storage import frame_region
    from core.source_frames import _small, resolve_frame

    base = resolve_frame(base_image, should_cancel=cancelled)
    max_strokes, max_bytes = undo_limits if undo_limits is not None else (
        DEFAULT_MAX_STROKES, DEFAULT_MAX_BYTES)
    document = RetouchDocument(base, context, restoring=restoring,
                               max_strokes=max_strokes, max_bytes=max_bytes)
    document.source_previews = []
    document.source_navigation_previews = []
    edge = _navigation_edge(document.frames)
    remaining = _NAVIGATION_PREVIEW_BYTES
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
                    # Even small previews must outlive the frame lease.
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

TILE = 128  # undo granularity (pixels)
DEFAULT_MAX_STROKES = RETOUCH_UNDO_DEFAULT_STROKES
DEFAULT_MAX_BYTES = RETOUCH_UNDO_DEFAULT_MIB * 1024 * 1024


class _LazyRegionSource:
    """On-demand region reader for brush compositing without eager full-frame pinning."""

    def __init__(self, lazy_frame, document: "RetouchDocument", index: int):
        self._frame = lazy_frame
        self._doc = document
        self._index = index
        self._resolved = None
        self.shape = tuple(lazy_frame.shape)
        self.dtype = np.dtype(lazy_frame.dtype)
        self.ndim = len(self.shape)

    def __getitem__(self, key):
        if self._resolved is not None:
            return self._resolved[key]
        from core.frame_storage import frame_region
        from core.source_frames import (
            PreparedFrame,
            ProcessedFrame,
            RetainedFrame,
            _try_resolve_region_direct,
        )

        if (isinstance(self._frame, ProcessedFrame)
                and not isinstance(self._frame, (PreparedFrame, RetainedFrame))
                and isinstance(key, tuple) and len(key) == 2
                and all(isinstance(s, slice) and s.step in (None, 1)
                        and s.start is not None and s.stop is not None for s in key)):
            sy, sx = key
            try:
                direct = _try_resolve_region_direct(
                    self._frame,
                    int(sx.start),
                    int(sy.start),
                    int(sx.stop) - int(sx.start),
                    int(sy.stop) - int(sy.start),
                    borrow=True,
                )
            except Exception:
                _logger.debug("Retouch direct region read fell back to source_pixels", exc_info=True)
                direct = None
            if direct is not None:
                with frame_region(direct) as region:
                    return np.array(region, copy=True)

        # Avoid repeating full-frame resolves on every dab when direct region
        # reads are unsupported (e.g. SourceFrame / RAW / compressed TIFF / PNG).
        pixels = self._doc.source_pixels(self._index)
        self._resolved = pixels
        return pixels[key]


def _dtype_max(dtype) -> float:
    if dtype == np.uint16:
        return 65535.0
    if dtype == np.uint8:
        return 255.0
    return 255.0  # float frames in this project are 0-255 scaled


def _to_dtype(patch: np.ndarray, dst_dtype) -> np.ndarray:
    """Rescale a patch of any project dtype to float32 in dst's value range."""
    scale = _dtype_max(dst_dtype) / _dtype_max(patch.dtype)
    out = patch.astype(np.float32)
    if scale != 1.0:
        out *= scale
    return out


def adjust_tones(image: np.ndarray, exposure: float, contrast: float, *,
                 highlights: float = 0., shadows: float = 0.,
                 saturation: float = 0., temperature: float = 0.) -> np.ndarray:
    """Apply global tone and colour adjustments in the image's native range."""
    for value in (highlights, shadows, saturation, temperature):
        if not np.isfinite(value) or not -1 <= value <= 1:
            raise ValueError("Tone adjustment must be finite and between -1 and 1")
    maximum = _dtype_max(image.dtype)
    pixels = image.astype(np.float32)
    color = pixels[..., :3] if pixels.ndim == 3 and pixels.shape[2] == 4 else pixels
    color *= 2.0 ** exposure
    color -= maximum / 2.0
    color *= 2.0 ** contrast
    color += maximum / 2.0
    if highlights or shadows or saturation or temperature:
        rgb = color.ndim == 3 and color.shape[2] >= 3
        if highlights or shadows or (saturation and rgb):
            if rgb:
                luminance = (color[..., 0] * 0.114 + color[..., 1] * 0.587
                             + color[..., 2] * 0.299)
            else:
                luminance = color
            level = np.clip(luminance / maximum, 0, 1)
            if highlights or shadows:
                smooth = level * level * (3 - 2 * level)
                delta = maximum * (highlights * smooth * (1 - level)
                                   + shadows * (1 - smooth) * level)
                if rgb:
                    color += delta[..., None]
                else:
                    color += delta
            if saturation and rgb:
                # Recompute luminance after the tonal adjustments.
                luminance = (color[..., 0] * 0.114 + color[..., 1] * 0.587
                             + color[..., 2] * 0.299)
                color -= luminance[..., None]
                color *= 1 + saturation
                color += luminance[..., None]
        if temperature and rgb:
            # OpenCV images use BGR channel order.
            color[..., 0] *= 1 - 0.25 * temperature
            color[..., 2] *= 1 + 0.25 * temperature
    np.clip(color, 0, maximum, out=color)
    if np.issubdtype(image.dtype, np.integer):
        np.rint(color, out=color)
    result = pixels.astype(image.dtype)
    if image.ndim == 3 and image.shape[2] == 4:
        result[..., 3] = image[..., 3]
    return result


def _as_bgr(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return img[:, :, :3]
    return img


_F32_ZERO = np.float32(0.0)
_F32_ONE = np.float32(1.0)
_F32_EPS = np.float32(1e-6)
_COSINE_LUT_SIZE = 4096
_COSINE_FALLOFF_LUT = (
    0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, _COSINE_LUT_SIZE + 1, dtype=np.float32)))
).astype(np.float32)
_COSINE_FALLOFF_LUT[0] = _F32_ONE
_COSINE_FALLOFF_LUT[-1] = _F32_ZERO
_COSINE_FALLOFF_LUT.setflags(write=False)


def brush_mask(diameter: int, hardness: float) -> np.ndarray:
    """Circular brush alpha, exactly `diameter` x `diameter`, in [0, 1].

    `hardness` is the fraction of the radius that stays fully opaque; the
    remainder falls off with a raised cosine.  100 % is a hard-edged disc
    and diameter 1 is a single opaque pixel.

    Returns a writable mask independent of the masks reused while stamping.
    """
    d = max(1, int(diameter))
    if d == 1:
        return np.ones((1, 1), np.float32)
    h = float(np.clip(hardness, 0.0, 1.0))
    radius = np.float32(d * 0.5)
    coords = np.arange(d, dtype=np.float32) - np.float32((d - 1) * 0.5)
    c2 = coords * coords
    dist_sq = c2[:, None] + c2[None, :]
    if h >= 1.0:
        return (dist_sq <= np.float32(radius * radius)).astype(np.float32)
    dist = np.sqrt(dist_sq, out=dist_sq)
    dist *= np.float32(1.0 / float(radius))
    inv_span = np.float32(1.0 / (1.0 - h))
    t = (dist - np.float32(h)) * inv_span
    np.clip(t, _F32_ZERO, _F32_ONE, out=t)
    lut_idx = np.rint(t * np.float32(_COSINE_LUT_SIZE)).astype(np.int32)
    alpha = _COSINE_FALLOFF_LUT[lut_idx].copy()
    alpha[dist > _F32_ONE] = _F32_ZERO
    return alpha


@lru_cache(maxsize=32)
def _cached_brush_mask(diameter: int, hardness: float) -> np.ndarray:
    alpha = brush_mask(diameter, hardness)
    alpha.setflags(write=False)
    return alpha


class StrokeCoverage:
    """Per-pixel maximum brush coverage of one stroke, stored in tiles.

    Allocating a full-image float mask per stroke costs 96 MB on a 24 MP
    result; a stroke that touches a small area should only cost the tiles
    it actually touches.  `apply` returns the incremental blend factor k
    such that `cur + (src - cur) * k` reaches the maximum coverage exactly
    once, no matter how many overlapping dabs arrive.
    """

    def __init__(self, height: int, width: int, tile: int = TILE):
        self.height = int(height)
        self.width = int(width)
        self.tile = int(tile)
        self._tiles: dict[tuple[int, int], np.ndarray] = {}

    def clear(self) -> None:
        self._tiles.clear()

    def active_subrect(self, x0: int, y0: int, x1: int, y1: int,
                       alpha: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        """Tight local (rx0, ry0, rx1, ry1) where `alpha` can increase coverage.

        Because color similarity only attenuates `alpha` by a factor in [0, 1],
        any pixel already covered to >= `alpha` cannot change and can be skipped
        before running `_color_similarity_mask`.
        """
        t = self.tile
        min_x = x1 - x0
        min_y = y1 - y0
        max_x = 0
        max_y = 0
        tiles = self._tiles
        for ty in range(y0 // t, (y1 - 1) // t + 1):
            tile_y0 = ty * t
            tile_h = min(t, self.height - tile_y0)
            iy0 = y0 if y0 > tile_y0 else tile_y0
            iy1 = y1 if y1 < tile_y0 + tile_h else tile_y0 + tile_h
            if iy0 >= iy1:
                continue
            ly0, ly1 = iy0 - tile_y0, iy1 - tile_y0
            ay0, ay1 = iy0 - y0, iy1 - y0
            for tx in range(x0 // t, (x1 - 1) // t + 1):
                tile_x0 = tx * t
                tile_w = min(t, self.width - tile_x0)
                ix0 = x0 if x0 > tile_x0 else tile_x0
                ix1 = x1 if x1 < tile_x0 + tile_w else tile_x0 + tile_w
                if ix0 >= ix1:
                    continue
                ax0, ax1 = ix0 - x0, ix1 - x0
                tile = tiles.get((tx, ty))
                a_sub = alpha[ay0:ay1, ax0:ax1]
                if tile is None:
                    diff = a_sub > _F32_ZERO
                else:
                    prev = tile[ly0:ly1, ix0 - tile_x0:ix1 - tile_x0]
                    diff = a_sub > prev
                if not diff.any():
                    continue
                nz_y = np.flatnonzero(diff.any(axis=1))
                nz_x = np.flatnonzero(diff.any(axis=0))
                cy0 = ay0 + int(nz_y[0])
                cy1 = ay0 + int(nz_y[-1]) + 1
                cx0 = ax0 + int(nz_x[0])
                cx1 = ax0 + int(nz_x[-1]) + 1
                if cx0 < min_x:
                    min_x = cx0
                if cy0 < min_y:
                    min_y = cy0
                if cx1 > max_x:
                    max_x = cx1
                if cy1 > max_y:
                    max_y = cy1
        if min_x >= max_x or min_y >= max_y:
            return None
        return min_x, min_y, max_x, max_y

    def apply(self, x0: int, y0: int, x1: int, y1: int,
              alpha: np.ndarray) -> np.ndarray:
        out = np.zeros(alpha.shape, dtype=np.float32)
        t = self.tile
        tiles = self._tiles
        for ty in range(y0 // t, (y1 - 1) // t + 1):
            tile_y0 = ty * t
            tile_h = min(t, self.height - tile_y0)
            iy0 = y0 if y0 > tile_y0 else tile_y0
            iy1 = y1 if y1 < tile_y0 + tile_h else tile_y0 + tile_h
            if iy0 >= iy1:
                continue
            ly0, ly1 = iy0 - tile_y0, iy1 - tile_y0
            ay0, ay1 = iy0 - y0, iy1 - y0
            for tx in range(x0 // t, (x1 - 1) // t + 1):
                tile_x0 = tx * t
                tile_w = min(t, self.width - tile_x0)
                ix0 = x0 if x0 > tile_x0 else tile_x0
                ix1 = x1 if x1 < tile_x0 + tile_w else tile_x0 + tile_w
                if ix0 >= ix1:
                    continue
                lx0, lx1 = ix0 - tile_x0, ix1 - tile_x0
                ax0, ax1 = ix0 - x0, ix1 - x0
                a_sub = alpha[ay0:ay1, ax0:ax1]
                key = (tx, ty)
                tile = tiles.get(key)
                if tile is None:
                    if not a_sub.any():
                        continue
                    tile = np.zeros((tile_h, tile_w), dtype=np.float32)
                    tiles[key] = tile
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
        tile = history._current.get(key)
        if tile is None:
            continue
        if original is None:
            original = patch.copy()
        bx, by = key[0] * TILE, key[1] * TILE
        ix0, iy0 = max(x0, bx), max(y0, by)
        ix1 = min(x1, bx + tile.shape[1])
        iy1 = min(y1, by + tile.shape[0])
        if ix0 < ix1 and iy0 < iy1:
            original[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0] = tile[iy0 - by:iy1 - by, ix0 - bx:ix1 - bx]
    return patch if original is None else original


def _color_similarity_mask(ref_255: Tuple[float, ...], patch: np.ndarray,
                           dtype_max: float, tolerance: int) -> np.ndarray:
    """Smooth feather-attenuated perceptual color similarity mask in [0, 1].

    Operates purely in float32 on 2D channel slices without allocating a full
    3-channel float32 copy or promoting intermediate values to float64.
    """
    scale = np.float32(255.0 / dtype_max)
    needs_scale = dtype_max != 255.0
    if patch.ndim == 3 and patch.shape[2] >= 3 and len(ref_255) >= 3:
        ref_b = np.float32(ref_255[0])
        ref_g = np.float32(ref_255[1])
        ref_r = np.float32(ref_255[2])
        if needs_scale:
            r = np.multiply(patch[..., 2], scale, dtype=np.float32)
            g = np.multiply(patch[..., 1], scale, dtype=np.float32)
            b = np.multiply(patch[..., 0], scale, dtype=np.float32)
        else:
            r = patch[..., 2].astype(np.float32, copy=True)
            g = patch[..., 1].astype(np.float32, copy=True)
            b = patch[..., 0].astype(np.float32, copy=True)
        # Redmean perceptual distance completely in-place in float32
        rm = np.add(r, ref_r)
        rm *= np.float32(0.5)
        r -= ref_r
        r *= r
        g -= ref_g
        g *= g
        b -= ref_b
        b *= b
        # dist_sq = ((2 + rm/256) * dr^2 + 4 * dg^2 + (2 + (255 - rm)/256) * db^2) / 9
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
            b = patch[..., 0].astype(np.float32, copy=True)
            b *= np.float32(0.114 * float(scale))
            g = np.multiply(patch[..., 1], np.float32(0.587 * float(scale)), dtype=np.float32)
            b += g
            r = np.multiply(patch[..., 2], np.float32(0.299 * float(scale)), dtype=np.float32)
            b += r
            dist = b
        else:
            dist = (np.multiply(patch, scale, dtype=np.float32) if needs_scale
                    else patch.astype(np.float32, copy=True))
        dist -= ref_val
        np.abs(dist, out=dist)
    limit = float(max(1, min(100, int(tolerance)))) * 2.55
    inner = np.float32(limit * 0.65)
    outer = np.float32(max(float(inner) + 1.0, limit * 1.15))
    inv_span = np.float32(1.0 / (float(outer) - float(inner)))
    dist -= inner
    dist *= inv_span
    np.clip(dist, _F32_ZERO, _F32_ONE, out=dist)
    # Smoothstep: 1 - t*t*(3 - 2*t), computed purely in float32
    sim = np.multiply(dist, np.float32(-2.0))
    sim += np.float32(3.0)
    sim *= dist
    sim *= dist
    np.subtract(_F32_ONE, sim, out=sim)
    return sim


def _reflect_coords(coords: np.ndarray, length: int) -> np.ndarray:
    """Continuous mirrored coordinates in [0, length - 1] for seamless pattern tiling."""
    if length <= 1:
        return np.zeros_like(coords)
    period = 2 * length - 2
    rem = np.mod(coords, period)
    return np.where(rem < length, rem, period - rem)


def _extract_pattern_patch(target: np.ndarray, history: Optional["TileHistory"],
                           spec: dict, tx0: int, ty0: int, tx1: int, ty1: int) -> np.ndarray:
    """Tile a mirrored local patch around the clone origin cleanly without drift."""
    px0, py0, tile_w, tile_h = spec["tile_rect"]
    tile = spec.get("tile")
    if tile is None:
        tile = _stroke_original_patch(target, history, px0, py0, px0 + tile_w, py0 + tile_h)
    lx = int(round(spec["origin_x"])) - px0
    ly = int(round(spec["origin_y"])) - py0
    sx = int(round(spec["start_x"]))
    sy = int(round(spec["start_y"]))
    rx = _reflect_coords(np.arange(tx0, tx1, dtype=np.int32) - sx + lx, tile_w)
    ry = _reflect_coords(np.arange(ty0, ty1, dtype=np.int32) - sy + ly, tile_h)
    return tile[ry[:, None], rx[None, :]]


def apply_dab(
    target: np.ndarray,
    source: np.ndarray,
    cx: float,
    cy: float,
    diameter: int,
    hardness: float = 0.4,
    opacity: float = 1.0,
    coverage: Optional[StrokeCoverage] = None,
    history: Optional["TileHistory"] = None,
    source_valid: Optional[np.ndarray] = None,
    offset: Tuple[int, int] = (0, 0),
    exposure: Optional[float] = None,
    color_tolerance: int = 0,
    tolerance_ref: Optional[Tuple[float, ...]] = None,
    brightness_gain: float = 1.0,
    source_from_history: bool = False,
    pattern_spec: Optional[dict] = None,
) -> Optional[Tuple[int, int, int, int]]:
    """Blend one brush dab from `source` into `target` in place.

    `offset` places the source's top-left in target coordinates (ROI paste or
    local alignment/clone shift).  `source_valid` is an optional boolean mask
    in source coordinates; pixels outside it are never written.  Returns the
    dirty rect or None.
    """
    if exposure == 0:
        return None
    th, tw = target.shape[:2]
    sh, sw = source.shape[:2]
    d = max(1, int(diameter))
    ox, oy = int(offset[0]), int(offset[1])
    x0 = int(np.floor(cx - d / 2.0 + 0.5))
    y0 = int(np.floor(cy - d / 2.0 + 0.5))
    x1, y1 = x0 + d, y0 + d

    tx0, ty0 = max(0, x0), max(0, y0)
    tx1, ty1 = min(tw, x1), min(th, y1)
    if tx0 >= tx1 or ty0 >= ty1:
        return None

    nsx0 = nsy0 = nsx1 = nsy1 = 0
    if pattern_spec is None:
        sx0, sy0 = tx0 - ox, ty0 - oy
        sx1, sy1 = tx1 - ox, ty1 - oy
        nsx0, nsy0 = max(0, sx0), max(0, sy0)
        nsx1, nsy1 = min(sw, sx1), min(sh, sy1)
        if nsx0 >= nsx1 or nsy0 >= nsy1:
            return None
        if nsx0 != sx0:
            tx0 += nsx0 - sx0
        if nsy0 != sy0:
            ty0 += nsy0 - sy0
        tx1 = tx0 + (nsx1 - nsx0)
        ty1 = ty0 + (nsy1 - nsy0)
        if tx0 >= tx1 or ty0 >= ty1:
            return None

    h = float(np.clip(hardness, 0.0, 1.0))
    mask = _cached_brush_mask(d, h)[ty0 - y0:ty1 - y0, tx0 - x0:tx1 - x0]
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
            sub = coverage.active_subrect(tx0, ty0, tx1, ty1, alpha)
            if sub is None:
                return None
            rx0, ry0, rx1, ry1 = sub
            if rx0 > 0 or ry0 > 0 or rx1 < (tx1 - tx0) or ry1 < (ty1 - ty0):
                alpha = alpha[ry0:ry1, rx0:rx1]
                tx0 += rx0
                ty0 += ry0
                tx1 = tx0 + (rx1 - rx0)
                ty1 = ty0 + (ry1 - ry0)
                if pattern_spec is None:
                    nsx0 += rx0
                    nsy0 += ry0
                    nsx1 = nsx0 + (rx1 - rx0)
                    nsy1 = nsy0 + (ry1 - ry0)
        orig_tgt = _stroke_original_patch(target, history, tx0, ty0, tx1, ty1)
        sim = _color_similarity_mask(tolerance_ref, orig_tgt, _dtype_max(target.dtype), color_tolerance)
        if alpha is mask:
            alpha = np.multiply(alpha, sim)
        else:
            alpha = alpha.copy() if not alpha.flags.writeable else alpha
            alpha *= sim
        if not alpha.any():
            return None

    blend = (coverage.apply(tx0, ty0, tx1, ty1, alpha)
             if coverage is not None else alpha)

    # Tighten to the exact non-zero dirty bounding box so overlapping dabs
    # skip unchanged crescent pixels in history, source conversion, and blend.
    row_any = blend.any(axis=1)
    nz_y = np.flatnonzero(row_any)
    if nz_y.size == 0:
        return None
    ry0 = int(nz_y[0])
    ry1 = int(nz_y[-1]) + 1
    col_any = blend[ry0:ry1].any(axis=0)
    nz_x = np.flatnonzero(col_any)
    rx0 = int(nz_x[0])
    rx1 = int(nz_x[-1]) + 1
    if rx0 > 0 or ry0 > 0 or rx1 < (tx1 - tx0) or ry1 < (ty1 - ty0):
        blend = blend[ry0:ry1, rx0:rx1]
        tx0 += rx0
        ty0 += ry0
        tx1 = tx0 + (rx1 - rx0)
        ty1 = ty0 + (ry1 - ry0)
        if pattern_spec is None:
            nsx0 += rx0
            nsy0 += ry0
            nsx1 = nsx0 + (rx1 - rx0)
            nsy1 = nsy0 + (ry1 - ry0)

    if history is not None:
        history.remember(target, tx0, ty0, tx1, ty1)

    dmax = np.float32(_dtype_max(target.dtype))
    if pattern_spec is not None:
        raw_src = _extract_pattern_patch(target, history, pattern_spec, tx0, ty0, tx1, ty1)
        src = _to_dtype(_as_bgr(raw_src), target.dtype)
    elif exposure is None:
        raw_src = (_stroke_original_patch(source, history, nsx0, nsy0, nsx1, nsy1)
                   if source_from_history else source[nsy0:nsy1, nsx0:nsx1])
        src = _to_dtype(_as_bgr(raw_src), target.dtype)
        if brightness_gain != 1.0:
            src *= np.float32(brightness_gain)
            np.clip(src, _F32_ZERO, dmax, out=src)
    else:
        # Use the pixels at the beginning of the stroke, so overlapping
        # dabs cannot compound the adjustment within one stroke.
        original = _stroke_original_patch(target, history, tx0, ty0, tx1, ty1)
        src = original.astype(np.float32)
        src *= np.float32(2.0 ** exposure)
        np.clip(src, _F32_ZERO, dmax, out=src)
    tgt = target[ty0:ty1, tx0:tx1]
    cur = tgt.astype(np.float32)
    if cur.ndim == 2 and src.ndim == 3:
        src = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
    factor = blend[..., None] if cur.ndim == 3 else blend
    src -= cur
    src *= factor
    cur += src
    if np.issubdtype(target.dtype, np.integer):
        np.rint(cur, out=cur)
        np.clip(cur, _F32_ZERO, dmax, out=cur)
    target[ty0:ty1, tx0:tx1] = cur.astype(target.dtype)
    return tx0, ty0, tx1, ty1


class _HistoryCapacityError(Exception):
    """An active history entry would exceed its commit budget."""


class TileHistory:
    """Stroke-level undo with exact 8/16-bit tiles and a hard byte budget.

    One entry stores the pixels *before* a stroke for the tiles it touched.
    Undo swaps the current pixels into a redo entry, so redo is exact.  The
    dirty-tile set is derived from a comparison against the session's base
    image, not from "has history", so undoing back to the base clears it.
    """

    def __init__(self, target: np.ndarray, base: np.ndarray,
                 max_strokes: int = DEFAULT_MAX_STROKES,
                 max_bytes: int = DEFAULT_MAX_BYTES):
        if target.shape != base.shape or target.dtype != base.dtype:
            raise ValueError("target and base must share shape and dtype")
        self.target = target
        self.base = base
        self.max_strokes = max(1, int(max_strokes))
        self.max_bytes = max(1, int(max_bytes))
        self._undo: list[dict] = []
        self._redo: list[dict] = []
        self._current: Optional[dict] = None
        self._current_bytes = 0
        self._reserved_bytes = 0  # document diagnostics share this hard budget
        self._dirty: set[tuple[int, int]] = set()
        self.evicted = False

    # ------------------------------------------------------------ stroke
    def begin(self) -> None:
        if self._current is not None:
            raise RuntimeError("a stroke is already open")
        self._current = {}
        self._current_bytes = 0

    def remember(self, target, x0: int, y0: int, x1: int, y1: int) -> None:
        if self._current is None:
            return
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

    def end(self, cancelled=None) -> str:
        """Commit the open stroke, rolling back if it is too large or cancelled."""
        if self._current is None:
            return "idle"
        if self._current_bytes + self._reserved_bytes > self.max_bytes:
            self.abort()
            return "oversize"
        if not self._current:
            self._current = None
            self._current_bytes = 0
            return "empty"
        # Determine dirty state before publishing history.  Comparing full-image
        # tiles can take long enough for cancellation to arrive during commit.
        dirty = set(self._dirty)
        for key in self._current:
            if cancelled is not None and cancelled():
                self.abort()
                return "cancelled"
            sl = self._tile_slice(key)
            if np.array_equal(self.target[sl], self.base[sl]):
                dirty.discard(key)
            else:
                dirty.add(key)
        if cancelled is not None and cancelled():
            self.abort()
            return "cancelled"
        undo = self._undo + [self._current]
        evicted = self.evicted
        retained_bytes = sum(self._entry_bytes(entry) for entry in self._undo) + self._current_bytes
        while (len(undo) > self.max_strokes or
               retained_bytes + self._reserved_bytes > self.max_bytes):
            retained_bytes -= self._entry_bytes(undo.pop(0))
            evicted = True
        self._undo = undo
        self._redo = []
        self._dirty = dirty
        self.evicted = evicted
        self._current = None
        self._current_bytes = 0
        return "committed"

    def abort(self) -> bool:
        """Roll the open stroke back to its before pixels."""
        if self._current is None:
            return False
        for key, data in self._current.items():
            self._write_tile(self.target, key, data)
        self._current = None
        self._current_bytes = 0
        return True

    # ------------------------------------------------------------- undo
    def _prepare_swap(self, target, undo):
        source = self._undo if undo else self._redo
        if not source:
            return None
        entry = source[-1]
        back = {key: self._tile_copy(target, key) for key in entry}
        dirty = set(self._dirty)
        for key, data in entry.items():
            if np.array_equal(data, self.base[self._tile_slice(key)]):
                dirty.discard(key)
            else:
                dirty.add(key)
        undo_entries = self._undo[:-1] if undo else self._undo + [back]
        redo_entries = self._redo + [back] if undo else self._redo[:-1]
        evicted = self.evicted
        retained_bytes = self._total_bytes()  # A swap preserves the size of its tiles.
        while (len(undo_entries) + len(redo_entries) > self.max_strokes
               or retained_bytes + self._reserved_bytes > self.max_bytes):
            if undo_entries:
                retained_bytes -= self._entry_bytes(undo_entries.pop(0))
            elif redo_entries:
                retained_bytes -= self._entry_bytes(redo_entries.pop(0))
            else:
                break
            evicted = True
        return entry, back, undo_entries, redo_entries, dirty, evicted

    def _commit_swap(self, target, plan):
        entry, back, undo_entries, redo_entries, dirty, evicted = plan
        keys = tuple(entry)
        attempted = 0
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
        self._undo, self._redo, self._dirty = undo_entries, redo_entries, dirty
        self.evicted = evicted

    def undo(self, target=None) -> bool:
        target = self.target if target is None else target
        plan = self._prepare_swap(target, True)
        if plan is None:
            return False
        self._commit_swap(target, plan)
        return True

    def redo(self, target=None) -> bool:
        target = self.target if target is None else target
        plan = self._prepare_swap(target, False)
        if plan is None:
            return False
        self._commit_swap(target, plan)
        return True

    def restore_all(self) -> bool:
        """Restore every dirty tile to the base as one undoable step."""
        keys = list(self._dirty)
        if not keys:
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

    # ------------------------------------------------------------ state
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

    # ---------------------------------------------------------- helpers
    def _tile_keys(self, x0, y0, x1, y1):
        t = TILE
        for ty in range(y0 // t, (y1 - 1) // t + 1):
            for tx in range(x0 // t, (x1 - 1) // t + 1):
                yield tx, ty

    def _tile_slice(self, key):
        tx, ty = key
        return (slice(ty * TILE, ty * TILE + min(TILE, self.target.shape[0] - ty * TILE)),
                slice(tx * TILE, tx * TILE + min(TILE, self.target.shape[1] - tx * TILE)))

    def entry_rect(self, entry) -> Optional[Tuple[int, int, int, int]]:
        """Pixel bounds (x0, y0, x1, y1) covered by the tiles of one entry."""
        rect = None
        height, width = self.target.shape[:2]
        for tx, ty in entry:
            tile = (tx * TILE, ty * TILE, min(width, (tx + 1) * TILE),
                    min(height, (ty + 1) * TILE))
            rect = _union_rect(rect, tile)
        return rect

    def _tile_copy(self, image, key):
        return np.ascontiguousarray(image[self._tile_slice(key)].copy())

    def _write_tile(self, image, key, data):
        image[self._tile_slice(key)] = data

    def _refresh_dirty(self, key) -> None:
        sl = self._tile_slice(key)
        if np.array_equal(self.target[sl], self.base[sl]):
            self._dirty.discard(key)
        else:
            self._dirty.add(key)

    def _entry_bytes(self, entry: dict) -> int:
        return sum(data.nbytes for data in entry.values())

    def _total_bytes(self) -> int:
        return (sum(self._entry_bytes(e) for e in self._undo)
                + sum(self._entry_bytes(e) for e in self._redo))

    def _enforce_budget(self) -> None:
        # The budget covers both directions: undoing a stroke moves its tiles
        # into the redo stack, and that memory must not be ignored.
        while (len(self._undo) + len(self._redo) > self.max_strokes
               or self._total_bytes() + self._reserved_bytes > self.max_bytes):
            if self._undo:
                self._undo.pop(0)
            elif self._redo:
                self._redo.pop(0)
            else:
                break
            self.evicted = True




class RetouchDocument:
    """One retouch session: base image, source frames, brush and history."""

    TOOLS = ("source", "restore", "exposure", "clone")
    CLONE_MODES = ("area", "pattern")
    MAX_SOURCE_OFFSET = 200

    def __init__(self, base_image: np.ndarray, context: RenderContext,
                 *, max_strokes: int = DEFAULT_MAX_STROKES,
                 max_bytes: int = DEFAULT_MAX_BYTES, restoring=False):
        if base_image is None:
            raise ValueError("a base image is required")
        if base_image.shape[0] != context.height or base_image.shape[1] != context.width:
            raise ValueError("base image does not match the render context")
        from core.image_loader import _has_transparency, UnsupportedTransparency
        from core.source_frames import ProcessedFrame, SourceFrame as LazySourceFrame
        def transparent(image):
            if isinstance(image, (LazySourceFrame, ProcessedFrame)):
                return image.ndim == 3 and image.shape[2] == 4
            return _has_transparency(image)
        if (transparent(base_image) or any(
                frame.image is not None and transparent(frame.image)
                for frame in context.frames)):
            raise UnsupportedTransparency("Retouching transparent images is unsupported")
        from core.frame_storage import scratch_directory, storage_directory, store_frame
        if restoring:
            # A restored workspace is published only after checkpoint loading
            # installs its working pixels and history. Borrow its owned base until then.
            base = working = base_image
        else:
            with scratch_directory(explicit_directory=storage_directory()):
                base = store_frame(base_image)
                working = store_frame(base)
        self._initialize(base, working, context, max_strokes, max_bytes,
                         frame_index=0 if restoring else None)

    @classmethod
    def _for_replay(cls, document, *, max_strokes, max_bytes, snapshot=False):
        from core.frame_storage import (create_transient_frame, scratch_directory,
                                        storage_directory, store_frame)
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

    _MAX_MASK_CACHE_ENTRIES = 256

    def _initialize(self, base, working, context, max_strokes, max_bytes, *, frame_index=None):
        self.base = base
        self.working = working
        self.context = context
        self.frames: list[SourceFrame] = list(context.frames)
        self._source_cache = OrderedDict()
        self._source_cache_bytes = 0
        self._source_lock = threading.Lock()
        self.frame_index = self._first_usable_frame() if frame_index is None else frame_index
        self.tool = "source"
        self.diameter = 64
        self.hardness = 0.4
        self.opacity = 1.0
        self.exposure = 0.5
        self.color_tolerance = 0
        self.brush_brightness = 0
        self.brush_auto_brightness = False
        self.source_offset_x = 0
        self.source_offset_y = 0
        self.clone_mode = "area"
        self.clone_origin: Optional[Tuple[float, float]] = None
        self._source_index_map: Optional[np.ndarray] = None
        self._source_index_map_origin: Tuple[int, int] = (0, 0)
        self._source_index_map_scale: Tuple[float, float] = (1.0, 1.0)
        self._source_index_map_valid: Optional[np.ndarray] = None
        self.history = TileHistory(self.working, self.base,
                                   max_strokes=max_strokes,
                                   max_bytes=max_bytes)
        self._stroke: Optional[dict] = None
        self._stroke_cache: Optional[dict] = None
        self._coverage: Optional[StrokeCoverage] = None
        self._stroke_failure = None
        self._stroke_start_rect = None
        self._mask_cache: OrderedDict[int, Optional[np.ndarray]] = OrderedDict()
        self._mask_cache_bytes = 0
        self._checkpoint_lock = threading.Lock()
        self._provenance = None
        self._operations = []
        self._cursor = 0
        self._point_count = 0
        self._record_overflow = False
        self.last_status = ""
        # Diagnostic results belong to image states, including successful
        # analyses that changed no pixels. No-op parameters make those states
        # replayable without adding an undo entry or changing dirty pixels.
        self._background_fills = {}
        self._background_analyses = {}
        # Set only while migrating a tile-only JSON v1 checkpoint. Replay
        # retains its final reachable diagnostics without charging old edits
        # a budget that their original recording did not include.
        self._checkpoint_background_states = None
        # The stacked result this image was retouched from, when the session
        # starts on an already retouched output: Auto background analyses it
        # instead of a background that may already have been replaced.
        self.stacked_image = None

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

    # ----------------------------------------------------------- basics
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

    def retain_prepared_source(self, index, pixels, valid):
        """Publish a completed selection without replacing its lazy descriptor."""
        if pixels is not self.frames[index].image:
            with self._source_lock:
                self._remember_pixels(index, pixels)
        if self.frames[index].aligned:
            self._remember_mask(index, valid)

    def _remember_pixels(self, index, pixels):
        from constants import FRAME_RAM_BUDGET_BYTES
        from core.frame_storage import is_mapped_frame

        prev = self._source_cache.pop(index, None)
        if prev is not None and not is_mapped_frame(prev):
            self._source_cache_bytes -= int(prev.nbytes)
        self._source_cache[index] = pixels
        if not is_mapped_frame(pixels):
            self._source_cache_bytes += int(pixels.nbytes)
        max_mapped = max(4, min(16, len(self.frames)))
        while len(self._source_cache) > 1 and (
            self._source_cache_bytes > FRAME_RAM_BUDGET_BYTES
            or len(self._source_cache) > max_mapped
        ):
            _, evicted = self._source_cache.popitem(last=False)
            if not is_mapped_frame(evicted):
                self._source_cache_bytes -= int(evicted.nbytes)

    def source_pixels(self, index: int):
        """Resolve the selected captured frame, retaining recent frames within budget."""
        from core.frame_storage import is_mapped_frame, store_frame
        from core.source_frames import ProcessedFrame, SourceFrame as LazySourceFrame, resolve_frame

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
            self._remember_pixels(index, pixels)
            return pixels

    def _source_reader(self, index: int):
        """Return cached pixels or an on-demand region reader for brush compositing."""
        from core.source_frames import ProcessedFrame, SourceFrame as LazySourceFrame

        image = self.frames[index].image
        if not isinstance(image, (LazySourceFrame, ProcessedFrame)):
            return image
        with self._source_lock:
            cached = self._source_cache.get(index)
            if cached is not None:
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
        history = self.history
        return (len(history._undo), len(history._redo), history._total_bytes() +
                sum(self._background_map_bytes(fill) for fill in self._background_fills.values()))

    def _first_usable_frame(self) -> int:
        from core.source_frames import SourceFrame as LazySourceFrame, ProcessedFrame
        for index, frame in enumerate(self.frames):
            image = frame.image
            if image is not None and image.size:
                if isinstance(image, (LazySourceFrame, ProcessedFrame)) or np.any(image):
                    return index
        return 0

    def resolve_source(self, index: int, cancelled=None):
        return self.resolve_source_frame(self.frames[index], cancelled)

    @staticmethod
    def resolve_source_frame(frame, cancelled=None):
        """Resolve one captured frame, retaining its full-quality pixels."""
        from core.source_frames import SourceFrame as LazySourceFrame, ProcessedFrame, resolve_frame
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

    def adjust_tones(self, exposure: float, contrast: float, cancelled=None, *,
                     highlights: float = 0., shadows: float = 0.,
                     saturation: float = 0., temperature: float = 0.) -> str:
        """Apply a whole-image adjustment as one bounded history transaction.

        Cancellation and errors restore every changed tile.
        """
        if self.stroke_active:
            return "busy"
        for value in (highlights, shadows, saturation, temperature):
            if not np.isfinite(value) or not -1 <= value <= 1:
                raise ValueError("Tone adjustment must be finite and between -1 and 1")
        if not any((exposure, contrast, highlights, shadows, saturation, temperature)):
            return "empty"
        if self._cursor >= 100000:
            self.last_status = "record_limit"
            return "record_limit"
        if self.working.nbytes > self.history.max_bytes:
            return "oversize"
        self.history.begin()
        try:
            for key in self.history._tile_keys(0, 0, self.width, self.height):
                if cancelled is not None and cancelled():
                    self.history.abort()
                    return "cancelled"
                sl = self.history._tile_slice(key)
                tile = self.working[sl]
                adjusted = adjust_tones(tile, exposure, contrast, highlights=highlights,
                                        shadows=shadows, saturation=saturation,
                                        temperature=temperature)
                if not np.array_equal(tile, adjusted):
                    self.history.remember_tile(key)
                    tile[...] = adjusted
            if cancelled is not None and cancelled():
                self.history.abort()
                return "cancelled"
            operation = {"type": "tones", "exposure": float(exposure),
                         "contrast": float(contrast), "highlights": float(highlights),
                         "shadows": float(shadows), "saturation": float(saturation),
                         "temperature": float(temperature)}
            return self._commit_stroke_operation(operation, cancelled=cancelled)
        except _HistoryCapacityError:
            self.history.abort()
            return "oversize"
        except BaseException:
            self.history.abort()
            raise

    def auto_background_supported(self) -> bool:
        """Every frame must cover the whole result (not an ROI paste)."""
        return len(self.frames) >= 2 and all(
            frame.image is not None and frame.offset_x == 0 and frame.offset_y == 0
            and frame.image.shape[:2] == (self.height, self.width)
            for frame in self.frames)

    def _compute_background(self, stacked, preset, clean, keep_soft_parts,
                            cancelled, progress, use_gpu, near_end=None, thread_count=1,
                            *, resource_preference="balanced", resource_notice=None):
        from core.background_fill import replace_background
        from core.frame_resolution_cache import borrow_retained_frame
        from core.resource_policy import heavy_job

        if progress is not None:
            progress(0., 'waiting for processing')
        with heavy_job(cancelled):
            def analyse(fraction, message):
                if message != 'done':
                    progress(0.96 * fraction, message)

            # Aligned pixels the window still retains for this render are the
            # same samples the descriptors would decode and warp again.
            return replace_background(
                [borrow_retained_frame(frame.image) for frame in self.frames], stacked, preset=preset,
                aligned=[frame.aligned for frame in self.frames], clean=clean,
                keep_soft_parts=keep_soft_parts, near_end=near_end,
                composite_onto=None if stacked is self.base and not self.is_dirty else self.working,
                cancelled=cancelled, progress=analyse if progress is not None else None,
                use_gpu=use_gpu, thread_count=thread_count, resource_preference=resource_preference,
                resource_notice=resource_notice)

    def _focus_near_end(self, cancelled=None) -> Optional[int]:
        """The nearest-focus end of the frames from their sources' EXIF focus
        steps, or None when the sources are not all known and readable."""
        import os

        paths = tuple(getattr(self.context, "source_paths", ()) or ())
        if len(paths) != len(self.frames) or not all(paths):
            return None
        # The paths must be these frames, in this order.
        if any(os.path.basename(path) != frame.name for path, frame in zip(paths, self.frames)):
            return None
        from core.focus_order import focus_near_end
        return focus_near_end(paths, cancelled=cancelled)

    def auto_background(self, preset: str = "auto", clean: bool = True,
                        cancelled=None, progress=None, keep_soft_parts: bool = False,
                        *, use_gpu: bool = True, near_end=_FROM_SOURCES, thread_count: int = 1,
                        resource_preference: str = "balanced", resource_notice=None) -> str:
        """Replace the background of the current result with one source
        frame (see core.background_fill) as one history transaction.

        Strokes already painted on the subject survive; analysis always uses
        the session base (or its original stacked result), so a replaced
        background never feeds back into the next analysis. Returns "committed",
        "empty" (nothing to replace, e.g. a ground-level scene), "cancelled", "busy",
        "unsupported", "oversize" or "record_limit".  Input problems raise
        `core.background_fill.BackgroundFillError`.

        `near_end` (the nearest-focus end of the frames) is read from the
        sources' focus metadata by default; a checkpoint replay passes the
        value recorded with the edit so the result does not depend on the
        source files still being readable.
        """
        from core.background_fill import BackgroundFillCancelled
        from core.focus_order import FocusProbeCancelled
        from core.registration import RegistrationCancelled   # heavy_job's cancel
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
                near_end = self._focus_near_end(cancelled)
            result = self._compute_background(stacked, preset, clean, keep_soft_parts,
                                              cancelled, progress, use_gpu, near_end, thread_count,
                                              resource_preference=resource_preference,
                                              resource_notice=resource_notice)
        except (BackgroundFillCancelled, FocusProbeCancelled, RegistrationCancelled):
            return "cancelled"
        if progress is not None:
            progress(0.96, 'saving the retouch')
        image = result.image
        map_bytes = sum(layer.nbytes for _, layer, _ in result.missing.layers())
        changed = not np.array_equal(image, self.working)
        before = self.background_fill if changed else (
            self._background_fill_at(self._cursor - 1) if self.can_undo else None)
        required_maps = map_bytes + self._background_map_bytes(before)
        if self._checkpoint_background_states is not None:
            required_maps = 0
        minimum_entry = (self.history._entry_bytes(self.history._undo[-1])
                         if not changed and self.can_undo else 0)
        if required_maps + minimum_entry > self.history.max_bytes:
            return "oversize"
        old_reserved = self.history._reserved_bytes
        published = False
        self.history._reserved_bytes = required_maps
        self.history.begin()
        try:
            for key in self.history._tile_keys(0, 0, self.width, self.height):
                if cancelled is not None and cancelled():
                    self.history.abort()
                    return "cancelled"
                sl = self.history._tile_slice(key)
                tile = self.working[sl]
                new = image[sl]
                if not np.array_equal(tile, new):
                    if (self.history._current_bytes + tile.nbytes + required_maps
                            > self.history.max_bytes):
                        self.history.abort()
                        return "oversize"
                    self.history.remember_tile(key)
                    tile[...] = new
                if progress is not None and sl[1].stop == self.width:
                    progress(0.96 + 0.03 * sl[0].stop / self.height, 'saving the retouch')
            if cancelled is not None and cancelled():
                self.history.abort()
                return "cancelled"
            operation = {"type": "auto_background", "preset": str(preset),
                         "clean": bool(clean)}
            if keep_soft_parts:
                operation["keep_soft_parts"] = True
            if near_end is not None:
                operation["near_end"] = int(near_end)
            operation["from_stacked" if stacked is self.stacked_image else "from_base"] = True
            fill = dataclasses.replace(result, image=None)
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
            if not published:
                self.history._reserved_bytes = old_reserved

    # ---------------------------------------------------------- choices
    def set_frame(self, index: int) -> bool:
        if self._stroke is not None:
            return False
        if not 0 <= int(index) < len(self.frames):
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

    def set_source_offset(self, dx: int, dy: int) -> bool:
        if self._stroke is not None:
            return False
        limit = self.MAX_SOURCE_OFFSET
        self.source_offset_x = max(-limit, min(limit, int(dx)))
        self.source_offset_y = max(-limit, min(limit, int(dy)))
        return True

    def reset_source_offset(self) -> bool:
        return self.set_source_offset(0, 0)

    def set_clone_mode(self, mode: str) -> bool:
        if self._stroke is not None or mode not in self.CLONE_MODES:
            return False
        self.clone_mode = mode
        return True

    def set_clone_origin(self, x: float, y: float) -> bool:
        if self._stroke is not None:
            return False
        if not (0 <= x < self.width and 0 <= y < self.height):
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
        frame = self.active_frame
        source = self.source_pixels(self.frame_index)
        sh, sw = source.shape[:2]
        w = max(32, min(256, int(window_size), self.width, self.height, sw, sh))
        half = w // 2
        ix = int(round(cx))
        iy = int(round(cy))
        # Clamp extraction window inside both target and active frame domains.
        tx0 = max(frame.offset_x, min(self.width - w, frame.offset_x + sw - w, ix - half))
        ty0 = max(frame.offset_y, min(self.height - w, frame.offset_y + sh - w, iy - half))
        tx0 = max(0, max(frame.offset_x, tx0))
        ty0 = max(0, max(frame.offset_y, ty0))
        sx0 = tx0 - frame.offset_x
        sy0 = ty0 - frame.offset_y
        pw = min(w, self.width - tx0, sw - sx0)
        ph = min(w, self.height - ty0, sh - sy0)
        if pw < 16 or ph < 16:
            return self.source_offset_x, self.source_offset_y, 0.0

        def _to_gray_f32(patch):
            arr = _to_dtype(_as_bgr(patch), np.uint8) if patch.ndim == 3 else (
                patch.astype(np.float32) * np.float32(255.0 / _dtype_max(patch.dtype)))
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

    # ---------------------------------------------- depth / source index map
    def _quantize_rendered_depth(self, max_side: Optional[int] = None) -> Optional[Tuple[np.ndarray, Tuple[int, int], Optional[np.ndarray]]]:
        depth = getattr(self.context, "rendered_depth", None)
        n = len(self.frames)
        if depth is None or n == 0:
            return None
        index01 = depth.index
        valid_mask = depth.valid_mask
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
        origin = (self.frames[0].offset_x, self.frames[0].offset_y)
        return idx, origin, valid_mask

    def overlay_depth_index(self, max_side: int = 1024) -> Optional[Tuple[np.ndarray, Tuple[int, int], Optional[np.ndarray]]]:
        """Return a bounded-resolution index map suitable for instant display overlays.

        Stride-subsamples high-resolution `rendered_depth` before quantizing so
        45MP–102MP depth overlays materialize in a few milliseconds without
        allocating full-resolution RGB buffers.
        """
        rendered = self._quantize_rendered_depth(max_side=max_side)
        if rendered is not None:
            return rendered
        if self._source_index_map is not None:
            return self._source_index_map, self._source_index_map_origin, self._source_index_map_valid
        return None

    def source_index_map(self, max_side: int = 512, cancelled=None) -> Tuple[np.ndarray, Tuple[int, int], Optional[np.ndarray]]:
        """Return a compact per-pixel contributing source frame index map.

        Uses the render's retained `rendered_depth` directly when present;
        otherwise computes a fast bounded-resolution fallback map against the
        aligned source frames and caches it on the document.
        """
        if self._source_index_map is not None:
            return self._source_index_map, self._source_index_map_origin, self._source_index_map_valid

        rendered = self._quantize_rendered_depth()
        if rendered is not None:
            idx, origin, valid_mask = rendered
            self._source_index_map = idx
            self._source_index_map_origin = origin
            self._source_index_map_scale = (1.0, 1.0)
            self._source_index_map_valid = valid_mask
            return idx, origin, valid_mask

        n = len(self.frames)
        dtype = np.uint8 if n <= 256 else np.uint16
        if n <= 1:
            idx = np.zeros((self.height, self.width), dtype=dtype)
            self._source_index_map = idx
            self._source_index_map_origin = (0, 0)
            self._source_index_map_scale = (1.0, 1.0)
            self._source_index_map_valid = None
            return idx, (0, 0), None

        base_img = self.stacked_image if (
            self.stacked_image is not None and self.stacked_image.shape[:2] == (self.height, self.width)
        ) else self.base
        scale = min(1.0, float(max(64, int(max_side))) / float(max(self.height, self.width, 1)))
        mh = max(1, int(round(self.height * scale)))
        mw = max(1, int(round(self.width * scale)))

        def _prep_small(arr, tw, th):
            if arr.shape[1] != tw or arr.shape[0] != th:
                arr = cv2.resize(arr, (tw, th), interpolation=cv2.INTER_AREA)
            out = arr.astype(np.float32) * np.float32(255.0 / _dtype_max(arr.dtype))
            if out.ndim == 2:
                out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
            elif out.shape[2] == 4:
                out = out[..., :3]
            return out

        base_small = _prep_small(base_img, mw, mh)
        best_score = np.full((mh, mw), np.inf, dtype=np.float32)
        best_idx = np.zeros((mh, mw), dtype=dtype)
        any_valid = np.zeros((mh, mw), dtype=bool)
        nav_previews = getattr(self, "source_navigation_previews", None)

        for i, frame in enumerate(self.frames):
            if cancelled is not None and cancelled():
                raise ValueError("Source index map cancelled")
            pixels = None
            if isinstance(frame.image, np.ndarray):
                pixels = frame.image
            elif nav_previews is not None and i < len(nav_previews) and nav_previews[i] is not None:
                pixels = nav_previews[i]
            else:
                pixels = self.source_pixels(i)
            if pixels is None or pixels.size == 0:
                continue
            sx0 = max(0, int(round(frame.offset_x * scale)))
            sy0 = max(0, int(round(frame.offset_y * scale)))
            fw = max(1, int(round(frame.width * scale)))
            fh = max(1, int(round(frame.height * scale)))
            sx1 = min(mw, sx0 + fw)
            sy1 = min(mh, sy0 + fh)
            if sx0 >= sx1 or sy0 >= sy1:
                continue
            sub_w, sub_h = sx1 - sx0, sy1 - sy0
            src_small = _prep_small(pixels, sub_w, sub_h)
            diff = np.mean(np.abs(src_small - base_small[sy0:sy1, sx0:sx1]), axis=2)
            diff = cv2.GaussianBlur(diff, (5, 5), 0)
            gray = cv2.cvtColor(src_small, cv2.COLOR_BGR2GRAY)
            sharp = cv2.GaussianBlur(np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3)), (5, 5), 0)
            # Primary criterion: pixel agreement with fused result; tiny sharpness
            # tie-breaker handles identical flat regions cleanly.
            score = diff - np.float32(1e-4) * sharp
            valid_local = np.ones((sub_h, sub_w), dtype=bool)
            if frame.aligned:
                mask = self.mask_for(i)
                if mask is not None:
                    valid_local = cv2.resize(
                        mask.astype(np.uint8), (sub_w, sub_h),
                        interpolation=cv2.INTER_NEAREST) > 0
            region_best = best_score[sy0:sy1, sx0:sx1]
            take = valid_local & (score < region_best)
            region_best[take] = score[take]
            best_idx[sy0:sy1, sx0:sx1][take] = i
            any_valid[sy0:sy1, sx0:sx1] |= valid_local

        valid_mask = None if np.all(any_valid) else any_valid
        self._source_index_map = best_idx
        self._source_index_map_origin = (0, 0)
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
        ix = min(self.width - 1, max(0, int(round(x))))
        iy = min(self.height - 1, max(0, int(round(y))))

        depth = getattr(self.context, "rendered_depth", None)
        if depth is not None:
            ox, oy = self.frames[0].offset_x, self.frames[0].offset_y
            lx, ly = ix - ox, iy - oy
            dh, dw = depth.index.shape[:2]
            if 0 <= lx < dw and 0 <= ly < dh:
                if depth.valid_mask is None or bool(depth.valid_mask[ly, lx]):
                    val = float(depth.index[ly, lx])
                    if np.isfinite(val):
                        idx = int(np.floor(np.clip(val, 0.0, 1.0) * (n - 1) + 0.5))
                        if depth.reverse_order:
                            idx = (n - 1) - idx
                        return max(0, min(n - 1, idx))

        if self._source_index_map is not None:
            ox, oy = self._source_index_map_origin
            sx, sy = self._source_index_map_scale
            mh, mw = self._source_index_map.shape[:2]
            mx = int(np.floor((ix - ox) * sx))
            my = int(np.floor((iy - oy) * sy))
            if 0 <= mx < mw and 0 <= my < mh:
                if self._source_index_map_valid is None or bool(self._source_index_map_valid[my, mx]):
                    return max(0, min(n - 1, int(self._source_index_map[my, mx])))

        # Fast single-point local patch fallback (11x11 window around cursor).
        base_img = self.stacked_image if (
            self.stacked_image is not None and self.stacked_image.shape[:2] == (self.height, self.width)
        ) else self.base
        r = 5
        tx0, ty0 = max(0, ix - r), max(0, iy - r)
        tx1, ty1 = min(self.width, ix + r + 1), min(self.height, iy + r + 1)
        base_patch = base_img[ty0:ty1, tx0:tx1].astype(np.float32) * np.float32(255.0 / _dtype_max(base_img.dtype))
        if base_patch.ndim == 2:
            base_patch = cv2.cvtColor(base_patch, cv2.COLOR_GRAY2BGR)
        elif base_patch.shape[2] == 4:
            base_patch = base_patch[..., :3]

        nav_previews = getattr(self, "source_navigation_previews", None)
        best_index = None
        best_cost = float("inf")
        for i, frame in enumerate(self.frames):
            if not frame.contains(ix, iy):
                continue
            if isinstance(frame.image, np.ndarray):
                sx0, sy0 = tx0 - frame.offset_x, ty0 - frame.offset_y
                sx1, sy1 = tx1 - frame.offset_x, ty1 - frame.offset_y
                nsx0, nsy0 = max(0, sx0), max(0, sy0)
                nsx1, nsy1 = min(frame.width, sx1), min(frame.height, sy1)
                if nsx0 >= nsx1 or nsy0 >= nsy1:
                    continue
                bx0, by0 = nsx0 - sx0, nsy0 - sy0
                bx1, by1 = bx0 + (nsx1 - nsx0), by0 + (nsy1 - nsy0)
                patch = frame.image[nsy0:nsy1, nsx0:nsx1]
                src_patch = patch.astype(np.float32) * np.float32(255.0 / _dtype_max(patch.dtype))
                if src_patch.ndim == 2:
                    src_patch = cv2.cvtColor(src_patch, cv2.COLOR_GRAY2BGR)
                elif src_patch.shape[2] == 4:
                    src_patch = src_patch[..., :3]
                if frame.aligned:
                    mask = self.mask_for(i)
                    if mask is not None and not bool(mask[int(iy - frame.offset_y), int(ix - frame.offset_x)]):
                        continue
                diff = float(np.mean(np.abs(src_patch - base_patch[by0:by1, bx0:bx1])))
                gray = cv2.cvtColor(src_patch, cv2.COLOR_BGR2GRAY)
                sharp = float(np.mean(np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))))
                cost = diff - 1e-4 * sharp
            elif nav_previews is not None and i < len(nav_previews) and nav_previews[i] is not None:
                nav = nav_previews[i]
                nh, nw = nav.shape[:2]
                nx = min(nw - 1, max(0, int(round((ix - frame.offset_x) * nw / max(1, frame.width)))))
                ny = min(nh - 1, max(0, int(round((iy - frame.offset_y) * nh / max(1, frame.height)))))
                px_nav = nav[ny, nx].astype(np.float32)
                if px_nav.ndim == 0:
                    px_nav = np.array([px_nav, px_nav, px_nav], dtype=np.float32)
                b_center = base_patch[iy - ty0, ix - tx0]
                cost = float(np.mean(np.abs(px_nav[:3] - b_center)))
            else:
                pixels = self.source_pixels(i)
                sx0, sy0 = max(0, tx0 - frame.offset_x), max(0, ty0 - frame.offset_y)
                sx1, sy1 = min(frame.width, tx1 - frame.offset_x), min(frame.height, ty1 - frame.offset_y)
                if sx0 >= sx1 or sy0 >= sy1:
                    continue
                bx0, by0 = sx0 - (tx0 - frame.offset_x), sy0 - (ty0 - frame.offset_y)
                bx1, by1 = bx0 + (sx1 - sx0), by0 + (sy1 - sy0)
                patch = pixels[sy0:sy1, sx0:sx1]
                src_patch = patch.astype(np.float32) * np.float32(255.0 / _dtype_max(patch.dtype))
                if src_patch.ndim == 2:
                    src_patch = cv2.cvtColor(src_patch, cv2.COLOR_GRAY2BGR)
                elif src_patch.shape[2] == 4:
                    src_patch = src_patch[..., :3]
                cost = float(np.mean(np.abs(src_patch - base_patch[by0:by1, bx0:bx1])))
            if cost < best_cost:
                best_cost = cost
                best_index = i
        return best_index

    # ------------------------------------------------------ source masks
    def mask_for(self, index: int, *, cancelled=None) -> Optional[np.ndarray]:
        frame = self.frames[index]
        if not frame.aligned:
            return None
        if index in self._mask_cache:
            self._mask_cache.move_to_end(index)
            return self._mask_cache[index]
        from core.frame_storage import frame_region
        with frame_region(self.source_pixels(index)) as pixels:
            mask = dataclasses.replace(frame, image=pixels).valid_mask(should_cancel=cancelled)
        self._remember_mask(index, mask)
        return mask

    def _remember_mask(self, index, mask):
        from constants import FRAME_RAM_BUDGET_BYTES
        prev = self._mask_cache.pop(index, None)
        if prev is not None:
            self._mask_cache_bytes -= int(prev.nbytes)
        self._mask_cache[index] = mask
        if mask is not None:
            self._mask_cache_bytes += int(mask.nbytes)
        mask_budget = max(1, FRAME_RAM_BUDGET_BYTES // 3)
        while len(self._mask_cache) > 1 and (
            self._mask_cache_bytes > mask_budget
            or len(self._mask_cache) > self._MAX_MASK_CACHE_ENTRIES
        ):
            _, evicted = self._mask_cache.popitem(last=False)
            if evicted is not None:
                self._mask_cache_bytes -= int(evicted.nbytes)

    def source_valid_at(self, x: float, y: float) -> bool:
        if not (0 <= x < self.width and 0 <= y < self.height):
            return False
        if self.tool in ("restore", "exposure"):
            return True
        if self.tool == "clone":
            return self.clone_origin is not None
        frame = self.active_frame
        sx = x - self.source_offset_x
        sy = y - self.source_offset_y
        if not frame.contains(sx, sy):
            return False
        lx, ly = frame.local_point(sx, sy)
        mask = self.mask_for(self.frame_index)
        if mask is None:
            return True
        return bool(mask[int(ly), int(lx)])

    def _sample_color_255(self, x: float, y: float) -> Tuple[float, ...]:
        ix = min(self.width - 1, max(0, int(round(x))))
        iy = min(self.height - 1, max(0, int(round(y))))
        px = self.working[iy, ix]
        scale = 255.0 / _dtype_max(self.working.dtype)
        if np.ndim(px) == 0:
            return (round(float(px) * scale, 4),)
        return tuple(round(float(v) * scale, 4) for v in px[:3])

    def _estimate_auto_brightness_gain(self, frame_index: int, x: float, y: float,
                                       offset: Tuple[int, int], diameter: int) -> float:
        source = self._source_reader(frame_index)
        valid = self.mask_for(frame_index)
        sh, sw = source.shape[:2]
        r = max(4, min(64, int(diameter) // 2))
        ix, iy = int(round(x)), int(round(y))
        tx0, ty0 = max(0, ix - r), max(0, iy - r)
        tx1, ty1 = min(self.width, ix + r + 1), min(self.height, iy + r + 1)
        ox, oy = int(offset[0]), int(offset[1])
        sx0, sy0 = tx0 - ox, ty0 - oy
        sx1, sy1 = tx1 - ox, ty1 - oy
        nsx0, nsy0 = max(0, sx0), max(0, sy0)
        nsx1, nsy1 = min(sw, sx1), min(sh, sy1)
        if nsx0 >= nsx1 or nsy0 >= nsy1:
            return 1.0
        tx0 += nsx0 - sx0
        ty0 += nsy0 - sy0
        tx1 = tx0 + (nsx1 - nsx0)
        ty1 = ty0 + (nsy1 - nsy0)
        if tx0 >= tx1 or ty0 >= ty1:
            return 1.0
        tgt = self.working[ty0:ty1, tx0:tx1].astype(np.float32)
        src = _to_dtype(_as_bgr(source[nsy0:nsy1, nsx0:nsx1]), self.working.dtype)
        if tgt.ndim == 2 and src.ndim == 3:
            src = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
        if tgt.ndim == 3 and tgt.shape[2] >= 3:
            w_b, w_g, w_r = np.float32(0.114), np.float32(0.587), np.float32(0.299)
            tgt_luma = tgt[..., 0] * w_b + tgt[..., 1] * w_g + tgt[..., 2] * w_r
            src_luma = src[..., 0] * w_b + src[..., 1] * w_g + src[..., 2] * w_r
        else:
            tgt_luma = tgt
            src_luma = src
        if valid is not None:
            v = valid[nsy0:nsy1, nsx0:nsx1]
            if not np.any(v):
                return 1.0
            tgt_vals = tgt_luma[v]
            src_vals = src_luma[v]
        else:
            tgt_vals = tgt_luma.ravel()
            src_vals = src_luma.ravel()
        floor = 1e-3 * _dtype_max(self.working.dtype)
        src_med = float(np.median(src_vals))
        tgt_med = float(np.median(tgt_vals))
        if src_med <= floor or tgt_med <= floor:
            return 1.0
        return round(float(np.clip(tgt_med / src_med, 0.5, 2.0)), 4)

    def _clone_pattern_spec(self, origin: Tuple[float, float], start: Tuple[float, float],
                            diameter: int, *, cache_tile: bool = False) -> dict:
        tile_w = min(self.width, max(16, int(diameter)))
        tile_h = min(self.height, max(16, int(diameter)))
        ax, ay = float(origin[0]), float(origin[1])
        px0 = max(0, min(self.width - tile_w, int(round(ax)) - tile_w // 2))
        py0 = max(0, min(self.height - tile_h, int(round(ay)) - tile_h // 2))
        spec = {
            "tile_rect": (px0, py0, tile_w, tile_h),
            "origin_x": ax,
            "origin_y": ay,
            "start_x": float(start[0]),
            "start_y": float(start[1]),
        }
        if cache_tile:
            spec["tile"] = self.working[py0:py0 + tile_h, px0:px0 + tile_w].copy()
        return spec

    def _build_stroke_cache(self, locked: dict) -> dict:
        """Resolve per-stroke invariant source/mask/gain/pattern buffers once."""
        color_tolerance = 0
        tolerance_ref = None
        brightness_gain = 1.0
        source_from_history = False
        pattern_spec = None
        if locked["tool"] == "source":
            frame = self.frames[locked["frame"]]
            source = self._source_reader(locked["frame"])
            sox, soy = locked.get("source_offset", (0, 0))
            offset = (frame.offset_x + int(sox), frame.offset_y + int(soy))
            valid = self.mask_for(locked["frame"])
            color_tolerance = int(locked.get("color_tolerance", 0))
            if color_tolerance > 0 and "tolerance_ref" in locked:
                tolerance_ref = tuple(locked["tolerance_ref"])
            manual_gain = 1.0 + float(locked.get("brightness", 0)) / 100.0
            auto_gain = float(locked.get("auto_brightness_gain", 1.0))
            brightness_gain = manual_gain * auto_gain
        elif locked["tool"] == "clone":
            source = self.working
            valid = None
            origin = locked["clone_origin"]
            start = locked["points"][0]
            if locked.get("clone_mode") == "pattern":
                offset = (0, 0)
                pattern_spec = self._clone_pattern_spec(
                    origin, start, locked["diameter"], cache_tile=True)
            else:
                dx = int(round(origin[0] - start[0]))
                dy = int(round(origin[1] - start[1]))
                offset = (-dx, -dy)
                source_from_history = True
        else:
            source = self.base
            offset = (0, 0)
            valid = None
        return {
            "source": source,
            "valid": valid,
            "offset": offset,
            "color_tolerance": color_tolerance,
            "tolerance_ref": tolerance_ref,
            "brightness_gain": brightness_gain,
            "source_from_history": source_from_history,
            "pattern_spec": pattern_spec,
            "exposure": locked["exposure"] if locked["tool"] == "exposure" else None,
        }

    # ----------------------------------------------------------- strokes
    @property
    def stroke_start_rect(self):
        return self._stroke_start_rect

    def _fail_stroke(self, capacity=False):
        self.history.abort()
        self._coverage = None
        self._stroke_cache = None
        self._record_overflow = False
        self._stroke_start_rect = None
        if capacity:
            self._stroke_failure = "oversize"
        else:
            self._stroke = None
            self._stroke_failure = None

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
            "frame": self.frame_index,
            "tool": self.tool,
            "diameter": self.diameter,
            "hardness": self.hardness,
            "opacity": self.opacity,
            "exposure": self.exposure,
            "last": (float(x), float(y)),
            "points": [(float(x), float(y))],
        }
        if self.tool == "source":
            if self.color_tolerance > 0:
                stroke["color_tolerance"] = int(self.color_tolerance)
                stroke["tolerance_ref"] = list(self._sample_color_255(x, y))
            if self.brush_brightness != 0:
                stroke["brightness"] = int(self.brush_brightness)
            if self.source_offset_x != 0 or self.source_offset_y != 0:
                stroke["source_offset"] = [int(self.source_offset_x), int(self.source_offset_y)]
            if self.brush_auto_brightness:
                frame = self.frames[self.frame_index]
                eff_offset = (frame.offset_x + self.source_offset_x,
                              frame.offset_y + self.source_offset_y)
                stroke["auto_brightness_gain"] = self._estimate_auto_brightness_gain(
                    self.frame_index, x, y, eff_offset, self.diameter)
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
            step = max(1.0, self._stroke["diameter"] / 8.0)
            count = max(1, int(np.ceil(dist / step)))
            dirty = None
            for i in range(1, count + 1):
                t = i / count
                rect = self._dab(last_x + dx * t, last_y + dy * t)
                if rect is not None:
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
            else:
                operation = {key: value for key, value in self._stroke.items() if key != "last"}
                operation["type"] = "stroke"
                status = self._commit_stroke_operation(operation)
            self.last_status = status
            return status
        except BaseException:
            self.history.abort()
            raise
        finally:
            self._stroke = None
            self._stroke_cache = None
            self._coverage = None
            self._stroke_failure = None
            self._stroke_start_rect = None
            self._record_overflow = False

    def _commit_stroke_operation(self, operation, cancelled=None, fill=None):
        import copy
        candidate = copy.copy(self)
        candidate.history = copy.copy(self.history)
        candidate.history._undo = self.history._undo.copy()
        candidate.history._redo = self.history._redo.copy()
        candidate._operations = self._operations.copy()
        candidate._background_fills = self._background_fills.copy()
        candidate._background_analyses = self._background_analyses.copy()
        status = candidate.history.end(cancelled=cancelled)
        if status not in ("committed", "empty") or (status == "empty" and fill is None):
            self.history._current = candidate.history._current
            self.history._current_bytes = candidate.history._current_bytes
            return status
        if status == "committed":
            candidate._record_operation(operation)
        else:
            candidate._background_analyses[candidate._cursor] = operation
        if fill is not None:
            candidate._background_fills[candidate._cursor] = fill
            candidate._enforce_background_budget()
        self.history._undo = candidate.history._undo
        self.history._redo = candidate.history._redo
        self.history._dirty = candidate.history._dirty
        self.history.evicted = candidate.history.evicted
        self.history._reserved_bytes = candidate.history._reserved_bytes
        self.history._current = None
        self.history._current_bytes = 0
        self._operations = candidate._operations
        self._cursor = candidate._cursor
        self._point_count = candidate._point_count
        self._background_fills = candidate._background_fills
        self._background_analyses = candidate._background_analyses
        return status

    def cancel_stroke(self) -> bool:
        if self._stroke is None:
            return False
        restored = self.history.abort()
        self._stroke = None
        self._stroke_cache = None
        self._record_overflow = False
        self._coverage = None
        self._stroke_failure = None
        self._stroke_start_rect = None
        self.last_status = "cancelled"
        return restored

    def _dab(self, x: float, y: float):
        assert self._stroke is not None
        locked = self._stroke
        cache = self._stroke_cache
        if cache is None:
            cache = self._build_stroke_cache(locked)
            self._stroke_cache = cache
        return apply_dab(
            self.working, cache["source"], x, y,
            diameter=locked["diameter"],
            hardness=locked["hardness"],
            opacity=locked["opacity"],
            coverage=self._coverage,
            history=self.history,
            source_valid=cache["valid"],
            offset=cache["offset"],
            exposure=cache["exposure"],
            color_tolerance=cache["color_tolerance"],
            tolerance_ref=cache["tolerance_ref"],
            brightness_gain=cache["brightness_gain"],
            source_from_history=cache["source_from_history"],
            pattern_spec=cache["pattern_spec"],
        )

    # -------------------------------------------------------- history ops
    def _swap_history(self, undo, *, return_rect):
        import copy
        if self._stroke is not None:
            self.end_stroke()
        plan = self.history._prepare_swap(self.working, undo)
        if plan is None:
            return False
        rect = self.history.entry_rect(plan[0]) if return_rect else None
        candidate = copy.copy(self)
        candidate.history = copy.copy(self.history)
        candidate.history._undo, candidate.history._redo = plan[2], plan[3]
        candidate.history._dirty, candidate.history.evicted = plan[4], plan[5]
        candidate._cursor = self._cursor + (-1 if undo else 1)
        candidate._operations = self._operations.copy()
        candidate._background_fills = self._background_fills.copy()
        candidate._background_analyses = self._background_analyses.copy()
        candidate._trim_redo()
        plan = (plan[0], plan[1], candidate.history._undo, candidate.history._redo,
                candidate.history._dirty, candidate.history.evicted)
        self.history._commit_swap(self.working, plan)
        self._cursor = candidate._cursor
        self._operations = candidate._operations
        self._point_count = candidate._point_count
        self._background_fills = candidate._background_fills
        self._background_analyses = candidate._background_analyses
        self.history._reserved_bytes = candidate.history._reserved_bytes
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
        keys = list(self.history._dirty)
        if not keys:
            return False
        self.history.begin()
        try:
            for key in keys:
                self.history.remember_tile(key)
                self.history._write_tile(self.working, key,
                                         self.base[self.history._tile_slice(key)])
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
            for state in [state for state in states if state > start]:
                del states[state]

    def _trim_redo(self):
        self._drop_operations_from(self._cursor + len(self.history._redo))
        self._enforce_background_budget()

    def _prune_background_fills(self):
        # Every undo/redo state can need diagnostics, as can the baseline
        # immediately before the oldest reachable edit. Older full-size maps
        # cannot be reached and must not accumulate after history eviction.
        if self._checkpoint_background_states is not None:
            for states in (self._background_fills, self._background_analyses):
                for state in list(states):
                    if state not in self._checkpoint_background_states:
                        del states[state]
            return
        first = self._cursor - len(self.history._undo)
        last = self._cursor + len(self.history._redo)
        older = [state for state in self._background_fills if state <= first]
        baseline = max(older) if older else None
        if baseline is not None and any(op.get("type") == "restore_all"
                                        for op in self._operations[baseline:first]):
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
        if self._checkpoint_background_states is not None:
            self.history._reserved_bytes = 0
            return
        if not self._background_fills:
            self.history._reserved_bytes = 0
            return
        tile_bytes = self.history._total_bytes()
        while (tile_bytes + sum(self._background_map_bytes(fill)
                                for fill in self._background_fills.values()) > self.history.max_bytes):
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

    def _record_operation(self, operation):
        self._drop_operations_from(self._cursor)
        self._operations.append(operation)
        self._cursor += 1
        self._point_count += len(operation.get("points", ()))
        self._enforce_background_budget()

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
