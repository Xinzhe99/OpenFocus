"""Headless high-performance display pyramid, viewport/wipe renderer, and brush dab engine.

Wraps the pure C++17 ``openfocus_core`` canvas engine exposed via ``core._openfocus_native``
and provides a bit-compatible pure-NumPy fallback when the native extension is absent.
This module is strictly UI-free (zero PyQt6 imports).
"""
from __future__ import annotations

import math
from typing import Any, Literal, cast

import numpy as np
from numpy.typing import NDArray

from core import _native

PixelFormat = Literal["rgb", "bgr", "rgba", "bgra", "gray"]
InterpMode = Literal["auto", "nearest", "bilinear"]
WipeOrientation = Literal["vertical", "horizontal"]
WipePeekSide = Literal["none", "a", "b"]
DirtyRect = tuple[int, int, int, int]
BgraColor = tuple[int, int, int, int]

_DEFAULT_BG: BgraColor = (30, 30, 30, 255)
_DEFAULT_DIVIDER: BgraColor = (255, 255, 255, 255)
_FORMAT_CHANNELS: dict[str, int] = {"rgb": 3, "bgr": 3, "rgba": 4, "bgra": 4, "gray": 1}
_FORMAT_ALIASES: dict[str, str] = {"grey": "gray", "luma": "gray"}
_ORIENT_MAP: dict[str, str] = {"vertical": "vertical", "v": "vertical", "horizontal": "horizontal", "h": "horizontal"}
_PEEK_MAP: dict[str, str] = {"": "none", "none": "none", "a": "a", "show_a": "a", "b": "b", "show_b": "b"}


def native_canvas_available() -> bool:
    """Return True when the C++17 canvas engine symbols are loaded in ``_openfocus_native``."""
    mod = _native.load_native()
    return mod is not None and hasattr(mod, "OfDisplayPyramid")


def _normalize_format(pixel_format: str) -> str:
    key = pixel_format.strip().lower()
    key = _FORMAT_ALIASES.get(key, key)
    if key not in _FORMAT_CHANNELS:
        raise ValueError(f"Unsupported pixel_format: {pixel_format!r}")
    return key


def _normalize_interp(interp: str) -> str:
    key = interp.strip().lower()
    if key not in ("auto", "nearest", "bilinear"):
        raise ValueError(f"Unsupported interpolation mode: {interp!r}")
    return key


def _normalize_orientation(orientation: str) -> str:
    key = _ORIENT_MAP.get(orientation.strip().lower())
    if key is None:
        raise ValueError(f"Unsupported wipe orientation: {orientation!r}")
    return key


def _normalize_peek(peek: str) -> str:
    key = _PEEK_MAP.get(peek.strip().lower())
    if key is None:
        raise ValueError(f"Unsupported wipe peek side: {peek!r}")
    return key


def _clamp_bgra(color: BgraColor) -> BgraColor:
    return (
        max(0, min(255, int(color[0]))),
        max(0, min(255, int(color[1]))),
        max(0, min(255, int(color[2]))),
        max(0, min(255, int(color[3]))),
    )


def _validate_source_array(image: np.ndarray, pixel_format: str) -> np.ndarray:
    arr = np.asarray(image)
    if arr.dtype not in (np.uint8, np.uint16):
        raise ValueError(f"Expected uint8 or uint16 image, got {arr.dtype}")
    expected_ch = _FORMAT_CHANNELS[pixel_format]
    if arr.ndim == 2:
        if expected_ch != 1:
            raise ValueError(f"pixel_format={pixel_format!r} requires 3D array with {expected_ch} channels")
    elif arr.ndim == 3:
        if arr.shape[2] != expected_ch:
            raise ValueError(
                f"pixel_format={pixel_format!r} requires {expected_ch} channels, got {arr.shape[2]}"
            )
    else:
        raise ValueError(f"Expected 2D or 3D image array, got {arr.ndim}D")
    if arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise ValueError("Image height and width must be positive")
    return arr


def _ensure_row_contiguous(arr: np.ndarray) -> np.ndarray:
    """Return ``arr`` unchanged when pixel-contiguous along rows, else a C-contiguous copy."""
    if arr.flags.c_contiguous:
        return arr
    item = arr.itemsize
    if arr.ndim == 2:
        h, w = arr.shape
        if (w <= 1 or arr.strides[1] == item) and (h <= 1 or arr.strides[0] >= w * item):
            return arr
    elif arr.ndim == 3:
        h, w, c = arr.shape
        if (
            (c <= 1 or arr.strides[2] == item)
            and (w <= 1 or arr.strides[1] == c * item)
            and (h <= 1 or arr.strides[0] >= w * c * item)
        ):
            return arr
    return np.ascontiguousarray(arr)


def _convert_patch_to_bgra_np(patch: np.ndarray, pixel_format: str) -> NDArray[np.uint8]:
    src = (
        ((patch.astype(np.uint32) + np.uint32(128)) // np.uint32(257)).astype(np.uint8)
        if patch.dtype == np.uint16
        else patch.astype(np.uint8, copy=False)
    )
    h, w = src.shape[:2]
    out = np.empty((h, w, 4), dtype=np.uint8)
    if pixel_format == "bgr":
        out[:, :, 0:3] = src
        out[:, :, 3] = 255
    elif pixel_format == "rgb":
        out[:, :, 0:3] = src[:, :, ::-1]
        out[:, :, 3] = 255
    elif pixel_format == "bgra":
        out[:, :, :] = src
    elif pixel_format == "rgba":
        out[:, :, 0:3] = src[:, :, 2::-1]
        out[:, :, 3] = src[:, :, 3]
    else:  # gray
        g = src[:, :, 0] if src.ndim == 3 else src
        out[:, :, 0] = out[:, :, 1] = out[:, :, 2] = g
        out[:, :, 3] = 255
    return out


def _downsample_region_np(
    src_bgra: NDArray[np.uint8], dst_bgra: NDArray[np.uint8], x0: int, y0: int, x1: int, y1: int
) -> DirtyRect:
    sh, sw = src_bgra.shape[:2]
    dh, dw = dst_bgra.shape[:2]
    dx0, dy0 = max(0, min(dw, x0 >> 1)), max(0, min(dh, y0 >> 1))
    dx1, dy1 = max(0, min(dw, (x1 + 1) >> 1)), max(0, min(dh, (y1 + 1) >> 1))
    if dx0 >= dx1 or dy0 >= dy1:
        return (0, 0, 0, 0)

    px, py = min(dx1, sw >> 1), min(dy1, sh >> 1)
    if py > dy0 and px > dx0:
        sy0, sy1, sx0, sx1 = dy0 * 2, py * 2, dx0 * 2, px * 2
        s = (
            src_bgra[sy0:sy1:2, sx0:sx1:2].astype(np.uint16)
            + src_bgra[sy0:sy1:2, sx0 + 1 : sx1 : 2].astype(np.uint16)
            + src_bgra[sy0 + 1 : sy1 : 2, sx0:sx1:2].astype(np.uint16)
            + src_bgra[sy0 + 1 : sy1 : 2, sx0 + 1 : sx1 : 2].astype(np.uint16)
        )
        dst_bgra[dy0:py, dx0:px] = ((s + 2) >> 2).astype(np.uint8)
    if dx1 > px and py > dy0:
        sy0, sy1, sx = dy0 * 2, py * 2, px * 2
        s = src_bgra[sy0:sy1:2, sx].astype(np.uint16) + src_bgra[sy0 + 1 : sy1 : 2, sx].astype(np.uint16)
        dst_bgra[dy0:py, px] = ((s + 1) >> 1).astype(np.uint8)
    if dy1 > py and px > dx0:
        sy, sx0, sx1 = py * 2, dx0 * 2, px * 2
        s = src_bgra[sy, sx0:sx1:2].astype(np.uint16) + src_bgra[sy, sx0 + 1 : sx1 : 2].astype(np.uint16)
        dst_bgra[py, dx0:px] = ((s + 1) >> 1).astype(np.uint8)
    if dy1 > py and dx1 > px:
        dst_bgra[py, px] = src_bgra[py * 2, px * 2]
    return (dx0, dy0, dx1, dy1)


def _render_region_np(
    pyr: "DisplayPyramid",
    out_bgra: NDArray[np.uint8],
    vx0: int,
    vy0: int,
    vx1: int,
    vy1: int,
    src_x: float,
    src_y: float,
    zoom: float,
    interp: str,
    bg_bgra: BgraColor,
) -> None:
    if vx0 >= vx1 or vy0 >= vy1:
        return
    region = out_bgra[vy0:vy1, vx0:vx1]
    region[:, :] = bg_bgra
    if pyr.width <= 0 or pyr.height <= 0:
        return

    inv_zoom = 1.0 / zoom
    img_x = src_x + (np.arange(vx0, vx1, dtype=np.float64) + 0.5) * inv_zoom
    img_y = src_y + (np.arange(vy0, vy1, dtype=np.float64) + 0.5) * inv_zoom
    ix_idx = np.flatnonzero((img_x >= 0.0) & (img_x < float(pyr.width)))
    iy_idx = np.flatnonzero((img_y >= 0.0) & (img_y < float(pyr.height)))
    if ix_idx.size == 0 or iy_idx.size == 0:
        return

    lvl_idx = pyr.select_level(zoom)
    lvl = pyr._levels_np[lvl_idx] if pyr._levels_np is not None else pyr.level_bgra(lvl_idx)
    lh, lw = lvl.shape[:2]
    lx = img_x[ix_idx] * (float(lw) / float(pyr.width))
    ly = img_y[iy_idx] * (float(lh) / float(pyr.height))

    if interp == "nearest" or (interp == "auto" and zoom >= 2.0):
        sx = np.clip(np.floor(lx).astype(np.int64), 0, lw - 1)
        sy = np.clip(np.floor(ly).astype(np.int64), 0, lh - 1)
        sampled = lvl[sy[:, None], sx[None, :]]
    else:
        fx = np.clip(lx - 0.5, 0.0, float(lw - 1))
        fy = np.clip(ly - 0.5, 0.0, float(lh - 1))
        x0, y0 = np.floor(fx).astype(np.int64), np.floor(fy).astype(np.int64)
        x1, y1 = np.minimum(x0 + 1, lw - 1), np.minimum(y0 + 1, lh - 1)
        wx = np.rint((fx - x0) * 256.0).astype(np.uint32)[None, :, None]
        wy = np.rint((fy - y0) * 256.0).astype(np.uint32)[:, None, None]
        iwx, iwy = np.uint32(256) - wx, np.uint32(256) - wy
        top = (
            lvl[y0[:, None], x0[None, :]].astype(np.uint32) * iwx
            + lvl[y0[:, None], x1[None, :]].astype(np.uint32) * wx
            + np.uint32(128)
        ) >> np.uint32(8)
        bot = (
            lvl[y1[:, None], x0[None, :]].astype(np.uint32) * iwx
            + lvl[y1[:, None], x1[None, :]].astype(np.uint32) * wx
            + np.uint32(128)
        ) >> np.uint32(8)
        sampled = ((top * iwy + bot * wy + np.uint32(128)) >> np.uint32(8)).astype(np.uint8)

    region[iy_idx[0] : iy_idx[-1] + 1, ix_idx[0] : ix_idx[-1] + 1] = sampled


class DisplayPyramid:
    """In-memory BGRA32 mipmap pyramid for interactive 8K zoom/pan/wipe/retouch display."""

    def __init__(
        self,
        image: np.ndarray,
        *,
        pixel_format: PixelFormat = "bgr",
        min_dim: int = 256,
        num_threads: int = 0,
        use_native: bool = True,
    ) -> None:
        fmt = _normalize_format(pixel_format)
        if min_dim < 1:
            raise ValueError("min_dim must be >= 1")
        arr = _validate_source_array(image, fmt)
        self._min_dim = int(min_dim)
        self._native_pyr: Any = None
        self._levels_np: list[NDArray[np.uint8]] | None = None

        mod = _native.load_native() if use_native else None
        if mod is not None and hasattr(mod, "OfDisplayPyramid"):
            self._native_pyr = mod.OfDisplayPyramid.from_array(
                _ensure_row_contiguous(arr),
                pixel_format=fmt,
                min_dim=self._min_dim,
                num_threads=int(num_threads),
            )
        else:
            levels: list[NDArray[np.uint8]] = [_convert_patch_to_bgra_np(arr, fmt)]
            h, w = levels[0].shape[:2]
            while min(w, h) > self._min_dim and (w > 1 or h > 1):
                nw, nh = (w + 1) >> 1, (h + 1) >> 1
                nxt = np.empty((nh, nw, 4), dtype=np.uint8)
                _downsample_region_np(levels[-1], nxt, 0, 0, w, h)
                levels.append(nxt)
                w, h = nw, nh
            self._levels_np = levels

    @property
    def is_native(self) -> bool:
        """Return True when backed by the compiled C++17 ``openfocus_core`` pyramid."""
        return self._native_pyr is not None

    @property
    def width(self) -> int:
        if self._native_pyr is not None:
            return int(self._native_pyr.width)
        assert self._levels_np is not None
        return int(self._levels_np[0].shape[1])

    @property
    def height(self) -> int:
        if self._native_pyr is not None:
            return int(self._native_pyr.height)
        assert self._levels_np is not None
        return int(self._levels_np[0].shape[0])

    @property
    def num_levels(self) -> int:
        if self._native_pyr is not None:
            return int(self._native_pyr.num_levels)
        assert self._levels_np is not None
        return len(self._levels_np)

    @property
    def min_dim(self) -> int:
        return self._min_dim

    @property
    def memory_bytes(self) -> int:
        if self._native_pyr is not None:
            return int(self._native_pyr.memory_bytes)
        assert self._levels_np is not None
        return int(sum(lvl.nbytes for lvl in self._levels_np))

    def level_shape(self, level: int) -> tuple[int, int]:
        """Return ``(height, width)`` of mipmap level ``level``."""
        if self._native_pyr is not None:
            h, w = self._native_pyr.level_shape(int(level))
            return (int(h), int(w))
        assert self._levels_np is not None
        if level < 0 or level >= len(self._levels_np):
            raise IndexError(f"Level index {level} out of range [0, {len(self._levels_np)})")
        lvl = self._levels_np[level]
        return (int(lvl.shape[0]), int(lvl.shape[1]))

    def level_bgra(self, level: int) -> NDArray[np.uint8]:
        """Return a contiguous ``(height, width, 4)`` BGRA32 copy of ``level``."""
        if self._native_pyr is not None:
            return cast(NDArray[np.uint8], np.asarray(self._native_pyr.level_bgra(int(level)), dtype=np.uint8))
        assert self._levels_np is not None
        if level < 0 or level >= len(self._levels_np):
            raise IndexError(f"Level index {level} out of range [0, {len(self._levels_np)})")
        return self._levels_np[level].copy()

    def select_level(self, zoom: float) -> int:
        """Select the optimal mipmap level for ``zoom`` (screen pixels per image pixel)."""
        if self._native_pyr is not None:
            return int(self._native_pyr.select_level(float(zoom)))
        if self.num_levels <= 1 or zoom >= 1.0 or not (zoom > 0.0):
            return 0
        return max(0, min(self.num_levels - 1, int(math.floor(math.log2(1.0 / zoom)))))

    def update_dirty_rect(
        self,
        source: np.ndarray,
        rect: DirtyRect,
        *,
        pixel_format: PixelFormat = "bgr",
        num_threads: int = 0,
    ) -> DirtyRect:
        """Incrementally update ``[x0, y0, x1, y1)`` in level 0 and propagate upward."""
        fmt = _normalize_format(pixel_format)
        arr = _validate_source_array(source, fmt)
        if arr.shape[1] != self.width or arr.shape[0] != self.height:
            raise ValueError(
                f"Dirty rect source shape {(arr.shape[0], arr.shape[1])} does not match "
                f"pyramid {(self.height, self.width)}"
            )
        x0, y0, x1, y1 = int(rect[0]), int(rect[1]), int(rect[2]), int(rect[3])
        if self._native_pyr is not None:
            rx0, ry0, rx1, ry1 = self._native_pyr.update_dirty_rect(
                _ensure_row_contiguous(arr), x0, y0, x1, y1, pixel_format=fmt, num_threads=int(num_threads)
            )
            return (int(rx0), int(ry0), int(rx1), int(ry1))

        assert self._levels_np is not None
        cx0, cy0 = max(0, min(self.width, x0)), max(0, min(self.height, y0))
        cx1, cy1 = max(0, min(self.width, x1)), max(0, min(self.height, y1))
        if cx0 >= cx1 or cy0 >= cy1:
            return (0, 0, 0, 0)
        self._levels_np[0][cy0:cy1, cx0:cx1] = _convert_patch_to_bgra_np(arr[cy0:cy1, cx0:cx1], fmt)
        cur: DirtyRect = (cx0, cy0, cx1, cy1)
        for idx in range(len(self._levels_np) - 1):
            cur = _downsample_region_np(self._levels_np[idx], self._levels_np[idx + 1], *cur)
            if cur[0] >= cur[2] or cur[1] >= cur[3]:
                break
        return (cx0, cy0, cx1, cy1)

    def render_viewport(
        self,
        out_bgra: NDArray[np.uint8] | None = None,
        *,
        viewport_size: tuple[int, int] | None = None,
        src_x: float = 0.0,
        src_y: float = 0.0,
        zoom: float = 1.0,
        interp: InterpMode = "auto",
        bg_bgra: BgraColor = _DEFAULT_BG,
        num_threads: int = 0,
    ) -> NDArray[np.uint8]:
        """Render visible viewport pixels into ``out_bgra`` (or allocate ``viewport_size``)."""
        if out_bgra is None:
            if viewport_size is None:
                raise ValueError("Provide either out_bgra or viewport_size=(vw, vh)")
            vw, vh = int(viewport_size[0]), int(viewport_size[1])
            if vw < 0 or vh < 0:
                raise ValueError("viewport_size dimensions must be non-negative")
            out_bgra = np.empty((vh, vw, 4), dtype=np.uint8)
        return render_viewport_bgra(
            self, out_bgra, src_x=src_x, src_y=src_y, zoom=zoom,
            interp=interp, bg_bgra=bg_bgra, num_threads=num_threads,
        )


def _validate_out_bgra(out_bgra: np.ndarray) -> NDArray[np.uint8]:
    if not isinstance(out_bgra, np.ndarray) or out_bgra.dtype != np.uint8:
        raise ValueError("out_bgra must be a writable uint8 NumPy array")
    if out_bgra.ndim != 3 or out_bgra.shape[2] != 4:
        raise ValueError("out_bgra must have shape (vh, vw, 4)")
    if not out_bgra.flags.writeable:
        raise ValueError("out_bgra must be writable")
    return out_bgra


def render_viewport_bgra(
    pyramid: DisplayPyramid,
    out_bgra: NDArray[np.uint8],
    *,
    src_x: float = 0.0,
    src_y: float = 0.0,
    zoom: float = 1.0,
    interp: InterpMode = "auto",
    bg_bgra: BgraColor = _DEFAULT_BG,
    num_threads: int = 0,
) -> NDArray[np.uint8]:
    """Render visible viewport pixels from ``pyramid`` directly into ``out_bgra``."""
    dst = _validate_out_bgra(out_bgra)
    interp_norm, bg = _normalize_interp(interp), _clamp_bgra(bg_bgra)
    if not (math.isfinite(zoom) and zoom > 0.0 and math.isfinite(src_x) and math.isfinite(src_y)):
        raise ValueError("zoom must be finite > 0 and src_x/src_y must be finite")
    vh, vw = dst.shape[:2]
    if vw == 0 or vh == 0:
        return dst
    if pyramid._native_pyr is not None and _ensure_row_contiguous(dst) is dst:
        pyramid._native_pyr.render_viewport_bgra(
            dst, src_x=float(src_x), src_y=float(src_y), zoom=float(zoom),
            interp=interp_norm, bg_bgra=bg, num_threads=int(num_threads),
        )
        return dst
    _render_region_np(pyramid, dst, 0, 0, vw, vh, float(src_x), float(src_y), float(zoom), interp_norm, bg)
    return dst


def render_wipe_viewport_bgra(
    pyramid_a: DisplayPyramid,
    pyramid_b: DisplayPyramid,
    out_bgra: NDArray[np.uint8],
    *,
    src_x: float = 0.0,
    src_y: float = 0.0,
    zoom: float = 1.0,
    split_pos: float = 0.5,
    orientation: WipeOrientation = "vertical",
    peek: WipePeekSide = "none",
    divider_thickness: int = 0,
    divider_bgra: BgraColor = _DEFAULT_DIVIDER,
    interp: InterpMode = "auto",
    bg_bgra: BgraColor = _DEFAULT_BG,
    num_threads: int = 0,
) -> NDArray[np.uint8]:
    """Composite ``pyramid_a`` and ``pyramid_b`` across a split line in one pass."""
    dst = _validate_out_bgra(out_bgra)
    interp_norm = _normalize_interp(interp)
    orient_norm, peek_norm = _normalize_orientation(orientation), _normalize_peek(peek)
    bg, div = _clamp_bgra(bg_bgra), _clamp_bgra(divider_bgra)
    if not (
        math.isfinite(zoom) and zoom > 0.0 and math.isfinite(src_x)
        and math.isfinite(src_y) and math.isfinite(split_pos)
    ):
        raise ValueError("Viewport and wipe coordinates must be finite with zoom > 0")
    vh, vw = dst.shape[:2]
    if vw == 0 or vh == 0:
        return dst

    mod = _native.load_native()
    if (
        mod is not None
        and hasattr(mod, "of_canvas_render_wipe_viewport_bgra")
        and pyramid_a._native_pyr is not None
        and pyramid_b._native_pyr is not None
        and _ensure_row_contiguous(dst) is dst
    ):
        mod.of_canvas_render_wipe_viewport_bgra(
            pyramid_a._native_pyr, pyramid_b._native_pyr, dst,
            src_x=float(src_x), src_y=float(src_y), zoom=float(zoom),
            split_pos=float(split_pos), orientation=orient_norm, peek=peek_norm,
            divider_thickness=int(divider_thickness), divider_bgra=div,
            interp=interp_norm, bg_bgra=bg, num_threads=int(num_threads),
        )
        return dst

    if peek_norm == "a":
        return render_viewport_bgra(
            pyramid_a, dst, src_x=src_x, src_y=src_y, zoom=zoom, interp=interp, bg_bgra=bg, num_threads=num_threads
        )
    if peek_norm == "b":
        return render_viewport_bgra(
            pyramid_b, dst, src_x=src_x, src_y=src_y, zoom=zoom, interp=interp, bg_bgra=bg, num_threads=num_threads
        )

    clamped, thickness = max(0.0, min(1.0, float(split_pos))), max(0, int(divider_thickness))
    if orient_norm == "vertical":
        split_x = max(0, min(vw, int(math.floor(clamped * vw + 0.5))))
        d0 = max(0, min(vw, split_x - thickness // 2)) if thickness > 0 else split_x
        d1 = max(0, min(vw, d0 + thickness)) if thickness > 0 else split_x
        _render_region_np(pyramid_a, dst, 0, 0, min(split_x, d0), vh, float(src_x), float(src_y), float(zoom), interp_norm, bg)
        if d1 > d0:
            dst[:, d0:d1] = div
        _render_region_np(pyramid_b, dst, max(split_x, d1), 0, vw, vh, float(src_x), float(src_y), float(zoom), interp_norm, bg)
    else:
        split_y = max(0, min(vh, int(math.floor(clamped * vh + 0.5))))
        d0 = max(0, min(vh, split_y - thickness // 2)) if thickness > 0 else split_y
        d1 = max(0, min(vh, d0 + thickness)) if thickness > 0 else split_y
        _render_region_np(pyramid_a, dst, 0, 0, vw, min(split_y, d0), float(src_x), float(src_y), float(zoom), interp_norm, bg)
        if d1 > d0:
            dst[d0:d1, :] = div
        _render_region_np(pyramid_b, dst, 0, max(split_y, d1), vw, vh, float(src_x), float(src_y), float(zoom), interp_norm, bg)
    return dst


def composite_brush_dab(
    canvas: np.ndarray,
    source: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    *,
    hardness: float = 0.5,
    opacity: float = 1.0,
    mask: np.ndarray | None = None,
    offset: tuple[int, int] = (0, 0),
    num_threads: int = 0,
    use_native: bool = True,
) -> DirtyRect:
    """Composite a circular soft/hard brush dab from ``source`` onto ``canvas`` in place.

    Returns the tight modified dirty rect ``(x0, y0, x1, y1)`` ready to feed directly into
    :meth:`DisplayPyramid.update_dirty_rect`.
    """
    if not isinstance(canvas, np.ndarray) or not canvas.flags.writeable:
        raise ValueError("canvas must be a writable NumPy array")
    src = np.asarray(source)
    if canvas.dtype not in (np.uint8, np.uint16) or src.dtype != canvas.dtype:
        raise ValueError("canvas and source must share dtype uint8 or uint16")
    if canvas.shape != src.shape or canvas.ndim not in (2, 3):
        raise ValueError("canvas and source must have matching 2D or 3D shapes")
    if canvas.ndim == 3 and canvas.shape[2] not in (1, 3, 4):
        raise ValueError("Brush dab supports 1, 3, or 4 channels")
    h, w = canvas.shape[:2]
    if h == 0 or w == 0:
        return (0, 0, 0, 0)
    if not all(math.isfinite(v) for v in (cx, cy, radius, hardness, opacity)):
        raise ValueError("Brush dab parameters must be finite")

    mask_arr: np.ndarray | None = None
    if mask is not None:
        mask_arr = np.asarray(mask)
        if mask_arr.ndim != 2 or mask_arr.shape != (h, w):
            raise ValueError(f"mask must have shape {(h, w)}, got {mask_arr.shape}")
        if mask_arr.dtype not in (np.float32, np.uint8, np.bool_):
            raise ValueError(f"mask dtype must be float32, uint8, or bool, got {mask_arr.dtype}")

    ox, oy = int(offset[0]), int(offset[1])
    mod = _native.load_native() if use_native else None
    if mod is not None and hasattr(mod, "of_canvas_composite_brush_dab") and _ensure_row_contiguous(canvas) is canvas:
        rx0, ry0, rx1, ry1 = mod.of_canvas_composite_brush_dab(
            canvas, _ensure_row_contiguous(src), float(cx), float(cy), float(radius),
            hardness=float(hardness), opacity=float(opacity),
            mask=_ensure_row_contiguous(mask_arr) if mask_arr is not None else None,
            offset_x=ox, offset_y=oy, num_threads=int(num_threads),
        )
        return (int(rx0), int(ry0), int(rx1), int(ry1))

    op = max(0.0, min(1.0, float(opacity)))
    if radius <= 0.0 or op <= 0.0:
        return (0, 0, 0, 0)
    hard = max(0.0, min(1.0, float(hardness)))
    x0 = max(0, min(w, int(math.floor(cx - radius))), -ox)
    y0 = max(0, min(h, int(math.floor(cy - radius))), -oy)
    x1 = max(0, min(w, int(math.ceil(cx + radius)) + 1, w - ox))
    y1 = max(0, min(h, int(math.ceil(cy + radius)) + 1, h - oy))
    if x0 >= x1 or y0 >= y1:
        return (0, 0, 0, 0)

    xs = np.arange(x0, x1, dtype=np.float64) - float(cx)
    ys = np.arange(y0, y1, dtype=np.float64) - float(cy)
    dist2 = ys[:, None] * ys[:, None] + xs[None, :] * xs[None, :]
    inside = dist2 <= (float(radius) * float(radius))
    if not inside.any():
        return (0, 0, 0, 0)

    if hard >= 1.0 - 1e-12:
        falloff = inside.astype(np.float32)
    else:
        t = np.clip((np.sqrt(np.where(inside, dist2, 0.0)) / float(radius) - hard) / (1.0 - hard), 0.0, 1.0)
        falloff = np.where(inside, 0.5 * (1.0 + np.cos(np.pi * t)), 0.0).astype(np.float32)

    alpha = falloff * np.float32(op)
    if mask_arr is not None:
        msub = mask_arr[y0:y1, x0:x1]
        if msub.dtype == np.float32:
            mval = np.clip(msub, 0.0, 1.0)
        elif msub.dtype == np.uint8:
            mval = msub.astype(np.float32) * np.float32(1.0 / 255.0)
        else:
            mval = msub.astype(np.float32)
        alpha = alpha * mval

    active = alpha > 0.0
    if not active.any():
        return (0, 0, 0, 0)

    ay, ax = np.nonzero(active)
    ry0, ry1, rx0, rx1 = int(ay.min()), int(ay.max()) + 1, int(ax.min()), int(ax.max()) + 1
    ty0, ty1, tx0, tx1 = y0 + ry0, y0 + ry1, x0 + rx0, x0 + rx1
    a_exp = alpha[ry0:ry1, rx0:rx1][..., None] if canvas.ndim == 3 else alpha[ry0:ry1, rx0:rx1]
    dst_sub, src_sub = canvas[ty0:ty1, tx0:tx1], src[ty0 + oy : ty1 + oy, tx0 + ox : tx1 + ox]
    max_val = np.float32(65535.0 if canvas.dtype == np.uint16 else 255.0)
    blended = np.clip(dst_sub.astype(np.float32) + a_exp * (src_sub.astype(np.float32) - dst_sub.astype(np.float32)), np.float32(0.0), max_val)
    out_patch = np.where(a_exp >= np.float32(1.0), src_sub, (blended + np.float32(0.5)).astype(canvas.dtype))
    np.copyto(dst_sub, out_patch, where=a_exp > np.float32(0.0))
    return (tx0, ty0, tx1, ty1)


__all__ = [
    "BgraColor", "DirtyRect", "DisplayPyramid", "InterpMode", "PixelFormat",
    "WipeOrientation", "WipePeekSide", "composite_brush_dab",
    "native_canvas_available", "render_viewport_bgra", "render_wipe_viewport_bgra",
]
