"""Pseudo-color LUTs for depth/index maps (256x3 uint8 BGR)."""
import colorsys
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np

_BUILTIN_CV = (
    ("turbo", "COLORMAP_TURBO"), ("parula", "COLORMAP_PARULA"), ("viridis", "COLORMAP_VIRIDIS"),
    ("plasma", "COLORMAP_PLASMA"), ("inferno", "COLORMAP_INFERNO"), ("magma", "COLORMAP_MAGMA"),
    ("cividis", "COLORMAP_CIVIDIS"), ("jet", "COLORMAP_JET"), ("rainbow", "COLORMAP_RAINBOW"),
    ("hot", "COLORMAP_HOT"), ("cool", "COLORMAP_COOL"), ("bone", "COLORMAP_BONE"),
    ("spring", "COLORMAP_SPRING"), ("summer", "COLORMAP_SUMMER"), ("autumn", "COLORMAP_AUTUMN"),
)
_LUT_CACHE: Dict[str, np.ndarray] = {}


def build_lut_from_stops(stops: Sequence[Tuple[float, str]]) -> np.ndarray:
    """Interpolate color stops [(pos 0-1, '#RRGGBB'), ...] into a 256 LUT."""
    pts = []
    for pos, color in stops:
        h = color.lstrip("#").strip()
        if len(h) != 6:
            raise ValueError(f"Bad hex color: {color!r}")
        r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
        pts.append((max(0.0, min(1.0, float(pos))), (b, g, r)))
    pts.sort()
    if not pts:
        raise ValueError("At least one color stop is required")
    if len(pts) == 1:
        return np.tile(np.array(pts[0][1], np.uint8), (256, 1))
    lut = np.zeros((256, 3), np.uint8)
    xs = np.array([p for p, _ in pts])
    t = np.linspace(0, 1, 256)
    for ch in range(3):
        lut[:, ch] = np.interp(t, xs, np.array([c[ch] for _, c in pts], np.float64)).round()
    return lut


def get_lut(colormap_id: str, custom_stops: Sequence[Tuple[float, str]] = None) -> np.ndarray:
    """256x3 uint8 BGR LUT by id ('viridis', 'jet_r', 'gray', 'gray_r', 'custom:<name>')."""
    if colormap_id in _LUT_CACHE:
        return _LUT_CACHE[colormap_id]
    if colormap_id in ("gray", "gray_r"):
        ramp = np.arange(256, dtype=np.uint8)
        lut = np.tile((255 - ramp if colormap_id == "gray_r" else ramp)[:, None], (1, 3))
    elif colormap_id.startswith("custom:"):
        if not custom_stops:
            raise ValueError(f"{colormap_id} requires color stops")
        return build_lut_from_stops(custom_stops)
    else:
        rev = colormap_id.endswith("_r")
        attr = dict(_BUILTIN_CV).get(colormap_id[:-2] if rev else colormap_id)
        if attr is None or not hasattr(cv2, attr):
            raise ValueError(f"Unknown colormap: {colormap_id}")
        ramp = np.arange(256, dtype=np.uint8).reshape(1, 256)
        lut = cv2.applyColorMap(ramp, getattr(cv2, attr)).reshape(256, 3)
        if rev:
            lut = lut[::-1].copy()
    _LUT_CACHE[colormap_id] = lut
    return lut


def builtin_choices() -> List[Tuple[str, bool]]:
    """(id, reversed-available) for every colormap this cv2 supports."""
    return [(cid, True) for cid, attr in _BUILTIN_CV if hasattr(cv2, attr)]


def colorize(
    index01: np.ndarray, colormap_id: str, invert: bool = False, gamma: float = 1.0,
    custom_stops: Sequence[Tuple[float, str]] = None,
) -> np.ndarray:
    """Map a float [0,1] index image to a uint8 BGR pseudo-color image."""
    lut = get_lut(colormap_id, custom_stops)
    valid = np.isfinite(index01)
    x = np.clip(np.where(valid, index01, 0).astype(np.float32), 0.0, 1.0)
    if invert:
        x = 1.0 - x
    if abs(gamma - 1.0) > 1e-6:
        x = np.power(x, max(0.05, gamma))
    colored = lut[np.clip(x * 255.0, 0, 255).astype(np.uint8)]
    colored[~valid] = (96, 96, 96)
    return colored


def lut_preview_bgr(lut: np.ndarray, width: int = 64, height: int = 12) -> np.ndarray:
    """Render a LUT as a small horizontal gradient strip (for combo icons)."""
    return lut[np.repeat(np.linspace(0, 255, width, dtype=np.uint8)[None, :], height, 0)]


def default_stops() -> List[Tuple[float, str]]:
    """Sensible default for a user's first custom scheme (blue->green->red)."""
    return [(0.0, "#0000D0"), (0.5, "#20C020"), (1.0, "#D00000")]


def hsv_variant_stops(n: int = 5) -> List[Tuple[float, str]]:
    """n evenly spaced HSV hues as stops — 'rainbow' style custom scheme."""
    denom = max(1, n - 1)
    stops = []
    for i in range(n):
        r, g, b = colorsys.hsv_to_rgb(i / denom, 0.85, 0.95)
        stops.append((i / denom, f"#{round(r * 255):02X}{round(g * 255):02X}{round(b * 255):02X}"))
    return stops
