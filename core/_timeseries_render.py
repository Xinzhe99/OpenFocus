"""Annotation, compositing, and per-timepoint rendering for Time-Series Comparison."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field, replace
import math
import os
import threading
from typing import Callable, Optional, Sequence

import cv2
import numpy as np

from core._timeseries_scan import (
    ALIGN_MODES, CORNERS, DEFAULT_LABEL_TEXT, KIND_VIDEO,
    LAYER_MODES, LAYOUTS, WIPE_MOTIONS, WIPE_PERIOD_MAX, WIPE_PERIOD_MIN,
    MatchedPair, VideoReaderPool, _check, common_panel_size, decode_still,
    fit_panel, read_raw_layer, resolve_layer, resolve_timepoint_meta, scaled_size,
)
from utils.logging_setup import get_logger

logger = get_logger(__name__)

# Native annotations (scale bar, label, badges) synchronized on both panels
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LabelStyle:
    enabled: bool = True
    text: str = DEFAULT_LABEL_TEXT
    position: str = "top-left"
    size_percent: float = 4.0
    font_family: str = ""
    font_color: tuple[int, int, int] = (255, 255, 255)
    bg_color: tuple[int, int, int] = (0, 0, 0)
    transparent_bg: bool = False


@dataclass(frozen=True)
class BadgeStyle:
    enabled: bool = True
    raw_text: str = "Raw single layer ({layer}/{layers})"
    fused_text: str = "Full depth-of-field fusion"
    position: str = "auto"
    size_percent: Optional[float] = None


@dataclass(frozen=True)
class AnnotationSettings:
    scale_bar: Optional[dict] = None
    label: LabelStyle = field(default_factory=LabelStyle)
    badges: BadgeStyle = field(default_factory=BadgeStyle)
    timestamp_source: str = "auto"
    watermark: Optional[dict] = None


@dataclass(frozen=True)
class TimepointInfo:
    number: int
    total: int
    layer: int
    layers: int
    meta: dict = field(default_factory=dict)


def expand_text(template: str, info: TimepointInfo) -> str:
    """Expand ``{layer}``/``{layers}`` plus native EXIF/filename/render macros."""
    from core.exif_macros import expand_exif_macros
    text = str(template or "").replace("{layer}", str(info.layer)).replace("{layers}", str(info.layers))
    return expand_exif_macros(text, info.meta, value=info.number).strip()


def _intersects(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


class PanelAnnotator:
    """Burn the identical native scale bar, label and corner badge onto equal-size panels.

    Geometry (scale-bar layout, margins, font sizes) is computed once per run and
    every burn touches only small regions of interest, so per-frame cost stays
    independent of the panel resolution.
    """

    def __init__(self, width: int, height: int, settings: AnnotationSettings, *, px_scale: float = 1.0) -> None:
        self.width, self.height, self.settings = int(width), int(height), settings
        cfg = settings.scale_bar
        px_um = float(cfg.get("px_um") or 0.0) if cfg else 0.0
        if cfg and px_um > 0:
            scale_cfg = dict(cfg, px_um=px_um * float(px_scale))
            raw_fs = float(cfg.get("font_size") or 0.0)
            if raw_fs > 0 and px_scale > 0:
                scale_cfg["font_size"] = max(6.0, raw_fs / float(px_scale))
            self.scale_cfg = scale_cfg
        else:
            self.scale_cfg = None
        self.scale_bar_too_small = False
        self._bar_bounds: Optional[tuple[int, int, int, int]] = None
        self._bar_mean_rect: Optional[tuple[int, int, int, int]] = None
        self._bar_overlays: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._cache_lock = threading.Lock()
        self._font_cache: dict[tuple[int, str, frozenset], object] = {}
        self._patch_cache: OrderedDict[tuple, tuple] = OrderedDict()
        self._margin = min(max(10, int(round(min(self.height, self.width) * 0.02))), max(1, self.height // 4), max(1, self.width // 4))
        self._label_px = max(8, int(round(self.height * float(settings.label.size_percent) / 100.0)))
        badge_pct = settings.label.size_percent if settings.badges.size_percent is None else settings.badges.size_percent
        self._badge_px = max(8, int(round(self.height * float(badge_pct) / 100.0)))
        if self.scale_cfg:
            self._plan_scale_bar()

    def _render_scale_overlay(self, color_name: str, roi_w: int, roi_h: int, origin: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        from utils import scalebar
        cfg = dict(self.scale_cfg, color=color_name)
        black = np.zeros((roi_h, roi_w, 3), dtype=np.uint8)
        white = np.full((roi_h, roi_w, 3), 255, dtype=np.uint8)
        on_black = scalebar.burn(black, cfg, canvas_size=(self.width, self.height), origin=origin)
        on_white = scalebar.burn(white, cfg, canvas_size=(self.width, self.height), origin=origin)
        inv_alpha = np.clip(on_white.astype(np.int16) - on_black.astype(np.int16), 0, 255).astype(np.uint16)
        return np.ascontiguousarray(on_black), np.ascontiguousarray(inv_alpha)

    def _plan_scale_bar(self) -> None:
        from utils import scalebar
        cfg = self.scale_cfg
        probe = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        _drawn, info = scalebar.draw_scale_bar_ex(
            probe, cfg["px_um"], cfg.get("position", "bottom-right"), cfg.get("color", "auto"),
            font_family=cfg.get("font_family"), font_size=cfg.get("font_size", 0.0), font_bold=cfg.get("font_bold", False),
            text_align=cfg.get("text_align", "auto"), custom_x=cfg.get("custom_x"), custom_y=cfg.get("custom_y"),
        )
        bounds = info.get("bounds")
        if info.get("too_small") or bounds is None:
            self.scale_bar_too_small = True
            self.scale_cfg = None
            return
        x0, y0, x1, y1 = (int(math.floor(bounds[0])) - 2, int(math.floor(bounds[1])) - 2,
                          int(math.ceil(bounds[2])) + 2, int(math.ceil(bounds[3])) + 2)
        self._bar_bounds = (max(0, x0), max(0, y0), min(self.width, x1), min(self.height, y1))
        bx0, by0, bx1, by1 = self._bar_bounds
        bar_rect = info.get("bar_rect")
        if bar_rect is not None:
            rx, ry, rw, rh = bar_rect
            m = self._margin
            self._bar_mean_rect = (
                max(0, int(round(rx - m))), max(0, int(round(ry - m))),
                min(self.width, int(round(rx + rw + m))), min(self.height, int(round(ry + rh + m))),
            )
        color = cfg.get("color", "auto")
        variants = ("white", "black") if color == "auto" else (color if color in ("white", "black") else "white",)
        for variant in variants:
            self._bar_overlays[variant] = self._render_scale_overlay(variant, bx1 - bx0, by1 - by0, (bx0, by0))

    def _burn_scale_bar(self, panel: np.ndarray) -> None:
        x0, y0, x1, y1 = self._bar_bounds
        color = self.scale_cfg.get("color", "auto")
        if color == "auto":
            mx0, my0, mx1, my1 = self._bar_mean_rect or self._bar_bounds
            mean = float(panel[my0:my1, mx0:mx1].mean()) if mx1 > mx0 and my1 > my0 else 128.0
            variant = "white" if mean < 128.0 else "black"
        else:
            variant = "black" if color == "black" else "white"
        premul, inv_alpha = self._bar_overlays[variant]
        roi = panel[y0:y1, x0:x1]
        fn = _native_timeseries_blend_patch()
        if fn is not None:
            try:
                if fn(roi, premul, inv_alpha, True) == 0:
                    return
            except (RuntimeError, ValueError, TypeError) as exc:
                logger.debug("Native timeseries scale-bar blend fallback: %s", exc)
        roi[:] = premul + ((roi.astype(np.uint16) * inv_alpha + 127) // 255).astype(np.uint8)

    def _get_font(self, font_px: int, family: str, text: str):
        key = (int(font_px), family or "", frozenset(text))
        with self._cache_lock:
            if key in self._font_cache:
                return self._font_cache[key]
        from utils.fonts import covers_text, load_font_for_text
        font, _family, _sub = load_font_for_text(font_px, family, text)
        if font is not None and not covers_text(font, text):
            font = None
        with self._cache_lock:
            self._font_cache[key] = font
        return font

    def _text_box(self, text: str, font_px: int, family: str, corner: str, pad: int,
                  occupied: Sequence[tuple[int, int, int, int]], push: bool) -> Optional[tuple[int, int, int, int, int, int]]:
        font = self._get_font(font_px, family, text)
        if font is None:
            return None
        left, top, right, bottom = font.getbbox(text)
        tw, th = max(1, right - left), max(1, bottom - top)
        m = self._margin
        x = m + pad if corner.endswith("left") else self.width - m - pad - tw
        y = m + pad + th if corner.startswith("top") else self.height - m - pad
        box = (x - pad, y - th - pad, x + tw + pad, y + pad)
        if push:
            step = th + 2 * pad + max(2, m // 2)
            for _ in range(8):
                hit = next((o for o in occupied if _intersects(box, o)), None)
                if hit is None:
                    break
                dy = (hit[3] - box[1] + max(2, m // 2)) if corner.startswith("top") else (hit[1] - box[3] - max(2, m // 2))
                dy = dy if dy else (step if corner.startswith("top") else -step)
                y += dy
                box = (box[0], box[1] + dy, box[2], box[3] + dy)
        if box[0] < 0 or box[1] < 0 or box[2] > self.width or box[3] > self.height:
            return None
        return (x, y, *box)

    def _draw_text(self, panel: np.ndarray, text: str, font_px: int, placed, style_bg, style_fg,
                   family: str, transparent: bool) -> None:
        font = self._get_font(font_px, family, text)
        if font is None:
            return
        x, y, bx0, by0, bx1, by1 = placed
        rx0, ry0, rx1, ry1 = max(0, bx0), max(0, by0), min(self.width, bx1 + 1), min(self.height, by1 + 1)
        left, top, right, bottom = font.getbbox(text)
        tw, th = max(1, right - left), max(1, bottom - top)
        inner_pad = 0 if transparent else max(3, font_px // 10)
        ix0 = max(rx0, x - inner_pad)
        iy0 = max(ry0, y - th - inner_pad)
        ix1 = min(rx1, x + tw + inner_pad)
        iy1 = min(ry1, y + inner_pad)
        if ix0 >= ix1 or iy0 >= iy1:
            return
        pw, ph = ix1 - ix0, iy1 - iy0
        ox, oy = x - ix0 - left, (y - th) - iy0 - top
        fg = tuple(max(0, min(255, int(round(float(c))))) for c in style_fg[:3])
        bg = tuple(max(0, min(255, int(round(float(c))))) for c in style_bg[:3])
        cache_key = (text, font_px, family or "", fg, bg, bool(transparent), pw, ph, ox, oy)
        with self._cache_lock:
            cached = self._patch_cache.get(cache_key)
            if cached is not None:
                self._patch_cache.move_to_end(cache_key)
        if cached is None:
            from PIL import Image, ImageDraw
            mask = Image.new("L", (pw, ph), 0)
            ImageDraw.Draw(mask).text((ox, oy), text, font=font, fill=255)
            alpha_u8 = np.asarray(mask, dtype=np.uint8)
            if not alpha_u8.any():
                return
            a16 = alpha_u8[:, :, None].astype(np.uint16)
            fg16 = np.asarray(fg, dtype=np.uint16).reshape(1, 1, 3)
            if transparent:
                cached = (np.ascontiguousarray((fg16 * a16).astype(np.uint16)),
                          np.ascontiguousarray((255 - a16).astype(np.uint16)))
            else:
                bg16 = np.asarray(bg, dtype=np.uint16).reshape(1, 1, 3)
                patch = np.ascontiguousarray(((fg16 * a16 + bg16 * (255 - a16) + 127) // 255).astype(np.uint8))
                cached = (patch,)
            with self._cache_lock:
                self._patch_cache[cache_key] = cached
                if len(self._patch_cache) > 64:
                    self._patch_cache.popitem(last=False)
        roi = panel[iy0:iy1, ix0:ix1]
        if transparent:
            fg_mul, inv_a = cached
            fn = _native_timeseries_blend_patch()
            if fn is not None:
                try:
                    if fn(roi, fg_mul, inv_a, False) == 0:
                        return
                except (RuntimeError, ValueError, TypeError) as exc:
                    logger.debug("Native timeseries text blend fallback: %s", exc)
            roi[:] = ((fg_mul + roi.astype(np.uint16) * inv_a + 127) // 255).astype(np.uint8)
        else:
            roi[:] = cached[0]

    def badge_corner_order(self, side: str, wipe: bool, *, swap_sides: bool = False) -> tuple[str, ...]:
        pos = self.settings.badges.position
        if pos in CORNERS:
            return (pos,)
        if wipe:
            is_left = (side == "fused") if swap_sides else (side == "raw")
            return ("top-left", "bottom-left") if is_left else ("top-right", "bottom-right")
        return ("top-right", "top-left", "bottom-right", "bottom-left")

    def burn(self, panel: np.ndarray, side: str, info: TimepointInfo, *, wipe: bool = False,
             swap_sides: bool = False) -> np.ndarray:
        """Annotate ``panel`` in place (``side`` is ``"raw"`` or ``"fused"``) and return it."""
        if not panel.flags.writeable or not panel.flags.c_contiguous:
            panel = np.ascontiguousarray(panel).copy()
        occupied: list[tuple[int, int, int, int]] = []
        if self.scale_cfg and self._bar_bounds is not None:
            self._burn_scale_bar(panel)
            occupied.append(self._bar_bounds)
        if self.settings.watermark:
            from utils import watermark
            try:
                drawn = watermark.burn(panel, self.settings.watermark, exif_meta=info.meta, value=info.number)
                if drawn is not panel:
                    panel[...] = drawn
            except watermark.WatermarkError as exc:
                logger.debug("Watermark skipped on time-series panel: %s", exc)
        label = self.settings.label
        if label.enabled and (text := expand_text(label.text, info)):
            pad = 0 if label.transparent_bg else max(3, self._label_px // 10)
            placed = self._text_box(text, self._label_px, label.font_family, label.position, pad, occupied, True)
            if placed is not None:
                self._draw_text(panel, text, self._label_px, placed, label.bg_color, label.font_color,
                                label.font_family, label.transparent_bg)
                occupied.append(placed[2:])
        badges = self.settings.badges
        template = badges.raw_text if side == "raw" else badges.fused_text
        if badges.enabled and (text := expand_text(template, info)):
            pad = 0 if label.transparent_bg else max(3, self._badge_px // 3)
            order = self.badge_corner_order(side, wipe, swap_sides=swap_sides)
            placed = next((p for corner in order
                           if (p := self._text_box(text, self._badge_px, label.font_family, corner, pad, (), False)) is not None
                           and not any(_intersects(p[2:], o) for o in occupied)), None)
            if placed is None:
                placed = self._text_box(text, self._badge_px, label.font_family, order[0], pad, occupied, True)
            if placed is not None:
                self._draw_text(panel, text, self._badge_px, placed, label.bg_color, label.font_color,
                                label.font_family, label.transparent_bg)
        return panel


# ---------------------------------------------------------------------------
# Layout composition
# ---------------------------------------------------------------------------

def divider_width(panel_w: int, panel_h: int) -> int:
    return max(4, int(round(min(panel_w, panel_h) / 180.0)) // 2 * 2)


def composite_size(layout: str, panel_w: int, panel_h: int) -> tuple[int, int]:
    gap = divider_width(panel_w, panel_h)
    if layout == "side_by_side":
        return 2 * panel_w + gap, panel_h
    if layout == "top_bottom":
        return panel_w, 2 * panel_h + gap
    return panel_w, panel_h


def even_size(width: int, height: int) -> tuple[int, int]:
    return width + (width & 1), height + (height & 1)


def _fill_divider(region: np.ndarray, vertical: bool) -> None:
    region[...] = 28
    size = region.shape[1] if vertical else region.shape[0]
    core = max(2, size // 2)
    start = (size - core) // 2
    if vertical:
        region[:, start:start + core] = 235
    else:
        region[start:start + core, :] = 235


def ease_in_out(u: float) -> float:
    return 0.5 - 0.5 * math.cos(math.pi * min(1.0, max(0.0, u)))


def wipe_position(frame_index: int, fps: float, period: float, motion: str, fixed: float = 0.5) -> float:
    """Divider position (0..1 of the width) for one output frame of the wipe sweep."""
    if motion == "fixed":
        return min(1.0, max(0.0, float(fixed)))
    period = min(WIPE_PERIOD_MAX, max(WIPE_PERIOD_MIN, float(period)))
    phase = ((frame_index / max(0.5, float(fps))) % period) / period
    if motion == "left_to_right":
        return ease_in_out(phase)
    if motion == "right_to_left":
        return 1.0 - ease_in_out(phase)
    return ease_in_out(2.0 * phase if phase < 0.5 else 2.0 - 2.0 * phase)


_LAYOUT_IDS = {
    "side_by_side": 0,
    "top_bottom": 1,
    "wipe": 2,
    "raw_only": 3,
    "fused_only": 4,
}


def _native_timeseries_compose():
    try:
        from core._native import load_native
        mod = load_native()
        return None if mod is None else getattr(mod, "of_timeseries_compose", None)
    except (ImportError, OSError, RuntimeError, AttributeError, ValueError, TypeError):
        return None


def _native_timeseries_blend_patch():
    try:
        from core._native import load_native
        mod = load_native()
        return None if mod is None else getattr(mod, "of_timeseries_blend_patch_u8", None)
    except (ImportError, OSError, RuntimeError, AttributeError, ValueError, TypeError):
        return None


def _is_bgr_u8_contig(arr: Optional[np.ndarray], ph: int, pw: int) -> bool:
    return (
        isinstance(arr, np.ndarray)
        and arr.dtype == np.uint8
        and arr.ndim == 3
        and arr.shape == (ph, pw, 3)
        and arr.flags.c_contiguous
    )


def compose(layout: str, raw: Optional[np.ndarray], fused: Optional[np.ndarray], *, split: float = 0.5,
            swap_sides: bool = False, out: Optional[np.ndarray] = None) -> np.ndarray:
    """Compose two equal-size annotated panels into one even-dimension video frame."""
    first, second = (fused, raw) if swap_sides else (raw, fused)
    panel = first if first is not None else second
    ph, pw = panel.shape[:2]
    comp_w, comp_h = composite_size(layout, pw, ph)
    width, height = even_size(comp_w, comp_h)
    if out is None or out.shape != (height, width, 3):
        out = np.empty((height, width, 3), dtype=np.uint8)
    gap = divider_width(pw, ph)
    layout_id = _LAYOUT_IDS.get(layout)
    if (
        layout_id is not None
        and out.dtype == np.uint8
        and out.flags.c_contiguous
        and out.flags.writeable
        and (raw is None or _is_bgr_u8_contig(raw, ph, pw))
        and (fused is None or _is_bgr_u8_contig(fused, ph, pw))
        and (
            (layout_id == 3 and raw is not None)
            or (layout_id == 4 and fused is not None)
            or (layout_id in (0, 1, 2) and raw is not None and fused is not None)
        )
    ):
        fn = _native_timeseries_compose()
        if fn is not None:
            try:
                if fn(raw, fused, out, layout_id, gap, float(split), bool(swap_sides), 0) == 0:
                    return out
            except (RuntimeError, ValueError, TypeError) as exc:
                logger.debug("Native timeseries compose fallback: %s", exc)
    if layout == "side_by_side":
        out[:ph, :pw], out[:ph, pw + gap:2 * pw + gap] = first, second
        _fill_divider(out[:ph, pw:pw + gap], True)
    elif layout == "top_bottom":
        out[:ph, :pw], out[ph + gap:2 * ph + gap, :pw] = first, second
        _fill_divider(out[ph:ph + gap, :pw], False)
    elif layout == "wipe":
        x = int(round(min(1.0, max(0.0, split)) * pw))
        out[:ph, :x], out[:ph, x:pw] = first[:, :x], second[:, x:]
        line = max(2, gap // 2)
        lo, hi = max(0, x - line // 2 - 1), min(pw, x + (line + 1) // 2 + 1)
        out[:ph, lo:hi] = 28
        out[:ph, max(0, x - line // 2):min(pw, x + (line + 1) // 2)] = 245
    else:
        out[:ph, :pw] = raw if layout == "raw_only" else fused
    if width > comp_w:
        out[:comp_h, comp_w:] = out[:comp_h, comp_w - 1:comp_w]
    if height > comp_h:
        out[comp_h:] = out[comp_h - 1:comp_h]
    return out


def parse_frame_ranges(spec: str, total: int) -> set[int]:
    """Parse 1-based inclusive frame numbers/ranges such as ``'5, 10-20, 30~35'``."""
    text = (spec or "").strip()
    if not text:
        return set()
    if total <= 0:
        raise ValueError("No timepoints available")
    normalized = text
    for sep in ("，", ";", "；", "\n", "\t"):
        normalized = normalized.replace(sep, ",")
    for dash in ("–", "—", "~", "～"):
        normalized = normalized.replace(dash, "-")
    result: set[int] = set()
    for raw_part in normalized.split(","):
        part = raw_part.strip()
        if not part:
            continue
        if "-" in part:
            pieces = [p.strip() for p in part.split("-")]
            if len(pieces) != 2 or not pieces[0].isdigit() or not pieces[1].isdigit():
                raise ValueError(f"Invalid frame range: {part!r}")
            lo, hi = int(pieces[0]), int(pieces[1])
            if lo > hi:
                lo, hi = hi, lo
            if lo < 1 or hi > total:
                raise ValueError(f"Range {lo}-{hi} is outside 1-{total}")
            result.update(range(lo, hi + 1))
        else:
            if not part.isdigit():
                raise ValueError(f"Invalid frame number: {part!r}")
            idx = int(part)
            if idx < 1 or idx > total:
                raise ValueError(f"Frame {idx} is outside 1-{total}")
            result.add(idx)
    return result


def format_frame_ranges(indices: Sequence[int] | set[int] | frozenset[int]) -> str:
    """Compact 1-based frame numbers into human ranges such as ``'5, 10–12, 30'``."""
    ordered = sorted({int(i) for i in indices if int(i) >= 1})
    if not ordered:
        return ""
    spans: list[str] = []
    start = prev = ordered[0]
    for cur in ordered[1:]:
        if cur == prev + 1:
            prev = cur
        else:
            spans.append(f"{start}" if start == prev else f"{start}–{prev}")
            start = prev = cur
    spans.append(f"{start}" if start == prev else f"{start}–{prev}")
    return ", ".join(spans)


def slice_pairs(pairs: Sequence[MatchedPair], start: int = 1, end: Optional[int] = None,
                stride: int = 1, excluded: Optional[Sequence[int] | set[int] | frozenset[int]] = None) -> tuple[MatchedPair, ...]:
    """Return 1-based inclusive ``[start, end]`` timepoints stepped by ``stride``, skipping ``excluded``."""
    total = len(pairs)
    if not total:
        return ()
    lo = min(total, max(1, int(start)))
    hi = total if end is None else min(total, max(lo, int(end)))
    step = max(1, int(stride))
    skip = frozenset(excluded) if excluded else frozenset()
    if not skip:
        return tuple(pairs[lo - 1:hi:step])
    return tuple(pairs[idx - 1] for idx in range(lo, hi + 1, step) if idx not in skip)


# ---------------------------------------------------------------------------
# Rendering one timepoint (shared by live preview and export)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RenderSettings:
    layout: str = "side_by_side"
    layer_mode: str = "index"
    layer_value: float = 1.0
    align_mode: str = "center_crop"
    annotations: AnnotationSettings = field(default_factory=AnnotationSettings)
    wipe_motion: str = "ping_pong"
    wipe_period: float = 4.0
    wipe_split: float = 0.5
    swap_sides: bool = False

    def normalized(self) -> "RenderSettings":
        pick = lambda value, allowed, default: value if value in allowed else default
        return RenderSettings(
            layout=pick(self.layout, LAYOUTS, "side_by_side"), layer_mode=pick(self.layer_mode, LAYER_MODES, "index"),
            layer_value=float(self.layer_value), align_mode=pick(self.align_mode, ALIGN_MODES, "center_crop"),
            annotations=self.annotations, wipe_motion=pick(self.wipe_motion, WIPE_MOTIONS, "ping_pong"),
            wipe_period=min(WIPE_PERIOD_MAX, max(WIPE_PERIOD_MIN, float(self.wipe_period))),
            wipe_split=min(1.0, max(0.0, float(self.wipe_split))),
            swap_sides=bool(self.swap_sides),
        )

    @property
    def needs_raw(self) -> bool:
        return self.layout != "fused_only"

    @property
    def needs_fused(self) -> bool:
        return self.layout != "raw_only"


class SourceCache:
    """Byte-capped LRU for aligned, downscaled preview panels."""

    def __init__(self, max_bytes: int = 48 * 1024 * 1024, max_entries: int = 16) -> None:
        self.max_bytes, self.max_entries = int(max_bytes), int(max_entries)
        self._items: OrderedDict[tuple, np.ndarray] = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()

    @property
    def nbytes(self) -> int:
        return self._bytes

    def __len__(self) -> int:
        return len(self._items)

    def get(self, key: tuple) -> Optional[np.ndarray]:
        with self._lock:
            item = self._items.get(key)
            if item is not None:
                self._items.move_to_end(key)
            return item

    def put(self, key: tuple, value: np.ndarray) -> None:
        if value.nbytes > self.max_bytes:
            return
        with self._lock:
            if (old := self._items.pop(key, None)) is not None:
                self._bytes -= old.nbytes
            self._items[key] = value
            self._bytes += value.nbytes
            while self._items and (self._bytes > self.max_bytes or len(self._items) > self.max_entries):
                self._bytes -= self._items.popitem(last=False)[1].nbytes

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
            self._bytes = 0


@dataclass
class RenderedTimepoint:
    raw: Optional[np.ndarray]
    fused: Optional[np.ndarray]
    info: TimepointInfo
    panel_size: tuple[int, int]


def _panel_key(path: str, extra: tuple) -> tuple:
    try:
        stat = os.stat(path)
        return (path, stat.st_mtime_ns, stat.st_size, *extra)
    except OSError:
        return (path, 0, 0, *extra)


def render_timepoint(pair: MatchedPair, settings: RenderSettings, *, number: int, total: int,
                     panel_size: Optional[tuple[int, int]] = None, out_size: Optional[tuple[int, int]] = None,
                     max_edge: Optional[int] = None, pool: Optional[VideoReaderPool] = None,
                     cache: Optional[SourceCache] = None, annotator: Optional[PanelAnnotator] = None,
                     annotate: bool = True,
                     should_cancel: Optional[Callable[[], bool]] = None) -> RenderedTimepoint:
    """Decode the single selected layer + fused image, align, scale and annotate both panels."""
    s = settings
    layer = resolve_layer(pair.raw.frame_count, s.layer_mode, s.layer_value)
    scale = s.align_mode == "scale_fill"
    raw = fused = None
    _check(should_cancel)
    if panel_size is None:
        panel_size = common_panel_size((pair,), s.align_mode)
    target = out_size
    if target is None and panel_size is not None and max_edge and max(panel_size) > max_edge:
        target = scaled_size(*panel_size, max_edge / max(panel_size))

    def load(kind: str) -> np.ndarray:
        nonlocal panel_size, target
        path = pair.fused.path if kind == "fused" else (pair.raw.path if pair.raw.kind == KIND_VIDEO else pair.raw.frames[layer])
        key = _panel_key(path, (kind, layer if kind == "raw" else -1, s.align_mode, panel_size, target))
        if cache is not None and panel_size is not None and (hit := cache.get(key)) is not None:
            return hit
        image = decode_still(pair.fused.path) if kind == "fused" else read_raw_layer(pair.raw, layer, pool)
        _check(should_cancel)
        if panel_size is None:
            panel_size = (image.shape[1], image.shape[0])
            if max_edge and max(panel_size) > max_edge and out_size is None:
                target = scaled_size(*panel_size, max_edge / max(panel_size))
            key = _panel_key(path, (kind, layer if kind == "raw" else -1, s.align_mode, panel_size, target))
        panel = fit_panel(image, *panel_size, scale=scale and kind == "raw")
        del image
        if target is not None and target != panel_size:
            panel = cv2.resize(panel, target, interpolation=cv2.INTER_AREA)
        panel = np.ascontiguousarray(panel)
        if cache is not None:
            panel.flags.writeable = False  # shared with the cache: annotation burns into a copy
            cache.put(key, panel)
        return panel

    if s.needs_fused:
        fused = load("fused")
    if s.needs_raw:
        raw = load("raw")
    meta = resolve_timepoint_meta(pair, layer, source=s.annotations.timestamp_source, number=number, total=total)
    info = TimepointInfo(int(number), int(total), layer + 1, max(1, pair.raw.frame_count), meta)
    out_w, out_h = target if target is not None else panel_size
    if annotate:
        if annotator is None or (annotator.width, annotator.height) != (out_w, out_h):
            annotator = PanelAnnotator(out_w, out_h, s.annotations, px_scale=panel_size[0] / float(out_w))
        wipe = s.layout == "wipe"
        raw = annotator.burn(raw, "raw", info, wipe=wipe, swap_sides=s.swap_sides) if raw is not None else None
        fused = annotator.burn(fused, "fused", info, wipe=wipe, swap_sides=s.swap_sides) if fused is not None else None
    return RenderedTimepoint(raw, fused, info, tuple(panel_size))


def save_comparison_frame(
    pair: MatchedPair, output_path: str, settings: RenderSettings, *, number: int = 1, total: int = 1,
    panel_size: Optional[tuple[int, int]] = None, split: Optional[float] = None,
    pool: Optional[VideoReaderPool] = None, should_cancel: Optional[Callable[[], bool]] = None,
) -> str:
    """Render and save the current comparison frame as a still image via the native writer."""
    from utils.image_utils import imwrite_auto
    s = settings.normalized()
    layout = "side_by_side" if s.layout == "dual_streams" else s.layout
    rendered = render_timepoint(pair, replace(s, layout=layout), number=number, total=total,
                                panel_size=panel_size, pool=pool, should_cancel=should_cancel)
    frame = compose(layout, rendered.raw, rendered.fused,
                    split=s.wipe_split if split is None else float(split), swap_sides=s.swap_sides)
    dest = os.path.abspath(os.fspath(output_path))
    os.makedirs(os.path.dirname(dest) or os.getcwd(), exist_ok=True)
    if not imwrite_auto(dest, frame):
        raise OSError(f"Failed to save comparison frame: {dest}")
    return dest


# ---------------------------------------------------------------------------
