"""Visible tiled text watermark for source frames and exported results."""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, replace
import functools
import math
from typing import Dict, Optional, Sequence, Tuple
from typing import TYPE_CHECKING

from utils.logging_setup import get_logger

_logger = get_logger(__name__)

if TYPE_CHECKING: import numpy as np

TARGETS = ("source", "registered", "output")
DENSITY_GAPS = {"sparse": 1.900, "standard": 1.400, "dense": 1.080}
COLORS = ("white", "black")
DEFAULT_FONT_FAMILY, DEFAULT_SIZE_PERCENT, DEFAULT_OPACITY = "", 3.5, 0.28
DEFAULT_COLOR, DEFAULT_ANGLE, DEFAULT_DENSITY = "white", -25.0, "standard"
MODES = ("tiled", "single")
POSITIONS = ("bottom_right", "bottom_left", "top_right", "top_left", "center", "custom")
DEFAULT_MODE = "tiled"
DEFAULT_POSITION = "bottom_right"
DEFAULT_CUSTOM_X, DEFAULT_CUSTOM_Y = 0.95, 0.95
MIN_SIZE_PERCENT, MAX_SIZE_PERCENT = 1.0, 12.0
MIN_OPACITY, MAX_OPACITY = 0.05, 0.90
MIN_ANGLE, MAX_ANGLE = -60.0, 60.0
MAX_TEXT_CHARS, MIN_FONT_PX, MAX_CELLS = 80, 6, 8000
MAX_STAMP_BYTES, MAX_IN_MEMORY_BURN_BYTES = 64 * 1024 * 1024, 128 * 1024 * 1024
_STAMP_CACHE_SIZE, _MISSING = 4, object()
STACK_LINEAGE_ATTR, _STACK_LINEAGE_HWM_ATTR = "stack_lineage_id", "stack_lineage_hwm"

_REASONS = {
    "text_empty": "watermark_text_empty", "text_too_long": "watermark_text_too_long",
    "text_control": "watermark_text_control", "font_missing": "watermark_font_missing",
    "too_small": "watermark_too_small", "text_too_long_for_image": "watermark_text_too_long_for_image",
    "too_many_cells": "watermark_too_many", "bad_config": "watermark_invalid_config",
}
_ATTRS = {
    "text": ("watermark_text", ""), "font_family": ("watermark_font_family", DEFAULT_FONT_FAMILY),
    "size_percent": ("watermark_size_percent", DEFAULT_SIZE_PERCENT),
    "opacity": ("watermark_opacity", DEFAULT_OPACITY), "color": ("watermark_color", DEFAULT_COLOR),
    "angle": ("watermark_angle", DEFAULT_ANGLE), "density": ("watermark_density", DEFAULT_DENSITY),
    "copyright_enabled": ("watermark_copyright_enabled", False),
    "copyright_position": ("watermark_copyright_position", "prefix"),
    "mode": ("watermark_mode", DEFAULT_MODE),
    "position": ("watermark_position", DEFAULT_POSITION),
    "custom_x": ("watermark_custom_x", DEFAULT_CUSTOM_X),
    "custom_y": ("watermark_custom_y", DEFAULT_CUSTOM_Y),
}
_SCOPE_ATTRS = {
    "source": ("watermark_source_enabled", True),
    "registered": ("watermark_registered_enabled", False),
    "output": ("watermark_output_enabled", True),
}
_TARGET_CONFIG_ATTRS = {t: f"watermark_{t}_config" for t in TARGETS}
ATTRS, SCOPE_ATTRS, TARGET_CONFIG_ATTRS = _ATTRS, _SCOPE_ATTRS, _TARGET_CONFIG_ATTRS


class WatermarkCancelled(Exception):
    """Raised when a caller asked to cancel during a long compositing loop."""


class WatermarkError(ValueError):
    """Validation or geometry failure with a stable reason code."""

    def __init__(self, reason: str, detail: str = ""):
        self.reason = reason if reason in _REASONS else "bad_config"
        self.detail = detail
        super().__init__(detail or self.reason)

    @property
    def message_key(self) -> str:
        return _REASONS[self.reason]


@dataclass(frozen=True)
class WatermarkConfig:
    """One immutable watermark style (no scope; scope lives on the window)."""

    text: str
    font_family: str = DEFAULT_FONT_FAMILY
    size_percent: float = DEFAULT_SIZE_PERCENT
    opacity: float = DEFAULT_OPACITY
    color: str = DEFAULT_COLOR
    angle: float = DEFAULT_ANGLE
    density: str = DEFAULT_DENSITY
    copyright_enabled: bool = False
    copyright_position: str = "prefix"
    mode: str = DEFAULT_MODE
    position: str = DEFAULT_POSITION
    custom_x: float = DEFAULT_CUSTOM_X
    custom_y: float = DEFAULT_CUSTOM_Y

    def to_dict(self) -> dict:
        data = asdict(self)
        for key in ("size_percent", "opacity", "angle", "custom_x", "custom_y"):
            data[key] = float(data[key])
        return data


@dataclass(frozen=True)
class Layout:
    """Geometry for one canvas; values are in canvas (original) pixels."""

    config: WatermarkConfig
    width: int
    height: int
    font_px: int
    stamp_width: int
    stamp_height: int
    row_pitch: float
    col_pitch: float
    u: Tuple[float, float]
    v: Tuple[float, float]
    cells: Tuple[Tuple[float, float], ...]
    actual_family: str = ""
    substituted: str = ""


def _number(value, name: str, low: float, high: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise WatermarkError("bad_config", name) from exc
    if not math.isfinite(number) or number < low or number > high:
        raise WatermarkError("bad_config", name)
    return number


def _text(value) -> str:
    if not isinstance(value, str):
        raise WatermarkError("text_empty")
    if len(value) > MAX_TEXT_CHARS:
        raise WatermarkError("text_too_long", f"{len(value)} > {MAX_TEXT_CHARS}")
    for char in value:
        code = ord(char)
        if code < 128:
            forbidden = code < 32 or code == 127
        else:
            import unicodedata
            forbidden = unicodedata.category(char) in ("Cc", "Zl", "Zp")
        if forbidden:
            raise WatermarkError("text_control", repr(char))
    if not value.strip():
        raise WatermarkError("text_empty")
    return value


def _build_config(mapping: dict, *, strict: bool, fallback_color: bool = False) -> WatermarkConfig:
    text = _text(mapping.get("text", ""))

    def _pick(key, default, check, *, enforce=strict):
        val = mapping.get(key, default)
        if key == "font_family" and val is None and strict and not fallback_color:
            return ""
        if check(val):
            return val
        if enforce:
            raise WatermarkError("bad_config", key)
        return default

    family = _pick("font_family", DEFAULT_FONT_FAMILY, lambda v: isinstance(v, str))
    color = _pick("color", DEFAULT_COLOR, lambda v: v in COLORS, enforce=strict and not fallback_color)
    density = _pick("density", DEFAULT_DENSITY, lambda v: isinstance(v, str) and v in DENSITY_GAPS)
    enabled = _pick("copyright_enabled", False, lambda v: isinstance(v, bool))
    position = _pick("copyright_position", "prefix", lambda v: isinstance(v, str) and v in ("prefix", "suffix"))
    mode = _pick("mode", DEFAULT_MODE, lambda v: isinstance(v, str) and v in MODES)
    layout_position = _pick("position", DEFAULT_POSITION,
                            lambda v: isinstance(v, str) and v in POSITIONS)
    nums = {}
    for name, default, low, high in (
        ("size_percent", DEFAULT_SIZE_PERCENT, MIN_SIZE_PERCENT, MAX_SIZE_PERCENT),
        ("opacity", DEFAULT_OPACITY, MIN_OPACITY, MAX_OPACITY),
        ("angle", DEFAULT_ANGLE, MIN_ANGLE, MAX_ANGLE),
        ("custom_x", DEFAULT_CUSTOM_X, 0.0, 1.0),
        ("custom_y", DEFAULT_CUSTOM_Y, 0.0, 1.0),
    ):
        try:
            nums[name] = _number(mapping.get(name, default), name, low, high)
        except WatermarkError:
            if strict:
                raise
            nums[name] = default
    return WatermarkConfig(text=text, font_family=family, color=color, density=density,
                           copyright_enabled=enabled, copyright_position=position,
                           mode=mode, position=layout_position, **nums)


def normalize_config(config) -> WatermarkConfig:
    """Validate a mapping/config and return an immutable copy."""
    if isinstance(config, WatermarkConfig):
        return replace_config(config)
    if not isinstance(config, dict):
        raise WatermarkError("bad_config")
    return _build_config(config, strict=True)


def replace_config(config: WatermarkConfig) -> WatermarkConfig:
    """Revalidate a dataclass instance (keeps frozen immutability)."""
    return _build_config(asdict(config), strict=True, fallback_color=True)


def safe_config(value) -> Optional[WatermarkConfig]:
    """Project/record restore: valid text, clamped style, or None."""
    mapping = value.to_dict() if isinstance(value, WatermarkConfig) else value
    if not isinstance(mapping, dict):
        return None
    try:
        return _build_config(mapping, strict=False)
    except WatermarkError:
        return None


# Export, the CLI and the watermark dialog call these through this module; they
# load core.exif_macros on first use so GUI startup stays free of it.
def has_exif_macros(template: str) -> bool:
    from core import exif_macros
    return exif_macros.has_exif_macros(template)


def expand_exif_macros(template: str, exif_meta=None, **kwargs) -> str:
    from core import exif_macros
    return exif_macros.expand_exif_macros(template, exif_meta, **kwargs)


def effective_text(config: WatermarkConfig, exif_meta=None, *, value=None) -> str:
    raw = config.text
    from core import exif_macros
    if exif_macros.has_exif_macros(raw):
        raw = exif_macros.expand_exif_macros(raw, exif_meta, value=value).strip() or raw
    if not config.copyright_enabled:
        return raw
    return (raw + " ©") if config.copyright_position == "suffix" else ("© " + raw)


def _aligned_record_only(record):
    return record if record is not None and getattr(record, "kind", None) == "aligned" else None


def _seq_at(seq, index: int, default=None):
    return seq[index] if seq is not None and 0 <= index < len(seq) else default


def _frame_label(frame) -> str:
    return str(getattr(frame, "name", "") or getattr(getattr(frame, "source", None), "path", "") or "")


def _resolve_context_filename(window, target: str, record, frame_index: int) -> str:
    if target == "registered":
        record = _aligned_record_only(record)
    ctx = getattr(record, "context", None) if record is not None else None
    if target in ("source", "input") and window is not None:
        for attr in ("image_filenames", "image_source_paths"):
            if val := _seq_at(getattr(window, attr, None), frame_index):
                return str(val)
        frame = _seq_at(getattr(window, "raw_images", None), frame_index)
        return str(path) if frame is not None and (path := getattr(frame, "path", None)) else ""
    idx = frame_index if target == "registered" else 0
    if target == "registered" and window is not None:
        if val := _seq_at(getattr(window, "registration_filenames", None), frame_index):
            return str(val)
        reg_idx = _seq_at(getattr(window, "registered_source_indices", None), frame_index)
        if reg_idx is not None and (mapped := _resolve_context_filename(window, "input", None, int(reg_idx))):
            return mapped
    if record is not None and (val := _seq_at(getattr(record, "aligned_names", None), idx)):
        return str(val)
    if (frame := _seq_at(getattr(ctx, "frames", None), idx)) is not None and (name := _frame_label(frame)):
        return name
    return _resolve_context_filename(window, "input", None, idx) if window is not None else ""


def resolve_frame_exif_bytes(window, target: str = "output", record=None, frame_index: int = 0) -> bytes:
    """Resolve raw EXIF bytes for a single target frame without stealing sibling EXIF."""
    ctx = getattr(record, "context", None) if record is not None else None
    loader_exif = lambda: bytes(getattr(getattr(window, "image_loader", None), "source_exif", b"") or b"")
    exifs = (getattr(window, "image_source_exifs", None) or ()) if window is not None else ()
    if target == "output":
        if record is not None and (exif := getattr(ctx, "source_exif", b"") or getattr(record, "source_exif", b"")):
            return bytes(exif)
        return (bytes(next((e for e in exifs if e), b"")) or loader_exif()) if window is not None else b""
    if target == "registered":
        reg_record = _aligned_record_only(record)
        reg_ctx = getattr(reg_record, "context", None) if reg_record is not None else None
        frame_exifs = (getattr(reg_ctx, "frame_exif", None)
                       or (getattr(reg_record, "frame_exif", None) if reg_record is not None else None) or ())
        if (val := _seq_at(frame_exifs, frame_index)) is not None:
            return bytes(val or b"")
        if reg_record is not None and (rec_exif := getattr(reg_record, "source_exif", b"")):
            return bytes(rec_exif)
        if window is None:
            return b""
        if exifs:
            reg_idx = _seq_at(getattr(window, "registered_source_indices", None), frame_index)
            if (val := _seq_at(exifs, int(reg_idx) if reg_idx is not None else frame_index)) is not None:
                return bytes(val or b"")
        return loader_exif()
    if window is not None:
        return bytes(val or b"") if (val := _seq_at(exifs, frame_index)) is not None else loader_exif()
    return b""


def context_exif_meta(window, target: str = "output", record=None, frame_index: int = 0, *,
                      filename: str = "", extract_time_from_filename: bool = True) -> dict[str, str]:
    """Build normalized EXIF & render metadata dict for macro expansion."""
    exif_bytes = resolve_frame_exif_bytes(window, target=target, record=record, frame_index=frame_index)
    method, frames_count = "", None
    ctx = getattr(record, "context", None) if record is not None else None
    if target == "output" and record is not None:
        alg = getattr(ctx, "algorithm", "") or getattr(getattr(record, "fusion_details", None), "algorithm", "")
        if alg and alg != "unknown":
            try:
                from core.algorithms import get_fusion
                method = get_fusion(alg).display_name
            except Exception:
                method = str(alg)
        if ctx is not None and getattr(ctx, "frames", None):
            frames_count = len(ctx.frames)
    elif target == "registered":
        reg_record = _aligned_record_only(record)
        if reg_record is not None and getattr(reg_record, "aligned_frames", None):
            frames_count = len(reg_record.aligned_frames)
    if not method and window is not None and callable(fn := getattr(window, "current_fusion_method", None)):
        try:
            code = fn()
            if code and code != "none":
                from core.algorithms import get_fusion
                method = get_fusion(code).display_name
        except Exception:
            _logger.debug("Current fusion method probe skipped", exc_info=True)
    if frames_count is None and window is not None and (raw_imgs := getattr(window, "raw_images", None)):
        frames_count = len(raw_imgs)
    if extract_time_from_filename and not filename:
        filename = _resolve_context_filename(window, target, record, frame_index)
    from core import exif_macros
    return exif_macros.extract_exif_metadata(
        exif_bytes, method=method, frames=frames_count,
        filename=filename, extract_time_from_filename=extract_time_from_filename)


def _resolve_font(font_px: int, family: str, text: str):
    from utils.fonts import covers_text, load_font_for_text
    font, actual, substituted = load_font_for_text(int(font_px), family, text)
    if font is None or not covers_text(font, text):
        raise WatermarkError("font_missing", family or actual or "default")
    return font, actual or family or "default", substituted


def _estimate_stamp(font_px: int, family: str, text: str, stroke: int, angle: float):
    font, actual, substituted = _resolve_font(font_px, family, text)
    try:
        length = float(font.getlength(text))
        ascent, descent = font.getmetrics()
        raw_h = float(ascent) + float(descent)
    except Exception:
        length, raw_h = float(len(text)) * float(font_px), float(font_px) * 1.4
    pad = max(2, stroke + 2)
    width = max(1, int(math.ceil(length)) + 2 * stroke + 2 * pad)
    height = max(1, int(math.ceil(raw_h)) + 2 * stroke + 2 * pad)
    rad = math.radians(abs(angle))
    cos_a, sin_a = abs(math.cos(rad)), abs(math.sin(rad))
    return (width, height, int(math.ceil(width * cos_a + height * sin_a)) + 2,
            int(math.ceil(width * sin_a + height * cos_a)) + 2, actual, substituted)


@functools.lru_cache(maxsize=_STAMP_CACHE_SIZE)
def _stamp(text: str, font_px: int, family: str, angle: float,
           stroke: int) -> Tuple[np.ndarray, np.ndarray, str, str]:
    import numpy as np
    from PIL import Image, ImageDraw
    font, actual, substituted = _resolve_font(font_px, family, text)
    try:
        left, top, right, bottom = font.getbbox(text, stroke_width=stroke)
    except TypeError:
        left, top, right, bottom = font.getbbox(text)
        left, top, right, bottom = left - stroke, top - stroke, right + stroke, bottom + stroke
    pad = max(2, stroke + 2)
    width, height = max(1, int(math.ceil(right - left)) + 2 * pad), max(1, int(math.ceil(bottom - top)) + 2 * pad)
    fill, outer = Image.new("L", (width, height), 0), Image.new("L", (width, height), 0)
    origin = (pad - int(math.floor(left)), pad - int(math.floor(top)))
    ImageDraw.Draw(fill).text(origin, text, font=font, fill=255)
    ImageDraw.Draw(outer).text(origin, text, font=font, fill=255, stroke_width=stroke, stroke_fill=255)
    fill_arr = np.asarray(fill, dtype=np.uint8)
    ring = np.clip(np.asarray(outer, dtype=np.int16) - fill_arr.astype(np.int16), 0, 255).astype(np.uint8)
    if angle:
        kw = dict(expand=True, resample=Image.Resampling.BICUBIC)
        fill_arr = np.asarray(Image.fromarray(fill_arr).rotate(-angle, **kw))
        ring = np.asarray(Image.fromarray(ring).rotate(-angle, **kw))
    return fill_arr, ring, actual, substituted


def _render_stamp_checked(text: str, font_px: int, family: str, angle: float, stroke: int):
    try:
        return _stamp(text, font_px, family, angle, stroke)
    except WatermarkError:
        raise
    except Exception as exc:
        raise WatermarkError("font_missing", str(exc)) from exc


@functools.lru_cache(maxsize=12)
def _plan_cached(config: WatermarkConfig, width: int, height: int) -> Layout:
    if width <= 0 or height <= 0:
        raise WatermarkError("too_small", f"{width}x{height}")
    cfg = normalize_config(config)
    text = effective_text(cfg)
    font_px = int(round(min(int(width), int(height)) * cfg.size_percent / 100.0))
    if font_px < MIN_FONT_PX:
        raise WatermarkError("too_small", f"font {font_px}px")
    stroke = max(1, int(round(font_px * 0.035)))
    try:
        raw_w, raw_h, rot_w, rot_h, _actual, _sub = _estimate_stamp(
            font_px, cfg.font_family, text, stroke, cfg.angle)
    except WatermarkError:
        raise
    except Exception as exc:
        raise WatermarkError("font_missing", str(exc)) from exc
    longest = 2.5 * max(int(width), int(height))
    if rot_w > longest or rot_h > longest:
        raise WatermarkError("text_too_long_for_image", f"{rot_w}x{rot_h} > {longest:.0f}")
    estimated_bytes = 4 * (raw_w * raw_h + rot_w * rot_h)
    if estimated_bytes > MAX_STAMP_BYTES:
        raise WatermarkError("text_too_long_for_image", f"stamp ~{estimated_bytes // (1024 * 1024)} MiB")
    fill, ring, actual, substituted = _render_stamp_checked(text, font_px, cfg.font_family, cfg.angle, stroke)
    if not (fill.any() or ring.any()):
        raise WatermarkError("text_empty")
    stamp_h, stamp_w = fill.shape
    if stamp_w < 4 or stamp_h < 4:
        raise WatermarkError("too_small", f"stamp {stamp_w}x{stamp_h}")
    if stamp_w > longest:
        raise WatermarkError("text_too_long_for_image", f"{stamp_w} > 2.5 x {max(width, height)}")
    if cfg.mode == "single":
        margin = max(8, int(round(min(int(width), int(height)) * 0.03)))
        max_x = max(0.0, float(width - stamp_w))
        max_y = max(0.0, float(height - stamp_h))
        if cfg.position == "bottom_right":
            left, top = width - margin - stamp_w, height - margin - stamp_h
        elif cfg.position == "bottom_left":
            left, top = margin, height - margin - stamp_h
        elif cfg.position == "top_right":
            left, top = width - margin - stamp_w, margin
        elif cfg.position == "top_left":
            left, top = margin, margin
        elif cfg.position == "center":
            left, top = max_x / 2.0, max_y / 2.0
        else:  # "custom"
            left, top = cfg.custom_x * max_x, cfg.custom_y * max_y
        left = max(0.0, min(max_x, float(left)))
        top = max(0.0, min(max_y, float(top)))
        cx, cy = left + stamp_w / 2.0, top + stamp_h / 2.0
        rad = math.radians(cfg.angle)
        u, v = (math.cos(rad), math.sin(rad)), (-math.sin(rad), math.cos(rad))
        return Layout(config=cfg, width=int(width), height=int(height), font_px=font_px,
                      stamp_width=stamp_w, stamp_height=stamp_h, row_pitch=float(stamp_h),
                      col_pitch=float(stamp_w), u=u, v=v, cells=((cx, cy),),
                      actual_family=actual, substituted=substituted)
    gap = DENSITY_GAPS[cfg.density]
    row_pitch, col_pitch = max(float(stamp_h) + 0.5, float(stamp_h) * gap), max(float(stamp_w) + 0.5, float(stamp_w) * gap)
    rad = math.radians(cfg.angle)
    u, v = (math.cos(rad), math.sin(rad)), (-math.sin(rad), math.cos(rad))
    radius = 0.5 * math.hypot(width, height)
    n_rows, n_cols = int(math.ceil((radius + stamp_h) / row_pitch)), int(math.ceil((radius + stamp_w) / col_pitch))
    if (2 * n_rows + 1) * (2 * n_cols + 1) > MAX_CELLS:
        raise WatermarkError("too_many_cells", f"{(2 * n_rows + 1) * (2 * n_cols + 1)} > {MAX_CELLS}")
    cx, cy = width / 2.0, height / 2.0
    cells = tuple(
        (cx + (col + (row & 1) * 0.5) * col_pitch * u[0] + row * row_pitch * v[0],
         cy + (col + (row & 1) * 0.5) * col_pitch * u[1] + row * row_pitch * v[1])
        for row in range(-n_rows, n_rows + 1) for col in range(-n_cols, n_cols + 1)
    )
    return Layout(config=cfg, width=int(width), height=int(height), font_px=font_px,
                  stamp_width=stamp_w, stamp_height=stamp_h, row_pitch=row_pitch,
                  col_pitch=col_pitch, u=u, v=v, cells=cells, actual_family=actual, substituted=substituted)


def _resolve_config_with_macros(config, exif_meta=None, value=None) -> WatermarkConfig:
    cfg = normalize_config(config)
    from core import exif_macros
    if not exif_macros.has_exif_macros(cfg.text):
        return cfg
    expanded = exif_macros.expand_exif_macros(cfg.text, exif_meta, value=value).strip()
    return replace(cfg, text=expanded[:MAX_TEXT_CHARS]) if expanded else cfg


def plan(config, width: int, height: int, *, exif_meta=None, value=None) -> Layout:
    """Cached validated layout for a full canvas (throws WatermarkError)."""
    return _plan_cached(_resolve_config_with_macros(config, exif_meta, value), int(width), int(height))


def analyze(config, width: int, height: int, *, exif_meta=None, value=None) -> dict:
    """Non-throwing geometry probe for dialogs/previews."""
    try:
        cfg = _resolve_config_with_macros(config, exif_meta, value)
        base = _plan_cached(cfg, int(width), int(height))
    except WatermarkError as exc:
        return {"ok": False, "reason": exc.reason, "message_key": exc.message_key, "detail": exc.detail}
    return {"ok": True, "layout": base, "font_px": base.font_px, "cells": len(base.cells),
            "actual_family": base.actual_family, "substituted": base.substituted,
            "resolved_text": effective_text(cfg)}


def _float_scale_max(arr: np.ndarray) -> float:
    import numpy as np
    if arr.size == 0:
        return 1.0
    peak = float(np.nanmax(arr))
    return 1.0 if (not math.isfinite(peak) or peak <= 1.0 + 1e-6) else 255.0


def _blend_patch(base: np.ndarray, ring: np.ndarray, fill: np.ndarray, config: WatermarkConfig, *,
                 maximum: Optional[float] = None) -> None:
    import numpy as np
    alpha = config.opacity
    is_float = np.issubdtype(base.dtype, np.floating)
    if maximum is None:
        maximum = _float_scale_max(base) if is_float else float(np.iinfo(base.dtype).max)
    ink = config.color == "white"
    try:
        from core._native import load_native
        native = load_native()
        fn = getattr(native, "of_watermark_blend_patch", None) if native is not None else None
        if fn is not None:
            fn(base, ring, fill, float(alpha), float(maximum), ink)
            return
    except (ImportError, OSError, RuntimeError, AttributeError, ValueError, TypeError):
        pass
    ring_a, fill_a = ring.astype(np.float32) * (alpha / 255.0), fill.astype(np.float32) * (alpha / 255.0)
    touched = (ring_a > 0) | (fill_a > 0)
    if base.ndim == 3 and base.shape[2] == 4:
        touched &= base[..., 3] > 0
    if not touched.any():
        return
    ink, edge = (maximum, 0.0) if ink else (0.0, maximum)
    work = base[touched].astype(np.float32, copy=False)
    color = work[:, None] if base.ndim == 2 else work[:, :3]
    ring_a, fill_a = ring_a[touched, None], fill_a[touched, None]
    color *= 1.0 - ring_a
    color += edge * ring_a
    color *= 1.0 - fill_a
    color += ink * fill_a
    blended = work.astype(np.float64) if is_float else np.rint(work).astype(np.float64)
    base[touched] = np.clip(blended, 0.0, maximum).astype(base.dtype, copy=False)


def burn(image: np.ndarray, config, *, canvas_size: Optional[Sequence[int]] = None,
         origin: Sequence[float] = (0.0, 0.0), scale: Optional[float] = None,
         should_cancel=None, exif_meta=None, value=None) -> np.ndarray:
    """Return a copy of ``image`` with the watermark burned in."""
    if config is None or image is None:
        return image

    def check_cancel():
        if should_cancel is not None and should_cancel():
            raise WatermarkCancelled()

    cfg = _resolve_config_with_macros(config, exif_meta, value)
    if image.ndim not in (2, 3) or (image.ndim == 3 and image.shape[2] not in (1, 3, 4)):
        raise WatermarkError("bad_config", "image shape")
    canvas_w, canvas_h = ((int(image.shape[1]), int(image.shape[0])) if canvas_size is None
                          else (int(canvas_size[0]), int(canvas_size[1])))
    origin_x, origin_y = float(origin[0]), float(origin[1])
    scale = float(image.shape[1]) / canvas_w if (scale is None and canvas_w) else float(1.0 if scale is None else scale)
    if not math.isfinite(scale) or scale <= 0:
        raise WatermarkError("bad_config", "scale")
    if canvas_w <= 0 or canvas_h <= 0:
        raise WatermarkError("too_small", f"{canvas_w}x{canvas_h}")
    base = plan(cfg, canvas_w, canvas_h)
    font_px = max(3, int(round(base.font_px * scale)))
    stroke = max(1, int(round(font_px * 0.035)))
    fill, ring, _actual, _sub = _render_stamp_checked(effective_text(cfg), font_px, cfg.font_family, cfg.angle, stroke)
    stamp_h, stamp_w = fill.shape
    import numpy as np
    patch_max = _float_scale_max(image) if np.issubdtype(image.dtype, np.floating) else float(np.iinfo(image.dtype).max)
    result, height, width = None, int(image.shape[0]), int(image.shape[1])
    for cell_index, (cell_x, cell_y) in enumerate(base.cells):
        if cell_index % 64 == 0:
            check_cancel()
        left = int(math.floor((cell_x - origin_x) * scale - stamp_w / 2.0 + 0.5))
        top = int(math.floor((cell_y - origin_y) * scale - stamp_h / 2.0 + 0.5))
        src_left, src_top, dst_left, dst_top = max(0, -left), max(0, -top), max(0, left), max(0, top)
        copy_w, copy_h = min(stamp_w - src_left, width - dst_left), min(stamp_h - src_top, height - dst_top)
        if copy_w <= 0 or copy_h <= 0:
            continue
        if result is None:
            check_cancel()
            if int(image.nbytes) >= MAX_IN_MEMORY_BURN_BYTES:
                from core.frame_storage import store_frame
                result = store_frame(image, prefer_ram=False)
            else:
                result = image.copy()
        sub_fill = fill[src_top:src_top + copy_h, src_left:src_left + copy_w]
        sub_ring = ring[src_top:src_top + copy_h, src_left:src_left + copy_w]
        if sub_fill.any() or sub_ring.any():
            _blend_patch(result[dst_top:dst_top + copy_h, dst_left:dst_left + copy_w], sub_ring, sub_fill, cfg,
                         maximum=patch_max)
    return image if result is None else result


def draft_config(window) -> Optional[WatermarkConfig]:
    """The last style edited in the dialog (never an active scope by itself)."""
    try:
        return normalize_config({k: getattr(window, attr, default) for k, (attr, default) in _ATTRS.items()})
    except WatermarkError:
        return None


def target_config(window, target: str) -> Optional[WatermarkConfig]:
    """The committed configuration for one independent scope, or None."""
    if target not in TARGETS:
        return None
    raw = getattr(window, _TARGET_CONFIG_ATTRS[target], _MISSING)
    if raw is not _MISSING:
        return safe_config(raw)
    return draft_config(window) if bool(getattr(window, *_SCOPE_ATTRS[target])) else None


def active_targets(window) -> Tuple[str, ...]:
    return tuple(t for t in TARGETS if target_config(window, t) is not None)


def config_from_window(window) -> Optional[WatermarkConfig]:
    """First active target's style, then the last draft (dialog fallback)."""
    for target in TARGETS:
        if (cfg := target_config(window, target)) is not None:
            return cfg
    return draft_config(window)


config_for_target = target_config


def set_target_config(window, target: str, config: Optional[WatermarkConfig]) -> None:
    if target in TARGETS:
        setattr(window, _TARGET_CONFIG_ATTRS[target], config.to_dict() if config else None)
        setattr(window, _SCOPE_ATTRS[target][0], config is not None)


def _record_config(record) -> Optional[WatermarkConfig]:
    if record is None or getattr(record, "watermark_baked", False) or not getattr(record, "watermark_initialized", False):
        return None
    return safe_config(getattr(record, "watermark_config", None))


def _pos_int(value) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


def _rotate_stack_lineage(window) -> int:
    high = max(_pos_int(getattr(window, _STACK_LINEAGE_HWM_ATTR, None)),
               _pos_int(getattr(window, STACK_LINEAGE_ATTR, None)))
    gen = _pos_int(getattr(getattr(window, "source_manager", None), "_load_generation", None))
    value = max(high + 1, gen, 1)
    setattr(window, STACK_LINEAGE_ATTR, value)
    setattr(window, _STACK_LINEAGE_HWM_ATTR, value)
    return value


def stack_lineage(window) -> int:
    """Runtime identity of the currently loaded source stack."""
    return _pos_int(getattr(window, STACK_LINEAGE_ATTR, None)) or _rotate_stack_lineage(window)


def record_belongs_to_current_stack(window, record) -> bool:
    """Stable enough to avoid applying this stack's watermark to another's."""
    if record is None:
        return False
    lineage, window_lineage = _pos_int(getattr(record, "stack_lineage", None)), _pos_int(getattr(window, STACK_LINEAGE_ATTR, None))
    if lineage and window_lineage:
        return lineage == window_lineage
    raw_ids = {id(frame) for frame in (getattr(window, "raw_images", ()) or ())}
    revision = getattr(window, "source_revision", 0)
    window_names = {n for n in (getattr(window, "image_filenames", ()) or ()) if n}
    if getattr(record, "kind", "") == "aligned":
        frames = tuple(getattr(record, "aligned_source_frames", ()) or ())
        if frames and raw_ids and any(id(f) in raw_ids for f in frames):
            return True
        names = {n for n in (getattr(record, "aligned_names", ()) or ()) if n}
        return bool(names and window_names and names <= window_names
                    and getattr(record, "aligned_source_revision", None) == revision)
    context = getattr(record, "context", None)
    if context is None:
        return False
    frames = tuple(getattr(context, "frames", ()) or ())
    if frames and raw_ids and any(id(getattr(f, "image", None)) in raw_ids for f in frames):
        return True
    same_rev = getattr(context, "source_revision", None) == revision
    paths = {p for p in (getattr(context, "source_paths", ()) or ()) if p}
    window_paths = {p for p in (getattr(window, "image_source_paths", ()) or ()) if p}
    if paths and window_paths and paths <= window_paths and same_rev:
        return True
    names = {getattr(f, "name", "") for f in frames} - {""}
    return bool(names and window_names and names <= window_names and same_rev)


def export_cfg(window, target: str = "output", record=None) -> Optional[dict]:
    """Frozen configuration for one export, or None when it does not apply."""
    if record is not None:
        if getattr(record, "watermark_baked", False):
            return None
        if getattr(record, "watermark_initialized", False):
            cfg = _record_config(record)
            return cfg.to_dict() if cfg else None
        if not record_belongs_to_current_stack(window, record):
            return None
    cfg = config_for_target(window, target)
    return cfg.to_dict() if cfg else None


def record_export_cfg(record) -> Optional[dict]:
    """The record's own snapshot only (never borrow the current stack)."""
    cfg = _record_config(record)
    return cfg.to_dict() if cfg else None


def set_record_config(record, config: Optional[WatermarkConfig]) -> None:
    if record is not None:
        record.watermark_config = config.to_dict() if config else None
        record.watermark_initialized = True


def any_active(window, record=None) -> bool:
    return _record_config(record) is not None or bool(active_targets(window))


def _iter_records(window):
    manager, items = getattr(window, "output_manager", None), getattr(window, "output_list", None)
    if manager is not None and items is not None:
        for row in range(items.count()):
            if (record := manager.record_for_row(row)) is not None:
                yield record


def _clear_record_if_set(record) -> int:
    if record_export_cfg(record) is None:
        return 0
    set_record_config(record, None)
    return 1


def apply_to_records(window, config: Optional[WatermarkConfig], targets: Sequence[str],
                     selected_record=None, clear_targets: Sequence[str] = ()) -> int:
    """Update/clear record snapshots owned by the current stack."""
    targets, clear, changed = tuple(t for t in TARGETS if t in targets), tuple(t for t in TARGETS if t in clear_targets), 0
    for record in _iter_records(window):
        if getattr(record, "watermark_baked", False):
            continue
        relevant = "registered" if getattr(record, "kind", "") == "aligned" else "output"
        if not (record is selected_record or record_belongs_to_current_stack(window, record)):
            continue
        if relevant in targets:
            before = record_export_cfg(record)
            set_record_config(record, config)
            changed += record_export_cfg(record) != before
        elif relevant in clear:
            changed += _clear_record_if_set(record)
    return changed


def record_configs(window) -> Dict[str, dict]:
    return {
        output_id: {
            "config": copy.deepcopy(getattr(record, "watermark_config", None)),
            "initialized": bool(getattr(record, "watermark_initialized", False)),
        }
        for record in _iter_records(window)
        if (output_id := getattr(record, "output_id", None))
    }


def capture_state(window) -> dict:
    """Snapshot draft style, independent target configs and record bindings."""
    state = {key: getattr(window, attr, default) for key, (attr, default) in _ATTRS.items()}
    for target in TARGETS:
        cfg = target_config(window, target)
        state[f"target_{target}"] = cfg.to_dict() if cfg else None
    state["targets"] = list(active_targets(window))
    state["stack_lineage"] = stack_lineage(window)
    state["stack_frames"] = tuple(id(f) for f in (getattr(window, "raw_images", ()) or ()))
    state["outputs"] = record_configs(window)
    return state


def restore_state(window, state) -> None:
    if not isinstance(state, dict):
        return
    for key, (attr, default) in _ATTRS.items():
        if key in state or key in ("copyright_enabled", "copyright_position"):
            setattr(window, attr, state.get(key, default))
    restored_targets = False
    for target, attr in _TARGET_CONFIG_ATTRS.items():
        if f"target_{target}" in state:
            setattr(window, attr, copy.deepcopy(state[f"target_{target}"]))
            restored_targets = True
    if isinstance(targets := state.get("targets"), (list, tuple, set)):
        for target in TARGETS:
            setattr(window, _SCOPE_ATTRS[target][0], target in targets)
        if not restored_targets:
            cfg = draft_config(window)
            for target in TARGETS:
                setattr(window, _TARGET_CONFIG_ATTRS[target], cfg.to_dict() if cfg and target in targets else None)
    lineage, snap_frames = state.get("stack_lineage"), state.get("stack_frames")
    current_frames = tuple(id(f) for f in (getattr(window, "raw_images", ()) or ()))
    if _pos_int(lineage) and isinstance(snap_frames, tuple) and snap_frames == current_frames:
        setattr(window, STACK_LINEAGE_ATTR, lineage)
    if isinstance(saved_outputs := state.get("outputs"), dict):
        for record in _iter_records(window):
            if isinstance(entry := saved_outputs.get(getattr(record, "output_id", None)), dict):
                record.watermark_config = copy.deepcopy(entry.get("config"))
                record.watermark_initialized = bool(entry.get("initialized", True))


def reset_for_new_stack(window) -> None:
    """A newly loaded stack must not inherit the previous stack's watermark."""
    _rotate_stack_lineage(window)
    for attr in _TARGET_CONFIG_ATTRS.values():
        setattr(window, attr, None)
    for key, (attr, default) in _ATTRS.items():
        if key not in ("copyright_enabled", "copyright_position"):
            setattr(window, attr, default)
    for attr, default in _SCOPE_ATTRS.values():
        setattr(window, attr, default)


def remove_target(window, where: str, selected_record=None) -> int:
    """Clear one scope; returns how many editable records changed."""
    changed = 0
    for target in ("source", "registered"):
        if where in (target, "all"):
            set_target_config(window, target, None)
    if where == "all":
        set_target_config(window, "output", None)
        for record in _iter_records(window):
            if not getattr(record, "watermark_baked", False):
                changed += _clear_record_if_set(record)
        return changed
    if where == "output":
        if selected_record is None:
            set_target_config(window, "output", None)
        elif not getattr(selected_record, "watermark_baked", False):
            changed += _clear_record_if_set(selected_record)
    if where == "registered":
        for record in _iter_records(window):
            if (getattr(record, "kind", "") == "aligned"
                    and not getattr(record, "watermark_baked", False)
                    and record_belongs_to_current_stack(window, record)):
                changed += _clear_record_if_set(record)
    return changed


def _style_dict_with_fallback(mapping: dict) -> tuple[Optional[WatermarkConfig], dict]:
    if (cfg := safe_config(mapping)) is not None:
        return cfg, cfg.to_dict()
    values = safe_config(dict(mapping, text="x")).to_dict()
    values["text"] = ""
    return None, values


def settings_from_window(window) -> dict:
    """Project/QSettings values, including independent target configurations."""
    _, values = _style_dict_with_fallback({k: getattr(window, attr, default) for k, (attr, default) in _ATTRS.items()})
    values["targets"] = list(active_targets(window))
    for target in TARGETS:
        cfg = target_config(window, target)
        values[target] = cfg.to_dict() if cfg else None
    return values


def apply_settings(window, settings) -> None:
    """Restore validated settings; unknown/corrupt fields are ignored."""
    if not isinstance(settings, dict) or not (set(ATTRS) | set(TARGETS) | {"targets", "outputs"}).intersection(settings):
        return
    mapping = {
        key: settings.get(key, default if key in ("copyright_enabled", "copyright_position")
                          else getattr(window, attr, default))
        for key, (attr, default) in ATTRS.items()
    }
    cfg, values = _style_dict_with_fallback(mapping)
    target_values = None
    if any(t in settings for t in TARGETS):
        target_values = {t: (c.to_dict() if (c := safe_config(settings.get(t))) else None) for t in TARGETS}
    elif isinstance(targets := settings.get("targets"), (list, tuple, set)):
        target_values = {t: cfg.to_dict() if cfg and t in targets else None for t in TARGETS}
    record_values = []
    if isinstance(outputs := settings.get("outputs"), dict):
        valid = {
            oid: ((oc.to_dict() if (oc := safe_config(entry.get("config"))) else None),
                  bool(entry.get("initialized", True)))
            for oid, entry in outputs.items() if isinstance(oid, str) and isinstance(entry, dict)
        }
        if valid:
            for record in _iter_records(window):
                if (entry := valid.get(getattr(record, "output_id", None))) is not None:
                    record_values.append((record, copy.deepcopy(entry[0]), entry[1]))
    for key, value in values.items():
        setattr(window, ATTRS[key][0], value)
    if target_values is not None:
        for target, value in target_values.items():
            setattr(window, _TARGET_CONFIG_ATTRS[target], value)
    for target in TARGETS:
        setattr(window, _SCOPE_ATTRS[target][0], target_config(window, target) is not None)
    for record, value, initialized in record_values:
        record.watermark_config = value
        record.watermark_initialized = initialized
