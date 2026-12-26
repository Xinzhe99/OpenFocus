"""Publication-grade scale bars for microscopy images."""
import math
import os
import re
from typing import Optional

import cv2
import numpy as np

from utils.logging_setup import get_logger

_logger = get_logger(__name__)

BAR_FRACTION = 0.12
_VALID_POSITIONS = ("bottom-right", "bottom-left", "top-right", "top-left", "custom")
_VALID_COLORS = ("auto", "white", "black")
_TARGETS = ("source", "registered", "output")
_UM_PER_UNIT = {
    "nm": 1e-3, "nanometer": 1e-3, "nanometers": 1e-3,
    "um": 1.0, "µm": 1.0, "\u00b5m": 1.0, "\u00e2\u00b5m": 1.0, "\u00c2\u00b5m": 1.0,
    "micron": 1.0, "microns": 1.0, "micronmeter": 1.0, "micrometer": 1.0, "micrometers": 1.0,
    "mm": 1e3, "millimeter": 1e3, "millimeters": 1e3,
    "cm": 1e4, "centimeter": 1e4, "centimeters": 1e4,
    "m": 1e6, "meter": 1e6, "meters": 1e6,
}
_STATE_FIELDS = {
    "enabled": ("scale_bar_enabled", False), "manual": ("scale_um_per_px_manual", 0.0),
    "position": ("scale_bar_position", "bottom-right"), "color": ("scale_bar_color", "auto"),
    "font_family": ("scale_bar_font_family", ""), "font_size": ("scale_bar_font_size", 0.0),
    "font_bold": ("scale_bar_font_bold", False), "text_align": ("scale_bar_text_align", "auto"),
    "target": ("scale_bar_target", "all"),
    "custom_x": ("scale_bar_custom_x", 0.95), "custom_y": ("scale_bar_custom_y", 0.95),
}


def _rational(value) -> Optional[float]:
    """TIFF rationals arrive as IFDRational, float, int or (num, den)."""
    try:
        if isinstance(value, (tuple, list)) and len(value) >= 2:
            den = float(value[1])
            return float(value[0]) / den if den else None
        return float(value)
    except (TypeError, ValueError, ZeroDivisionError):
        num = getattr(value, "num", None)
        den = getattr(value, "denom", None) or getattr(value, "den", None) or getattr(value, "denominator", None)
        try:
            return float(num) / float(den) if num is not None and den else None
        except (TypeError, ValueError, ZeroDivisionError):
            return None


def _plausible_um(value: Optional[float]) -> Optional[float]:
    return value if value is not None and math.isfinite(value) and 1e-4 <= value <= 1e3 else None


def _calibration_from_tags(desc, xres, resunit) -> Optional[float]:
    """Shared microscopy-calibration rules for TIFF and TIFF-based DNG tags."""
    if "PhysicalSizeX=" in desc and (mv := re.search(r'PhysicalSizeX="([\d.eE+-]+)"', desc)):
        mu = re.search(r'PhysicalSizeXUnit="([^"]+)"', desc)
        if um_per_unit := _UM_PER_UNIT.get((mu.group(1) if mu else "µm").strip().lower()):
            try:
                if (hit := _plausible_um(float(mv.group(1)) * um_per_unit)) is not None:
                    return hit
            except ValueError:
                pass
    from core._microscope_tiff import extract_microscope_calibration_um_from_desc
    if (hit := extract_microscope_calibration_um_from_desc(str(desc or ""))) is not None:
        return hit
    if not xres or xres <= 0:
        return None
    if "ImageJ=" in desc:
        m = re.search(r"unit=([^\r\n;]+)", desc)
        if um_per_unit := _UM_PER_UNIT.get((m.group(1).strip() if m else "").lower()):
            if (hit := _plausible_um(um_per_unit / xres)) is not None:
                return hit
    return _plausible_um(1e4 / xres) if resunit == 3 else None


def _read_tiff_calibration_tags(path: str):
    from PIL import Image
    with Image.open(path) as im:
        tags = getattr(im, "tag_v2", None) or getattr(im, "tag", {})
        return str(tags.get(270, "") or ""), _rational(tags.get(282)), tags.get(296, 2)


def _read_dng_calibration_tags(path: str):
    """Read TIFF tags from a DNG IFD, including LinearRaw payloads PIL rejects."""
    import tifffile
    with tifffile.TiffFile(path) as tif:
        tags = tif.pages[0].tags
        desc = tags.get(270).value if 270 in tags else ""
        xres = _rational(tags.get(282).value) if 282 in tags else None
        resunit = int(tags.get(296).value) if 296 in tags else 2
    return str(desc or ""), xres, resunit


def detect_px_size_um(path: str) -> Optional[float]:
    """Read µm/px from a TIFF or TIFF-based DNG's microscopy metadata."""
    ext = os.path.splitext(path)[1].lower()
    if ext not in (".tif", ".tiff", ".tf2", ".tf8", ".btf", ".lsm", ".dng"):
        return None
    tags = None
    try:
        tags = _read_dng_calibration_tags(path) if ext == ".dng" else _read_tiff_calibration_tags(path)
    except Exception:
        _logger.debug("Scalebar calibration tags unreadable", exc_info=True)
    if tags is not None:
        if (hit := _calibration_from_tags(*tags)) is not None:
            return hit
    try:
        import tifffile
        from core._microscope_tiff import extract_microscope_calibration_um_from_tiff
        with tifffile.TiffFile(path) as tif:
            return extract_microscope_calibration_um_from_tiff(tif)
    except Exception:
        _logger.debug("Scalebar microscope calibration unreadable", exc_info=True)
        return None


def _next_shorter_nice(value: float) -> float:
    if value <= 0:
        return 0.0
    k = math.floor(math.log10(value))
    return next((m * 10 ** k for m in (5.0, 2.0, 1.0) if m * 10 ** k < value * 0.999), 10 ** (k - 1))


def nice_bar_um(target_um: float) -> float:
    """Round to the nearest 1-2-5 x 10^k value (>= 75% of the target)."""
    if target_um <= 0:
        return 1.0
    k = math.floor(math.log10(target_um))
    return next((m * 10 ** k for m in (1.0, 2.0, 5.0) if m * 10 ** k >= target_um * 0.75), 10.0 ** (k + 1))


def format_length(um: float) -> str:
    if um >= 1000.0:
        return f"{um / 1000.0:g} mm"
    return f"{um * 1000.0:g} nm" if um < 1.0 else f"{um:g} µm"


def _region_mean(img, x1: int, y1: int, x2: int, y2: int) -> float:
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(img.shape[1], x2), min(img.shape[0], y2)
    return float(img[y1:y2, x1:x2].mean()) if x2 > x1 and y2 > y1 else 128.0


def draw_scale_bar_ex(img: np.ndarray, px_um: float, position: str = "bottom-right", color: str = "auto",
                      font_family: str = None, font_size: float = 0.0, font_bold: bool = False,
                      text_align: str = "auto", custom_x: float = None, custom_y: float = None, *,
                      canvas_size=None, origin=(0, 0), region_mean=None, render_scale=1.0):
    """Draw the bar and report what actually happened."""
    info = {"bar_um": None, "bar_px": None, "font_size_px": None, "too_small": False, "substituted_font": ""}
    drawn = draw_scale_bar(
        img, px_um, position, color, font_family=font_family, font_size=font_size, font_bold=font_bold,
        text_align=text_align, custom_x=custom_x, custom_y=custom_y, _info=info, canvas_size=canvas_size,
        origin=origin, region_mean=region_mean, render_scale=render_scale,
    )
    return drawn, info


def draw_scale_bar(img: np.ndarray, px_um: float, position: str = "bottom-right", color: str = "auto",
                   font_family: str = None, font_size: float = 0.0, font_bold: bool = False,
                   text_align: str = "auto", custom_x: float = None, custom_y: float = None,
                   _info: Optional[dict] = None, *, canvas_size=None, origin=(0, 0),
                   region_mean=None, render_scale=1.0) -> np.ndarray:
    """Return a copy of ``img`` (BGR) with a scale bar burned into a corner."""
    if img is None or not px_um or not math.isfinite(px_um) or px_um <= 0:
        return img
    if position not in _VALID_POSITIONS or (position == "custom" and (custom_x is None or custom_y is None)):
        position = "bottom-right"
    if color not in _VALID_COLORS:
        color = "auto"
    if text_align not in ("auto", "left", "center", "right"):
        text_align = "auto"
    if img.dtype != np.uint8:
        is_float = np.issubdtype(img.dtype, np.floating)
        peak = float(np.nanmax(img)) if (is_float and img.size) else 0.0
        is_unit_float = bool(is_float and (not math.isfinite(peak) or peak <= 1.0 + 1e-6))
        img8 = (cv2.convertScaleAbs(img, alpha=255.0 / 65535.0) if img.dtype == np.uint16
                else np.clip(np.rint(img * 255.0), 0, 255).astype(np.uint8) if is_unit_float
                else np.clip(img, 0, 255).astype(np.uint8))
        drawn = draw_scale_bar(
            img8, px_um, position, color, font_family=font_family, font_size=font_size, font_bold=font_bold,
            text_align=text_align, custom_x=custom_x, custom_y=custom_y, _info=_info, canvas_size=canvas_size,
            origin=origin, region_mean=region_mean, render_scale=render_scale,
        )
        if drawn is img8:
            return img
        mask = drawn != img8 if img.ndim == 2 else np.any(drawn != img8, axis=2)
        out = img.copy()
        if img.dtype == np.uint16:
            out[mask] = drawn[mask].astype(np.uint16) * 257
        elif is_unit_float:
            out[mask] = (drawn[mask].astype(np.float32) / 255.0).astype(img.dtype)
        else:
            out[mask] = drawn[mask].astype(img.dtype)
        return out

    layout = _scale_bar_layout(img, px_um, position, font_family, font_size, font_bold,
                               text_align, custom_x, custom_y, _info, canvas_size)
    if layout is None:
        return img
    (font, label, font_size, left, top, text_h, stroke_w, stroke, margin,
     thickness, bar_px, bar_x1, bar_x2, bar_y1, bar_y2, text_x, text_y) = layout
    if _info is not None:
        _info["font_size_px"] = font_size

    from PIL import Image, ImageDraw
    from utils.fonts import load_font_for_text
    gray, bgr = img.ndim == 2, img.ndim == 3 and img.shape[2] == 3
    canvas = img if bgr else cv2.cvtColor(img, cv2.COLOR_GRAY2RGB if gray else cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(canvas)
    draw = ImageDraw.Draw(pil)
    if color == "auto":
        mean = (region_mean((bar_x1 - margin, bar_y1 - margin, bar_px + 2 * margin, thickness + 2 * margin))
                if region_mean is not None else
                _region_mean(img, round(bar_x1 - margin - origin[0]), round(bar_y1 - margin - origin[1]),
                             round(bar_x2 + margin - origin[0]), round(bar_y2 + margin - origin[1])))
        bar_rgb = (255, 255, 255) if mean < 128 else (0, 0, 0)
    else:
        bar_rgb = (255, 255, 255) if color == "white" else (0, 0, 0)
    edge_rgb = (0, 0, 0) if bar_rgb == (255, 255, 255) else (255, 255, 255)

    scale = float(render_scale)
    bar_x1, bar_x2 = round((bar_x1 - origin[0]) * scale), round((bar_x2 - origin[0]) * scale)
    bar_y1, bar_y2 = round((bar_y1 - origin[1]) * scale), round((bar_y2 - origin[1]) * scale)
    text_x, text_y = round((text_x - origin[0]) * scale), round((text_y - origin[1]) * scale)
    draw_caption = True
    if render_scale != 1.0:
        bar_x2, bar_y2 = max(bar_x1 + 1, bar_x2), max(bar_y1 + 1, bar_y2)
        stroke, stroke_w = max(1, round(stroke * scale)), max(1, round(stroke_w * scale))
        font_size = round(font_size * scale)
        draw_caption = font_size >= 6
        if draw_caption and font is not None:
            font, _, _ = load_font_for_text(font_size, font_family, label, bold=font_bold)
            left, top = font.getbbox(label)[:2] if font is not None else (0, 0)
        text_h = round(text_h * scale)

    draw.rectangle((bar_x1 - stroke, bar_y1 - stroke, bar_x2 + stroke, bar_y2 + stroke), fill=edge_rgb)
    draw.rectangle((bar_x1, bar_y1, bar_x2 - 1, bar_y2 - 1), fill=bar_rgb)
    if draw_caption and font is not None:
        draw.text((text_x - left, text_y - top), label, font=font, fill=bar_rgb,
                  stroke_width=stroke_w, stroke_fill=edge_rgb)
    out = np.array(pil)
    if not bgr:
        out = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
    if draw_caption and font is None:
        cv2.putText(out, label, (text_x, text_y + text_h), cv2.FONT_HERSHEY_SIMPLEX,
                    font_size / 30.0, bar_rgb, stroke_w, cv2.LINE_AA)
    return out[:, :, 0] if gray else out


def _scale_bar_layout(img, px_um, position, font_family, font_size, font_bold,
                      text_align, custom_x, custom_y, _info, canvas_size):
    """Compute original-pixel geometry shared by all bar renderers."""
    h, w = img.shape[:2] if canvas_size is None else (canvas_size[1], canvas_size[0])
    thickness = min(max(2, int(round(h * 0.004))), max(1, h // 3))
    margin = min(max(10, int(round(min(h, w) * 0.02))), max(1, h // 4), max(1, w // 4))
    available_px = max(0, w - 2 * margin)
    target_um = min(w * px_um * BAR_FRACTION, available_px * px_um) if available_px > 0 else w * px_um * BAR_FRACTION
    bar_um = nice_bar_um(target_um)
    bar_px = int(round(bar_um / px_um))
    while bar_px > available_px and bar_um > 0:
        bar_um = _next_shorter_nice(bar_um)
        bar_px = int(round(bar_um / px_um))
    if bar_px < 4 or bar_px > available_px:
        if _info is not None:
            _info["too_small"], _info["bar_um"] = True, (bar_um if bar_um > 0 else None)
        return None
    if _info is not None:
        _info["bar_um"], _info["bar_px"] = bar_um, bar_px

    from utils.fonts import default_annotation_font_size, load_font_for_text
    caption_room = h - 2 * margin - thickness
    font_size = (max(6, min(int(round(float(font_size))), max(8, caption_room // 2)))
                 if font_size and float(font_size) > 0
                 else max(8, min(default_annotation_font_size(w, h), int(caption_room / 2.6))))
    label = format_length(bar_um)
    font, actual_family, substituted = load_font_for_text(font_size, font_family, label, bold=font_bold)
    if _info is not None and substituted:
        _info["substituted_font"] = f"{substituted} → {actual_family}"
    if font is None:
        label = label.replace("µ", "u")
        (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_size / 30.0, max(1, font_size // 14))
        left = top = 0
    else:
        left, top, right, bottom = font.getbbox(label)
        text_w, text_h = right - left, bottom - top

    stroke_w = max(1, font_size // 14)
    gap = max(4, font_size // 3) + stroke_w
    stroke = 1 if thickness <= 3 else 2
    if text_w + 2 * stroke_w > w or text_h + gap + thickness + 2 * stroke_w > h:
        if _info is not None:
            _info["too_small"] = True
        return None

    bar_x1 = (int(round(float(custom_x) * (w - bar_px))) if position == "custom"
              else (w - margin - bar_px) if position.endswith("right") else margin)
    bar_x2 = bar_x1 + bar_px
    eff_align = ("right" if position.endswith("right") else "left") if text_align == "auto" else text_align
    text_x = (bar_x1 if eff_align == "left"
              else bar_x1 + (bar_px - text_w) // 2 if eff_align == "center" else bar_x2 - text_w)
    if position == "custom":
        bar_y1 = int(round(float(custom_y) * (h - thickness)))
        bar_y2 = bar_y1 + thickness
        text_y = bar_y1 - gap - text_h
        if text_y < 0:
            text_y = bar_y2 + gap
    elif position.startswith("bottom"):
        bar_y2 = h - margin
        bar_y1 = bar_y2 - thickness
        text_y = bar_y1 - gap - text_h
        if text_y < 0:
            bar_y1, bar_y2, text_y = bar_y1 - text_y, min(h - 1, bar_y2 - text_y), 0
    else:
        bar_y1, bar_y2, text_y = margin, margin + thickness, margin + thickness + gap

    bar_x1 = min(max(bar_x1, stroke), w - bar_px - stroke)
    bar_x2 = bar_x1 + bar_px
    lower, upper = min(text_y - stroke_w, bar_y1 - stroke), max(text_y + text_h + stroke_w, bar_y2 + stroke)
    if upper - lower > h:
        if _info is not None:
            _info["too_small"] = True
        return None
    shift = max(0, -lower) - max(0, upper - h)
    text_y, bar_y1, bar_y2 = text_y + shift, bar_y1 + shift, bar_y2 + shift
    text_x = max(stroke_w, min(int(text_x), w - text_w - stroke_w))
    if _info is not None:
        _info["bounds"] = (min(bar_x1 - stroke, text_x - stroke_w), min(bar_y1 - stroke, text_y - stroke_w),
                           max(bar_x2 + stroke, text_x + text_w + stroke_w), max(bar_y2 + stroke, text_y + text_h + stroke_w))
        _info["bar_rect"] = (bar_x1, bar_y1, bar_px, thickness)
    return (font, label, font_size, left, top, text_h, stroke_w, stroke, margin,
            thickness, bar_px, bar_x1, bar_x2, bar_y1, bar_y2, text_x, text_y)


def applies_to(scope: str, target: str) -> bool:
    return scope == "all" or (isinstance(scope, str) and target in scope.split(","))


def remove_live_target(state: dict, target: str) -> None:
    """Subtract the requested scope from the live stack configuration."""
    if not state["enabled"]:
        return
    scope = state["target"] or "all"
    active = [kind for kind in _TARGETS if applies_to(scope, kind)]
    remaining = [kind for kind in active if not applies_to(target, kind)]
    if remaining == active:
        return
    if remaining:
        state["target"] = ",".join(remaining)
    else:
        state["enabled"] = False


def _iter_records(window):
    manager, outputs = getattr(window, "output_manager", None), getattr(window, "output_list", None)
    if manager is not None and outputs is not None:
        for row in range(outputs.count()):
            if (record := manager.record_for_row(row)) is not None:
                yield record


def capture_state(window) -> dict:
    state = {key: getattr(window, attr, default) for key, (attr, default) in _STATE_FIELDS.items()}
    outputs = {
        record.output_id: {
            "config": dict(record.scale_bar_config) if record.scale_bar_config is not None else None,
            "initialized": record.scale_bar_initialized,
        }
        for record in _iter_records(window)
    }
    if outputs or (getattr(window, "output_manager", None) is not None and getattr(window, "output_list", None) is not None):
        state["outputs"] = outputs
    return state


def restore_state(window, state) -> None:
    if not isinstance(state, dict):
        return
    for key, (attr, default) in _STATE_FIELDS.items():
        setattr(window, attr, state.get(key, default))
    saved_outputs = state.get("outputs", {})
    for record in _iter_records(window):
        if record.output_id in saved_outputs:
            saved = saved_outputs[record.output_id]
            cfg = saved["config"]
            record.scale_bar_config = dict(cfg) if cfg is not None else None
            record.scale_bar_initialized = saved["initialized"]


def _valid_px(val) -> Optional[float]:
    try:
        f = float(val) if val is not None else math.nan
    except (TypeError, ValueError):
        return None
    return f if f > 0 and math.isfinite(f) else None


def effective_px_um(window) -> Optional[float]:
    """Calibration for the CURRENT working pixels of this window."""
    if (manual := _valid_px(getattr(window, "scale_um_per_px_manual", 0.0))) is not None:
        scale = _valid_px(getattr(window, "current_scale_factor", 1.0) or 1.0)
        return manual / scale if scale is not None else None
    return _valid_px(getattr(window, "source_px_um", None))


def calibration_px_um(window, record=None) -> Optional[float]:
    """Physical µm per pixel for a record's own pixels, or the working stack."""
    if record is None:
        return effective_px_um(window)
    cfg, context = getattr(record, "scale_bar_config", None), getattr(record, "context", None)
    if isinstance(cfg, dict) and (context is not None or cfg.get("mode") == "manual" or "manual" in cfg):
        if (px_um := _valid_px(cfg.get("px_um"))) is not None:
            return px_um
    return _valid_px(getattr(context, "pixel_size_um", None)) if context is not None else None


def export_cfg(window, target: str = "output", *, record=None) -> Optional[dict]:
    """Config passed to burn() at export time; None when disabled/unknown."""
    if record is not None and getattr(record, "annotations_baked", False):
        return None
    if record is not None and getattr(record, "scale_bar_initialized", False):
        return record.scale_bar_config
    if not getattr(window, "scale_bar_enabled", False) or not applies_to(getattr(window, "scale_bar_target", "all") or "all", target):
        return None
    px_um = record.context.pixel_size_um if (record is not None and record.context is not None) else effective_px_um(window)
    if not px_um or px_um <= 0:
        return None
    return {
        "px_um": px_um,
        "position": getattr(window, "scale_bar_position", "bottom-right"),
        "color": getattr(window, "scale_bar_color", "auto"),
        "font_family": getattr(window, "scale_bar_font_family", "") or None,
        "font_size": float(getattr(window, "scale_bar_font_size", 0.0) or 0.0),
        "font_bold": bool(getattr(window, "scale_bar_font_bold", False)),
        "text_align": getattr(window, "scale_bar_text_align", "auto"),
        "custom_x": getattr(window, "scale_bar_custom_x", None),
        "custom_y": getattr(window, "scale_bar_custom_y", None),
    }


def burn(img: np.ndarray, cfg: Optional[dict], *, strict=False, **region) -> np.ndarray:
    """Apply an export config. Strict exports require a legible bar to fit."""
    if not cfg:
        return img
    if img.ndim == 3 and img.shape[2] == 4:
        raise ValueError("Scale bars on transparent images are unsupported")
    info = {} if strict else None
    drawn = draw_scale_bar(
        img, cfg["px_um"], cfg["position"], cfg["color"], font_family=cfg.get("font_family"),
        font_size=cfg.get("font_size", 0.0), font_bold=cfg.get("font_bold", False),
        text_align=cfg.get("text_align", "auto"), custom_x=cfg.get("custom_x"),
        custom_y=cfg.get("custom_y"), _info=info, **region,
    )
    if strict and info.get("too_small"):
        from locales import trans
        raise ValueError(trans.t("scalebar_too_small"))
    return drawn
