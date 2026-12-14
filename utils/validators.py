from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple, Any, Dict


class _Deferred:  # module stand-in importing its module on first attribute use
    def __init__(self, name): self._name, self._module = name, None
    def __getattr__(self, item):
        self._module = self._module or __import__(self._name, fromlist=[item])
        return getattr(self._module, item)


cv2, np = _Deferred("cv2"), _Deferred("numpy")


def normalize_kernel_size(value: int) -> int:
    value = max(1, int(value))
    return max(1, value - 1) if value % 2 == 0 else value


def intersect_roi(x: int, y: int, width: int, height: int, image_width: int, image_height: int):
    """Return the visible part of a rectangle inside the image as (x, y, w, h), or None."""
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(x + width, image_width), min(y + height, image_height)
    return None if x1 <= x0 or y1 <= y0 else (x0, y0, x1 - x0, y1 - y0)


def crop_roi(images: List[Any], roi_rect: Tuple[float, float, float, float]) -> Tuple[List[Any], None]:
    if not images:
        return images, None
    h, w = images[0].shape[:2]
    rx, ry, rw, rh = (int(v) for v in roi_rect[:4])
    region = intersect_roi(rx, ry, rw, rh, w, h)
    if region is None:
        raise ValueError(f"ROI {roi_rect} does not intersect the image {w}x{h}")
    rx, ry, rw, rh = region
    return [img[ry:ry + rh, rx:rx + rw, :] if img.ndim == 3 else img[ry:ry + rh, rx:rx + rw]
            for img in images], None


def paste_roi(result: Any, base: Any, roi_rect: Tuple[int, int, int, int]) -> Any:
    rx, ry, rw, rh = roi_rect
    if base.ndim == 3 and result.ndim == 3:
        base[ry:ry + rh, rx:rx + rw, :] = result[:rh, :rw, :]
    elif base.ndim == 2 and result.ndim == 2:
        base[ry:ry + rh, rx:rx + rw] = result[:rh, :rw]
    elif base.ndim == 3 and result.ndim == 2:
        for c in range(3):
            base[ry:ry + rh, rx:rx + rw, c] = result[:rh, :rw]
    return base


@dataclass(frozen=True)
class LabelRange:
    """A parsed 1-based frame range; ``valid`` is False on mistyped specs."""

    valid: bool
    all_frames: bool
    intervals: tuple = ()
    error: str = ""

    @property
    def frames(self):
        return tuple(sorted({f for start, end in self.intervals for f in range(start, end + 1)}))

    def matches(self, index: int) -> bool:
        if not self.valid or index < 0:
            return False
        return self.all_frames or any(start <= index + 1 <= end for start, end in self.intervals)


def parse_label_range(spec, total=None) -> LabelRange:
    """Parse a one-based range; reject malformed or unavailable frame numbers."""
    text = ("" if spec is None else str(spec)).strip()
    if not text or text.lower() == "all":
        return LabelRange(True, True)
    intervals = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            return LabelRange(False, False, (), "range_empty_part")
        start_text, sep, end_text = part.partition("-")
        try:
            start, end = (int(start_text), int(end_text)) if sep else (int(part), int(part))
        except ValueError:
            return LabelRange(False, False, (), "range_not_a_number")
        if start < 1 or end < 1:
            return LabelRange(False, False, (), "range_must_be_positive")
        if start > end:
            start, end = end, start
        if total is not None and end > total:
            return LabelRange(False, False, (), "range_out_of_bounds")
        intervals.append((start, end))
    return LabelRange(True, False, tuple(intervals))


class LabelConfig:
    def __init__(self) -> None:
        self.label_id: str = ""
        self.enabled: bool = True
        self.target: str = "registered"
        self.target_stack: int = 1
        self.format: str = "{value}"
        self.starting_value: int = 1
        self.interval: int = 1
        self.x_location: int = 20
        self.y_location: int = 80
        self.font_size: int = 80
        self.font_family: str = "Arial"
        self.text: str = ""
        self.range: str = "All"
        self.frame_ids = None
        self.output_id: str = ""
        self.transparent_bg: bool = True
        self.bg_color: Tuple[int, int, int] = (0, 0, 0)
        self.font_color: Tuple[int, int, int] = (255, 255, 255)
        self.extract_time_from_filename: bool = True

    def update_config(self, config_dict: Dict[str, Any]) -> None:
        for key, value in config_dict.items():
            if hasattr(self, key):
                setattr(self, key, bool(value) if key == "extract_time_from_filename" else value)


def _bgr_tuple(colour) -> tuple:
    try:
        values = tuple(int(round(float(c))) for c in colour)
    except (TypeError, ValueError):
        return (0, 0, 0)
    if len(values) < 3:
        values = (values + (0, 0, 0))[:3]
    return tuple(max(0, min(255, c)) for c in values[:3])


def build_label_text(format_str: str, fallback_text: str, value: int, exif_meta=None) -> str:
    """Resolve label text by expanding supported EXIF/filename/render macros."""
    from core.exif_macros import expand_exif_macros

    fmt = (format_str or "").strip() or (fallback_text or "").strip()
    if not fmt:
        return ""
    try:
        number = int(round(float(value)))
    except (TypeError, ValueError):
        number = value
    return expand_exif_macros(fmt, exif_meta, value=number).strip()


class LabelAdder:
    """Draw one label onto a BGR/uint16 image with a real system font."""

    def __init__(self) -> None:
        self.config = LabelConfig()
        self.exif_meta = None
        self.last_error = ""
        self.last_substituted_font = ""
        self.last_out_of_range = False
        self.last_bounds = None

    def add_label_to_image(self, image: np.ndarray, index: int,
                           *, validate_only: bool = False, exif_meta=None) -> np.ndarray:
        self.last_error = self.last_substituted_font = ""
        self.last_out_of_range = False
        self.last_bounds = None
        try:
            cfg = self.config
            if not cfg.enabled:
                self.last_out_of_range = True
                return image
            parsed_range = parse_label_range(cfg.range)
            if not parsed_range.valid:
                self.last_error = parsed_range.error or "range_invalid"
                return image
            if not parsed_range.matches(index):
                self.last_out_of_range = True
                return image
            current_value = int(round(float(cfg.starting_value))) + index * int(round(float(cfg.interval)))
            meta = self.exif_meta if exif_meta is None else exif_meta
            label_text = build_label_text(cfg.format, cfg.text, current_value, exif_meta=meta)
            if not label_text:
                return image
            return _draw_text_on_image(
                image, label_text, int(round(float(cfg.x_location))), int(round(float(cfg.y_location))),
                max(1, int(round(float(cfg.font_size)))), cfg.font_family,
                _bgr_tuple(cfg.bg_color), _bgr_tuple(cfg.font_color),
                transparent_bg=bool(cfg.transparent_bg),
                on_font_substituted=lambda v: setattr(self, "last_substituted_font", v),
                on_error=lambda v: setattr(self, "last_error", v),
                on_bounds=lambda v: setattr(self, "last_bounds", v),
                validate_only=validate_only,
            )
        except Exception as exc:
            import logging
            logging.getLogger("openfocus").exception("label draw failed on frame %s", index)
            self.last_error = str(exc)
            return image

    @staticmethod
    def _index_in_range(range_spec: str, index: int) -> bool:
        return parse_label_range(range_spec).matches(index)


def _draw_text_on_image(image: np.ndarray, label_text: str, x: int, y: int,
                        font_size: int, font_family: str, bg_color: tuple, font_color: tuple,
                        transparent_bg: bool = True, on_font_substituted=None,
                        on_error=None, on_bounds=None, validate_only=False) -> np.ndarray:
    if image is None or not label_text:
        return image
    if image.ndim not in (2, 3) or (image.ndim == 3 and image.shape[2] != 3):
        raise ValueError("Unsupported label image shape")
    from PIL import Image, ImageDraw
    from utils.fonts import covers_text, load_font_for_text

    font, actual_family, substituted = load_font_for_text(font_size, font_family, label_text)
    if font is not None and not covers_text(font, label_text):
        if on_error is not None:
            on_error("font_missing_glyphs")
        return image
    requested = (font_family or "").strip()
    if requested and actual_family.casefold() != requested.casefold():
        substituted = requested
    if font is None:
        if on_error is not None:
            on_error("font_unavailable")
        return image
    if substituted and on_font_substituted is not None:
        on_font_substituted(f"{requested} → {actual_family}")

    left, top, right, bottom = font.getbbox(label_text)
    text_w, text_h = max(1, right - left), max(1, bottom - top)
    height, width = image.shape[:2]
    draw_x, draw_y = int(x), int(y) - text_h
    if on_bounds is not None:
        on_bounds((draw_x, draw_y, text_w, text_h))
    pad = 0 if transparent_bg else max(3, font_size // 10)
    x0, y0 = max(0, draw_x - pad), max(0, draw_y - pad)
    x1, y1 = min(width, draw_x + text_w + pad), min(height, draw_y + text_h + pad)
    if x0 >= x1 or y0 >= y1:
        if on_error is not None:
            on_error("label_outside_image")
        return image
    mask = Image.new("L", (x1 - x0, y1 - y0), 0)
    ImageDraw.Draw(mask).text((draw_x - x0 - left, draw_y - y0 - top), label_text, font=font, fill=255)
    alpha = np.asarray(mask, dtype=np.float64) / 255.0
    if not np.any(alpha):
        if on_error is not None:
            on_error("label_outside_image")
        return image
    if validate_only:
        return image
    scale = 257.0 if image.dtype == np.uint16 else 1.0
    foreground = np.asarray(font_color, dtype=np.float64) * scale
    background = np.asarray(bg_color, dtype=np.float64) * scale
    if image.ndim == 2:
        weights = np.asarray((0.114, 0.587, 0.299))
        foreground, background = float(foreground @ weights), float(background @ weights)
    else:
        alpha = alpha[:, :, None]
    out = image.copy()
    roi = out[y0:y1, x0:x1]
    base = roi.astype(np.float64) if transparent_bg else background
    values = base * (1.0 - alpha) + foreground * alpha
    if np.issubdtype(image.dtype, np.integer):
        values = np.rint(values)
    roi[:] = values.astype(image.dtype)
    return out
