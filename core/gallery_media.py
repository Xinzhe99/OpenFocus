"""Client-side media preparation for OpenFocus Gallery. Purely local; zero network I/O."""
from __future__ import annotations

import hashlib
import io
import math
import numbers
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Union

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from utils.fonts import load_font_for_text
from utils.image_utils import imwrite_auto, read_image_exif, to_display_uint8
from utils.logging_setup import get_logger
from utils.raw_exif import read_raw_exif_bytes

_logger = get_logger(__name__)

DEFAULT_MAX_LONG_EDGE, DEFAULT_THUMB_LONG_EDGE = 2560, 480
DEFAULT_MAIN_QUALITY, DEFAULT_THUMB_QUALITY = 84, 78
DEFAULT_MAX_MAIN_BYTES, DEFAULT_MAX_THUMB_BYTES = 2 * 1024 * 1024, 256 * 1024
DEFAULT_WATERMARK_POSITION = "top_left"
WATERMARK_POSITIONS: tuple[str, ...] = ("top_left", "top_right", "bottom_left", "bottom_right")
_EXIF_IFD, _DNG_UNIQUE_CAMERA_MODEL = 0x8769, 50708
_PUBLIC_EXIF_TEXT_FIELDS = ("make", "model", "camera", "lens", "focal_length", "aperture", "shutter", "date_time")

def filter_public_exif(metadata: Optional[Mapping]) -> dict:
    """Keep only the scalar camera and exposure fields Gallery publishes."""
    if not isinstance(metadata, Mapping):
        return {}
    summary = {f: text for f in _PUBLIC_EXIF_TEXT_FIELDS
               if isinstance((val := metadata.get(f)), str) and (text := _clean_text(val))}
    iso = metadata.get("iso")
    if isinstance(iso, str):
        iso = _clean_text(iso).upper().removeprefix("ISO ")
    if isinstance(iso, (str, numbers.Real)) and (val := _as_positive_int(iso)) is not None:
        summary["iso"] = val
    return summary

def format_exif_summary(exif: Optional[Mapping[str, Any]]) -> str:
    """Format camera / lens / exposure metadata into one compact EXIF line."""
    if not isinstance(exif, Mapping) or not exif:
        return ""
    camera = str(exif.get("camera") or "").strip() or _format_camera(
        str(exif.get("make") or "").strip(), str(exif.get("model") or "").strip())
    parts = [v for v in (camera, *(str(exif.get(k) or "").strip()
                                   for k in ("lens", "focal_length", "aperture", "shutter"))) if v]
    if iso := str(exif.get("iso") or "").strip():
        parts.append(iso if iso.upper().startswith("ISO") else f"ISO {iso}")
    return " \u00b7 ".join(parts)

@dataclass(frozen=True)
class PreparedGalleryUpload:
    """Result of local client-side upload media preparation."""

    main_webp: bytes
    thumb_webp: bytes
    width: int
    height: int
    thumb_width: int
    thumb_height: int
    full_bytes: int
    thumb_bytes: int
    sha256: str
    thumb_sha256: str
    exif: dict
    watermark_enabled: bool = False
    watermark_position: str = DEFAULT_WATERMARK_POSITION
    attribution: str = ""
    main_quality: int = DEFAULT_MAIN_QUALITY
    thumb_quality: int = DEFAULT_THUMB_QUALITY

def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        value = value.split(b"\x00", 1)[0].decode("utf-8", errors="replace")
    return " ".join(str(value).replace("\x00", "").strip().split())

def _as_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (tuple, list)):
        if len(value) == 2 and all(isinstance(x, numbers.Real) for x in value):
            if (den := float(value[1])) == 0.0:
                return None
            return num if math.isfinite(num := float(value[0]) / den) else None
        return _as_float(value[0]) if value else None
    try:
        num = float(value)
    except (TypeError, ValueError, ZeroDivisionError, OverflowError):
        return None
    return num if math.isfinite(num) else None

def _as_positive_int(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (tuple, list)):
        return next((p for item in value if (p := _as_positive_int(item)) is not None), None)
    num = _as_float(value)
    return int(round(num)) if num is not None and num > 0 else None

def _format_decimal(value: float, places: int = 1) -> str:
    rounded = round(value, places)
    if abs(rounded - round(rounded)) < 1e-6:
        return str(int(round(rounded)))
    return f"{rounded:.{places}f}".rstrip("0").rstrip(".")

def _format_camera(make: str, model: str) -> str:
    if make and model:
        first_word = make.split()[0]
        if (model.casefold().startswith(make.casefold())
                or (len(first_word) >= 3 and model.casefold().startswith(first_word.casefold() + " "))):
            return model
        return f"{make} {model}"
    return model or make

def _format_shutter(seconds: float) -> str:
    if seconds <= 0:
        return ""
    if seconds >= 1.0:
        return f"{_format_decimal(seconds, 1)}s"
    nearest = round(reciprocal := 1.0 / seconds)
    if seconds < 0.3 or (nearest >= 2 and abs(reciprocal - nearest) / nearest < 0.05):
        return f"1/{max(1, int(nearest))}s"
    return f"{_format_decimal(seconds, 2)}s"

def _summary_from_pil_exif(exif_obj: Image.Exif) -> dict:
    if not exif_obj or not len(exif_obj):
        return {}
    if isinstance(raw_sub := exif_obj.get(_EXIF_IFD), dict):
        sub = dict(raw_sub)
    else:
        try:
            sub = dict(exif_obj.get_ifd(_EXIF_IFD))
        except Exception:
            sub = {}
    make = _clean_text(exif_obj.get(271))
    model = _clean_text(exif_obj.get(272)) or _clean_text(exif_obj.get(_DNG_UNIQUE_CAMERA_MODEL))
    lens_make, lens_model = _clean_text(sub.get(0xA433)), _clean_text(sub.get(0xA434))
    lens = ((lens_model if lens_model.casefold().startswith(lens_make.casefold()) else f"{lens_make} {lens_model}")
            if (lens_make and lens_model) else (lens_model or lens_make))
    focal_val = _as_float(sub.get(0x920A)) or _as_float(sub.get(0xA405))
    aperture_val = _as_float(sub.get(0x829D))
    if (aperture_val is None or aperture_val <= 0) and (av := _as_float(sub.get(0x9202))) is not None:
        aperture_val = 2.0 ** (av / 2.0)
    shutter_val = _as_float(sub.get(0x829A))
    if (shutter_val is None or shutter_val <= 0) and (tv := _as_float(sub.get(0x9201))) is not None:
        shutter_val = 2.0 ** (-tv)
    iso = next((v for t in (0x8827, 0x8832, 0x8831, 0x8833) if (v := _as_positive_int(sub.get(t))) is not None), None)
    pairs = (
        ("make", make), ("model", model), ("camera", _format_camera(make, model)), ("lens", lens),
        ("focal_length", f"{_format_decimal(focal_val, 1)}mm" if focal_val and focal_val > 0 else ""),
        ("aperture", f"f/{_format_decimal(aperture_val, 1)}" if aperture_val and aperture_val > 0 else ""),
        ("shutter", _format_shutter(shutter_val) if shutter_val and shutter_val > 0 else ""), ("iso", iso),
        ("date_time", _clean_text(sub.get(0x9003)) or _clean_text(sub.get(0x9004)) or _clean_text(exif_obj.get(306))),
    )
    return {k: v for k, v in pairs if v not in ("", None)}

def _summary_from_exif_bytes(raw: bytes) -> dict:
    if not raw:
        return {}
    exif = Image.Exif()
    exif.load(raw)
    return _summary_from_pil_exif(exif)

def _pil_or_raw_summary(open_arg, raw_arg) -> dict:
    try:
        with Image.open(open_arg) as img:
            if summary := _summary_from_pil_exif(read_image_exif(img)):
                return summary
    except Exception:
        _logger.debug('PIL EXIF summary extraction failed', exc_info=True)
    return _summary_from_exif_bytes(read_raw_exif_bytes(raw_arg))

def _extract_summary_from_source(path_or_bytes) -> dict:
    if path_or_bytes is None:
        return {}
    if isinstance(path_or_bytes, Image.Exif):
        return _summary_from_pil_exif(path_or_bytes)
    if isinstance(path_or_bytes, Image.Image):
        try:
            return _summary_from_pil_exif(read_image_exif(path_or_bytes))
        except Exception:
            _logger.debug('PIL EXIF summary failed', exc_info=True)
            return {}
    if isinstance(path_or_bytes, (bytes, bytearray, memoryview)):
        if not (raw := bytes(path_or_bytes)):
            return {}
        if raw.startswith(b"Exif\x00\x00"):
            return _summary_from_exif_bytes(raw)
        if raw.startswith((b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+")):
            import tifffile
            from core.image_loader import _tiff_page_exif, tiff_source_pages
            with tifffile.TiffFile(io.BytesIO(raw)) as tif:
                if not tif.is_dng and tif.pages and tif.pages[0].imagewidth:
                    entry = next(tiff_source_pages(tif), None)
                    return {} if entry is None else _summary_from_exif_bytes(
                        _tiff_page_exif(tif, entry[1], "<TIFF bytes>"))
            return _summary_from_exif_bytes(read_raw_exif_bytes(raw))
        return _pil_or_raw_summary(io.BytesIO(raw), raw)
    try:
        path_str = os.fspath(path_or_bytes)
    except TypeError:
        return {}
    if not path_str or not os.path.isfile(path_str):
        return {}
    from core.image_loader import _read_safe_exif, is_raw_source
    if os.path.splitext(path_str)[1].lower() in (".tif", ".tiff"):
        return _summary_from_exif_bytes(_read_safe_exif(path_str))
    if is_raw_source(path_str):
        return _summary_from_exif_bytes(read_raw_exif_bytes(path_str))
    return _pil_or_raw_summary(path_str, path_str)

def extract_exif_summary(path_or_bytes) -> dict:
    """Extract a clean camera/exposure EXIF summary dict from image files or bytes."""
    try:
        return _extract_summary_from_source(path_or_bytes)
    except Exception:
        _logger.debug('EXIF summary extraction failed', exc_info=True)
        return {}

def _format_watermark_label(attribution: str) -> str:
    clean = _clean_text(attribution)
    if clean.startswith("©"):
        clean = clean[1:].strip()
    return f"© {clean}" if clean else ""

def render_watermark(image_bgr_or_rgb: np.ndarray, attribution: str, enabled: bool = False, *,
                     position: str = DEFAULT_WATERMARK_POSITION) -> np.ndarray:
    """Render a crisp ``© <attribution>`` watermark on an image without mutating input."""
    if not enabled or image_bgr_or_rgb is None or not (label := _format_watermark_label(attribution)):
        return image_bgr_or_rgb
    pos = position if position in WATERMARK_POSITIONS else DEFAULT_WATERMARK_POSITION
    arr = np.asarray(image_bgr_or_rgb)
    if arr.ndim not in (2, 3) or arr.shape[0] < 8 or arr.shape[1] < 8:
        return image_bgr_or_rgb
    h, w = arr.shape[:2]
    margin = max(6, min(40, round((short_edge := min(h, w)) * 0.02)))
    font_px, max_badge_w = max(11, min(36, round(short_edge * 0.024))), max(16, int(w - 2 * margin))
    text_w, text_h, bbox = 0, 0, (0, 0, 0, 0)
    while font_px >= 9:
        if (font := load_font_for_text(font_px, "", label)[0]) is None:
            return arr.copy()
        bbox = ImageDraw.Draw(Image.new("RGBA", (1, 1))).textbbox((0, 0), label, font=font)
        text_w, text_h = max(1, bbox[2] - bbox[0]), max(1, bbox[3] - bbox[1])
        if text_w + 2 * max(6, round(font_px * 0.45)) <= max_badge_w or font_px == 9:
            break
        font_px = max(9, font_px - 2)
    pad_x, pad_y, shadow = max(5, round(font_px * 0.45)), max(3, round(font_px * 0.28)), max(1, round(font_px * 0.06))
    badge_w, badge_h = min(w, text_w + 2 * pad_x + shadow), min(h, text_h + 2 * pad_y + shadow)
    if badge_w <= 0 or badge_h <= 0:
        return arr.copy()
    overlay = Image.new("RGBA", (badge_w, badge_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    draw.rounded_rectangle((0, 0, badge_w - 1, badge_h - 1),
                           radius=max(3, min(badge_h // 2, round(font_px * 0.35))), fill=(0, 0, 0, 112))
    tx, ty = pad_x - bbox[0], pad_y - bbox[1]
    draw.text((tx + shadow, ty + shadow), label, font=font, fill=(0, 0, 0, 175))
    draw.text((tx, ty), label, font=font, fill=(255, 255, 255, 238))
    ov = np.asarray(overlay, dtype=np.float32)
    x1 = max(0, w - margin - badge_w) if pos.endswith("right") else min(max(0, w - badge_w), margin)
    y1 = max(0, h - margin - badge_h) if pos.startswith("bottom") else min(max(0, h - badge_h), margin)
    x2, y2 = min(w, x1 + badge_w), min(h, y1 + badge_h)
    alpha, rgb_val = ov[:y2 - y1, :x2 - x1, 3:4] / 255.0, ov[:y2 - y1, :x2 - x1, 0:1]
    out = arr.copy()
    roi = out[y1:y2, x1:x2]
    fg = rgb_val * (257.0 if arr.dtype == np.uint16 else (1.0 / 255.0 if arr.dtype.kind == "f" else 1.0))
    a, f = (alpha[:, :, 0], fg[:, :, 0]) if roi.ndim == 2 else (alpha, fg)
    target = roi if roi.ndim == 2 else roi[:, :, :min(3, roi.shape[2])]
    blended = target.astype(np.float32) * (1.0 - a) + f * a
    target[:] = (np.clip(blended, 0.0, 1.0) if arr.dtype.kind == "f"
                 else np.clip(np.rint(blended), 0, 65535 if arr.dtype == np.uint16 else 255)).astype(arr.dtype)
    return out

def _to_rgb_uint8(image: np.ndarray, *, source_is_rgb: bool = False) -> np.ndarray:
    arr = to_display_uint8(np.asarray(image))
    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    if arr.ndim == 3 and arr.shape[2] == 4:
        rgb = (arr[:, :, :3] if source_is_rgb else cv2.cvtColor(arr[:, :, :3], cv2.COLOR_BGR2RGB)).astype(np.float32)
        a = arr[:, :, 3:4].astype(np.float32) / 255.0
        return np.clip(np.rint(rgb * a + 255.0 * (1.0 - a)), 0, 255).astype(np.uint8)
    if arr.ndim == 3 and arr.shape[2] == 3:
        return np.ascontiguousarray(arr) if source_is_rgb else cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    raise ValueError(f"Unsupported image shape for gallery media: {arr.shape}")

def _resize_long_edge(rgb: np.ndarray, max_long_edge: int) -> np.ndarray:
    if max_long_edge <= 0:
        raise ValueError("max_long_edge must be positive")
    h, w = rgb.shape[:2]
    if (long_edge := max(h, w)) <= max_long_edge:
        return rgb
    scale = max_long_edge / float(long_edge)
    return cv2.resize(rgb, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)

def _encode_webp(rgb: np.ndarray, *, quality: int, method: int = 4) -> bytes:
    buf = io.BytesIO()
    with Image.fromarray(rgb, mode="RGB") as pil_img:
        pil_img.save(buf, format="WEBP", quality=int(quality), method=int(method))
    return buf.getvalue()

def _encode_bounded_webp(
    rgb: np.ndarray, *, initial_quality: int, max_bytes: int, min_step_q: int,
    tail_steps: tuple[int, ...], min_edge: int, resize_qualities: tuple[int, ...], error_label: str,
) -> tuple[bytes, int, int, int]:
    current, q = rgb, max(1, min(100, int(initial_quality)))
    data = _encode_webp(current, quality=q, method=4)
    if max_bytes <= 0 or len(data) <= max_bytes:
        return data, current.shape[1], current.shape[0], q
    for candidate_q in (*range(q - 6, min_step_q, -6), *tail_steps):
        if len(data := _encode_webp(current, quality=candidate_q, method=6)) <= max_bytes:
            return data, current.shape[1], current.shape[0], candidate_q
    while len(data) > max_bytes and max(current.shape[:2]) > min_edge:
        current = _resize_long_edge(current, max(min_edge, int(max(current.shape[:2]) * 0.85)))
        for rq in resize_qualities:
            if len(data := _encode_webp(current, quality=rq, method=6)) <= max_bytes:
                return data, current.shape[1], current.shape[0], rq
    if len(data) > max_bytes:
        raise ValueError(f"{error_label} cannot fit within {max_bytes} bytes")
    return data, current.shape[1], current.shape[0], 1

def _encode_bounded_webp_thumb(thumb_rgb: np.ndarray, *, initial_quality: int, max_bytes: int):
    return _encode_bounded_webp(thumb_rgb, initial_quality=initial_quality, max_bytes=max_bytes, min_step_q=9,
                                tail_steps=(8, 5, 2, 1), min_edge=1, resize_qualities=(1,), error_label="Gallery thumbnail")

def _encode_bounded_webp_main(main_rgb: np.ndarray, *, initial_quality: int, max_bytes: int):
    return _encode_bounded_webp(main_rgb, initial_quality=initial_quality, max_bytes=max_bytes, min_step_q=39,
                                tail_steps=(34, 28, 20, 12, 6, 1), min_edge=64, resize_qualities=(50, 20),
                                error_label="Gallery image")

def prepare_gallery_upload(
    source: Union[str, os.PathLike, np.ndarray, Image.Image], *, attribution: str = "",
    watermark_enabled: bool = False, watermark_position: str = DEFAULT_WATERMARK_POSITION,
    max_long_edge: int = DEFAULT_MAX_LONG_EDGE, thumb_long_edge: int = DEFAULT_THUMB_LONG_EDGE,
    quality: int = DEFAULT_MAIN_QUALITY, thumb_quality: int = DEFAULT_THUMB_QUALITY,
    max_main_bytes: int = DEFAULT_MAX_MAIN_BYTES, max_thumb_bytes: int = DEFAULT_MAX_THUMB_BYTES,
    source_is_rgb: bool = False, exif: Optional[dict] = None,
) -> PreparedGalleryUpload:
    """Prepare a local image for Gallery upload (zero network I/O)."""
    metadata = exif if (exif is not None or isinstance(source, np.ndarray)) else extract_exif_summary(source)
    if isinstance(source, np.ndarray):
        rgb = _to_rgb_uint8(source, source_is_rgb=source_is_rgb)
    elif isinstance(source, Image.Image):
        rgb = np.asarray(source.convert("RGB"), dtype=np.uint8)
    else:
        if not os.path.isfile(path_str := os.fspath(source)):
            raise FileNotFoundError(f"Gallery upload source not found: {path_str}")
        from core.image_loader import decode_image
        if (decoded := decode_image(path_str, allow_transparent_png=True)) is None:
            with Image.open(path_str) as pil_img:
                rgb = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)
        else:
            rgb = _to_rgb_uint8(decoded, source_is_rgb=False)
    pos = watermark_position if watermark_position in WATERMARK_POSITIONS else DEFAULT_WATERMARK_POSITION
    main_rgb = _resize_long_edge(rgb, max_long_edge)
    if watermark_enabled and _format_watermark_label(attribution):
        main_rgb = render_watermark(main_rgb, attribution, enabled=True, position=pos)
    main_webp, main_w, main_h, actual_main_q = _encode_bounded_webp_main(
        main_rgb, initial_quality=quality, max_bytes=max_main_bytes)
    thumb_webp, thumb_w, thumb_h, actual_thumb_q = _encode_bounded_webp_thumb(
        _resize_long_edge(main_rgb, thumb_long_edge), initial_quality=thumb_quality, max_bytes=max_thumb_bytes)
    return PreparedGalleryUpload(
        main_webp=main_webp, thumb_webp=thumb_webp, width=int(main_w), height=int(main_h),
        thumb_width=int(thumb_w), thumb_height=int(thumb_h), full_bytes=len(main_webp), thumb_bytes=len(thumb_webp),
        sha256=hashlib.sha256(main_webp).hexdigest(), thumb_sha256=hashlib.sha256(thumb_webp).hexdigest(),
        exif=filter_public_exif(metadata), watermark_enabled=bool(watermark_enabled), watermark_position=pos,
        attribution=_clean_text(attribution), main_quality=actual_main_q, thumb_quality=actual_thumb_q,
    )

def convert_webp_to_jpeg(
    webp_bytes_or_path: Union[bytes, bytearray, memoryview, str, os.PathLike],
    dest_path: Union[str, os.PathLike], *, quality: int = 94, exif_bytes: Optional[bytes] = None,
) -> Path:
    """Convert WebP bytes or file to a universal JPEG via atomic temp-file replace."""
    dest = Path(dest_path)
    if dest.suffix.lower() not in (".jpg", ".jpeg", ".jpe", ".jfif"):
        raise ValueError("Gallery JPEG destination requires a JPEG extension")
    dest.parent.mkdir(parents=True, exist_ok=True)
    jpeg_quality = max(1, min(100, int(quality)))
    source_ctx = (io.BytesIO(bytes(webp_bytes_or_path))
                  if isinstance(webp_bytes_or_path, (bytes, bytearray, memoryview)) else os.fspath(webp_bytes_or_path))
    with Image.open(source_ctx) as img:
        embedded_exif = img.info.get("exif", b"") if exif_bytes is None else exif_bytes
        ImageOps.exif_transpose(img, in_place=True)
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            with img.convert("RGBA") as rgba, Image.new("RGB", rgba.size, "white") as bg:
                bg.paste(rgba, mask=rgba.getchannel("A"))
                rgb_arr = np.asarray(bg)
        elif img.mode == "RGB":
            rgb_arr = np.asarray(img)
        else:
            with img.convert("RGB") as rgb:
                rgb_arr = np.asarray(rgb)
        bgr = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR)
    params = [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]
    if jpeg_quality >= 92 and hasattr(cv2, "IMWRITE_JPEG_SAMPLING_FACTOR_444"):
        params += [cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]
    if not imwrite_auto(str(dest), bgr, params, exif=embedded_exif or b"", raise_on_error=True):
        raise OSError(f"Unable to write Gallery JPEG: {dest}")
    return dest
