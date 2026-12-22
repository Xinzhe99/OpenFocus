"""Thread-safe Qt image decoding, watermark rendering, and WebP upload encoding for Gallery Hub."""
from __future__ import annotations

import os
from typing import Any

from PyQt6.QtCore import QRectF, QSize, Qt
from PyQt6.QtGui import QColor, QFontMetrics, QImage, QPainter, QPixmap

from core.gallery_media import (
    DEFAULT_WATERMARK_POSITION, WATERMARK_POSITIONS, prepare_gallery_upload,
)
from dialogs._gallery_common import _get, _make_font, _paint_pill
from utils.gallery_client import _accepted_kwargs
from utils.logging_setup import get_logger

_logger = get_logger(__name__)


def _array_to_uint8_rgb(arr: Any) -> Any:
    """Convert 8-bit, 16-bit, or float numpy image arrays safely to 8-bit RGB."""
    import numpy as np

    data = np.asarray(arr)
    if data.ndim == 2:
        data = np.stack([data, data, data], axis=-1)
    if data.ndim != 3 or data.shape[2] < 3:
        return None
    if data.dtype == np.uint16:
        data = (data >> 8).astype(np.uint8)
    elif np.issubdtype(data.dtype, np.floating):
        hi = float(np.nanmax(data)) if data.size else 1.0
        scale = 255.0 if hi <= 1.0 else (255.0 / 65535.0 if hi > 255.0 else 1.0)
        data = np.clip(np.rint(data * scale), 0, 255).astype(np.uint8)
    elif data.dtype != np.uint8:
        data = np.clip(data, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(data[:, :, :3][:, :, ::-1])


def _rgb_to_qimage(rgb: Any) -> QImage:
    h, w, _ = rgb.shape
    return QImage(rgb.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()


def _load_path_qimage(path: str) -> QImage:
    img = QImage()
    if not (path and os.path.isfile(path)):
        return img
    if os.path.splitext(path)[1].lower() in (".tif", ".tiff", ".png"):
        try:
            from utils.image_utils import imread_unicode
            raw = imread_unicode(path)
            if raw is not None and raw.dtype != "uint8":
                rgb = _array_to_uint8_rgb(raw)
                if rgb is not None:
                    return _rgb_to_qimage(rgb)
        except Exception as err:
            _logger.debug("16-bit decode fallback for %s: %s", path, err)
    img.load(path)
    if not img.isNull():
        return img
    try:
        import numpy as np
        from PIL import Image
        with Image.open(path) as pil_img:
            arr = np.asarray(pil_img)
            if arr.ndim == 2:
                if arr.dtype == np.uint16 or pil_img.mode.startswith("I;16"):
                    arr = (arr.astype(np.uint32) >> 8).astype(np.uint8)
                rgb = np.ascontiguousarray(np.stack([arr, arr, arr], axis=-1))
            else:
                rgb = np.ascontiguousarray(np.asarray(pil_img.convert("RGB"), dtype=np.uint8))
            return _rgb_to_qimage(rgb)
    except Exception:
        _logger.debug("PIL fallback decode failed for %s", path, exc_info=True)
        return QImage()


def _image_from_any(source: Any, *, size: QSize | None = None) -> QImage:
    """Thread-safe conversion of QImage/bytes/path/8-bit or 16-bit ndarray to QImage."""
    img = QImage()
    if isinstance(source, QImage):
        img = QImage(source)
    elif isinstance(source, QPixmap):
        img = source.toImage()
    elif isinstance(source, (bytes, bytearray)):
        img.loadFromData(bytes(source))
    elif isinstance(source, (str, os.PathLike)):
        img = _load_path_qimage(os.fspath(source))
    elif source is not None and hasattr(source, "shape"):
        try:
            rgb = _array_to_uint8_rgb(source)
            if rgb is not None:
                img = _rgb_to_qimage(rgb)
        except Exception:
            img = QImage()
    if not img.isNull() and size is not None:
        img = img.scaled(size, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
    return img


def _pixmap_from_any(source: Any, *, size: QSize | None = None) -> QPixmap:
    """Convert QPixmap, QImage, bytes, 8/16-bit ndarray, or path into QPixmap (GUI thread)."""
    if isinstance(source, QPixmap):
        pix = QPixmap(source)
        if not pix.isNull() and size is not None:
            pix = pix.scaled(size, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        return pix
    img = _image_from_any(source, size=size)
    return QPixmap.fromImage(img) if not img.isNull() else QPixmap()


def _draw_watermark_on_qimage(
    image: QImage, attribution: str, enabled: bool = False, *, position: str = DEFAULT_WATERMARK_POSITION,
) -> QImage:
    """Thread-safe ``© <attribution>`` watermark renderer on QImage (default top-left)."""
    clean_text = (attribution or "").strip()
    if image.isNull():
        return image
    if not enabled or not clean_text:
        return QImage(image)
    pos = position if position in WATERMARK_POSITIONS else DEFAULT_WATERMARK_POSITION
    result = image.convertToFormat(QImage.Format.Format_ARGB32_Premultiplied)
    label = clean_text if clean_text.startswith("©") else f"© {clean_text}"

    painter = QPainter(result)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
    font_px = max(11, min(20, int(min(result.width(), result.height()) * 0.045)))
    font = _make_font(px=font_px)
    painter.setFont(font)

    text_rect = QFontMetrics(font).boundingRect(label)
    margin = max(8, min(16, int(min(result.width(), result.height()) * 0.03)))
    box_w = min(result.width() - margin * 2, text_rect.width() + max(8, font_px // 2) * 2)
    box_h = text_rect.height() + max(4, font_px // 4) * 2
    x = max(margin, result.width() - box_w - margin) if "right" in pos else min(max(0, result.width() - box_w), margin)
    y = max(margin, result.height() - box_h - margin) if "bottom" in pos else min(max(0, result.height() - box_h), margin)
    box_rect = QRectF(float(x), float(y), float(box_w), float(box_h))

    _paint_pill(painter, box_rect, QColor(0, 0, 0, 148), QColor(0, 0, 0, 190), "", 6.0)
    painter.drawText(box_rect.adjusted(1.0, 1.0, 1.0, 1.0), Qt.AlignmentFlag.AlignCenter, label)
    painter.setPen(QColor(255, 255, 255, 242))
    painter.drawText(box_rect, Qt.AlignmentFlag.AlignCenter, label)
    painter.end()
    return result


def render_watermark_preview(
    source: Any, attribution: str, enabled: bool = False, *, position: str = DEFAULT_WATERMARK_POSITION,
) -> QPixmap:
    """Render a crisp ``© <attribution>`` watermark onto a QPixmap (default top-left)."""
    if isinstance(source, QPixmap):
        if source.isNull():
            return source
        img = source.toImage()
    else:
        img = _image_from_any(source)
        if img.isNull():
            return QPixmap()
    return QPixmap.fromImage(_draw_watermark_on_qimage(img, attribution, enabled=enabled, position=position))


def _encode_webp_pair(
    source: Any, *, attribution: str = "", watermark_enabled: bool = False,
    watermark_position: str = DEFAULT_WATERMARK_POSITION, media_helper: Any = None,
) -> tuple[bytes, bytes, dict[str, Any]]:
    """Prepare ``(thumb_webp, full_webp, meta)`` off the GUI thread."""
    prepare_fn = (
        media_helper.prepare_gallery_upload
        if media_helper is not None and hasattr(media_helper, "prepare_gallery_upload")
        else prepare_gallery_upload
    )
    upload_source = source
    if prepare_fn is prepare_gallery_upload and isinstance(source, (QImage, QPixmap)):
        qimg = source.toImage() if isinstance(source, QPixmap) else source
        if qimg.isNull():
            raise ValueError("invalid_media")
        from PIL import Image

        rgba_img = qimg.convertToFormat(QImage.Format.Format_RGBA8888)
        raw = rgba_img.constBits().asarray(rgba_img.sizeInBytes())
        upload_source = Image.frombytes("RGBA", (rgba_img.width(), rgba_img.height()), bytes(raw)).convert("RGB")
    prep_kwargs: dict[str, Any] = {"attribution": attribution, "watermark_enabled": watermark_enabled}
    prep_kwargs.update(_accepted_kwargs(prepare_fn, {"watermark_position": watermark_position}))
    prepared = prepare_fn(upload_source, **prep_kwargs)
    return (
        bytes(_get(prepared, "thumb_webp", b"")),
        bytes(_get(prepared, "main_webp", b"") or _get(prepared, "full_webp", b"")),
        {
            "width": int(_get(prepared, "width", 0) or 0),
            "height": int(_get(prepared, "height", 0) or 0),
            "exif": dict(_get(prepared, "exif", {}) or {}),
        },
    )
