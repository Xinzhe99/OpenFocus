"""Qt QPixmap/QImage conversions and stack thumbnail builders for desktop UI."""
from __future__ import annotations

from typing import List, Optional, Tuple

from PyQt6.QtGui import QImage, QPixmap

from utils.image_utils import (
    _Deferred,
    composite_transparent_for_display,
    to_display_uint8,
)
from utils.logging_setup import get_logger

np, cv2 = _Deferred("numpy"), _Deferred("cv2")


def pixmap_to_cv2(pixmap) -> Optional[object]:
    """Convert a Qt QPixmap into a contiguous BGR uint8 NumPy array."""
    try:
        qimage = pixmap.toImage().convertToFormat(QImage.Format.Format_RGBA8888)
        w, h = qimage.width(), qimage.height()
        ptr = qimage.bits()
        ptr.setsize(qimage.bytesPerLine() * h)
        return cv2.cvtColor(np.frombuffer(ptr, np.uint8).reshape((h, w, 4)), cv2.COLOR_RGBA2BGR)
    except Exception:
        get_logger(__name__).debug("QPixmap to NumPy conversion failed", exc_info=True)
        return None


def cv2_to_pixmap(
    cv2_img, *, icc_profile: bytes = b"", apply_icc: bool = True, display_profile: bytes = b"",
) -> QPixmap:
    """Make a raster pixmap, optionally rendering directly to the monitor ICC space."""
    try:
        if not apply_icc:
            from core.raw_look import finish_raw_look
            cv2_img = finish_raw_look(cv2_img, icc_profile)
        if apply_icc and (icc_profile or display_profile):
            import ui.qt_color_management  # noqa: F401 - registers Qt display backend
            from core.color_management import _qimage_for_display_pixels, convert_bgr_for_display
            converted = convert_bgr_for_display(cv2_img, icc_profile, display_profile)
            qimage = _qimage_for_display_pixels(converted) if converted is not cv2_img else None
            cv2_img = converted
            if qimage is not None:
                if cv2_img.shape[2] == 4:
                    for top in range(0, len(cv2_img), 128):
                        band = cv2_img[top:top + 128]
                        band[..., :3] = composite_transparent_for_display(band, origin=(0, top))
                        band[..., 3] = 255
                    qimage.reinterpretAsFormat(QImage.Format.Format_RGB32)
                return QPixmap.fromImage(qimage)
        if cv2_img.dtype != np.uint8:
            cv2_img = to_display_uint8(cv2_img)
        if cv2_img.ndim == 3 and cv2_img.shape[2] == 4:
            cv2_img = composite_transparent_for_display(cv2_img)
        if cv2_img.ndim == 3 and cv2_img.shape[2] == 3:
            bgr = np.ascontiguousarray(cv2_img)
            h, w = bgr.shape[:2]
            qimage = QImage(bgr.data, w, h, 3 * w, QImage.Format.Format_BGR888)
        else:
            gray = np.ascontiguousarray(cv2.cvtColor(cv2_img, cv2.COLOR_BGR2GRAY) if cv2_img.ndim == 3 else cv2_img)
            h, w = gray.shape[:2]
            qimage = QImage(gray.data, w, h, w, QImage.Format.Format_Grayscale8)
        return QPixmap.fromImage(qimage)
    except Exception:
        get_logger(__name__).debug("Pixmap rasterization failed", exc_info=True)
        return QPixmap()


def _prepare_display_img(img, max_size: Tuple[int, int]):
    from core.source_frames import display_image
    img = display_image(img)
    if img.ndim == 3 and img.shape[2] == 4:
        img = composite_transparent_for_display(img)
    h, w = img.shape[:2]
    if h <= 0 or w <= 0:
        raise ValueError(f"Invalid image dimensions: {w}x{h}")
    scale = min(max_size[0] / w, max_size[1] / h)
    return cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA) if scale < 1.0 else img


def cv_to_pixmap(cv_img, max_size: Optional[Tuple[int, int]] = None) -> QPixmap:
    """Convert a source frame or BGR array into a bounded QPixmap."""
    from core.source_frames import display_image
    return cv2_to_pixmap(_prepare_display_img(cv_img, max_size) if max_size is not None else display_image(cv_img))


def create_pixmaps(images: List, max_size: Tuple[int, int] = (800, 600)) -> List[QPixmap]:
    """Build display-sized QPixmaps for a sequence of frames."""
    return [cv_to_pixmap(img, max_size) for img in images]


def create_thumbnails(images: List, thumb_size: int = 40) -> List[QPixmap]:
    """Build square thumbnail QPixmaps for ready frames, empty QPixmap for unready ones."""
    from core.source_frames import preview_ready
    thumbnails = []
    for img in images:
        if not preview_ready(img):
            thumbnails.append(QPixmap())
        else:
            from core.raw_look import finish_preview
            small = to_display_uint8(finish_preview(img, _prepare_display_img(img, (thumb_size, thumb_size))))
            thumbnails.append(cv_to_pixmap(small, (thumb_size, thumb_size)))
    return thumbnails
