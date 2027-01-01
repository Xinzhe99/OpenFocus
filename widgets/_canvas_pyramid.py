"""Shared bounded DisplayPyramid cache & zero-copy BGRA32 QImage viewport renderer.

Provides reusable C++17 tile/mipmap canvas acceleration for zoomable desktop
preview surfaces (`widgets/magnifier_label.py`, `widgets/compare_canvas.py`,
`dialogs/compare.py`) with automatic fallback when `_openfocus_native` is absent
and deterministic cleanup via `WeakSet` + `atexit`.
"""
from __future__ import annotations

import atexit
import math
import sys
from typing import Any, Optional
import weakref

from PyQt6.QtCore import QRectF
from PyQt6.QtGui import QColor, QImage, QPainter, QPixmap

PYRAMID_MAX_BYTES = 256 * 1024 * 1024
DEFAULT_MIN_PIXELS = 1_000_000

_LIVE_CACHES: "weakref.WeakSet[CanvasPyramidCache]" = weakref.WeakSet()


def _release_all_caches() -> None:
    for cache in list(_LIVE_CACHES):
        cache.release(keep_external=False)


atexit.register(_release_all_caches)


def pixmap_to_pyramid(
    pixmap: Optional[QPixmap],
    *,
    max_bytes: int = PYRAMID_MAX_BYTES,
    min_pixels: int = 0,
    require_native: bool = True,
):
    """Build a bounded BGRA32 ``DisplayPyramid`` from a ``QPixmap``."""
    if pixmap is None or pixmap.isNull() or sys.byteorder != "little":
        return None
    w, h = pixmap.width(), pixmap.height()
    if w <= 0 or h <= 0 or w * h < min_pixels or (w * h * 4 * 4) // 3 > max_bytes:
        return None
    import numpy as np
    from core.canvas_engine import DisplayPyramid, native_canvas_available

    if require_native and not native_canvas_available():
        return None
    qimg = pixmap.toImage()
    if qimg.format() != QImage.Format.Format_ARGB32:
        qimg = qimg.convertToFormat(QImage.Format.Format_ARGB32)
    bpl = qimg.bytesPerLine()
    if bpl < w * 4 or bpl % 4 != 0:
        return None
    bits = qimg.constBits()
    bits.setsize(bpl * h)
    arr = np.frombuffer(bits, dtype=np.uint8).reshape((h, bpl // 4, 4))[:, :w, :]
    return DisplayPyramid(arr, pixel_format="bgra", min_dim=256)


def array_to_pyramid(
    image: Any,
    *,
    max_bytes: int = PYRAMID_MAX_BYTES,
    min_pixels: int = DEFAULT_MIN_PIXELS,
):
    """Build a bounded native ``DisplayPyramid`` from an in-memory NumPy image."""
    if sys.byteorder != "little":
        return None
    import numpy as np

    if not isinstance(image, np.ndarray) or image.dtype not in (np.uint8, np.uint16):
        return None
    if image.ndim not in (2, 3) or (image.ndim == 3 and image.shape[2] not in (1, 3, 4)):
        return None
    from core.canvas_engine import DisplayPyramid, native_canvas_available

    if not native_canvas_available():
        return None
    h, w = image.shape[:2]
    if w <= 0 or h <= 0 or w * h < min_pixels or (w * h * 4 * 4) // 3 > max_bytes:
        return None
    if image.ndim == 2 or image.shape[2] == 1:
        fmt = "gray"
    elif image.shape[2] == 4:
        fmt = "bgra"
    else:
        fmt = "bgr"
    return DisplayPyramid(image, pixel_format=fmt, min_dim=256)


def compare_array_pyramid(
    frame: Any,
    *,
    metadata: Any = None,
    icc_profile: bytes = b"",
    display_profile: bytes = b"",
    apply_icc: bool = True,
    min_pixels: int = DEFAULT_MIN_PIXELS,
):
    """Build a bounded ``DisplayPyramid`` for an unmanaged in-memory compare image."""
    from core.raw_look import is_raw_look
    if metadata is not None or is_raw_look(icc_profile) or (apply_icc and (icc_profile or display_profile)):
        return None
    return array_to_pyramid(frame, min_pixels=min_pixels)


def compare_entry_pyramid(
    entry: Optional[dict[str, Any]],
    *,
    metadata: Any = None,
    icc_profile: bytes = b"",
    display_profile: bytes = b"",
    apply_icc: bool = True,
    peer_entries: Any = (),
    max_total_bytes: int = PYRAMID_MAX_BYTES,
    priority: bool = False,
):
    """Lazily cache a bounded ``DisplayPyramid`` on a CompareDialog result entry."""
    if not entry:
        return None
    image = entry.get("image")
    key = (id(image), metadata is not None, bool(apply_icc), icc_profile, display_profile)
    if entry.get("_pyramid_key") == key:
        return entry.get("pyramid")
    est = 0
    shape = getattr(image, "shape", None)
    if shape is not None and len(shape) >= 2:
        est = (int(shape[0]) * int(shape[1]) * 4 * 4) // 3
    if est > max_total_bytes:
        entry["_pyramid_key"], entry["pyramid"] = key, None
        return None
    if peer_entries and est > 0:
        peers = [e for e in peer_entries if e is not entry and e.get("pyramid") is not None]
        used = sum(int(e["pyramid"].memory_bytes) for e in peers)
        if used + est > max_total_bytes:
            if not priority:
                return None
            for peer in peers:
                used -= int(peer["pyramid"].memory_bytes)
                peer["pyramid"] = None
                peer.pop("_pyramid_key", None)
                if used + est <= max_total_bytes:
                    break
            if used + est > max_total_bytes:
                return None
    pyr = compare_array_pyramid(
        image, metadata=metadata, icc_profile=icc_profile,
        display_profile=display_profile, apply_icc=apply_icc,
    )
    entry["_pyramid_key"] = key
    entry["pyramid"] = pyr
    return pyr


def compare_dialog_entry_pyramid(dialog: Any, entry: Optional[dict[str, Any]], *, priority: bool = False):
    """Resolve and lazily cache a bounded ``DisplayPyramid`` for a ``CompareDialog`` entry."""
    if not entry:
        return None
    from ui.display_profiles import display_profile_for

    metadata = dialog._calibration.get("linear_dng_metadata")
    record = entry.get("record")
    icc = record.context.icc_profile if record is not None else dialog._calibration.get("icc_profile", b"")
    apply_icc = bool(getattr(dialog.window_main, "enable_ui_icc_preview", True))
    disp = display_profile_for(dialog) if apply_icc else b""
    return compare_entry_pyramid(
        entry, metadata=metadata, icc_profile=icc if metadata is None else b"",
        display_profile=disp, apply_icc=apply_icc,
        peer_entries=dialog._results.values(), priority=priority,
    )


class CanvasPyramidCache:
    """Bounded per-widget ``DisplayPyramid`` and reusable BGRA32 ``QImage`` pair."""

    def __init__(
        self,
        *,
        min_pixels: int = DEFAULT_MIN_PIXELS,
        max_bytes: int = PYRAMID_MAX_BYTES,
    ) -> None:
        self.pyramid: Any = None
        self.pyramid_key: Optional[tuple[str, int]] = None
        self.buf: Any = None
        self.qimage: Optional[QImage] = None
        self._qimage_rgb32: Optional[QImage] = None
        self._loupe_buf: Any = None
        self._loupe_qimage: Optional[QImage] = None
        self.use_native: Optional[bool] = None
        self.min_pixels = int(min_pixels)
        self.max_bytes = int(max_bytes)
        _LIVE_CACHES.add(self)

    def enabled(self) -> bool:
        if self.use_native is not None:
            return bool(self.use_native)
        from core.canvas_engine import native_canvas_available

        return native_canvas_available()

    def release(self, *, keep_external: bool = False) -> None:
        self.qimage = None
        self._qimage_rgb32 = None
        self.buf = None
        self._loupe_qimage = None
        self._loupe_buf = None
        if not keep_external or self.pyramid_key is None or self.pyramid_key[0] != "external":
            self.pyramid = None
            self.pyramid_key = None

    def sync(self, pixmap: Optional[QPixmap], external_pyramid: Any = None) -> None:
        if external_pyramid is not None:
            self.pyramid = external_pyramid
            self.pyramid_key = ("external", id(external_pyramid))
            return
        if pixmap is None or pixmap.isNull():
            self.pyramid = None
            self.pyramid_key = None
            return
        key = ("pixmap", int(pixmap.cacheKey()))
        if self.pyramid_key != key:
            self.pyramid = None
            self.pyramid_key = None

    def ensure_pyramid(self, pixmap: Optional[QPixmap]):
        if not self.enabled():
            return None
        if self.pyramid is not None:
            return self.pyramid
        if pixmap is None or pixmap.isNull():
            return None
        pyr = pixmap_to_pyramid(pixmap, max_bytes=self.max_bytes, min_pixels=self.min_pixels)
        if pyr is not None:
            self.pyramid = pyr
            self.pyramid_key = ("pixmap", int(pixmap.cacheKey()))
        return pyr

    def has_external_for_size(self, size: Any) -> bool:
        if not self.enabled() or self.pyramid is None:
            return False
        if self.pyramid_key is None or self.pyramid_key[0] != "external" or size is None:
            return False
        if hasattr(size, "width"):
            sw, sh = float(size.width()), float(size.height())
        else:
            sw, sh = float(size[0]), float(size[1])
        return sw > 0.0 and sh > 0.0 and self.pyramid.width >= int(sw) and self.pyramid.height >= int(sh)

    def ensure_buffer(self, pw: int, ph: int):
        if self.buf is None or self.buf.shape != (ph, pw, 4):
            import numpy as np

            self.qimage = None
            self._qimage_rgb32 = None
            buf = np.empty((ph, pw, 4), dtype=np.uint8)
            self.buf = buf
            self.qimage = QImage(buf.data, pw, ph, pw * 4, QImage.Format.Format_ARGB32)
            self._qimage_rgb32 = QImage(buf.data, pw, ph, pw * 4, QImage.Format.Format_RGB32)
        return self.buf, self.qimage

    def _ensure_loupe_buffer(self, pw: int, ph: int):
        if self._loupe_buf is None or self._loupe_buf.shape != (ph, pw, 4):
            import numpy as np

            self._loupe_qimage = None
            buf = np.empty((ph, pw, 4), dtype=np.uint8)
            self._loupe_buf = buf
            self._loupe_qimage = QImage(buf.data, pw, ph, pw * 4, QImage.Format.Format_ARGB32)
        return self._loupe_buf, self._loupe_qimage

    def render_viewport(
        self,
        painter: QPainter,
        pyr: Any,
        *,
        pw: int,
        ph: int,
        dpr: float,
        src_x: float,
        src_y: float,
        zoom: float,
        interp: str = "auto",
        bg_bgra: tuple[int, int, int, int] = (0, 0, 0, 0),
        opaque: bool = True,
        use_rgb32: Optional[bool] = None,
        fill_bg: Optional[QColor] = None,
        fill_rect: Optional[QRectF] = None,
        target_rect: Optional[QRectF] = None,
    ) -> bool:
        if pyr is None or pw <= 0 or ph <= 0 or not (zoom > 0.0):
            return False
        buf, qimg = self.ensure_buffer(pw, ph)
        from core.canvas_engine import render_viewport_bgra

        render_viewport_bgra(
            pyr, buf, src_x=src_x, src_y=src_y, zoom=zoom, interp=interp, bg_bgra=bg_bgra,
        )
        blit_img = self._qimage_rgb32 if (use_rgb32 if use_rgb32 is not None else opaque) and self._qimage_rgb32 is not None else qimg
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        if opaque:
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
        elif fill_bg is not None and fill_rect is not None:
            painter.fillRect(fill_rect, fill_bg)
        if target_rect is not None:
            painter.drawImage(target_rect, blit_img)
        elif dpr == 1.0:
            painter.drawImage(0, 0, blit_img)
        else:
            painter.drawImage(QRectF(0.0, 0.0, pw / dpr, ph / dpr), blit_img)
        painter.restore()
        return True

    def render_to_backing(
        self,
        result: QPixmap,
        pixmap: Optional[QPixmap],
        *,
        x: float,
        y: float,
        scaled_w: float,
        scaled_h: float,
        dpr: float,
        interactive: bool,
        full_opaque: bool,
    ) -> bool:
        pyr = self.ensure_pyramid(pixmap)
        if pyr is None or scaled_w <= 0.0 or scaled_h <= 0.0:
            return False
        sx, sy = scaled_w / pyr.width, scaled_h / pyr.height
        if sx <= 0.0 or sy <= 0.0 or abs(sx - sy) > max(sx, sy) * 1e-3:
            return False
        pw, ph = result.width(), result.height()
        zoom = 0.5 * (sx + sy) * dpr
        if not full_opaque and not result.hasAlphaChannel():
            result.fill(QColor(0, 0, 0, 0))
        interp = "nearest" if (interactive or zoom >= 1.0) else "bilinear"
        painter = QPainter(result)
        try:
            return self.render_viewport(
                painter, pyr, pw=pw, ph=ph, dpr=dpr,
                src_x=-x / sx, src_y=-y / sy, zoom=zoom,
                interp=interp, bg_bgra=(0, 0, 0, 0), opaque=True,
                use_rgb32=full_opaque,
                target_rect=None if dpr == 1.0 else QRectF(0.0, 0.0, pw / dpr, ph / dpr),
            )
        finally:
            painter.end()

    def render_loupe(
        self,
        painter: QPainter,
        pixmap: Optional[QPixmap],
        source: QRectF,
        target: QRectF,
        dpr: float,
        *,
        domain_size: Optional[tuple[float, float]] = None,
        has_alpha: bool = False,
    ) -> bool:
        pyr = self.ensure_pyramid(pixmap)
        if pyr is None or source.width() <= 0.0 or source.height() <= 0.0:
            return False
        if target.width() <= 0.0 or target.height() <= 0.0:
            return False
        dw = float(domain_size[0]) if domain_size is not None and domain_size[0] > 0 else float(pyr.width)
        dh = float(domain_size[1]) if domain_size is not None and domain_size[1] > 0 else float(pyr.height)
        rx, ry = pyr.width / dw, pyr.height / dh
        sx, sy = target.width() / (source.width() * rx), target.height() / (source.height() * ry)
        if sx <= 0.0 or sy <= 0.0 or abs(sx - sy) > max(sx, sy) * 1e-3:
            return False
        pw = max(1, math.ceil(target.width() * dpr))
        ph = max(1, math.ceil(target.height() * dpr))
        zoom = 0.5 * (sx + sy) * dpr
        buf, qimg = self._ensure_loupe_buffer(pw, ph)
        from core.canvas_engine import render_viewport_bgra

        bg = (0, 0, 0, 0) if has_alpha else (24, 24, 24, 255)
        render_viewport_bgra(
            pyr, buf, src_x=source.x() * rx, src_y=source.y() * ry, zoom=zoom,
            interp="nearest" if zoom >= 1.0 else "bilinear", bg_bgra=bg,
        )
        painter.save()
        painter.setClipRect(target)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        painter.drawImage(QRectF(target.x(), target.y(), pw / dpr, ph / dpr), qimg)
        painter.restore()
        return True

    def composite_backing_pixmap(
        self,
        result: QPixmap,
        *,
        base_pixmap: QPixmap,
        source_pixmap: Optional[QPixmap],
        view_region: Optional[tuple[QPixmap, QRectF]],
        source_w: float,
        source_h: float,
        x: float,
        y: float,
        scaled_w: float,
        scaled_h: float,
        widget_rect: QRectF,
        dpr: float,
        interactive: bool,
    ) -> None:
        """Render the viewport into ``result`` via DisplayPyramid or QPainter fallback."""
        physical_w, physical_h = widget_rect.width() * dpr, widget_rect.height() * dpr
        visible = QRectF(x, y, scaled_w, scaled_h).intersected(widget_rect)
        has_ext = self.has_external_for_size((source_w, source_h))
        draw_preview = (source_pixmap is None and not has_ext) or (
            source_pixmap is not None
            and source_pixmap.hasAlphaChannel()
            and source_pixmap.cacheKey() != base_pixmap.cacheKey()
        )
        covering = base_pixmap if draw_preview else (source_pixmap or base_pixmap)
        full_opaque = (
            not covering.hasAlphaChannel()
            and visible == widget_rect
            and result.width() <= physical_w
            and result.height() <= physical_h
        )
        if not draw_preview and not visible.isEmpty() and self.render_to_backing(
            result, source_pixmap, x=x, y=y, scaled_w=scaled_w, scaled_h=scaled_h,
            dpr=dpr, interactive=interactive, full_opaque=full_opaque,
        ):
            return
        if source_pixmap is None:
            draw_preview = True
        if not full_opaque:
            result.fill(QColor(0, 0, 0, 0))
        painter = QPainter(result)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, not interactive)
        if not visible.isEmpty():
            if full_opaque:
                painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
            if draw_preview:
                sx, sy = base_pixmap.width() / scaled_w, base_pixmap.height() / scaled_h
                painter.drawPixmap(
                    visible, base_pixmap,
                    QRectF((visible.x() - x) * sx, (visible.y() - y) * sy, visible.width() * sx, visible.height() * sy),
                )
                if full_opaque:
                    painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
            pixels, region = source_pixmap, QRectF(0.0, 0.0, source_w, source_h)
            if pixels is None and view_region is not None:
                pixels, region = view_region
            if pixels is not None:
                scale = scaled_w / source_w
                tile_target = QRectF(x + region.x() * scale, y + region.y() * scale, region.width() * scale, region.height() * scale)
                if not (drawn := tile_target.intersected(visible)).isEmpty():
                    sx, sy = pixels.width() / tile_target.width(), pixels.height() / tile_target.height()
                    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, (not interactive) and scale * dpr < 1)
                    painter.drawPixmap(
                        drawn, pixels,
                        QRectF((drawn.x() - tile_target.x()) * sx, (drawn.y() - tile_target.y()) * sy, drawn.width() * sx, drawn.height() * sy),
                    )
        painter.end()
