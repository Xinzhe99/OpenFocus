"""A/B wipe comparison widget: two images in one frame with a draggable divider.

A peek (``begin_peek``/``end_peek``, held Space in the main window) shows the side
the pointer is not over across the whole view, so the same pixels flip in place.
"""
import atexit
from itertools import chain
import math
import sys
from typing import Optional
import weakref

from PyQt6.QtCore import QEvent, QObject, QPointF, QRect, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QCursor, QImage, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import QApplication, QWidget

from locales import trans
from utils.design_tokens import FIXED
from widgets.canvas_input import touchpad_pan_delta, wheel_zoom_steps

DIVIDER_HIT_RADIUS, ZOOM_STEP, ZOOM_MIN, ZOOM_MAX = 10, 1.15, 0.05, 20.0
_WIPE_PYRAMID_MAX_BYTES = 256 * 1024 * 1024
_LIVE_REGION_WORKERS = set()
_LIVE_WIPE_WIDGETS: "weakref.WeakSet[WipeCompareWidget]" = weakref.WeakSet()


def _release_all_wipe_pyramids() -> None:
    for widget in list(_LIVE_WIPE_WIDGETS):
        widget._release_canvas_buffers(keep_external=False)


atexit.register(_release_all_wipe_pyramids)


def _pixmap_to_pyramid(pixmap: Optional[QPixmap]):
    """Build a bounded BGRA32 DisplayPyramid from a QPixmap when native canvas is available."""
    if pixmap is None or pixmap.isNull() or sys.byteorder != "little":
        return None
    w, h = pixmap.width(), pixmap.height()
    if w <= 0 or h <= 0 or (w * h * 4 * 4) // 3 > _WIPE_PYRAMID_MAX_BYTES:
        return None
    import numpy as np
    from core.canvas_engine import DisplayPyramid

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


def wipe_tooltip() -> str:
    return f"{trans.t('wipe_hint')}\n{trans.t('wipe_peek_hint')}"


class _WipeRegions(QObject):
    """Selected side's native viewport. Retire its decoder before replacing it."""

    def __init__(self, widget):
        super().__init__(widget)
        self.source = self.worker = self.viewport = self.request = None
        self.generation = self.serial = 0
        self.pending, self.tiles, self._retained_tiles, self.error = [], [], [], ""

    def _clear_tiles(self):
        self.request = None
        self.pending.clear()
        self.tiles.clear()
        self._retained_tiles.clear()

    def set_source(self, source):
        if self.source is not source:
            self.release()
            self.source = source

    def release(self):
        self.generation += 1
        self.viewport, self.error = None, ""
        self._clear_tiles()
        if self.worker is not None and not self.worker.cancelled:
            self.worker.request_cancel()

    def show_region(self, rect, physical_size):
        from core.source_previews import DISPLAY_REGION_MAX_SIDE
        from ui.source_preview_workers import SourceRegionWorker

        if self.error:
            return
        viewport = (rect, physical_size)
        if self.viewport != viewport:
            self.viewport, self.request = viewport, None
            if self.tiles:
                self._retained_tiles = self._retained_tiles or self.tiles
                self.tiles = []
            x, y, w, h = rect
            pw, ph = physical_size
            edge = DISPLAY_REGION_MAX_SIDE - 2
            self.pending = [
                ((x + col * w / pw, y + row * h / ph, min(edge, pw - col) * w / pw, min(edge, ph - row) * h / ph),
                 (min(edge, pw - col), min(edge, ph - row)))
                for row in range(0, ph, edge) for col in range(0, pw, edge)
            ][::-1]
        if self.worker is None:
            frame, options = self.source
            worker = self.worker = SourceRegionWorker(frame, self.generation, **options)
            _LIVE_REGION_WORKERS.add(worker)
            worker.ready.connect(self._ready)
            worker.failed.connect(self._failed)
            worker.finished.connect(self._finished)
            worker.finished.connect(lambda: _LIVE_REGION_WORKERS.discard(worker))
            worker.finished.connect(worker.deleteLater)
            self.destroyed.connect(worker.request_cancel)
            self._submit()
            worker.start()
        elif not self.worker.cancelled:
            self._submit()

    def _submit(self):
        if self.request is None and self.pending:
            rect, size = self.pending.pop()
            self.serial += 1
            self.request = ("viewport", self.serial, rect, size)
            self.worker.submit(self.request)

    def _ready(self, key, request, pixels, sampled):
        if key != self.generation or request != self.request:
            return
        from ui.qt_image_utils import cv2_to_pixmap

        pixmap = cv2_to_pixmap(pixels) if pixels is not None else QPixmap()
        if pixmap.isNull():
            return self._failed(key, "")
        self.tiles.append((pixmap, sampled, request[2]))
        self.request = None
        if not self.pending:
            self._retained_tiles.clear()
        self._submit()
        self.parent().update()

    def _failed(self, key, message):
        if key != self.generation:
            return
        title = trans.t("msg_display_error_title")
        self.error = f"{title}: {message}" if message else title
        self._clear_tiles()
        self.worker.request_cancel()
        self.parent().update()

    def _finished(self):
        self.worker = None
        self.parent().update()


class WipeCompareWidget(QWidget):
    dividerRatioChanged = pyqtSignal(float)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._left_pixmap = self._right_pixmap = self._left_size = self._right_size = None
        self._left_pyramid = self._right_pyramid = None
        self._left_pyramid_key = self._right_pyramid_key = None
        self._canvas_buf = self._canvas_qimage = None
        self._use_canvas_engine: Optional[bool] = None
        _LIVE_WIPE_WIDGETS.add(self)
        self._left_offset = (0, 0)
        self._independent, self._interactive_detail, self._comparison_enabled = False, False, True
        self._notice = self._left_title = self._right_title = self._drag_mode = self._peek = ""
        self._divider_ratio, self._divider_at_press, self._zoom = 0.5, 0.5, 1.0
        self._pan = self._last_pos = QPointF(0, 0)
        self._left_regions, self._right_regions = _WipeRegions(self), _WipeRegions(self)
        self._detail_timer = QTimer(self, singleShot=True, interval=90)
        self._detail_timer.timeout.connect(self._flush_detail_requests)
        self.setMouseTracking(True)
        self._update_divider_hint()
        trans.languageChanged.connect(self._update_divider_hint)

    def _canvas_engine_enabled(self) -> bool:
        if self._use_canvas_engine is not None:
            return bool(self._use_canvas_engine)
        from core.canvas_engine import native_canvas_available
        return native_canvas_available()

    def _release_canvas_buffers(self, *, keep_external: bool = False) -> None:
        self._canvas_qimage = None
        self._canvas_buf = None
        for attr, key_attr in (("_left_pyramid", "_left_pyramid_key"), ("_right_pyramid", "_right_pyramid_key")):
            key = getattr(self, key_attr)
            if not keep_external or key is None or key[0] != "external":
                setattr(self, attr, None)
                setattr(self, key_attr, None)

    def _sync_side_pyramid(self, side_name: str, pixmap: Optional[QPixmap], external_pyramid) -> None:
        attr, key_attr = f"_{side_name}_pyramid", f"_{side_name}_pyramid_key"
        if external_pyramid is not None:
            setattr(self, attr, external_pyramid)
            setattr(self, key_attr, ("external", id(external_pyramid)))
            return
        if pixmap is None or pixmap.isNull():
            setattr(self, attr, None)
            setattr(self, key_attr, None)
            return
        key = ("pixmap", int(pixmap.cacheKey()))
        if getattr(self, key_attr) != key:
            setattr(self, attr, None)
            setattr(self, key_attr, None)

    def _ensure_side_pyramid(self, side_name: str):
        attr, key_attr = f"_{side_name}_pyramid", f"_{side_name}_pyramid_key"
        pyr = getattr(self, attr)
        if pyr is not None:
            return pyr
        if not self._canvas_engine_enabled():
            return None
        pixmap = self._left_pixmap if side_name == "left" else self._right_pixmap
        pyr = _pixmap_to_pyramid(pixmap)
        if pyr is not None:
            setattr(self, attr, pyr)
            setattr(self, key_attr, ("pixmap", int(pixmap.cacheKey())))
        return pyr

    def _ensure_canvas_buffer(self, pw: int, ph: int):
        if self._canvas_buf is None or self._canvas_buf.shape != (ph, pw, 4):
            import numpy as np
            self._canvas_qimage = None
            buf = np.empty((ph, pw, 4), dtype=np.uint8)
            self._canvas_buf = buf
            self._canvas_qimage = QImage(buf.data, pw, ph, pw * 4, QImage.Format.Format_ARGB32)
        return self._canvas_buf, self._canvas_qimage

    def _update_divider_hint(self) -> None:
        self.setAccessibleName(trans.t("btn_wipe"))
        self.setToolTip(wipe_tooltip())

    def _update_divider_focus(self) -> None:
        available = self._comparison_enabled and self.has_images()
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus if available else Qt.FocusPolicy.NoFocus)
        if not available and self.hasFocus():
            self.clearFocus()

    def _stop_drag(self) -> None:
        if self._drag_mode:
            self._drag_mode = ""
            self.unsetCursor()

    def _stop_detail(self) -> None:
        self._detail_timer.stop()
        self._interactive_detail = False

    def _defer_detail_requests(self) -> None:
        self._interactive_detail = True
        self._detail_timer.start()

    def _flush_detail_requests(self) -> None:
        self._detail_timer.stop()
        if self._interactive_detail:
            self._interactive_detail = False
            self.update()

    def _clamp_pan(self) -> None:
        regions = (
            ((self._image_rect(*r), r[3]) for r in self._regions())
            if self._independent else ((self._target_rect(), self.rect()),)
        )
        x_lim = y_lim = math.inf
        for img, clip in regions:
            if not img.isEmpty() and not clip.isEmpty():
                x_lim = min(x_lim, (img.width() + clip.width()) / 2 - min(40.0, img.width(), clip.width()))
                y_lim = min(y_lim, (img.height() + clip.height()) / 2 - min(40.0, img.height(), clip.height()))
        self._pan = QPointF(max(-x_lim, min(self._pan.x(), x_lim)), max(-y_lim, min(self._pan.y(), y_lim)))

    def set_images(
        self, left: Optional[QPixmap], right: Optional[QPixmap],
        left_title: str = "", right_title: str = "", *, left_offset=(0, 0),
        left_size=None, right_size=None, independent=False, notice="",
        left_native=None, right_native=None,
        left_pyramid=None, right_pyramid=None,
    ) -> None:
        if ((left is None and right is None)
                or (self._drag_mode == "divider" and (left is None or right is None))):
            self._stop_drag()
        if not self._drag_mode:
            self._stop_detail()
        self._left_regions.set_source(left_native)
        self._right_regions.set_source(right_native)
        self._left_pixmap, self._right_pixmap = left, right
        self._sync_side_pyramid("left", left, left_pyramid)
        self._sync_side_pyramid("right", right, right_pyramid)
        self._left_title, self._right_title = left_title, right_title
        self._left_offset, self._left_size, self._right_size = left_offset, left_size, right_size
        self._independent, self._notice = independent, notice
        if self._peek and not self._can_peek():
            self._peek = ""
        self._update_divider_focus()
        self._clamp_pan()
        self.update()

    def set_comparison_enabled(self, enabled: bool) -> None:
        self._comparison_enabled, self._peek = bool(enabled), ""
        if not enabled:
            self._left_regions.release()
        self._stop_drag()
        self._update_divider_focus()
        self._clamp_pan()
        self._flush_detail_requests()
        self.update()

    def set_titles(self, left_title: str, right_title: str) -> None:
        self._left_title, self._right_title = left_title, right_title
        self.update()

    def has_images(self) -> bool:
        return self._left_pixmap is not None and self._right_pixmap is not None

    def _can_peek(self) -> bool:
        # Independently fitted sides would move if either filled the whole view.
        return self._comparison_enabled and not self._independent and self.has_images()

    def peek_side(self) -> str:
        return self._peek

    def begin_peek(self, pos: Optional[QPointF] = None) -> bool:
        """Show the side the pointer is not over across the whole view; zoom, pan and divider are kept."""
        if self._peek:
            return True
        if not self._can_peek():
            return False
        if pos is None:
            pos = QPointF(self.mapFromGlobal(QCursor.pos()))
        self._peek = "right" if pos.x() < self._divider_x() else "left"
        if self._drag_mode == "divider":
            self._stop_drag()
        self._update_hover_cursor(QPointF(self.mapFromGlobal(QCursor.pos())))
        self.update()
        return True

    def peek_from_pointer(self) -> bool:
        """Start the Space peek when the pointer is over the visible view."""
        return self.isVisible() and self.underMouse() and self.begin_peek()

    def end_peek(self) -> bool:
        if not self._peek:
            return False
        self._peek = ""
        self._update_hover_cursor(QPointF(self.mapFromGlobal(QCursor.pos())))
        self.update()
        return True

    def clear(self) -> None:
        self._stop_drag()
        self._peek = ""
        self.cancel_regions()
        self._release_canvas_buffers(keep_external=False)
        self._left_pixmap = self._right_pixmap = None
        self._left_title = self._right_title = self._notice = ""
        self._independent = False
        self._update_divider_focus()
        self._reset_transform()

    def cancel_regions(self):
        sides = (self._left_regions, self._right_regions)
        for side in sides:
            side.set_source(None)
        return any(side.worker is not None and side.worker.isRunning() for side in sides)

    def event(self, event):
        handled = super().event(event)
        if event.type() in (QEvent.Type.Polish, QEvent.Type.StyleChange):
            self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
        elif event.type() in (QEvent.Type.FocusIn, QEvent.Type.FocusOut):
            self.update()
        elif event.type() == QEvent.Type.WindowDeactivate:
            self.end_peek()
        return handled

    def hideEvent(self, event):
        self._stop_detail()
        self._stop_drag()
        self._peek = ""
        self._release_canvas_buffers(keep_external=True)
        for side in (self._left_regions, self._right_regions):
            side.release()
        super().hideEvent(event)

    def closeEvent(self, event):  # noqa: N802
        self._release_canvas_buffers(keep_external=False)
        super().closeEvent(event)

    def resizeEvent(self, event):  # noqa: N802
        super().resizeEvent(event)
        if self._left_pixmap is not None or self._right_pixmap is not None:
            self._clamp_pan()
            if self.isVisible() and event.oldSize().isValid() and event.oldSize() != event.size():
                self._defer_detail_requests()

    def reset_view(self) -> None:
        if self.set_divider_ratio():
            self.dividerRatioChanged.emit(self._divider_ratio)
        self._reset_transform()

    def _reset_transform(self) -> None:
        self._stop_detail()
        self._zoom, self._pan = 1.0, QPointF(0, 0)
        self.update()

    def set_divider_ratio(self, ratio: float = 0.5) -> bool:
        if not math.isfinite(ratio):
            return False
        if (ratio := max(0.02, min(0.98, ratio))) == self._divider_ratio:
            return False
        self._divider_ratio = ratio
        if self._independent:
            self._clamp_pan()
            self._defer_detail_requests()
        self.update()
        return True

    def _base_pixmap_and_size(self):
        return (self._right_pixmap, self._right_size) if self._right_pixmap is not None else (self._left_pixmap, self._left_size)

    def _target_rect(self) -> QRectF:
        pixmap, size = self._base_pixmap_and_size()
        if pixmap is None or pixmap.isNull():
            return QRectF()
        width, height = size if size is not None else (pixmap.width(), pixmap.height())
        w, h = float(self.width()), float(self.height())
        scale = max(0.0001, min((w - 20) / width, (h - 20) / height) * self._zoom)
        dw, dh = width * scale, height * scale
        return QRectF((w - dw) / 2.0 + self._pan.x(), (h - dh) / 2.0 + self._pan.y(), dw, dh)

    def _image_rect(self, pixmap, offset, size, clip_rect):
        if pixmap is None or pixmap.isNull() or clip_rect.width() <= 0:
            return QRectF()
        if self._independent:
            width, height = size or (pixmap.width(), pixmap.height())
            scale = max(0.0001, min(max(1, clip_rect.width() - 20) / width, max(1, clip_rect.height() - 20) / height) * self._zoom)
            w, h = width * scale, height * scale
            return QRectF(clip_rect.x() + (clip_rect.width() - w) / 2 + self._pan.x(), (clip_rect.height() - h) / 2 + self._pan.y(), w, h)
        target, (base, base_size) = self._target_rect(), self._base_pixmap_and_size()
        if base is None or base.isNull():
            return QRectF()
        scale = target.width() / (base_size[0] if base_size is not None else base.width())
        width, height = size if size is not None else (pixmap.width(), pixmap.height())
        return QRectF(target.x() + offset[0] * scale, target.y() + offset[1] * scale, width * scale, height * scale)

    def _regions(self):
        if not self._comparison_enabled:
            return ((self._right_pixmap, (0, 0), self._right_size, self.rect()),)
        if self._peek == "left":
            return ((self._left_pixmap, self._left_offset, self._left_size, self.rect()),)
        if self._peek == "right":
            return ((self._right_pixmap, (0, 0), self._right_size, self.rect()),)
        divider = int(self._divider_x())
        return (
            (self._left_pixmap, self._left_offset, self._left_size, QRect(0, 0, divider, self.height())),
            (self._right_pixmap, (0, 0), self._right_size, QRect(divider, 0, self.width() - divider, self.height())),
        )

    def _divider_x(self) -> float:
        return self._divider_ratio * self.width()

    def _near_divider(self, pos: QPointF) -> bool:
        return self._comparison_enabled and not self._peek and abs(pos.x() - self._divider_x()) <= DIVIDER_HIT_RADIUS

    def _update_hover_cursor(self, pos: QPointF) -> None:
        self.setCursor(Qt.CursorShape.SizeHorCursor if self._near_divider(pos) else Qt.CursorShape.OpenHandCursor)

    def _draw_detail(self, painter, side, pixmap, image_rect, size, clip):
        if side.source is None:
            return
        visible = image_rect.intersected(QRectF(clip) if self._independent else QRectF(self.rect()))
        dpr = self.devicePixelRatioF()
        if visible.isEmpty() or not self.isVisible() or not (
            image_rect.width() * dpr > pixmap.width() + 0.5 or image_rect.height() * dpr > pixmap.height() + 0.5
        ):
            if not self._interactive_detail and side.viewport is not None:
                side.release()
            return
        size = size or (pixmap.width(), pixmap.height())
        sx, sy = image_rect.width() / size[0], image_rect.height() / size[1]
        if not self._interactive_detail:
            rect = ((visible.x() - image_rect.x()) / sx, (visible.y() - image_rect.y()) / sy, visible.width() / sx, visible.height() / sy)
            side.show_region(rect, (math.ceil(visible.width() * dpr), math.ceil(visible.height() * dpr)))
        target = lambda r: QRectF(image_rect.x() + r[0] * sx, image_rect.y() + r[1] * sy, r[2] * sx, r[3] * sy)
        for tile, sampled, requested in chain(side._retained_tiles, side.tiles):
            painter.save()
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, target(sampled).width() * dpr + 0.01 < tile.width())
            painter.setClipRect(target(requested), Qt.ClipOperation.IntersectClip)
            painter.drawPixmap(target(sampled), tile, QRectF(tile.rect()))
            painter.restore()

    def _side_has_native_pyramid(self, side, size) -> bool:
        pyr = self._left_pyramid if side is self._left_regions else self._right_pyramid
        if pyr is None or size is None:
            return False
        return pyr.width >= int(size[0]) and pyr.height >= int(size[1])

    def _render_canvas_viewport(self, painter: QPainter, bg_color: QColor) -> bool:
        if not self._canvas_engine_enabled() or self._independent or self._left_offset != (0, 0):
            return False
        w, h = self.width(), self.height()
        if w <= 0 or h <= 0:
            return False
        if self._peek == "left":
            show_left, show_right = self._left_pixmap is not None, False
        elif self._peek == "right" or not self._comparison_enabled:
            show_left, show_right = False, self._right_pixmap is not None
        else:
            if self._left_pixmap is None or self._right_pixmap is None:
                return False
            show_left = show_right = True
        if not show_left and not show_right:
            return False

        full_clip = self.rect()
        pyr_a = pyr_b = None
        rect_a = rect_b = None
        sx_a = sx_b = 0.0
        if show_left:
            rect_a = self._image_rect(self._left_pixmap, self._left_offset, self._left_size, full_clip)
            pyr_a = self._ensure_side_pyramid("left")
            if pyr_a is None or rect_a.isEmpty():
                return False
            sx_a, sy_a = rect_a.width() / pyr_a.width, rect_a.height() / pyr_a.height
            if sx_a <= 0.0 or sy_a <= 0.0 or abs(sx_a - sy_a) > max(sx_a, sy_a) * 1e-3:
                return False
        if show_right:
            rect_b = self._image_rect(self._right_pixmap, (0, 0), self._right_size, full_clip)
            pyr_b = self._ensure_side_pyramid("right")
            if pyr_b is None or rect_b.isEmpty():
                return False
            sx_b, sy_b = rect_b.width() / pyr_b.width, rect_b.height() / pyr_b.height
            if sx_b <= 0.0 or sy_b <= 0.0 or abs(sx_b - sy_b) > max(sx_b, sy_b) * 1e-3:
                return False
        if show_left and show_right:
            if (abs(sx_a - sx_b) > max(sx_a, sx_b) * 1e-3
                    or abs(rect_a.x() - rect_b.x()) > 0.5
                    or abs(rect_a.y() - rect_b.y()) > 0.5):
                return False
            scale, origin_x, origin_y = 0.5 * (sx_a + sx_b), rect_b.x(), rect_b.y()
        elif show_right:
            scale, origin_x, origin_y = sx_b, rect_b.x(), rect_b.y()
        else:
            scale, origin_x, origin_y = sx_a, rect_a.x(), rect_a.y()

        dpr = max(1.0, float(self.devicePixelRatioF()))
        pw, ph = max(1, math.ceil(w * dpr)), max(1, math.ceil(h * dpr))
        zoom = scale * dpr
        src_x, src_y = -origin_x / scale, -origin_y / scale
        bg_bgra = (bg_color.blue(), bg_color.green(), bg_color.red(), 255)
        buf, qimg = self._ensure_canvas_buffer(pw, ph)

        from core.canvas_engine import render_viewport_bgra, render_wipe_viewport_bgra

        if show_left and show_right:
            split_pos = (self._divider_ratio * w * dpr) / float(pw)
            render_wipe_viewport_bgra(
                pyr_a, pyr_b, buf,
                src_x=src_x, src_y=src_y, zoom=zoom,
                split_pos=split_pos, orientation="vertical", peek="none",
                divider_thickness=0, interp="auto", bg_bgra=bg_bgra,
            )
        elif self._peek in ("left", "right") and self._left_pyramid is not None and self._right_pyramid is not None:
            render_wipe_viewport_bgra(
                self._left_pyramid, self._right_pyramid, buf,
                src_x=src_x, src_y=src_y, zoom=zoom,
                split_pos=self._divider_ratio, orientation="vertical",
                peek="a" if self._peek == "left" else "b",
                divider_thickness=0, interp="auto", bg_bgra=bg_bgra,
            )
        else:
            render_viewport_bgra(
                pyr_b if show_right else pyr_a, buf,
                src_x=src_x, src_y=src_y, zoom=zoom,
                interp="auto", bg_bgra=bg_bgra,
            )
        opaque = True
        if show_left and self._left_pyramid_key is not None and self._left_pyramid_key[0] == "pixmap":
            if self._left_pixmap is not None and self._left_pixmap.hasAlphaChannel():
                opaque = False
        if opaque and show_right and self._right_pyramid_key is not None and self._right_pyramid_key[0] == "pixmap":
            if self._right_pixmap is not None and self._right_pixmap.hasAlphaChannel():
                opaque = False

        painter.save()
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        if opaque:
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
        else:
            painter.fillRect(self.rect(), bg_color)
        if dpr == 1.0:
            painter.drawImage(0, 0, qimg)
        else:
            painter.drawImage(QRectF(0.0, 0.0, pw / dpr, ph / dpr), qimg)
        painter.restore()
        return True

    def paintEvent(self, event) -> None:  # noqa: N802
        from ui.styles import tokens

        painter, theme = QPainter(self), tokens()
        bg_color = QColor(theme["wipeCanvas"])
        if self._left_pixmap is None and self._right_pixmap is None:
            painter.fillRect(self.rect(), bg_color)
            painter.setPen(QColor(theme["canvasText"]))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self._notice or self._left_title)
            return
        if self._peek:  # the hidden side keeps its detail tiles, so the split returns sharp
            sides = (self._left_regions if self._peek == "left" else self._right_regions,)
        else:
            sides = (self._left_regions, self._right_regions) if self._comparison_enabled else (self._right_regions,)
        rendered = self._render_canvas_viewport(painter, bg_color)
        if not rendered:
            painter.fillRect(self.rect(), bg_color)
        statuses = []
        for side, (pixmap, offset, size, clip_rect) in zip(sides, self._regions()):
            image_rect = self._image_rect(pixmap, offset, size, clip_rect)
            if image_rect.isEmpty():
                if side.viewport is not None:
                    side.release()
                continue
            painter.save()
            painter.setClipRect(clip_rect)
            if not rendered:
                painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
                painter.drawPixmap(image_rect, pixmap, QRectF(pixmap.rect()))
            if not (rendered and self._side_has_native_pyramid(side, size)):
                self._draw_detail(painter, side, pixmap, image_rect, size, clip_rect)
            if side.error:
                statuses.append(f"{'A' if side is self._left_regions else 'B'}: {side.error}")
            painter.restore()

        white = FIXED["contrastLight"]
        if self._peek:
            self._draw_title_chip(painter, self._left_title if self._peek == "left" else self._right_title,
                                  left=self._peek == "left")
        elif self._comparison_enabled and self.has_images():
            dx, hy = self._divider_x(), self.height() / 2.0
            for color, width in ((QColor(0, 0, 0, 170), 4), (QColor(white), 2)):
                painter.setPen(QPen(color, width))
                painter.drawLine(QPointF(dx, 0), QPointF(dx, self.height()))
            painter.setPen(QPen(QColor(theme["accent"]) if self.hasFocus() else QColor(0, 0, 0, 170), 2))
            painter.setBrush(QColor(white))
            painter.drawEllipse(QPointF(dx, hy), 11, 11)
            painter.setPen(QPen(QColor(FIXED["wipeTicks"]), 1))
            for d in (-1, 1):
                tip = QPointF(dx + d * 6, hy)
                painter.drawLine(tip, QPointF(dx + d * 3, hy - 3))
                painter.drawLine(tip, QPointF(dx + d * 3, hy + 3))
            self._draw_title_chip(painter, self._left_title, left=True)
            self._draw_title_chip(painter, self._right_title, left=False)
        else:
            self._draw_title_chip(painter, self._right_title, left=False)
        if notice := "\n".join(filter(None, [self._notice, *statuses])):
            flags = Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap
            measured = painter.fontMetrics().boundingRect(QRect(0, 0, max(1, self.width() - 32), 10000), int(flags), notice)
            height = min(self.height(), measured.height() + 12)
            box = QRect(8, max(0, self.height() - height - 8), max(0, self.width() - 16), height)
            painter.fillRect(box, QColor(0, 0, 0, 190))
            painter.setPen(QColor(white))
            painter.drawText(box.adjusted(8, 2, -8, -2), flags, notice)

    def _draw_title_chip(self, painter: QPainter, text: str, left: bool) -> None:
        if not text:
            return
        painter.setFont(QApplication.instance().font())
        metrics = painter.fontMetrics()
        tw, th = metrics.horizontalAdvance(text) + 16, metrics.height() + 6
        chip = QRect(8 if left else int(self.width() - tw - 8), 8, tw, th)
        painter.fillRect(chip, QColor(0, 0, 0, 150))
        painter.setPen(QColor(FIXED["wipeChipText"]))
        painter.drawText(chip, Qt.AlignmentFlag.AlignCenter, text)

    def wheelEvent(self, event) -> None:  # noqa: N802
        if self._left_pixmap is None and self._right_pixmap is None:
            return event.ignore()
        if (delta := touchpad_pan_delta(event)) is not None:
            self._pan_by(delta)
            return event.accept()
        if not (steps := wheel_zoom_steps(event)):
            return event.ignore()
        if self._independent:
            regions = self._regions()
            region = regions[0] if len(regions) == 1 or event.position().x() < self._divider_x() else regions[1]
            before = self._image_rect(*region)
        else:
            before = self._target_rect()
        size = region[2] if self._independent else (self._right_size or self._left_size)
        limit = max(ZOOM_MAX, self._zoom * size[0] / (before.width() * self.devicePixelRatioF())) if size and before.width() > 0 else ZOOM_MAX
        if (new_zoom := max(ZOOM_MIN, min(limit, self._zoom * ZOOM_STEP ** steps))) == self._zoom:
            return event.accept()
        mouse = QPointF(event.position())
        fx = (mouse.x() - before.x()) / before.width() if before.width() > 0 else -1.0
        fy = (mouse.y() - before.y()) / before.height() if before.height() > 0 else -1.0
        self._zoom = new_zoom
        if 0.0 <= fx <= 1.0 and 0.0 <= fy <= 1.0:
            after = self._image_rect(*region) if self._independent else self._target_rect()
            self._pan = QPointF(self._pan.x() + mouse.x() - (after.x() + fx * after.width()),
                                self._pan.y() + mouse.y() - (after.y() + fy * after.height()))
        else:
            self._clamp_pan()
        self._defer_detail_requests()
        self.update()
        event.accept()

    def keyPressEvent(self, event) -> None:  # noqa: N802
        key = event.key()
        if (
            self.hasFocus() and self._comparison_enabled and self.has_images() and not self._drag_mode and not self._peek
            and key in (Qt.Key.Key_Left, Qt.Key.Key_Right)
            and event.modifiers() in (Qt.KeyboardModifier.NoModifier, Qt.KeyboardModifier.KeypadModifier)
        ):
            step = -1 if key == Qt.Key.Key_Left else 1
            if self.set_divider_ratio((self._divider_x() + step) / max(1, self.width())):
                self.dividerRatioChanged.emit(self._divider_ratio)
            return event.accept()
        super().keyPressEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton:
            return super().mousePressEvent(event)
        pos = event.position()
        if self.has_images() and self._near_divider(pos):
            self.setFocus(Qt.FocusReason.MouseFocusReason)
            self._divider_at_press, self._drag_mode, self._last_pos = self._divider_ratio, "divider", pos
            self.setCursor(Qt.CursorShape.SizeHorCursor)
        elif self._left_pixmap is not None or self._right_pixmap is not None:
            self.clearFocus()
            self._drag_mode, self._last_pos = "pan", pos
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        else:
            return super().mousePressEvent(event)
        event.accept()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        pos = event.position()
        if self._drag_mode:
            self._drag_to(pos)
            if self._drag_mode == "pan":
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        self._update_hover_cursor(pos)
        super().mouseMoveEvent(event)

    def _drag_to(self, pos: QPointF) -> None:
        if self._drag_mode == "divider":
            if pos.x() != self._last_pos.x():
                self._last_pos = pos
                self.set_divider_ratio(pos.x() / max(1, self.width()))
            return
        self._pan_by(pos - self._last_pos)
        self._last_pos = pos

    def _pan_by(self, delta: QPointF) -> None:
        if delta.isNull():
            return
        previous = self._pan
        self._pan = previous + delta
        self._clamp_pan()
        if self._pan != previous:
            self._defer_detail_requests()
            self.update()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self._drag_mode and event.button() == Qt.MouseButton.LeftButton:
            self._drag_to(event.position())
            if self._drag_mode == "divider" and self._divider_ratio != self._divider_at_press:
                self.dividerRatioChanged.emit(self._divider_ratio)
            self._drag_mode = ""
            self._flush_detail_requests()
            self._update_hover_cursor(event.position())
            event.accept()
            return
        elif self._drag_mode:
            return super().mouseReleaseEvent(event)
        self._update_hover_cursor(event.position())
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        self.reset_view()
        super().mouseDoubleClickEvent(event)
