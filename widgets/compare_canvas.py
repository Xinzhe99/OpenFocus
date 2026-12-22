"""Source selection and exact result crops for the comparison workbench."""
from itertools import chain
import math

from PyQt6.QtCore import QPointF, QRect, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPen, QTransform
from PyQt6.QtWidgets import QWidget

from locales import trans
from widgets._canvas_pyramid import CanvasPyramidCache
from widgets.canvas_input import touchpad_pan_delta, wheel_zoom_steps

DEFAULT_DETAIL_SIZE = 340


class _Canvas(QWidget):
    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self._title = title

    def _background(self, painter):
        from ui.styles import tokens

        theme = tokens()
        painter.fillRect(self.rect(), QColor(theme["inspectionCanvas"]))
        painter.setPen(QColor(theme["border"]))
        painter.drawRect(self.rect().adjusted(0, 0, -1, -1))
        return theme

    def _label(self, painter, theme, title=None, elide_mode=Qt.TextElideMode.ElideRight):
        title, metrics = title or self._title, painter.fontMetrics()
        width = min(self.width() - 12, metrics.horizontalAdvance(title) + 20)
        bar = QRect(self.width() - width - 6, 6, width, max(22, metrics.height() + 4))
        painter.fillRect(bar, QColor(theme["accent"]))
        painter.setPen(QColor(theme["textOnAccent"]))
        painter.drawText(bar, Qt.AlignmentFlag.AlignCenter, metrics.elidedText(title, elide_mode, max(0, width - 12)))

    def _empty(self, painter, theme, status=""):
        painter.setPen(QColor(theme["canvasText"]))
        painter.drawText(
            self.rect().adjusted(12, 36, -12, -12),
            Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, status or trans.t("compare_no_image"),
        )

    @staticmethod
    def _draw_outline(painter, rect, color, width, style=Qt.PenStyle.SolidLine):
        painter.setPen(QPen(color, width, style))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(rect)


class SourceCanvas(_Canvas):
    """A fitted source image with a persistent, integer inspection square."""

    regionChanged = pyqtSignal(object)
    viewportChanged = pyqtSignal()

    def __init__(self, title: str, parent=None, *, fit_upscale=False):
        super().__init__(title, parent)
        self._fit_upscale, self._source_size = fit_upscale, (0, 0)
        self._pixmap = self._pixmap_rect = self._camera_size = self._region = self._region_centre = self._pan_from = None
        self._tiles, self._retained_tiles = [], []
        self._preview_only = self._actual = self._fit_pending = self._drag_region = False
        self._native_status, self._magnification, self._zoom = "", 1.0, 1.0
        self._detail_size, self._pan, self._region_enabled = DEFAULT_DETAIL_SIZE, QPointF(), True
        self._viewport_timer = QTimer(self, singleShot=True, interval=90)
        self._viewport_timer.timeout.connect(self.viewportChanged.emit)
        self._canvas_cache = CanvasPyramidCache()
        self.setMinimumSize(180, 130)
        self.setMouseTracking(True)
        self._reset_cursor()

    def _reset_cursor(self):
        self.setCursor(Qt.CursorShape.CrossCursor if self._region_enabled else Qt.CursorShape.ArrowCursor)

    def set_title(self, title):
        self._title = title
        self.setAccessibleName(title)
        self.update()

    def has_image(self) -> bool:
        return min(self._source_size) > 0

    def set_region_enabled(self, enabled: bool) -> None:
        if (enabled := bool(enabled)) == self._region_enabled:
            return
        self._region_enabled = enabled
        if not enabled:
            self._drag_region = False
        self._reset_cursor()
        self.update()

    def region_enabled(self) -> bool:
        return self._region_enabled

    def _emit_viewport_changed(self, *, immediate: bool = True) -> None:
        if immediate:
            self._viewport_timer.stop()
            self.viewportChanged.emit()
        else:
            self._viewport_timer.start()

    def set_pixmap(
        self, pixmap, reset=False, *, source_size=None, preview_only=False,
        preserve_tiles=False, pixmap_rect=None, pyramid=None,
    ):
        size = tuple(source_size) if source_size is not None else ((pixmap.width(), pixmap.height()) if pixmap is not None else (0, 0))
        if not preserve_tiles or reset or size != self._source_size:
            self._drag_region, self._native_status = False, ""
            if self._pan_from is not None:
                self._pan_from = None
                self._reset_cursor()
            self._tiles.clear()
            self._retained_tiles.clear()
        self._pixmap, self._pixmap_rect, self._preview_only, self._source_size = pixmap, pixmap_rect, preview_only, size
        if not self.has_image():
            self._canvas_cache.release(keep_external=False)
            self._native_status = ""
            self._set_region(None)
        else:
            full_rect = pixmap_rect is None or (pixmap is not None and not pixmap.isNull() and pixmap_rect == QRectF(pixmap.rect()))
            self._canvas_cache.sync(pixmap if full_rect else None, external_pyramid=pyramid)
            if reset or self._camera_size != self._source_size or self._region is None:
                if reset or self._camera_size != self._source_size:
                    self._camera_size, self._fit_pending = self._source_size, True
                self.set_region_centre(QPointF(self._source_size[0] / 2, self._source_size[1] / 2))
                if self._fit_pending and self.isVisible():
                    return self.fit()
        self.update()
        self._emit_viewport_changed(immediate=True)

    def viewport_tiles(self, max_side):
        if not self.has_image() or not self.isVisible() or self._fit_pending:
            return ()
        if self._canvas_cache.has_external_for_size(self._source_size):
            return ()
        width, height = self._source_size
        density = min(1.0, self._zoom * self.devicePixelRatioF())
        if self._pixmap is not None:
            inspecting = self._preview_only and (self._actual or self._zoom > self._fit_zoom())
            if not inspecting and self._pixmap.width() >= round(width * density) and self._pixmap.height() >= round(height * density):
                return ()
        visible = self._image_transform().inverted()[0].mapRect(QRectF(self.rect()))
        left, top = max(0, math.floor(visible.left())), max(0, math.floor(visible.top()))
        right, bottom = min(width, math.ceil(visible.right())), min(height, math.ceil(visible.bottom()))
        step = max(1, math.floor((max_side - 2) / density))
        return tuple(
            ((x, y, w := min(step, right - x), h := min(step, bottom - y)), (math.ceil(w * density), math.ceil(h * density)))
            for y in range(top, bottom, step) for x in range(left, right, step)
        )

    def set_native_status(self, text):
        self._native_status = text
        self.update()

    def clear_tiles(self):
        self._viewport_timer.stop()
        self._tiles.clear()
        self._retained_tiles.clear()
        self.update()

    def stash_tiles(self):
        if self._tiles:
            self._retained_tiles = self._retained_tiles or self._tiles
            self._tiles = []

    def clear_retained_tiles(self):
        if self._retained_tiles:
            self._retained_tiles.clear()
            self.update()

    def add_tile(self, rect, pixmap):
        self._tiles.append((QRectF(*rect), pixmap))
        self.update()

    def region(self):
        return self._region

    def _set_region(self, region):
        if region is None:
            self._region_centre = None
        if region != self._region:
            self._region = region
            self.update()
            self.regionChanged.emit(region)

    def set_region_centre(self, point: QPointF):
        if not self.has_image():
            return
        width, height = self._source_size
        side = min(width, height, max(1, round(self._detail_size * self.devicePixelRatioF() / self._magnification)))
        half = side / 2
        self._region_centre = QPointF(max(half, min(width - half, point.x())), max(half, min(height - half, point.y())))
        self._set_region((round(self._region_centre.x() - half), round(self._region_centre.y() - half), side, side))

    def set_detail_size(self, size: int):
        self._detail_size = max(1, int(size))
        self.set_magnification(self._magnification)

    def set_magnification(self, factor: float):
        self._magnification = max(0.25, min(8.0, float(factor)))
        if self._region_centre is not None:
            self.set_region_centre(self._region_centre)

    def magnification(self) -> float:
        return self._magnification

    def _fit_zoom(self):
        zoom = min(max(1, self.width() - 8) / self._source_size[0], max(1, self.height() - 8) / self._source_size[1])
        return zoom if self._fit_upscale else min(zoom, 1.0 / self.devicePixelRatioF())

    def fit(self):
        if not self.has_image():
            return
        self._actual, self._zoom, self._pan, self._fit_pending = False, self._fit_zoom(), QPointF(), not self.isVisible()
        self.update()
        self._emit_viewport_changed(immediate=True)

    def actual_size(self):
        if self._region_centre is not None:
            self._centre_at_actual_size(self._region_centre)

    def _centre_at_actual_size(self, point):
        dpr = self.devicePixelRatioF()
        self._actual, self._zoom, self._fit_pending = True, 1.0 / dpr, False
        self._pan += QPointF(self.width() / 2, self.height() / 2) - self.image_to_widget(point)
        origin = self.image_to_widget(QPointF()) * dpr
        self._pan += (QPointF(round(origin.x()), round(origin.y())) - origin) / dpr
        self.update()
        self._emit_viewport_changed(immediate=True)

    def display_density_changed(self):
        self.set_detail_size(self._detail_size)
        if self._actual and self.has_image():
            self._centre_at_actual_size(self.widget_to_image(QPointF(self.width() / 2, self.height() / 2)))
        else:
            self._emit_viewport_changed(immediate=True)

    def showEvent(self, event):  # noqa: N802
        super().showEvent(event)
        self.fit() if self._fit_pending else self._emit_viewport_changed(immediate=True)

    def resizeEvent(self, event):  # noqa: N802
        super().resizeEvent(event)
        if self.isVisible() and self.has_image() and not self._fit_pending:
            self._emit_viewport_changed(immediate=False)

    def _image_transform(self):
        if not self.has_image():
            return QTransform()
        x = (self.width() - self._source_size[0] * self._zoom) / 2 + self._pan.x()
        y = (self.height() - self._source_size[1] * self._zoom) / 2 + self._pan.y()
        return QTransform(self._zoom, 0, 0, self._zoom, x, y)

    def image_to_widget(self, point: QPointF):
        return self._image_transform().map(point)

    def widget_to_image(self, point: QPointF):
        return self._image_transform().inverted()[0].map(point)

    def mousePressEvent(self, event):  # noqa: N802
        if not self.has_image():
            return super().mousePressEvent(event)
        btn = event.button()
        if btn == Qt.MouseButton.LeftButton and self._region_enabled:
            self._drag_region = True
            self.set_region_centre(self.widget_to_image(event.position()))
        elif btn in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
            self._pan_from = QPointF(event.position())
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        else:
            return super().mousePressEvent(event)
        event.accept()

    def mouseMoveEvent(self, event):  # noqa: N802
        if self._drag_region and self._region_enabled and self.has_image():
            self.set_region_centre(self.widget_to_image(event.position()))
        elif self._pan_from is not None:
            self._pan_by(event.position() - self._pan_from)
            self._pan_from = event.position()
        else:
            return super().mouseMoveEvent(event)
        event.accept()

    def mouseReleaseEvent(self, event):  # noqa: N802
        btn = event.button()
        if btn == Qt.MouseButton.LeftButton and self._drag_region and self._region_enabled:
            self.set_region_centre(self.widget_to_image(event.position()))
            self._drag_region = False
        elif btn in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton) and self._pan_from is not None:
            self._pan, self._pan_from = self._pan + (event.position() - self._pan_from), None
            self._reset_cursor()
            self.update()
            self._emit_viewport_changed(immediate=True)
        else:
            return super().mouseReleaseEvent(event)
        event.accept()

    def _pan_by(self, delta: QPointF) -> None:
        if not delta.isNull():
            self._pan += delta
            self.update()
            self._emit_viewport_changed(immediate=False)

    def wheelEvent(self, event):  # noqa: N802
        if not self.has_image():
            return event.ignore()
        if (delta := touchpad_pan_delta(event)) is not None:
            self._pan_by(delta)
            return event.accept()
        if not (steps := wheel_zoom_steps(event)):
            return event.ignore()
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self._actual = False
            max_zoom = 12.0 * max(1.0, self._fit_zoom()) if self._fit_upscale else 12.0
            if (zoom := max(0.000001, min(max_zoom, self._zoom * 1.15 ** steps))) != self._zoom:
                anchor = self.widget_to_image(event.position())
                self._zoom = zoom
                self._pan += event.position() - self.image_to_widget(anchor)
                self.update()
                self._emit_viewport_changed(immediate=False)
        elif self._region_enabled:
            self.set_magnification(self._magnification * (1.2 if steps > 0 else 1 / 1.2))
        else:
            return event.ignore()
        event.accept()

    def hideEvent(self, event):  # noqa: N802
        self._canvas_cache.release(keep_external=True)
        super().hideEvent(event)

    def closeEvent(self, event):  # noqa: N802
        self._canvas_cache.release(keep_external=False)
        super().closeEvent(event)

    def _render_pyramid(self, painter: QPainter, bg_color: QColor) -> bool:
        full_rect = (
            self._pixmap_rect is None
            or (self._pixmap is not None and not self._pixmap.isNull() and self._pixmap_rect == QRectF(self._pixmap.rect()))
        )
        if not full_rect or self.width() <= 0 or self.height() <= 0 or not (self._zoom > 0.0):
            return False
        pyr = self._canvas_cache.ensure_pyramid(self._pixmap)
        if pyr is None:
            return False
        img_w, img_h = self._source_size[0] * self._zoom, self._source_size[1] * self._zoom
        ox = (self.width() - img_w) / 2.0 + self._pan.x()
        oy = (self.height() - img_h) / 2.0 + self._pan.y()
        sx, sy = img_w / pyr.width, img_h / pyr.height
        if sx <= 0.0 or sy <= 0.0 or abs(sx - sy) > max(sx, sy) * 1e-3:
            return False
        dpr = max(1.0, float(self.devicePixelRatioF()))
        pw, ph = max(1, math.ceil(self.width() * dpr)), max(1, math.ceil(self.height() * dpr))
        zoom = 0.5 * (sx + sy) * dpr
        opaque = not (self._pixmap is not None and self._pixmap.hasAlphaChannel())
        bg_bgra = (bg_color.blue(), bg_color.green(), bg_color.red(), 255) if opaque else (0, 0, 0, 0)
        interp = "nearest" if (self._pan_from is not None or self._zoom * dpr >= 1.0) else "bilinear"
        return self._canvas_cache.render_viewport(
            painter, pyr, pw=pw, ph=ph, dpr=dpr,
            src_x=-ox / sx, src_y=-oy / sy, zoom=zoom,
            interp=interp, bg_bgra=bg_bgra, opaque=opaque,
            fill_bg=bg_color, fill_rect=QRectF(self.rect()),
        )

    def paintEvent(self, event):  # noqa: N802
        from ui.styles import tokens

        painter = QPainter(self)
        theme = tokens()
        bg_color = QColor(theme["inspectionCanvas"])
        rendered = self.has_image() and self._render_pyramid(painter, bg_color)
        if rendered:
            painter.setPen(QColor(theme["border"]))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(self.rect().adjusted(0, 0, -1, -1))
        else:
            theme = self._background(painter)
        if self.has_image():
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, self._zoom * self.devicePixelRatioF() < 1.0)
            transform = self._image_transform()
            if not rendered and self._pixmap is not None:
                source = self._pixmap_rect or QRectF(self._pixmap.rect())
                painter.drawPixmap(transform.mapRect(QRectF(0, 0, *self._source_size)), self._pixmap, source)
            if not (rendered and self._canvas_cache.has_external_for_size(self._source_size)):
                for bounds, pixmap in chain(self._retained_tiles, self._tiles):
                    painter.drawPixmap(transform.mapRect(bounds), pixmap, QRectF(pixmap.rect()))
            if self._region is not None and self._region_enabled:
                self._draw_outline(painter, transform.mapRect(QRectF(*self._region)), QColor(255, 255, 255), 2)
        else:
            self._empty(painter, theme)
        self._label(painter, theme, self._native_status or self._title)
        painter.end()


class DetailCanvas(_Canvas):
    """Display only the requested aligned-image rectangle from stored pixels."""

    def __init__(self, title: str, parent=None):
        super().__init__(title, parent)
        self._pixmap = self._bounds = self._pyramid_bounds = self._region = None
        self._full = self._pending = self._selected = False
        self._status, self._view_mode = "", "detail"
        self._canvas_cache = CanvasPyramidCache()
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName(title)
        self.setAccessibleDescription(trans.t("compare_candidate_hint"))
        self.setFixedSize(DEFAULT_DETAIL_SIZE, DEFAULT_DETAIL_SIZE)

    def set_selected(self, selected: bool) -> None:
        self._selected = bool(selected)
        self.update()

    def is_selected(self) -> bool:
        return self._selected

    def set_view_mode(self, mode: str) -> None:
        self._view_mode = "full" if mode == "full" else "detail"
        self.update()

    def view_mode(self) -> str:
        return self._view_mode

    def can_show_full(self) -> bool:
        return bool(self._full and self._pixmap is not None and not self._pixmap.isNull())

    def set_result(self, pixmap, bounds, *, full=False, pending=False, pyramid=None, pyramid_bounds=None):
        self._pixmap, self._bounds = pixmap, tuple(bounds) if bounds is not None else None
        self._pyramid_bounds = tuple(pyramid_bounds) if pyramid_bounds is not None else self._bounds
        self._full, self._pending = bool(full), bool(pending)
        if pixmap is None or pixmap.isNull():
            self._canvas_cache.release(keep_external=False)
        else:
            self._canvas_cache.sync(pixmap, external_pyramid=pyramid)
        self.update()

    def set_region(self, region):
        self._region = tuple(region) if region is not None else None
        self.update()

    def set_status(self, text):
        self._status = text or ""
        self.update()

    def hideEvent(self, event):  # noqa: N802
        self._canvas_cache.release(keep_external=True)
        super().hideEvent(event)

    def closeEvent(self, event):  # noqa: N802
        self._canvas_cache.release(keep_external=False)
        super().closeEvent(event)

    def has_region(self) -> bool:
        if self._pixmap is None or self._pixmap.isNull() or self._bounds is None or self._region is None:
            return False
        x, y, w, h = self._region
        bx, by, bw, bh = self._bounds
        return w > 0 and h > 0 and x >= bx and y >= by and x + w <= bx + bw and y + h <= by + bh

    def displayed_pixels(self):
        covered = self.has_region()
        fallback = self._pending and self._pixmap is not None and not self._pixmap.isNull()
        if self.can_show_full() and (self._view_mode == "full" or (fallback and not covered)):
            return self._pixmap, QRectF(self._pixmap.rect()), self._bounds, True
        if not (covered or fallback):
            return None
        bounds = self._region if covered else self._bounds
        x, y, width, height = bounds
        bx, by, bw, bh = self._bounds
        sx, sy = self._pixmap.width() / bw, self._pixmap.height() / bh
        return self._pixmap, QRectF((x - bx) * sx, (y - by) * sy, width * sx, height * sy), bounds, False

    def _render_pyramid(self, painter: QPainter, bg_color: QColor, pixels) -> bool:
        pixmap, source, disp_bounds, whole = pixels
        if self.width() <= 0 or self.height() <= 0:
            return False
        pyr = self._canvas_cache.ensure_pyramid(pixmap)
        if pyr is None:
            return False
        if (self._canvas_cache.pyramid_key is not None
                and self._canvas_cache.pyramid_key[0] == "external"
                and self._pyramid_bounds is not None):
            bx, by, bw, bh = self._pyramid_bounds
            if bw <= 0 or bh <= 0:
                return False
            if whole:
                if self._bounds != self._pyramid_bounds:
                    return False
                psrc = QRectF(0.0, 0.0, float(pyr.width), float(pyr.height))
            else:
                rx, ry, rw, rh = disp_bounds
                if rx < bx or ry < by or rx + rw > bx + bw or ry + rh > by + bh:
                    return False
                rx_s, ry_s = pyr.width / float(bw), pyr.height / float(bh)
                psrc = QRectF((rx - bx) * rx_s, (ry - by) * ry_s, rw * rx_s, rh * ry_s)
        else:
            psrc = source
        if psrc.width() <= 0.0 or psrc.height() <= 0.0:
            return False
        target = QRectF(self.rect())
        if whole:
            scale = min(target.width() / psrc.width(), target.height() / psrc.height())
            tw, th = psrc.width() * scale, psrc.height() * scale
            target = QRectF(target.center().x() - tw / 2.0, target.center().y() - th / 2.0, tw, th)
        sx, sy = target.width() / psrc.width(), target.height() / psrc.height()
        if sx <= 0.0 or sy <= 0.0 or abs(sx - sy) > max(sx, sy) * 1e-3:
            return False
        dpr = max(1.0, float(self.devicePixelRatioF()))
        pw, ph = max(1, math.ceil(self.width() * dpr)), max(1, math.ceil(self.height() * dpr))
        zoom = 0.5 * (sx + sy) * dpr
        opaque = not (pixmap is not None and pixmap.hasAlphaChannel())
        bg_bgra = (bg_color.blue(), bg_color.green(), bg_color.red(), 255) if opaque else (0, 0, 0, 0)
        interp = "bilinear" if (whole or psrc.width() > self.width() * dpr) else "nearest"
        return self._canvas_cache.render_viewport(
            painter, pyr, pw=pw, ph=ph, dpr=dpr,
            src_x=psrc.x() - target.x() / sx, src_y=psrc.y() - target.y() / sy,
            zoom=zoom, interp=interp, bg_bgra=bg_bgra, opaque=opaque,
            fill_bg=bg_color, fill_rect=QRectF(self.rect()),
        )

    def paintEvent(self, event):  # noqa: N802
        from ui.styles import tokens

        painter = QPainter(self)
        theme = tokens()
        bg_color = QColor(theme["inspectionCanvas"])
        pixels = self.displayed_pixels()
        rendered = pixels is not None and self._render_pyramid(painter, bg_color, pixels)
        if rendered:
            painter.setPen(QColor(theme["border"]))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(self.rect().adjusted(0, 0, -1, -1))
        else:
            theme = self._background(painter)
            if pixels is not None:
                pixmap, source, _, whole = pixels
                target = QRectF(self.rect())
                if whole:
                    scale = min(target.width() / source.width(), target.height() / source.height())
                    w, h = source.width() * scale, source.height() * scale
                    target = QRectF(target.center().x() - w / 2, target.center().y() - h / 2, w, h)
                painter.setRenderHint(
                    QPainter.RenderHint.SmoothPixmapTransform,
                    whole or source.width() > self.width() * self.devicePixelRatioF(),
                )
                painter.drawPixmap(target, pixmap, source)
            else:
                self._empty(painter, theme, self._status)
        if self._selected:
            self._draw_outline(painter, self.rect().adjusted(1, 1, -2, -2), QColor(theme["accent"]), 3)
        if self.hasFocus():
            self._draw_outline(painter, self.rect().adjusted(5, 5, -6, -6), QColor(theme["accent"]), 2, Qt.PenStyle.DashLine)
        self._label(painter, theme, elide_mode=Qt.TextElideMode.ElideMiddle)
        painter.end()
