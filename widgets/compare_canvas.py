"""Source selection and exact result crops for the comparison workbench."""
from itertools import chain
import math

from PyQt6.QtCore import QPointF, QRect, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPen, QTransform
from PyQt6.QtWidgets import QWidget

from locales import trans


DEFAULT_DETAIL_SIZE = 340


class _Canvas(QWidget):
    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self._title = title

    def _background(self, painter):
        # Importing widgets must not initialize the application's UI package.
        from ui.styles import tokens

        theme = tokens()
        painter.fillRect(self.rect(), QColor(theme['inspectionCanvas']))
        painter.setPen(QColor(theme["border"]))
        painter.drawRect(self.rect().adjusted(0, 0, -1, -1))
        return theme

    def _label(self, painter, theme, title=None):
        title = title or self._title
        metrics = painter.fontMetrics()
        width = min(self.width() - 12,
                    metrics.horizontalAdvance(title) + 16)
        bar = QRect(self.width() - width - 6, 6, width,
                    max(22, metrics.height() + 4))
        painter.fillRect(bar, QColor(theme["accent"]))
        painter.setPen(QColor(theme["textOnAccent"]))
        title = metrics.elidedText(title, Qt.TextElideMode.ElideRight,
                                   max(0, width - 16))
        painter.drawText(bar, Qt.AlignmentFlag.AlignCenter, title)

    def _empty(self, painter, theme, status=""):
        painter.setPen(QColor(theme['canvasText']))
        painter.drawText(self.rect().adjusted(12, 36, -12, -12),
                         Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                         status or trans.t("compare_no_image"))


class SourceCanvas(_Canvas):
    """A fitted source image with a persistent, integer inspection square."""

    regionChanged = pyqtSignal(object)
    viewportChanged = pyqtSignal()

    def __init__(self, title: str, parent=None, *, fit_upscale=False):
        super().__init__(title, parent)
        self._fit_upscale = fit_upscale
        self._pixmap = None
        self._pixmap_rect = None
        self._tiles = []
        self._retained_tiles = []
        self._preview_only = False
        self._native_status = ''
        self._camera_size = None
        self._source_size = (0, 0)
        self._region = None
        self._region_centre = None
        self._magnification = 1.0
        self._detail_size = DEFAULT_DETAIL_SIZE
        self._zoom = 1.0
        self._actual = False
        self._pan = QPointF()
        self._fit_pending = False
        self._drag_region = False
        self._region_enabled = True
        self._pan_from = None
        self._viewport_timer = QTimer(self)
        self._viewport_timer.setSingleShot(True)
        self._viewport_timer.setInterval(90)
        self._viewport_timer.timeout.connect(self.viewportChanged.emit)
        self.setMinimumSize(180, 130)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.CrossCursor)

    def set_title(self, title):
        self._title = title
        self.setAccessibleName(title)
        self.update()

    def has_image(self) -> bool:
        return min(self._source_size) > 0

    def set_region_enabled(self, enabled: bool) -> None:
        """Show and accept the inspection square when enabled."""
        enabled = bool(enabled)
        if enabled == self._region_enabled:
            return
        self._region_enabled = enabled
        if not enabled:
            self._drag_region = False
        self.setCursor(Qt.CursorShape.CrossCursor if enabled
                       else Qt.CursorShape.ArrowCursor)
        self.update()

    def region_enabled(self) -> bool:
        return self._region_enabled

    def _emit_viewport_changed(self, *, immediate: bool = True) -> None:
        if immediate:
            self._viewport_timer.stop()
            self.viewportChanged.emit()
        else:
            self._viewport_timer.start()

    def set_pixmap(self, pixmap, reset=False, *, source_size=None, preview_only=False,
                   preserve_tiles=False, pixmap_rect=None):
        size = (tuple(source_size) if source_size is not None else
                (pixmap.width(), pixmap.height()) if pixmap is not None else (0, 0))
        if not preserve_tiles or reset or size != self._source_size:
            self._drag_region = False
            if self._pan_from is not None:
                self._pan_from = None
                self.setCursor(Qt.CursorShape.CrossCursor if self._region_enabled
                               else Qt.CursorShape.ArrowCursor)
            self._tiles.clear()
            self._retained_tiles.clear()
            self._native_status = ''
        self._pixmap = pixmap
        self._pixmap_rect = pixmap_rect
        self._preview_only = preview_only
        self._source_size = size
        if not self.has_image():
            self._native_status = ''
            self._set_region(None)
        elif reset or self._camera_size != self._source_size:
            self._camera_size = self._source_size
            self._fit_pending = True
            self.set_region_centre(QPointF(self._source_size[0] / 2,
                                          self._source_size[1] / 2))
            if self.isVisible():
                self.fit()
                return
        elif self._region is None:
            self.set_region_centre(QPointF(self._source_size[0] / 2, self._source_size[1] / 2))
        self.update()
        self._emit_viewport_changed(immediate=True)

    def viewport_tiles(self, max_side):
        """Return visible working-image rectangles and their physical display sizes."""
        if not self.has_image() or not self.isVisible() or self._fit_pending:
            return ()
        width, height = self._source_size
        density = min(1., self._zoom * self.devicePixelRatioF())
        if self._pixmap is not None:
            # Warped and resized previews can contain interpolated pixels even
            # when their stored dimensions appear sufficient for a closer look.
            inspecting = self._preview_only and (self._actual or self._zoom > self._fit_zoom())
            if (not inspecting and self._pixmap.width() >= round(width * density)
                    and self._pixmap.height() >= round(height * density)):
                return ()
        visible = self._image_transform().inverted()[0].mapRect(QRectF(self.rect()))
        left, top = max(0, math.floor(visible.left())), max(0, math.floor(visible.top()))
        right = min(width, math.ceil(visible.right()))
        bottom = min(height, math.ceil(visible.bottom()))
        step = max(1, math.floor((max_side - 2) / density))
        tiles = []
        for y in range(top, bottom, step):
            for x in range(left, right, step):
                w, h = min(step, right - x), min(step, bottom - y)
                tiles.append(((x, y, w, h), (math.ceil(w * density), math.ceil(h * density))))
        return tuple(tiles)

    def set_native_status(self, text):
        self._native_status = text
        self.update()

    def clear_tiles(self):
        self._viewport_timer.stop()
        self._tiles.clear()
        self._retained_tiles.clear()
        self.update()

    def stash_tiles(self):
        """Retain the current tiles underneath until replacement tiles arrive."""
        if self._tiles:
            if not self._retained_tiles:
                self._retained_tiles = self._tiles
            self._tiles = []

    def clear_retained_tiles(self):
        if self._retained_tiles:
            self._retained_tiles.clear()
            self.update()

    def add_tile(self, rect, pixmap):
        self._tiles.append((QRectF(*rect), pixmap))
        self.update()

    def region(self):
        """Return (x, y, width, height) in aligned-image pixels, or None."""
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
        side = min(width, height,
                   max(1, round(self._detail_size * self.devicePixelRatioF() / self._magnification)))
        half = side / 2
        # Keep the subpixel centre independently of the integer crop. Reusing
        # the rounded crop's centre accumulates drift while a slider moves.
        self._region_centre = QPointF(
            max(half, min(width - half, point.x())),
            max(half, min(height - half, point.y())))
        x = round(self._region_centre.x() - half)
        y = round(self._region_centre.y() - half)
        self._set_region((x, y, side, side))

    def set_detail_size(self, size: int):
        """Resize the inspected extent while retaining its centre and zoom."""
        self._detail_size = max(1, int(size))
        self.set_magnification(self._magnification)

    def set_magnification(self, factor: float):
        self._magnification = max(0.25, min(8.0, float(factor)))
        if self._region_centre is not None:
            self.set_region_centre(self._region_centre)

    def magnification(self) -> float:
        return self._magnification

    def _fit_zoom(self):
        zoom = min(max(1, self.width() - 8) / self._source_size[0],
                   max(1, self.height() - 8) / self._source_size[1])
        return zoom if self._fit_upscale else min(zoom, 1.0 / self.devicePixelRatioF())

    def fit(self):
        if not self.has_image():
            return
        self._actual = False
        self._zoom = self._fit_zoom()
        self._pan = QPointF()
        self._fit_pending = not self.isVisible()
        self.update()
        self._emit_viewport_changed(immediate=True)

    def actual_size(self):
        if self._region_centre is not None:
            self._centre_at_actual_size(self._region_centre)

    def _centre_at_actual_size(self, point):
        dpr = self.devicePixelRatioF()
        self._actual = True
        self._zoom = 1.0 / dpr
        self._fit_pending = False
        centre = QPointF(self.width() / 2, self.height() / 2)
        self._pan += centre - self.image_to_widget(point)
        # Align source pixel edges with physical device pixel edges.
        origin = self.image_to_widget(QPointF()) * dpr
        self._pan += (QPointF(round(origin.x()), round(origin.y())) - origin) / dpr
        self.update()
        self._emit_viewport_changed(immediate=True)

    def display_density_changed(self):
        self.set_detail_size(self._detail_size)
        if self._actual and self.has_image():
            centre = self.widget_to_image(QPointF(self.width() / 2, self.height() / 2))
            self._centre_at_actual_size(centre)
        else:
            self._emit_viewport_changed(immediate=True)

    def showEvent(self, event):  # noqa: N802
        super().showEvent(event)
        if self._fit_pending:
            self.fit()
        else:
            self._emit_viewport_changed(immediate=True)

    def resizeEvent(self, event):  # noqa: N802
        super().resizeEvent(event)
        if self.isVisible() and self.has_image() and not self._fit_pending:
            self._emit_viewport_changed(immediate=False)

    def _image_transform(self):
        if not self.has_image():
            return QTransform()
        x = (self.width() - self._source_size[0] * self._zoom) / 2
        y = (self.height() - self._source_size[1] * self._zoom) / 2
        return QTransform(self._zoom, 0, 0, self._zoom,
                          x + self._pan.x(), y + self._pan.y())

    def image_to_widget(self, point: QPointF):
        return self._image_transform().map(point)

    def widget_to_image(self, point: QPointF):
        inverse, _ = self._image_transform().inverted()
        return inverse.map(point)

    def mousePressEvent(self, event):  # noqa: N802
        if not self.has_image():
            return super().mousePressEvent(event)
        if (event.button() == Qt.MouseButton.LeftButton
                and self._region_enabled):
            self._drag_region = True
            self.set_region_centre(self.widget_to_image(event.position()))
            event.accept()
        elif event.button() in (Qt.MouseButton.RightButton,
                                Qt.MouseButton.MiddleButton):
            self._pan_from = QPointF(event.position())
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):  # noqa: N802
        if self._drag_region and self._region_enabled and self.has_image():
            self.set_region_centre(self.widget_to_image(event.position()))
            event.accept()
        elif self._pan_from is not None:
            delta = event.position() - self._pan_from
            if not delta.isNull():
                self._pan += delta
                self._pan_from = QPointF(event.position())
                self.update()
                self._emit_viewport_changed(immediate=False)
            event.accept()
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):  # noqa: N802
        if (event.button() == Qt.MouseButton.LeftButton and self._drag_region
                and self._region_enabled):
            self.set_region_centre(self.widget_to_image(event.position()))
            self._drag_region = False
            event.accept()
        elif (event.button() in (Qt.MouseButton.RightButton,
                                 Qt.MouseButton.MiddleButton)
              and self._pan_from is not None):
            self._pan += event.position() - self._pan_from
            self._pan_from = None
            self.setCursor(Qt.CursorShape.CrossCursor if self._region_enabled
                           else Qt.CursorShape.ArrowCursor)
            self.update()
            self._emit_viewport_changed(immediate=True)
            event.accept()
        else:
            super().mouseReleaseEvent(event)

    def wheelEvent(self, event):  # noqa: N802
        delta = event.angleDelta().y()
        if not self.has_image() or not delta:
            event.ignore()
            return
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self._actual = False
            factor = 1.15 if delta > 0 else 1 / 1.15
            max_zoom = 12.0 * max(1.0, self._fit_zoom()) if self._fit_upscale else 12.0
            zoom = max(0.000001, min(max_zoom, self._zoom * factor))
            if zoom != self._zoom:
                anchor = self.widget_to_image(event.position())
                self._zoom = zoom
                self._pan += event.position() - self.image_to_widget(anchor)
                self.update()
                self._emit_viewport_changed(immediate=False)
        elif self._region_enabled:
            factor = 1.2 if delta > 0 else 1 / 1.2
            self.set_magnification(self._magnification * factor)
        else:
            event.ignore()
            return
        event.accept()

    def paintEvent(self, event):  # noqa: N802
        painter = QPainter(self)
        theme = self._background(painter)
        if self.has_image():
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform,
                                  self._zoom * self.devicePixelRatioF() < 1.0)
            transform = self._image_transform()
            if self._pixmap is not None:
                source = self._pixmap_rect or QRectF(self._pixmap.rect())
                painter.drawPixmap(transform.mapRect(QRectF(0, 0, *self._source_size)),
                                   self._pixmap, source)
            for bounds, pixmap in chain(self._retained_tiles, self._tiles):
                painter.drawPixmap(transform.mapRect(bounds), pixmap, QRectF(pixmap.rect()))
            if self._region is not None and self._region_enabled:
                painter.setPen(QPen(QColor(255, 255, 255), 2))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawRect(transform.mapRect(QRectF(*self._region)))
        else:
            self._empty(painter, theme)
        self._label(painter, theme, self._native_status or self._title)
        painter.end()


class DetailCanvas(_Canvas):
    """Display only the requested aligned-image rectangle from stored pixels."""

    def __init__(self, title: str, parent=None):
        super().__init__(title, parent)
        self._pixmap = None
        self._bounds = None
        self._full = False
        self._pending = False
        self._region = None
        self._status = ""
        # "detail" crops to the inspection rectangle; "full" shows the whole
        # computed result. Computing a full frame and only ever displaying a
        # crop read as "the full frame was not really rendered".
        self._view_mode = "detail"
        self._selected = False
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
        """Only a display explicitly identified as a complete frame is full."""
        return bool(self._full and self._pixmap is not None and not self._pixmap.isNull())

    def set_result(self, pixmap, bounds, *, full=False, pending=False):
        """Store pixels and their (x, y, width, height) image-space bounds."""
        self._pixmap = pixmap
        self._bounds = tuple(bounds) if bounds is not None else None
        self._full = bool(full)
        self._pending = bool(pending)
        self.update()

    def set_region(self, region):
        self._region = tuple(region) if region is not None else None
        self.update()

    def set_status(self, text):
        self._status = text or ""
        self.update()

    def has_region(self) -> bool:
        """Whether stored pixels cover the entire current inspection region."""
        if (self._pixmap is None or self._pixmap.isNull()
                or self._bounds is None or self._region is None):
            return False
        x, y, width, height = self._region
        bx, by, bw, bh = self._bounds
        return (width > 0 and height > 0 and x >= bx and y >= by
                and x + width <= bx + bw and y + height <= by + bh)

    def displayed_pixels(self):
        """Return the shared pixmap, its source rectangle and aligned bounds."""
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
        source = QRectF((x - bx) * sx, (y - by) * sy, width * sx, height * sy)
        return self._pixmap, source, bounds, False

    def paintEvent(self, event):  # noqa: N802
        painter = QPainter(self)
        theme = self._background(painter)
        pixels = self.displayed_pixels()
        if pixels is not None:
            pixmap, source, _, whole = pixels
            target = QRectF(self.rect())
            if whole:
                scale = min(target.width() / source.width(), target.height() / source.height())
                width, height = source.width() * scale, source.height() * scale
                target = QRectF(target.center().x() - width / 2,
                                target.center().y() - height / 2, width, height)
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform,
                                  whole or source.width() > self.width() * self.devicePixelRatioF())
            painter.drawPixmap(target, pixmap, source)
        else:
            self._empty(painter, theme, self._status)
        if self._selected:
            # A visible border is the only selection cue; the title bar alone
            # is easy to miss among several equally sized cards.
            painter.setPen(QPen(QColor(theme["accent"]), 3))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(self.rect().adjusted(1, 1, -2, -2))
        if self.hasFocus():
            painter.setPen(QPen(QColor(theme["accent"]), 2, Qt.PenStyle.DashLine))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(self.rect().adjusted(5, 5, -6, -6))
        self._label(painter, theme)
        painter.end()
