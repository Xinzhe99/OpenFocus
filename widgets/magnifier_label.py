from typing import Optional

from PyQt6.QtCore import QCoreApplication, QEasingCurve, QEvent, QPointF, QPropertyAnimation, QRect, QRectF, QSizeF, Qt, QTimer, pyqtProperty, pyqtSignal
from PyQt6.QtGui import QColor, QContextMenuEvent, QFont, QImage, QPainter, QPen, QPixmap, QRegion, qGray
from PyQt6.QtWidgets import QApplication, QLabel

from locales import trans
from widgets.canvas_input import touchpad_pan_delta, wheel_zoom_steps
from widgets.canvas_empty_state import paint_empty_state

MAGNIFIER_MIN_SIZE = 64.0
MAGNIFIER_MAX_SIZE = 1024.0
DEFAULT_MAGNIFIER_SIZE = 320.0
DEFAULT_MAGNIFIER_ZOOM = 2.0
_PAN_BUTTONS = Qt.MouseButton.LeftButton | Qt.MouseButton.RightButton


def _paint_badge(
    painter: QPainter,
    rect: QRectF,
    text: str,
    bg: QColor,
    border: QPen | None = None,
    fg: QColor | None = None,
    radius: float = 0.0,
) -> None:
    if radius > 0.0:
        painter.setBrush(bg)
        painter.setPen(border if border is not None else Qt.PenStyle.NoPen)
        painter.drawRoundedRect(rect, radius, radius)
    else:
        painter.fillRect(rect, bg)
    painter.setPen(fg if fg is not None else QColor(255, 255, 255))
    painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)


def _make_oneshot_timer(parent, interval_ms: int, slot) -> QTimer:
    timer = QTimer(parent)
    timer.setSingleShot(True)
    timer.setInterval(interval_ms)
    timer.timeout.connect(slot)
    return timer


def _make_font(size: int, *, bold: bool = False, family: str | None = None) -> QFont:
    font = QFont()
    if family:
        font.setFamily(family)
    font.setPointSize(size)
    if bold:
        font.setBold(True)
    return font


class MagnifierLabel(QLabel):
    """Image label that supports zooming, a press-and-hold magnifier, and ROI selection."""

    enterPreview = pyqtSignal()
    leavePreview = pyqtSignal()
    roiChanged = pyqtSignal(QRectF)
    roiDeleted = pyqtSignal()
    roiModeExitRequested = pyqtSignal()
    alignRoiChanged = pyqtSignal(QRectF)
    alignRoiCleared = pyqtSignal()
    alignRoiModeExitRequested = pyqtSignal()
    sourceRegionRequested = pyqtSignal(object, object)
    sourceRegionsReleased = pyqtSignal(object)
    viewStateChanged = pyqtSignal()
    displayPixmapChanged = pyqtSignal(bool)
    magnifierSizeChanged = pyqtSignal(float)
    magnifierZoomChanged = pyqtSignal(float)

    def __init__(self, text: Optional[str] = "", parent=None, *, drag_to_pan: bool = False):
        super().__init__(parent)
        if text:
            self.setText(text)
        self.fusion_mask_editor = None
        self._magnifier_active = False
        self._magnifier_pos = QPointF()
        self._magnifier_size = DEFAULT_MAGNIFIER_SIZE
        self._magnifier_zoom = DEFAULT_MAGNIFIER_ZOOM
        self._loupe_zoom_initialized = False
        self._is_panning = False
        self._pan_button = Qt.MouseButton.NoButton
        self._pan_offset = QPointF(0, 0)
        self._last_mouse_pos = QPointF()
        self._right_press_pos: Optional[QPointF] = None
        self._right_drag_moved = False
        self._right_drag_pan_enabled = True
        self._suppress_mouse_context_menu = False
        self._loupe_hold_timer = (
            _make_oneshot_timer(self, QApplication.startDragTime(), self._show_loupe) if drag_to_pan else None
        )
        self._update_magnifier_hint()
        trans.languageChanged.connect(self._update_magnifier_hint)
        self.setMouseTracking(True)
        self._base_pixmap: Optional[QPixmap] = None
        self._source_pixmap: Optional[QPixmap] = None
        self._source_size = QSizeF()
        self._source_key = None
        self._source_regions = {}
        self._source_region_failed = False
        self._region_requests = {}
        self._region_serial = 0
        self._zoom_factor = 1.0
        self._min_zoom, self._max_zoom = 0.2, 5.0
        self._magnifier_min_zoom, self._magnifier_max_zoom = 0.5, 10.0

        self._zoom_indicator_visible = False
        self._zoom_indicator_opacity = 0.0
        self._zoom_indicator_animation = QPropertyAnimation(self, b"zoom_indicator_opacity")
        self._zoom_indicator_animation.setDuration(400)
        self._zoom_indicator_animation.setEasingCurve(QEasingCurve.Type.OutQuad)
        self._zoom_indicator_animation.finished.connect(self._on_zoom_indicator_animation_finished)
        self._zoom_indicator_timer = _make_oneshot_timer(self, 1000, self._start_zoom_indicator_fade)
        self._space_pressed = False
        self._last_cursor_state = None

        self._composite_key = None
        self._backing_pixmaps = [None, None]
        self._backing_index = 0
        self._interactive_transform = False
        self._refine_timer = _make_oneshot_timer(self, 90, self._refine_transform)

        self._roi_mode = False
        self._roi_rect: Optional[QRectF] = None
        self._roi_state = "none"
        self._roi_start_pos = QPointF()
        self._roi_original_rect = QRectF()
        self._roi_handle_size = 8
        self._hovering_handle = None

        self._align_roi_mode = False
        self._align_roi_rect: Optional[QRectF] = None
        self._align_roi_state = "none"
        self._align_roi_start_pos = QPointF()
        self._align_roi_original_rect = QRectF()
        self._align_hovering_handle = None

    @property
    def align_roi_mode(self) -> bool:
        return self._align_roi_mode

    @align_roi_mode.setter
    def align_roi_mode(self, enabled: bool):
        self._reset_interaction()
        self._align_roi_mode = bool(enabled)
        self._update_cursor()
        self.update()

    def get_align_roi_rect(self) -> Optional[QRectF]:
        """Return the current Alignment Detection Area in source image coordinates."""
        return self._align_roi_rect

    def set_align_roi_rect(self, rect: Optional[QRectF]) -> None:
        if rect is not None and not self._source_size.isEmpty():
            rect = self._clamp_roi_rect(rect)
        self._align_roi_rect = rect
        self.update()

    def clear_align_roi(self) -> None:
        had_rect = self._align_roi_rect is not None
        self._align_roi_rect = None
        self._align_roi_state = "none"
        self._align_hovering_handle = None
        if had_rect:
            self.alignRoiCleared.emit()
        self.update()

    @property
    def right_drag_pan_enabled(self) -> bool:
        """Whether dragging with the right mouse button pans the canvas."""
        return self._right_drag_pan_enabled

    @right_drag_pan_enabled.setter
    def right_drag_pan_enabled(self, enabled: bool) -> None:
        self._right_drag_pan_enabled = bool(enabled)
        if not self._right_drag_pan_enabled and self._pan_button == Qt.MouseButton.RightButton:
            self._reset_interaction()
            self._update_cursor()

    @property
    def roi_mode(self):
        return self._roi_mode

    @roi_mode.setter
    def roi_mode(self, enabled: bool):
        self._reset_interaction()
        self._roi_mode = enabled
        if not enabled:
            self._roi_rect = None
            self.roiDeleted.emit()
        self.update()

    def _reset_interaction(self):
        if self._loupe_hold_timer is not None:
            self._loupe_hold_timer.stop()
        self._is_panning = False
        self._pan_button = Qt.MouseButton.NoButton
        self._right_press_pos = None
        self._right_drag_moved = False
        self._last_mouse_pos = QPointF()
        if self._roi_state != "none":
            self._roi_rect = self._roi_original_rect
        self._roi_state = self._align_roi_state = "none"
        if self._hovering_handle is not None or self._align_hovering_handle is not None:
            self._hovering_handle = self._align_hovering_handle = None
            self.update()
        self._last_cursor_state = None
        self.unsetCursor()
        self._refine_timer.stop()
        self._interactive_transform = False

    def _stop_zoom_indicator(self) -> None:
        self._zoom_indicator_timer.stop()
        self._zoom_indicator_animation.stop()
        self._zoom_indicator_visible = False
        self._zoom_indicator_opacity = 0.0

    def _clear_source_state(self, *, release_regions: bool) -> None:
        if release_regions and self._source_key is not None:
            self.sourceRegionsReleased.emit(self._source_key)
        self._base_pixmap = self._source_pixmap = self._source_key = self._composite_key = None
        self._source_size = QSizeF()
        self._source_regions.clear()
        self._region_requests.clear()
        self._source_region_failed = False
        self._backing_pixmaps = [None, None]
        self._magnifier_active = False
        self._stop_zoom_indicator()

    def _begin_interactive_transform(self):
        self._interactive_transform = True
        self._refine_timer.start()

    def _refine_transform(self):
        self._refine_timer.stop()
        self._interactive_transform = False
        if self._has_pixmap():
            self._update_scaled_pixmap(clamp=False)

    def get_roi_rect(self) -> Optional[QRectF]:
        """Return the committed ROI in base image coordinates."""
        return self._roi_rect if self._roi_state == "none" else self._roi_original_rect

    def _clamp_point_to_source(self, point: QPointF) -> QPointF:
        if self._source_size.isEmpty():
            return QPointF(point)
        return QPointF(
            max(0.0, min(point.x(), self._source_size.width())),
            max(0.0, min(point.y(), self._source_size.height())),
        )

    def _clamp_roi_rect(self, rect: QRectF, *, preserve_size: bool = False) -> QRectF:
        if self._source_size.isEmpty():
            return QRectF(rect)
        max_w, max_h = self._source_size.width(), self._source_size.height()
        if preserve_size:
            w, h = min(rect.width(), max_w), min(rect.height(), max_h)
            return QRectF(max(0.0, min(rect.x(), max(0.0, max_w - w))), max(0.0, min(rect.y(), max(0.0, max_h - h))), w, h)
        return QRectF(
            QPointF(max(0.0, min(rect.left(), max_w)), max(0.0, min(rect.top(), max_h))),
            QPointF(max(0.0, min(rect.right(), max_w)), max(0.0, min(rect.bottom(), max_h))),
        ).normalized()

    def set_roi_rect(self, rect: Optional[QRectF], *, edited=False) -> bool:
        if rect is not None and not self._source_size.isEmpty():
            rect = self._clamp_roi_rect(rect)
        previous = self.get_roi_rect()
        self._roi_state = "none"
        self._roi_rect = rect
        changed = rect != previous
        if edited and changed:
            self.roiDeleted.emit() if rect is None else self.roiChanged.emit(rect)
        self.update()
        return changed
    def _has_pixmap(self) -> bool:
        return self._base_pixmap is not None and not self._base_pixmap.isNull()

    def _get_layout_params(self):
        """Calculate layout parameters: scale, offset_x, offset_y."""
        if not self._has_pixmap():
            return 1.0, 0.0, 0.0
        scaled_w, scaled_h = self._display_size()
        scale = scaled_w / self._source_size.width()
        x = (max(1, self.width()) - scaled_w) / 2.0 + self._pan_offset.x()
        y = (max(1, self.height()) - scaled_h) / 2.0 + self._pan_offset.y()
        return scale, x, y

    def visible_image_rect(self) -> QRect:
        """Return the drawn image bounds clipped to the viewport."""
        if not self._has_pixmap():
            return QRect()
        _, x, y = self._get_layout_params()
        return QRectF(x, y, *self._display_size()).toAlignedRect().intersected(self.rect())

    def displayed_image_brightness(self, rect: QRect) -> float:
        """Sample a canvas rectangle from the last composited image in widget coordinates."""
        pixmap = self._backing_pixmaps[self._backing_index]
        background = self.palette().color(self.backgroundRole())
        if pixmap is None or rect.isEmpty():
            return qGray(background.rgb())
        dpr = pixmap.devicePixelRatio()
        source = QRectF(rect.x() * dpr, rect.y() * dpr, rect.width() * dpr, rect.height() * dpr)
        patch = QImage(12, 4, QImage.Format.Format_RGB32)
        patch.fill(background)
        painter = QPainter(patch)
        painter.drawPixmap(QRectF(patch.rect()), pixmap, source)
        painter.end()
        return sum(qGray(patch.pixel(x, y)) for y in range(patch.height()) for x in range(patch.width())) / (
            patch.width() * patch.height()
        )

    def _map_from_base(self, point: QPointF) -> QPointF:
        scale, dx, dy = self._get_layout_params()
        return QPointF(point.x() * scale + dx, point.y() * scale + dy)

    def _map_to_base(self, point: QPointF) -> QPointF:
        scale, dx, dy = self._get_layout_params()
        return QPointF(0, 0) if scale == 0 else QPointF((point.x() - dx) / scale, (point.y() - dy) / scale)

    def _roi_in_widget(self, roi: QRectF) -> QRectF:
        scale, dx, dy = self._get_layout_params()
        return QRectF(roi.x() * scale + dx, roi.y() * scale + dy, roi.width() * scale, roi.height() * scale)

    def _get_handle_rects(self, widget_roi: QRectF):
        """Get handles in widget coordinates."""
        s, hs = self._roi_handle_size, self._roi_handle_size / 2
        l, t, r, b = widget_roi.left(), widget_roi.top(), widget_roi.right(), widget_roi.bottom()
        del_rect, del_sz = QRectF(), 16
        if widget_roi.intersects(QRectF(self.rect())) and min(self.width(), self.height()) >= del_sz:
            dx = r - hs - del_sz if r + hs + del_sz > self.width() else r + hs
            dy = t + hs if t - del_sz < 0 else t - del_sz
            del_rect = QRectF(max(0.0, min(dx, self.width() - del_sz)), max(0.0, min(dy, self.height() - del_sz)), del_sz, del_sz)
        return {
            "tl": QRectF(l - hs, t - hs, s, s),
            "tr": QRectF(r - hs, t - hs, s, s),
            "bl": QRectF(l - hs, b - hs, s, s),
            "br": QRectF(r - hs, b - hs, s, s),
            "del": del_rect,
        }

    def _get_zoom_indicator_opacity(self):
        return self._zoom_indicator_opacity

    def _set_zoom_indicator_opacity(self, value):
        self._zoom_indicator_opacity = value
        self.update()

    zoom_indicator_opacity = pyqtProperty(float, fget=_get_zoom_indicator_opacity, fset=_set_zoom_indicator_opacity)

    def _update_magnifier_hint(self):
        key = "canvas_drag_hint" if self._loupe_hold_timer is not None else "magnifier_hint"
        self.setToolTip(trans.t(key))

    def set_magnifier_settings(self, size=None, zoom=None, min_zoom=None, max_zoom=None):
        if size is not None and size > 0:
            self._magnifier_size = max(MAGNIFIER_MIN_SIZE, min(size, MAGNIFIER_MAX_SIZE))
        if zoom is not None and zoom > 0:
            self._magnifier_zoom = zoom
            self._loupe_zoom_initialized = True
        if min_zoom is not None and min_zoom > 0:
            self._magnifier_min_zoom = min_zoom
        if max_zoom is not None and max_zoom > 0:
            self._magnifier_max_zoom = max_zoom

    def reset_magnifier_settings(self):
        self._magnifier_size = DEFAULT_MAGNIFIER_SIZE
        self._magnifier_zoom = DEFAULT_MAGNIFIER_ZOOM
        self._loupe_zoom_initialized = False
        self.update()

    def set_display_pixmap(self, pixmap: Optional[QPixmap], *, source_size=None, source_key=None, source_pixmap=None):
        """Set a frame's preview and its original pixel domain."""
        self._reset_interaction()
        changed_source = source_key != self._source_key
        release = self._source_key is not None and (changed_source or pixmap is None or pixmap.isNull())
        if pixmap is None or pixmap.isNull():
            self._clear_source_state(release_regions=release)
            super().clear()
            self.viewStateChanged.emit()
            self.displayPixmapChanged.emit(False)
            self.update()
            return
        if release:
            self.sourceRegionsReleased.emit(self._source_key)
        self._source_regions.clear()
        self._region_requests.clear()
        self._source_region_failed = False
        self._composite_key = None
        self._base_pixmap = pixmap
        self._source_key = source_key
        self._source_size = QSizeF(*source_size) if source_size is not None else QSizeF(pixmap.size())
        self._source_pixmap = pixmap if source_size is None else source_pixmap
        if self._source_pixmap is not None and self._source_pixmap.isNull():
            self._source_pixmap = None
        self.setText("")
        if changed_source and self._magnifier_active:
            self._ensure_native_loupe()
        self._update_scaled_pixmap()
        self.viewStateChanged.emit()
        self.displayPixmapChanged.emit(True)

    def pixmap(self) -> QPixmap:
        if self._has_pixmap():
            self._update_scaled_pixmap(clamp=False, schedule_update=False)
        canvas = self._backing_pixmaps[self._backing_index]
        return QPixmap(canvas) if canvas is not None else super().pixmap()

    def set_source_region(self, pixmap, rect, *, source_key, request) -> bool:
        """Accept only the latest region of the current source generation."""
        kind = request[0]
        if (
            source_key != self._source_key
            or self._base_pixmap is None
            or self._region_requests.get(kind) != request
            or pixmap is None
            or pixmap.isNull()
        ):
            return False
        self._source_regions[kind] = (pixmap, QRectF(*rect))
        self._composite_key = None
        self.update()
        return True

    def set_source_region_failed(self, source_key):
        """Keep showing the current preview after original detail fails."""
        if source_key == self._source_key and self._base_pixmap is not None:
            self._source_region_failed = True
            self.update()

    def _fit_scale(self):
        if self._source_size.isEmpty():
            return 1.0
        return min(max(1, self.width()) / self._source_size.width(), max(1, self.height()) / self._source_size.height())

    def _view_max_zoom(self):
        return max(self._max_zoom, 8.0 / (self._fit_scale() * self.devicePixelRatioF()))

    def _loupe_max_zoom(self, scale=None):
        if scale is None:
            scale, _, _ = self._get_layout_params()
        return max(self._magnifier_max_zoom, 16.0 / (scale * self.devicePixelRatioF()))

    def _ensure_native_loupe(self):
        if not self._loupe_zoom_initialized:
            scale, _, _ = self._get_layout_params()
            self._magnifier_zoom = max(
                self._magnifier_zoom, self._magnifier_min_zoom, 1.0 / (scale * self.devicePixelRatioF())
            )
            self._loupe_zoom_initialized = True

    def _request_region(self, kind, rect, size):
        geometry = (rect.x(), rect.y(), rect.width(), rect.height())
        size = (max(1, round(size[0])), max(1, round(size[1])))
        old = self._region_requests.get(kind)
        if old is not None and old[2:] == (geometry, size):
            return
        self._region_serial += 1
        request = (kind, self._region_serial, geometry, size)
        self._region_requests[kind] = request
        self.sourceRegionRequested.emit(self._source_key, request)

    def _request_source_regions(self):
        if self._source_pixmap is not None or self._base_pixmap is None or self._source_region_failed:
            return
        dpr = self.devicePixelRatioF()
        if not (self._is_panning and self._interactive_transform):
            scale, x, y = self._get_layout_params()
            preview_scale = min(
                self._base_pixmap.width() / self._source_size.width(),
                self._base_pixmap.height() / self._source_size.height(),
            )
            if scale * dpr > preview_scale:
                visible = QRectF(x, y, *self._display_size()).intersected(QRectF(self.rect()))
                if not visible.isEmpty():
                    self._request_region(
                        "view",
                        QRectF((visible.x() - x) / scale, (visible.y() - y) / scale, visible.width() / scale, visible.height() / scale),
                        (visible.width() * dpr, visible.height() * dpr),
                    )
        if self._magnifier_active:
            source, target = self._magnifier_rects()
            self._request_region("loupe", source, (target.width() * dpr, target.height() * dpr))

    def refresh_display(self):
        self._update_scaled_pixmap()

    def view_zoom_state(self):
        """Return the fit-relative zoom, its limits, and image availability."""
        return self._zoom_factor, self._min_zoom, self._view_max_zoom(), self._has_pixmap()

    def native_pixel_zoom_factor(self) -> float:
        """Return the fit-relative zoom corresponding to 1:1 actual image pixels."""
        if not self._has_pixmap():
            return 1.0
        target = 1.0 / max(1e-6, self._fit_scale() * self.devicePixelRatioF())
        return min(max(target, self._min_zoom), self._view_max_zoom())

    def actual_zoom_percent(self) -> float:
        """Return the displayed percentage relative to 1:1 actual pixels."""
        return self._fit_scale() * self._zoom_factor * self.devicePixelRatioF() * 100.0 if self._has_pixmap() else 0.0

    def _apply_zoom_anchor(self, new_zoom: float, base_point: QPointF, anchor: QPointF) -> None:
        """Zoom keeping ``base_point`` at ``anchor``, then clamp pan to the visible bounds."""
        self._zoom_factor = new_zoom
        projected = self._map_from_base(base_point)
        self._pan_offset += anchor - projected
        self._clamp_pan_offset()

    def set_view_zoom(self, target_zoom: float, *, interactive: bool = False, show_indicator: bool = True) -> None:
        """Set fit-relative zoom anchored at viewport center."""
        old_zoom, minimum, maximum, available = self.view_zoom_state()
        if not available:
            return
        new_zoom = min(max(float(target_zoom), minimum), maximum)
        centre = QPointF(self.width() / 2.0, self.height() / 2.0)
        base_point = self._map_to_base(centre)
        self._apply_zoom_anchor(new_zoom, base_point, centre)
        if interactive:
            self._begin_interactive_transform()
        else:
            self._interactive_transform = False
            self._refine_timer.stop()
        # Pan was already clamped against the new zoom by _apply_zoom_anchor.
        self._update_scaled_pixmap(clamp=False)
        if show_indicator and abs(new_zoom - old_zoom) > 1e-6:
            self._show_zoom_indicator()
        self.viewStateChanged.emit()

    def zoom_to_actual_pixels(self) -> None:
        """Zoom the view cleanly to 1:1 actual source pixels."""
        self.set_view_zoom(self.native_pixel_zoom_factor(), interactive=False, show_indicator=True)

    def zoom_to_fit(self) -> None:
        """Zoom the view cleanly to fit inside the canvas."""
        self.reset_view()

    def zoom_view(self, zoom_in):
        """Zoom around the view centre, keeping the image within pan bounds."""
        old_zoom, minimum, maximum, available = self.view_zoom_state()
        if not available or (zoom_in and old_zoom >= maximum) or (not zoom_in and old_zoom <= minimum):
            return
        new_zoom = min(old_zoom * 1.1, maximum) if zoom_in else max(old_zoom / 1.1, minimum)
        if new_zoom != old_zoom:
            self.set_view_zoom(new_zoom, interactive=False, show_indicator=True)

    def reset_view(self):
        self._refine_timer.stop()
        self._interactive_transform = False
        self._stop_zoom_indicator()
        self._zoom_factor = 1.0
        self._pan_offset = QPointF(0, 0)
        self.viewStateChanged.emit()
        if not self._has_pixmap():
            super().clear()
            self._last_cursor_state = None
            self.unsetCursor()
            self.update()
            return
        self._update_scaled_pixmap()

    def clear(self):
        self._reset_interaction()
        self._clear_source_state(release_regions=True)
        self._zoom_factor = 1.0
        self._pan_offset = QPointF(0, 0)
        self._last_cursor_state = None
        self.unsetCursor()
        super().clear()
        self.viewStateChanged.emit()
        self.displayPixmapChanged.emit(False)

    def wheelEvent(self, event):
        if self._is_panning:
            event.accept()
            return

        if (hold := self._loupe_hold_timer) is not None and hold.isActive() and event.angleDelta().y():
            hold.stop()
            self._show_loupe()

        if self._magnifier_active:
            self._magnifier_pos = event.position()
            delta = event.angleDelta().y()
            if delta == 0:
                event.ignore()
                return
            if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
                steps = max(-100, min(delta / 120.0, 100))
                size = max(MAGNIFIER_MIN_SIZE, min(self._magnifier_size * (1.1 ** steps), MAGNIFIER_MAX_SIZE))
                if size != self._magnifier_size:
                    self._magnifier_size = size
                    self.magnifierSizeChanged.emit(size)
            else:
                maximum = self._loupe_max_zoom()
                current = min(max(self._magnifier_zoom, self._magnifier_min_zoom), maximum)
                zoom = min(max(current * 1.2 if delta > 0 else current / 1.2, self._magnifier_min_zoom), maximum)
                if zoom != current:
                    self._magnifier_zoom = zoom
                    self.magnifierZoomChanged.emit(zoom)
            self._request_source_regions()
            self.update()
            event.accept()
            return

        if not self._has_pixmap():
            super().wheelEvent(event)
            return

        if (delta := touchpad_pan_delta(event)) is not None:
            if delta.isNull():
                event.accept()
                return
            previous = self._pan_offset
            self._pan_offset = previous + delta
            self._clamp_pan_offset()
            if self._pan_offset != previous:
                self._begin_interactive_transform()
                self._composite_key = None
                self.update()
                self.viewStateChanged.emit()
            event.accept()
            return

        if not (steps := wheel_zoom_steps(event)):
            event.ignore()
            return

        old_zoom = self._zoom_factor
        new_zoom = max(self._min_zoom, min(old_zoom * 1.1 ** steps, self._view_max_zoom()))
        if new_zoom != old_zoom:
            mouse_pos = event.position()
            base_point = self._map_to_base(mouse_pos)
            anchor = mouse_pos
            if not (0 <= base_point.x() <= self._source_size.width() and 0 <= base_point.y() <= self._source_size.height()):
                base_point = QPointF(self._source_size.width() / 2.0, self._source_size.height() / 2.0)
                anchor = self._map_from_base(base_point)
            self._apply_zoom_anchor(new_zoom, base_point, anchor)
            self._begin_interactive_transform()
            self._composite_key = None
            self._request_source_regions()
            self.update()
            self._show_zoom_indicator()
            self.viewStateChanged.emit()
        event.accept()

    def _show_zoom_indicator(self) -> None:
        self._zoom_indicator_visible = True
        self._zoom_indicator_opacity = 1.0
        self._zoom_indicator_timer.stop()
        self._zoom_indicator_animation.stop()
        self._zoom_indicator_timer.start()
        self.update()

    def _start_zoom_indicator_fade(self) -> None:
        if not self._zoom_indicator_visible:
            return
        self._zoom_indicator_animation.stop()
        self._zoom_indicator_animation.setStartValue(1.0)
        self._zoom_indicator_animation.setEndValue(0.0)
        self._zoom_indicator_animation.setDuration(400)
        self._zoom_indicator_animation.start()

    def _on_zoom_indicator_animation_finished(self) -> None:
        self._zoom_indicator_visible = False
        self.update()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._has_pixmap():
            self._clamp_pan_offset()
            if self.isVisible() and event.oldSize().isValid() and event.oldSize() != event.size():
                self._begin_interactive_transform()
            self._composite_key = None
            self.update()
            self.viewStateChanged.emit()

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            if self._roi_mode and self._roi_rect is not None:
                self._roi_rect = None
                self._roi_state = "none"
                self.roiDeleted.emit()
                self.update()
                event.accept()
                return
            if self._align_roi_mode and self._align_roi_rect is not None:
                self.clear_align_roi()
                event.accept()
                return
        if self._align_roi_mode and event.key() == Qt.Key.Key_Escape:
            self.alignRoiModeExitRequested.emit()
            event.accept()
            return
        super().keyPressEvent(event)

    def _hit_test_roi_press(self, pos: QPointF, roi: Optional[QRectF]) -> tuple[str, Optional[Qt.CursorShape]]:
        if roi is not None:
            screen_roi = self._roi_in_widget(roi)
            handles = self._get_handle_rects(screen_roi)
            if "del" in handles and handles["del"].contains(pos):
                return "del", None
            for name, rect in handles.items():
                if name != "del" and rect.contains(pos):
                    return f"resizing_{name}", None
            if screen_roi.contains(pos):
                return "moving", Qt.CursorShape.SizeAllCursor
        return "creating", None

    def _update_roi_hover(
        self, pos: QPointF, roi: Optional[QRectF], current_hover: Optional[str]
    ) -> tuple[Optional[str], bool]:
        if roi is None:
            self.setCursor(Qt.CursorShape.CrossCursor)
            return current_hover, False
        screen_roi = self._roi_in_widget(roi)
        handles = self._get_handle_rects(screen_roi)
        if handles["del"].contains(pos):
            self.setCursor(Qt.CursorShape.PointingHandCursor)
            return "del", current_hover != "del"
        cursor = Qt.CursorShape.CrossCursor
        for name, rect in handles.items():
            if name != "del" and rect.contains(pos):
                cursor = Qt.CursorShape.SizeFDiagCursor if name in ("tl", "br") else Qt.CursorShape.SizeBDiagCursor
                break
        else:
            if screen_roi.contains(pos):
                cursor = Qt.CursorShape.SizeAllCursor
        self.setCursor(cursor)
        return None, current_hover is not None

    def _compute_roi_drag(self, pos: QPointF, state: str, start_pos: QPointF, orig_rect: QRectF) -> QRectF:
        base_pos = self._map_to_base(pos)
        if state == "creating":
            return QRectF(start_pos, self._clamp_point_to_source(base_pos)).normalized()
        delta = base_pos - start_pos
        if state == "moving":
            return self._clamp_roi_rect(orig_rect.translated(delta), preserve_size=True)
        corner = state.split("_")[1]
        return self._clamp_roi_rect(QRectF(
            QPointF(orig_rect.left() + (delta.x() if "l" in corner else 0), orig_rect.top() + (delta.y() if "t" in corner else 0)),
            QPointF(orig_rect.right() + (delta.x() if "r" in corner else 0), orig_rect.bottom() + (delta.y() if "b" in corner else 0)),
        ))

    def _update_align_roi_drag(self, pos: QPointF) -> None:
        self._align_roi_rect = self._compute_roi_drag(
            pos, self._align_roi_state, self._align_roi_start_pos, self._align_roi_original_rect
        )

    def _update_roi_drag(self, pos: QPointF) -> None:
        self._roi_rect = self._compute_roi_drag(pos, self._roi_state, self._roi_start_pos, self._roi_original_rect)

    def _show_loupe(self) -> None:
        self._magnifier_active = True
        self._ensure_native_loupe()
        self._request_source_regions()
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.update()

    def _start_primary_pan_if_moved(self, pos: QPointF) -> None:
        if (pos - self._last_mouse_pos).manhattanLength() >= QApplication.startDragDistance():
            self._start_pan(Qt.MouseButton.LeftButton, self._last_mouse_pos)

    def _start_pan(self, button: Qt.MouseButton, pos: QPointF) -> None:
        if self._loupe_hold_timer is not None:
            self._loupe_hold_timer.stop()
        self._is_panning = True
        self._pan_button = button
        self._last_mouse_pos = pos
        if button == Qt.MouseButton.RightButton:
            self._right_press_pos = pos
            self._right_drag_moved = False
            self._suppress_mouse_context_menu = True
        self.setCursor(Qt.CursorShape.ClosedHandCursor)
        self.update()

    def mousePressEvent(self, event):
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        if not self._right_drag_pan_enabled and not (self._roi_mode or self._align_roi_mode):
            button = event.button()
            if (button & _PAN_BUTTONS and event.buttons() & _PAN_BUTTONS == _PAN_BUTTONS
                    and self._has_pixmap()):
                self._right_press_pos = None
                self._magnifier_active = False
                self._suppress_mouse_context_menu = True
                self._start_pan(_PAN_BUTTONS, event.position())
                event.accept()
                return
            if button == Qt.MouseButton.RightButton and self.contextMenuPolicy() == Qt.ContextMenuPolicy.CustomContextMenu:
                # A second button may turn this press into a pan, even on platforms that open menus on press.
                self._right_press_pos = event.position()
                self._suppress_mouse_context_menu = True
                event.accept()
                return
        if self._is_panning:
            super().mousePressEvent(event)
            return

        if self._space_pressed and event.button() == Qt.MouseButton.LeftButton and self._has_pixmap():
            self._start_pan(Qt.MouseButton.LeftButton, event.position())
            event.accept()
            return

        if (self._align_roi_mode or self._roi_mode) and event.button() == Qt.MouseButton.LeftButton:
            if self._base_pixmap is None:
                return
            pos = event.position()
            base_pos = self._map_to_base(pos)
            is_align = self._align_roi_mode
            action, cursor = self._hit_test_roi_press(pos, self._align_roi_rect if is_align else self._roi_rect)
            if action == "del":
                if is_align:
                    self.clear_align_roi()
                    self.alignRoiModeExitRequested.emit()
                else:
                    self._roi_rect = None
                    self._roi_state = "none"
                    self.roiModeExitRequested.emit()
                    self.update()
                event.accept()
                return
            if cursor is not None:
                self.setCursor(cursor)
            start = self._clamp_point_to_source(base_pos) if action == "creating" else base_pos
            if is_align:
                self._align_roi_state, self._align_roi_start_pos = action, start
                if action == "creating":
                    self._align_roi_rect = None
                else:
                    self._align_roi_original_rect = QRectF(self._align_roi_rect)
            else:
                self._roi_state, self._roi_start_pos, self._roi_original_rect = action, start, self._roi_rect
                if action == "creating":
                    self._roi_rect = None
            event.accept()
            return

        if event.button() == Qt.MouseButton.MiddleButton and self._has_pixmap():
            self.reset_view()
            event.accept()
            return

        if event.button() == Qt.MouseButton.RightButton:
            if self._align_roi_mode:
                if not (self._align_roi_rect is not None and self._roi_in_widget(self._align_roi_rect).contains(event.position())):
                    self._suppress_mouse_context_menu = True
                    self._reset_interaction()
                    self.alignRoiModeExitRequested.emit()
                    self.update()
                    event.accept()
                    return
            if self._roi_mode:
                has_menu = self.contextMenuPolicy() == Qt.ContextMenuPolicy.CustomContextMenu
                if not self._roi_context_target(event.position()) or (self._roi_rect is None and not has_menu):
                    self._suppress_mouse_context_menu = True
                    self._reset_interaction()
                    self._roi_rect = None
                    self.roiModeExitRequested.emit()
                    self.update()
                    event.accept()
                    return
                if has_menu and self._roi_rect is None:
                    self._suppress_mouse_context_menu = False
                    event.accept()
                    return
            if self._right_drag_pan_enabled and self._has_pixmap():
                self._start_pan(Qt.MouseButton.RightButton, event.position())
                event.accept()
                return
            self._suppress_mouse_context_menu = bool(self._roi_mode or self._align_roi_mode)

        if event.button() == Qt.MouseButton.LeftButton and self._has_pixmap():
            self._magnifier_pos = event.position()
            if self._loupe_hold_timer is None:
                self._show_loupe()
            else:
                self._last_mouse_pos = self._magnifier_pos
                self._loupe_hold_timer.start()
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if (hold := self._loupe_hold_timer) is not None and hold.isActive():
            if event.buttons() & Qt.MouseButton.LeftButton:
                self._magnifier_pos = event.position()
                self._start_primary_pan_if_moved(self._magnifier_pos)
            else:
                hold.stop()

        if self._is_panning:
            if self._has_pixmap():
                if (event.buttons() & Qt.MouseButton.LeftButton) and self._magnifier_active:
                    self._magnifier_active = False
                    self._update_cursor()
                    self.update()
                if (
                    self._pan_button == Qt.MouseButton.RightButton
                    and self._right_press_pos is not None
                    and (event.position() - self._right_press_pos).manhattanLength() > 4.0
                ):
                    self._right_drag_moved = True
                if self._pan_to(event.position()):
                    self._begin_interactive_transform()
                    self.update()
            event.accept()
            return

        if self._align_roi_mode or self._roi_mode:
            pos, is_align = event.position(), self._align_roi_mode
            if (self._align_roi_state if is_align else self._roi_state) != "none":
                self._update_align_roi_drag(pos) if is_align else self._update_roi_drag(pos)
                self.update()
                return
            roi = self._align_roi_rect if is_align else self._roi_rect
            new_hover, changed = self._update_roi_hover(pos, roi, self._align_hovering_handle if is_align else self._hovering_handle)
            if changed:
                if is_align:
                    self._align_hovering_handle = new_hover
                else:
                    self._hovering_handle = new_hover
                self.update()
            return

        if self._magnifier_active:
            self._magnifier_pos = event.position()
            self._request_source_regions()
            self.update()
        super().mouseMoveEvent(event)

    def _pan_to(self, pos: QPointF) -> bool:
        previous = QPointF(self._pan_offset)
        self._pan_offset += pos - self._last_mouse_pos
        self._last_mouse_pos = pos
        self._clamp_pan_offset()
        if self._pan_offset == previous:
            return False
        self.viewStateChanged.emit()
        return True

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            if (hold := self._loupe_hold_timer) is not None and hold.isActive():
                hold.stop()
                self._start_primary_pan_if_moved(event.position())

        if self._is_panning and event.button() & self._pan_button:
            was_right_click = (
                self._pan_button == Qt.MouseButton.RightButton
                and not self._right_drag_moved
                and self._right_press_pos is not None
                and (event.position() - self._right_press_pos).manhattanLength() <= 4.0
            )
            self._pan_to(event.position())
            self._reset_interaction()
            self._update_cursor()
            if self._has_pixmap():
                self._update_scaled_pixmap(clamp=False)
            event.accept()
            if was_right_click and self.contextMenuPolicy() == Qt.ContextMenuPolicy.CustomContextMenu:
                self.customContextMenuRequested.emit(event.position().toPoint())
            return

        if (event.button() == Qt.MouseButton.RightButton and not self._right_drag_pan_enabled
                and self._right_press_pos is not None):
            self._right_press_pos = None
            self._suppress_mouse_context_menu = True
            QCoreApplication.postEvent(self, QContextMenuEvent(
                QContextMenuEvent.Reason.Other, event.position().toPoint(),
                event.globalPosition().toPoint(), event.modifiers(),
            ))
            event.accept()
            return

        if self._align_roi_mode:
            if event.button() == Qt.MouseButton.LeftButton and self._align_roi_state != "none":
                self._update_align_roi_drag(event.position())
                if self._align_roi_rect is None or self._align_roi_rect.width() < 8 or self._align_roi_rect.height() < 8:
                    self._align_roi_rect = None
                    self.alignRoiCleared.emit()
                else:
                    self.alignRoiChanged.emit(self._align_roi_rect)
                self._align_roi_state = "none"
                self.update()
            return

        if self._roi_mode:
            if event.button() == Qt.MouseButton.LeftButton and self._roi_state != "none":
                self._update_roi_drag(event.position())
                previous, creating_or_resizing = self._roi_original_rect, self._roi_state != "moving"
                rect = QRectF(*map(int, self._roi_rect.getRect()))
                self._roi_state = "none"
                if creating_or_resizing and min(rect.width(), rect.height()) < 5:
                    self._roi_rect = None
                    if previous is not None:
                        self.roiDeleted.emit()
                else:
                    self._roi_rect = rect
                    if rect != previous:
                        self.roiChanged.emit(rect)
                self.update()
            return

        if event.button() == Qt.MouseButton.MiddleButton:
            event.accept()
            return

        if event.button() == Qt.MouseButton.LeftButton and self._magnifier_active:
            self._magnifier_active = False
            self._update_cursor()
            self.update()
        super().mouseReleaseEvent(event)

    def _roi_context_target(self, position: QPointF) -> bool:
        if self._roi_rect is not None:
            return self._roi_in_widget(self._roi_rect).contains(position)
        return self.visible_image_rect().contains(position.toPoint())

    def event(self, event):
        kind = event.type()
        if kind in (QEvent.Type.Hide, QEvent.Type.UngrabMouse, QEvent.Type.WindowDeactivate):
            if self._is_panning or self._magnifier_active:
                self._magnifier_active = False
                self._reset_interaction()
                self._update_cursor()
                self.update()
            elif self._loupe_hold_timer is not None:
                self._loupe_hold_timer.stop()
        if kind == QEvent.Type.ContextMenu and event.reason() == QContextMenuEvent.Reason.Mouse:
            suppress = self._suppress_mouse_context_menu
            self._suppress_mouse_context_menu = False
            if suppress:
                roi_menu = (
                    self._roi_mode
                    and self._roi_rect is not None
                    and self.contextMenuPolicy() == Qt.ContextMenuPolicy.CustomContextMenu
                    and self._roi_context_target(QPointF(event.pos()))
                )
                if not roi_menu:
                    event.accept()
                    return True
        return super().event(event)

    def enterEvent(self, event):
        self.enterPreview.emit()
        super().enterEvent(event)

    def leaveEvent(self, event):
        if self._magnifier_active:
            self._magnifier_active = False
            self._update_cursor()
            self.update()
        self.leavePreview.emit()
        super().leaveEvent(event)

    def set_space_pressed(self, pressed: bool):
        self._space_pressed = pressed
        self._update_cursor()

    def _magnifier_rects(self, layout=None):
        """Original pixel sample and widget target, with the cursor at both centres."""
        scale, dx, dy = self._get_layout_params() if layout is None else layout
        zoom = min(max(self._magnifier_zoom, self._magnifier_min_zoom), self._loupe_max_zoom(scale))
        patch = self._magnifier_size / (zoom * scale)
        x, y = self._magnifier_pos.x(), self._magnifier_pos.y()
        return (
            QRectF((x - dx) / scale - patch / 2, (y - dy) / scale - patch / 2, patch, patch),
            QRectF(x - self._magnifier_size / 2, y - self._magnifier_size / 2, self._magnifier_size, self._magnifier_size),
        )

    def _paint_dim_cutout(self, painter: QPainter, screen_roi: QRectF, alpha: int) -> None:
        dim_region = QRegion(self.rect()).subtracted(QRegion(screen_roi.toRect()))
        painter.save()
        painter.setClipRegion(dim_region)
        painter.fillRect(self.rect(), QColor(0, 0, 0, alpha))
        painter.restore()

    def _paint_roi_handles(
        self, painter: QPainter, screen_roi: QRectF, hovering: Optional[str], border_pen: QPen
    ) -> None:
        handles = self._get_handle_rects(screen_roi)
        painter.setBrush(Qt.GlobalColor.white)
        painter.setPen(border_pen)
        for name, rect in handles.items():
            if name != "del":
                painter.drawRect(rect)
        del_rect = handles["del"]
        if not del_rect.isEmpty():
            painter.setBrush(QColor(232, 17, 35) if hovering == "del" else QColor(200, 50, 50))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawRect(del_rect)
            painter.setPen(QPen(Qt.GlobalColor.white, 2))
            l, t, r, b = int(del_rect.left() + 4), int(del_rect.top() + 4), int(del_rect.right() - 4), int(del_rect.bottom() - 4)
            painter.drawLine(l, t, r, b)
            painter.drawLine(l, b, r, t)

    def _paint_loupe(self, painter: QPainter) -> None:
        layout = self._get_layout_params()
        source, target = self._magnifier_rects(layout)
        painter.fillRect(target, QColor(24, 24, 24))
        region = QRectF(0, 0, self._source_size.width(), self._source_size.height())
        required = source.intersected(region)
        device_scale = target.width() / source.width() * self.devicePixelRatioF()

        def draw_region(pixels, domain, *, preview=False):
            clipped = source.intersected(domain)
            if pixels is None or pixels.isNull() or clipped.isEmpty():
                return
            ns = target.width() / source.width()
            drawn = QRectF(target.x() + (clipped.x() - source.x()) * ns, target.y() + (clipped.y() - source.y()) * ns, clipped.width() * ns, clipped.height() * ns)
            sx, sy = pixels.width() / domain.width(), pixels.height() / domain.height()
            sample = QRectF((clipped.x() - domain.x()) * sx, (clipped.y() - domain.y()) * sy, clipped.width() * sx, clipped.height() * sy)
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, preview or device_scale < 1)
            painter.drawPixmap(drawn, pixels, sample)

        complete = self._source_pixmap is not None or required.isEmpty()
        if self._source_pixmap is not None:
            draw_region(self._source_pixmap, region)
        else:
            usable, density = [], min(1.0, device_scale)
            for kind in ("view", "loupe"):
                cached = self._source_regions.get(kind)
                if cached is None:
                    continue
                pixels, domain = cached
                if pixels.width() + 0.5 < domain.width() * density or pixels.height() + 0.5 < domain.height() * density:
                    continue
                usable.append(cached)
                complete = complete or domain.contains(required)
            if not complete:
                draw_region(self._base_pixmap, region, preview=True)
            for pixels, domain in usable:
                draw_region(pixels, domain)

        painter.setPen(QPen(QColor(255, 255, 255, 220), 2))
        painter.drawRect(target)
        caption = (
            f"{device_scale * 100:.0f}% ({target.width() / (source.width() * layout[0]):.1f}x)"
            if complete
            else trans.t("label_preview" if self._source_region_failed else "native_detail_loading")
        )
        painter.setFont(_make_font(9))
        fm = painter.fontMetrics()
        caption = fm.elidedText(caption, Qt.TextElideMode.ElideRight, int(target.width() - 20))
        _paint_badge(painter, QRectF(target.x() + 4, target.y() + 4, fm.horizontalAdvance(caption) + 12, fm.height() + 2), caption, QColor(0, 0, 0, 180))

    def _paint_roi_box(
        self,
        painter: QPainter,
        roi: Optional[QRectF],
        *,
        active: bool,
        dim_alpha: int,
        hint_key: str,
        hint_size: int,
        hint_bold: bool,
        border_pen: QPen,
        handle_pen: QPen,
        hovering: Optional[str],
        fill: Optional[QColor] = None,
    ) -> Optional[QRectF]:
        if roi is None:
            if active:
                painter.fillRect(self.rect(), QColor(0, 0, 0, dim_alpha))
                painter.setPen(QColor(255, 255, 255))
                painter.setFont(_make_font(hint_size, bold=hint_bold))
                painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, trans.t(hint_key))
            return None
        screen_roi = self._roi_in_widget(roi)
        if active:
            self._paint_dim_cutout(painter, screen_roi, dim_alpha)
        if fill is not None:
            painter.fillRect(screen_roi, fill)
        painter.setPen(border_pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(screen_roi)
        if active:
            self._paint_roi_handles(painter, screen_roi, hovering, handle_pen)
        return screen_roi

    def _paint_roi_overlays(self, painter: QPainter) -> None:
        if self._roi_mode:
            screen_roi = self._paint_roi_box(
                painter, self._roi_rect, active=True, dim_alpha=150, hint_key="drag_roi_hint",
                hint_size=12, hint_bold=False, border_pen=QPen(QColor(0, 120, 215), 2),
                handle_pen=QPen(Qt.GlobalColor.black), hovering=self._hovering_handle,
            )
            if screen_roi is not None:
                painter.setFont(_make_font(9, bold=True, family="Consolas"))
                fm = painter.fontMetrics()
                ch = fm.height() + 4
                coord_str = f"{int(self._roi_rect.x())}, {int(self._roi_rect.y())}"
                cy = screen_roi.top() - ch - 2
                _paint_badge(painter, QRectF(screen_roi.left(), screen_roi.top() + 2 if cy < 0 else cy, fm.horizontalAdvance(coord_str) + 12, ch), coord_str, QColor(0, 0, 0, 180))
                res_str = f"{int(self._roi_rect.width())} x {int(self._roi_rect.height())}"
                rw, ry = fm.horizontalAdvance(res_str) + 12, screen_roi.bottom() + 2
                _paint_badge(painter, QRectF(screen_roi.center().x() - rw / 2, screen_roi.bottom() - ch - 2 if ry + ch > self.height() else ry, rw, ch), res_str, QColor(0, 0, 0, 180))

        if self._align_roi_mode or self._align_roi_rect is not None:
            accent = QColor(0, 120, 215)
            pen = QPen(accent, 2, Qt.PenStyle.DashLine)
            pen.setDashPattern([6, 4])
            screen_roi = self._paint_roi_box(
                painter, self._align_roi_rect, active=self._align_roi_mode,
                dim_alpha=100 if self._align_roi_rect is None else 80, hint_key="drag_align_area_hint",
                hint_size=11, hint_bold=True, border_pen=pen, handle_pen=QPen(accent, 1.5),
                hovering=self._align_hovering_handle, fill=QColor(0, 120, 215, 20),
            )
            if screen_roi is not None:
                painter.setFont(_make_font(9, bold=True))
                fm = painter.fontMetrics()
                badge_text = f"{trans.t('align_area_badge')} · {int(self._align_roi_rect.width())}×{int(self._align_roi_rect.height())}"
                bw, bh = fm.horizontalAdvance(badge_text) + 14, fm.height() + 6
                bx = max(2.0, min(screen_roi.left(), self.width() - bw - 2.0))
                by = screen_roi.top() - bh - 3
                _paint_badge(
                    painter, QRectF(bx, screen_roi.top() + 3 if by < 2.0 else by, bw, bh),
                    badge_text, QColor(24, 24, 28, 215), border=QPen(accent, 1.5), radius=4.0,
                )

    def paintEvent(self, event):
        if not self._has_pixmap():
            if not paint_empty_state(self): super().paintEvent(event)
            return
        self._update_scaled_pixmap(clamp=False, schedule_update=False)
        painter = QPainter(self)
        painter.drawPixmap(QPointF(0, 0), self._backing_pixmaps[self._backing_index])
        if self.fusion_mask_editor is not None:
            self.fusion_mask_editor.paint_overlay(painter)
        if self._magnifier_active:
            self._paint_loupe(painter)
        self._paint_roi_overlays(painter)
        self._draw_zoom_indicator(painter)

    def _draw_zoom_indicator(self, painter: QPainter) -> None:
        if not self._zoom_indicator_visible or self._zoom_indicator_opacity <= 0:
            return
        scale, _, _ = self._get_layout_params()
        text = f"{scale * self.devicePixelRatioF() * 100:.0f}% ({self._zoom_factor:.2f}x)"
        painter.setFont(_make_font(14, bold=True))
        tr = painter.boundingRect(QRectF(), Qt.AlignmentFlag.AlignCenter, text)
        w, h = tr.width() + 16, tr.height() + 8
        _paint_badge(
            painter, QRectF(self.width() / 2 - w / 2, self.height() / 2 - h / 2, w, h), text,
            QColor(0, 0, 0, int(160 * self._zoom_indicator_opacity)),
            fg=QColor(255, 255, 255, int(255 * self._zoom_indicator_opacity)),
        )

    def _display_size(self):
        """One uniform source-pixel to widget scale, without integer rounding."""
        if not self._has_pixmap():
            return 0.0, 0.0
        width, height = self._source_size.width(), self._source_size.height()
        scale = min(max(1, self.width()) / width, max(1, self.height()) / height) * self._zoom_factor
        return width * scale, height * scale

    def _update_scaled_pixmap(self, *, clamp=True, schedule_update=True):
        if not self._has_pixmap():
            super().clear()
            self._composite_key = None
            self._update_cursor()
            self.update()
            return
        if clamp:
            self._clamp_pan_offset()
        _, x, y = self._get_layout_params()
        scaled_w, scaled_h = self._display_size()
        dpr = self.devicePixelRatioF()
        self._request_source_regions()
        key = (
            x, y, scaled_w, scaled_h, self.width(), self.height(), dpr, self._interactive_transform,
            self._base_pixmap.cacheKey(),
            self._source_regions["view"][0].cacheKey() if "view" in self._source_regions else None,
            self._source_pixmap.cacheKey() if self._source_pixmap is not None else None,
        )
        if self._composite_key == key:
            return

        physical_w, physical_h = self.width() * dpr, self.height() * dpr
        pw, ph = max(1, round(physical_w)), max(1, round(physical_h))
        slot = self._backing_index ^ 1
        result = self._backing_pixmaps[slot]
        if result is None or result.width() != pw or result.height() != ph or result.devicePixelRatio() != dpr:
            result = QPixmap(pw, ph)
            result.setDevicePixelRatio(dpr)
            self._backing_pixmaps[slot] = result
        visible = QRectF(x, y, scaled_w, scaled_h).intersected(QRectF(self.rect()))
        draw_preview = self._source_pixmap is None or (
            self._source_pixmap.hasAlphaChannel() and self._source_pixmap.cacheKey() != self._base_pixmap.cacheKey()
        )
        covering = self._base_pixmap if draw_preview else self._source_pixmap
        full_opaque = not covering.hasAlphaChannel() and visible == QRectF(self.rect()) and pw <= physical_w and ph <= physical_h
        if not full_opaque:
            result.fill(Qt.GlobalColor.transparent)
        painter = QPainter(result)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, not self._interactive_transform)
        if not visible.isEmpty():
            if full_opaque:
                painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
            if draw_preview:
                sx, sy = self._base_pixmap.width() / scaled_w, self._base_pixmap.height() / scaled_h
                painter.drawPixmap(visible, self._base_pixmap, QRectF((visible.x() - x) * sx, (visible.y() - y) * sy, visible.width() * sx, visible.height() * sy))
                if full_opaque:
                    painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
            pixels = self._source_pixmap
            region = QRectF(0, 0, self._source_size.width(), self._source_size.height())
            if pixels is None and "view" in self._source_regions:
                pixels, region = self._source_regions["view"]
            if pixels is not None:
                scale = scaled_w / self._source_size.width()
                tile_target = QRectF(x + region.x() * scale, y + region.y() * scale, region.width() * scale, region.height() * scale)
                drawn = tile_target.intersected(visible)
                if not drawn.isEmpty():
                    sx, sy = pixels.width() / tile_target.width(), pixels.height() / tile_target.height()
                    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, (not self._interactive_transform) and scale * dpr < 1)
                    painter.drawPixmap(drawn, pixels, QRectF((drawn.x() - tile_target.x()) * sx, (drawn.y() - tile_target.y()) * sy, drawn.width() * sx, drawn.height() * sy))
        painter.end()
        self._backing_index = slot
        self._composite_key = key
        if schedule_update:
            self.update()

    def _clamp_pan_offset(self, scaled_width: int = None, scaled_height: int = None):
        if not self._has_pixmap():
            self._pan_offset = QPointF(0, 0)
            return
        if scaled_width is None or scaled_height is None:
            scaled_width, scaled_height = self._display_size()
        margin = 40
        for axis_len, scaled_len, getter, setter in (
            (max(1, self.width()), scaled_width, self._pan_offset.x, self._pan_offset.setX),
            (max(1, self.height()), scaled_height, self._pan_offset.y, self._pan_offset.setY),
        ):
            base = (axis_len - scaled_len) / 2.0
            lo, hi = margin - scaled_len, axis_len - margin
            setter((base if lo > hi else max(min(base + getter(), hi), lo)) - base)

    def _update_cursor(self):
        if not self._has_pixmap():
            new_cursor = None
        elif self._is_panning:
            new_cursor = Qt.CursorShape.ClosedHandCursor
        elif self._space_pressed:
            new_cursor = Qt.CursorShape.OpenHandCursor
        elif self._roi_mode or self._align_roi_mode or self._magnifier_active:
            new_cursor = Qt.CursorShape.CrossCursor
        else:
            new_cursor = Qt.CursorShape.ArrowCursor
        self._last_cursor_state = new_cursor
        self.unsetCursor() if new_cursor is None else self.setCursor(new_cursor)
