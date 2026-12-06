from typing import Optional

from PyQt6.QtCore import QEvent, QPointF, QRect, QRectF, QSizeF, Qt, QTimer, QPropertyAnimation, QEasingCurve, pyqtProperty, pyqtSignal
from PyQt6.QtGui import QColor, QContextMenuEvent, QFont, QImage, QInputDevice, QPainter, QPixmap, QPen, QRegion, qGray
from PyQt6.QtWidgets import QLabel

from locales import trans


MAGNIFIER_MIN_SIZE = 64.0
MAGNIFIER_MAX_SIZE = 1024.0
DEFAULT_MAGNIFIER_SIZE = 320.0
DEFAULT_MAGNIFIER_ZOOM = 2.0


# Pixels a touchpad pan moves per wheel-notch equivalent (120 angle units)
# when the platform reports only angle deltas: three 20 px lines, the same
# distance QAbstractScrollArea scrolls for one notch.
ANGLE_UNITS_PER_PIXEL = 2.0


def _is_touchpad_gesture(event):
    """True for a two-finger touchpad scroll, False for a mouse wheel.

    pixelDelta() is neither necessary nor sufficient: macOS and some
    high-resolution wheels report pixel deltas for an ordinary mouse wheel,
    while X11 reports touchpad scrolling with angle deltas only. Touchpad
    gestures are identified by their device type or by a scroll phase
    (begin/update/end, plus momentum on macOS); plain wheels have neither.
    """
    device = event.pointingDevice()
    if device is not None and device.type() == QInputDevice.DeviceType.TouchPad:
        return True
    return event.phase() != Qt.ScrollPhase.NoScrollPhase


def _platform_name():
    from PyQt6.QtGui import QGuiApplication
    return QGuiApplication.platformName()


def _gesture_pan(event):
    """How far a touchpad gesture moves the image, in pixels.

    Pixel deltas are used where the platform provides reliable ones.  On X11
    (xcb) Qt documents them as driver-specific and unreliable, so the angle
    deltas are converted there even when pixel deltas are present."""
    pixels = event.pixelDelta()
    if not pixels.isNull() and _platform_name() != "xcb":
        return QPointF(pixels)
    return QPointF(event.angleDelta()) / ANGLE_UNITS_PER_PIXEL


class MagnifierLabel(QLabel):
    """Image label that supports zooming, a press-and-hold magnifier, and ROI selection."""

    enterPreview = pyqtSignal()
    leavePreview = pyqtSignal()
    roiChanged = pyqtSignal(QRectF)  # Committed ROI in source pixels
    roiDeleted = pyqtSignal()
    roiModeExitRequested = pyqtSignal()  # 请求退出ROI模式（点击X按钮或右键）
    alignRoiChanged = pyqtSignal(QRectF)
    alignRoiCleared = pyqtSignal()
    alignRoiModeExitRequested = pyqtSignal()
    sourceRegionRequested = pyqtSignal(object, object)  # generation key, bounded region request
    sourceRegionsReleased = pyqtSignal(object)
    viewStateChanged = pyqtSignal()
    displayPixmapChanged = pyqtSignal(bool)
    magnifierSizeChanged = pyqtSignal(float)
    magnifierZoomChanged = pyqtSignal(float)

    def __init__(self, text: Optional[str] = "", parent=None):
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
        self.setToolTip(trans.t("magnifier_hint"))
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
        self._min_zoom = 0.2
        self._max_zoom = 5.0
        self._magnifier_min_zoom = 0.5
        self._magnifier_max_zoom = 10.0

        self._zoom_indicator_visible = False
        self._zoom_indicator_opacity = 0.0
        self._zoom_indicator_animation = QPropertyAnimation(self, b"zoom_indicator_opacity")
        self._zoom_indicator_animation.setDuration(400)
        self._zoom_indicator_animation.setEasingCurve(QEasingCurve.Type.OutQuad)
        self._zoom_indicator_animation.finished.connect(self._on_zoom_indicator_animation_finished)
        self._zoom_indicator_timer = QTimer(self)
        self._zoom_indicator_timer.setSingleShot(True)
        self._zoom_indicator_timer.setInterval(1000)
        self._zoom_indicator_timer.timeout.connect(self._start_zoom_indicator_fade)
        self._space_pressed = False
        self._last_cursor_state = None
        
        # Cache for smooth panning
        self._composite_key = None
        self._backing_pixmaps = [None, None]
        self._backing_index = 0
        self._interactive_transform = False
        self._refine_timer = QTimer(self)
        self._refine_timer.setSingleShot(True)
        self._refine_timer.setInterval(90)
        self._refine_timer.timeout.connect(self._refine_transform)

        # ROI Selection State
        self._roi_mode = False
        self._roi_rect: Optional[QRectF] = None  # In base image coordinates
        self._roi_state = "none"  # none, creating, moving, resizing_tl, resizing_tr, etc.
        self._roi_start_pos = QPointF()
        self._roi_original_rect = QRectF()
        self._roi_handle_size = 8
        self._hovering_handle = None  # None or handle ID string

        # Alignment Detection Area State (visually & functionally distinct from Output ROI)
        self._align_roi_mode = False
        self._align_roi_rect: Optional[QRectF] = None  # In source image coordinates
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
            self._right_press_pos = None
            self._right_drag_moved = False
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
            # Exiting the tool keeps the next render independent of this selection.
            self._roi_rect = None
            self.roiDeleted.emit()
        self.update()

    def _reset_interaction(self):
        self._is_panning = False
        self._pan_button = Qt.MouseButton.NoButton
        self._last_mouse_pos = QPointF()
        if self._roi_state != "none":
            self._roi_rect = self._roi_original_rect
        self._roi_state = "none"
        self._align_roi_state = "none"
        if self._hovering_handle is not None or self._align_hovering_handle is not None:
            self._hovering_handle = None
            self._align_hovering_handle = None
            self.update()
        self._last_cursor_state = None
        self.unsetCursor()
        self._refine_timer.stop()
        self._interactive_transform = False

    def _begin_interactive_transform(self):
        self._interactive_transform = True
        self._refine_timer.start()

    def _refine_transform(self):
        self._refine_timer.stop()
        self._interactive_transform = False
        if self._base_pixmap is not None and not self._base_pixmap.isNull():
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
            w = min(rect.width(), max_w)
            h = min(rect.height(), max_h)
            x = max(0.0, min(rect.x(), max(0.0, max_w - w)))
            y = max(0.0, min(rect.y(), max(0.0, max_h - h)))
            return QRectF(x, y, w, h)
        l = max(0.0, min(rect.left(), max_w))
        t = max(0.0, min(rect.top(), max_h))
        r = max(0.0, min(rect.right(), max_w))
        b = max(0.0, min(rect.bottom(), max_h))
        return QRectF(QPointF(l, t), QPointF(r, b)).normalized()

    def set_roi_rect(self, rect: Optional[QRectF], *, edited=False) -> bool:
        if rect is not None and not self._source_size.isEmpty():
            rect = self._clamp_roi_rect(rect)
        previous = self.get_roi_rect()
        self._roi_state = "none"
        self._roi_rect = rect
        changed = rect != previous
        if edited and changed:
            if rect is None:
                self.roiDeleted.emit()
            else:
                self.roiChanged.emit(rect)
        self.update()
        return changed

    # ... existing helpers ...

    def _get_layout_params(self):
        """Calculate layout parameters: scale, offset_x, offset_y."""
        if self._base_pixmap is None or self._base_pixmap.isNull():
            return 1.0, 0.0, 0.0

        label_width = max(1, self.width())
        label_height = max(1, self.height())

        scaled_w, scaled_h = self._display_size()

        scale = scaled_w / self._source_size.width()

        base_x = (label_width - scaled_w) / 2.0
        base_y = (label_height - scaled_h) / 2.0

        x = base_x + self._pan_offset.x()
        y = base_y + self._pan_offset.y()

        return scale, x, y

    def visible_image_rect(self) -> QRect:
        """Return the drawn image bounds clipped to the viewport."""
        if self._base_pixmap is None or self._base_pixmap.isNull():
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
        source = QRectF(rect.x() * dpr, rect.y() * dpr,
                        rect.width() * dpr, rect.height() * dpr)
        # Sample the same preview/native composite the canvas paints, without
        # copying the covered pixels or converting the backing pixmap to an image.
        patch = QImage(12, 4, QImage.Format.Format_RGB32)
        patch.fill(background)
        painter = QPainter(patch)
        painter.drawPixmap(QRectF(patch.rect()), pixmap, source)
        painter.end()
        total = sum(qGray(patch.pixel(x, y)) for y in range(patch.height())
                    for x in range(patch.width()))
        return total / (patch.width() * patch.height())

    def _map_from_base(self, point: QPointF) -> QPointF:
        scale, dx, dy = self._get_layout_params()
        return QPointF(point.x() * scale + dx, point.y() * scale + dy)

    def _map_to_base(self, point: QPointF) -> QPointF:
        scale, dx, dy = self._get_layout_params()
        if scale == 0: return QPointF(0,0)
        return QPointF((point.x() - dx) / scale, (point.y() - dy) / scale)

    def _roi_in_widget(self, roi: QRectF) -> QRectF:
        scale, dx, dy = self._get_layout_params()
        return QRectF(roi.x() * scale + dx, roi.y() * scale + dy,
                      roi.width() * scale, roi.height() * scale)

    def _get_handle_rects(self, widget_roi: QRectF):
        """Get handles in widget coordinates."""
        s = self._roi_handle_size
        hs = s / 2
        l, t, r, b = widget_roi.left(), widget_roi.top(), widget_roi.right(), widget_roi.bottom()
        
        # Flip the delete button at the canvas edges, clear of the resize handle.
        del_rect = QRectF()
        del_btn_size = 16
        if (widget_roi.intersects(QRectF(self.rect()))
                and min(self.width(), self.height()) >= del_btn_size):
            del_x = r + hs
            del_y = t - del_btn_size
            if del_x + del_btn_size > self.width():
                del_x = r - hs - del_btn_size
            if del_y < 0:
                del_y = t + hs
            del_x = max(0.0, min(del_x, self.width() - del_btn_size))
            del_y = max(0.0, min(del_y, self.height() - del_btn_size))
            del_rect = QRectF(del_x, del_y, del_btn_size, del_btn_size)
        
        return {
            "tl": QRectF(l - hs, t - hs, s, s),
            "tr": QRectF(r - hs, t - hs, s, s),
            "bl": QRectF(l - hs, b - hs, s, s),
            "br": QRectF(r - hs, b - hs, s, s),
            "del": del_rect
        }

    def _get_zoom_indicator_opacity(self):
        return self._zoom_indicator_opacity

    def _set_zoom_indicator_opacity(self, value):
        self._zoom_indicator_opacity = value
        self.update()

    zoom_indicator_opacity = pyqtProperty(float, fget=_get_zoom_indicator_opacity, fset=_set_zoom_indicator_opacity)

    def _update_magnifier_hint(self):
        self.setToolTip(trans.t("magnifier_hint"))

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

    def set_display_pixmap(self, pixmap: Optional[QPixmap], *, source_size=None,
                           source_key=None, source_pixmap=None):
        """Set a frame's preview and its original pixel domain.

        A preview with source_size requires original regions supplied separately;
        sourceRegionRequested lets the owner sample them away from the GUI thread.
        The key must identify the frame AND generation to reject stale completions.
        """
        self._reset_interaction()
        changed_source = source_key != self._source_key
        if self._source_key is not None and (changed_source or pixmap is None or pixmap.isNull()):
            self.sourceRegionsReleased.emit(self._source_key)
        self._source_regions.clear()
        self._region_requests.clear()
        self._source_region_failed = False
        self._base_pixmap = pixmap
        self._source_key = source_key
        self._composite_key = None
        if pixmap is None or pixmap.isNull():
            self._backing_pixmaps = [None, None]
            self._source_pixmap = None
            self._source_size = QSizeF()
            super().clear()
            self._magnifier_active = False
            self._zoom_indicator_timer.stop()
            self._zoom_indicator_animation.stop()
            self._zoom_indicator_visible = False
            self._zoom_indicator_opacity = 0.0
            self.viewStateChanged.emit()
            self.displayPixmapChanged.emit(False)
            self.update()
            return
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
        if self._base_pixmap is not None and not self._base_pixmap.isNull():
            self._update_scaled_pixmap(clamp=False, schedule_update=False)
        canvas = self._backing_pixmaps[self._backing_index]
        # Keep QLabel's QIcon cache out of the mutable backing buffers.
        return QPixmap(canvas) if canvas is not None else super().pixmap()

    def set_source_region(self, pixmap, rect, *, source_key, request) -> bool:
        """Accept only the latest region of the current source generation."""
        kind = request[0]
        if (source_key != self._source_key or self._base_pixmap is None
                or self._region_requests.get(kind) != request):
            return False
        if pixmap is None or pixmap.isNull():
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
        return min(max(1, self.width()) / self._source_size.width(),
                   max(1, self.height()) / self._source_size.height())

    def _view_max_zoom(self):
        # Reach eight device pixels per native source pixel at any screen DPI.
        return max(self._max_zoom, 8.0 / (self._fit_scale() * self.devicePixelRatioF()))

    def _loupe_max_zoom(self, scale=None):
        if scale is None:
            scale, _, _ = self._get_layout_params()
        return max(self._magnifier_max_zoom, 16.0 / (scale * self.devicePixelRatioF()))

    def _ensure_native_loupe(self):
        if not self._loupe_zoom_initialized:
            scale, _, _ = self._get_layout_params()
            self._magnifier_zoom = max(self._magnifier_zoom, self._magnifier_min_zoom,
                                       1.0 / (scale * self.devicePixelRatioF()))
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
            # A fit preview suffices until its actual pixels would be enlarged.
            preview_scale = min(self._base_pixmap.width() / self._source_size.width(),
                                self._base_pixmap.height() / self._source_size.height())
            if scale * dpr > preview_scale:
                visible = QRectF(x, y, *self._display_size()).intersected(QRectF(self.rect()))
                if not visible.isEmpty():
                    rect = QRectF((visible.x() - x) / scale, (visible.y() - y) / scale,
                                  visible.width() / scale, visible.height() / scale)
                    self._request_region('view', rect, (visible.width() * dpr, visible.height() * dpr))
        if self._magnifier_active:
            source, target = self._magnifier_rects()
            self._request_region('loupe', source, (target.width() * dpr, target.height() * dpr))

    def refresh_display(self):
        self._update_scaled_pixmap()

    def view_zoom_state(self):
        """Return the fit-relative zoom, its limits, and image availability."""
        available = self._base_pixmap is not None and not self._base_pixmap.isNull()
        return self._zoom_factor, self._min_zoom, self._view_max_zoom(), available

    def native_pixel_zoom_factor(self) -> float:
        """Return the fit-relative zoom corresponding to 1:1 actual image pixels."""
        if self._base_pixmap is None or self._base_pixmap.isNull():
            return 1.0
        scale = self._fit_scale() * self.devicePixelRatioF()
        target = 1.0 / max(1e-6, scale)
        return min(max(target, self._min_zoom), self._view_max_zoom())

    def actual_zoom_percent(self) -> float:
        """Return the displayed percentage relative to 1:1 actual pixels."""
        if self._base_pixmap is None or self._base_pixmap.isNull():
            return 0.0
        return self._fit_scale() * self._zoom_factor * self.devicePixelRatioF() * 100.0

    def set_view_zoom(
        self,
        target_zoom: float,
        *,
        interactive: bool = False,
        show_indicator: bool = True,
    ) -> None:
        """Set fit-relative zoom anchored at viewport center."""
        old_zoom, minimum, maximum, available = self.view_zoom_state()
        if not available:
            return
        new_zoom = min(max(float(target_zoom), minimum), maximum)
        centre = QPointF(self.width() / 2.0, self.height() / 2.0)
        base_point = self._map_to_base(centre)
        self._zoom_factor = new_zoom
        after = self._map_from_base(base_point)
        self._pan_offset += centre - after
        scaled_w, scaled_h = self._display_size()
        if scaled_w <= self.width() and scaled_h <= self.height():
            self._pan_offset = QPointF(0, 0)
        if interactive:
            self._interactive_transform = True
            self._refine_timer.start()
        else:
            self._interactive_transform = False
            self._refine_timer.stop()
        self._update_scaled_pixmap()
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
        new_zoom = (min(old_zoom * 1.1, maximum) if zoom_in
                    else max(old_zoom / 1.1, minimum))
        if new_zoom == old_zoom:
            return
        self.set_view_zoom(new_zoom, interactive=False, show_indicator=True)

    def reset_view(self):
        self._refine_timer.stop()
        self._interactive_transform = False
        self._zoom_indicator_timer.stop()
        self._zoom_indicator_animation.stop()
        self._zoom_indicator_visible = False
        self._zoom_indicator_opacity = 0.0
        self._zoom_factor = 1.0
        self._pan_offset = QPointF(0, 0)
        self.viewStateChanged.emit()
        if self._base_pixmap is None or self._base_pixmap.isNull():
            super().clear()
            self._last_cursor_state = None
            self.unsetCursor()
            self.update()
            return
        self._update_scaled_pixmap()

    def clear(self):
        self._reset_interaction()
        if self._source_key is not None:
            self.sourceRegionsReleased.emit(self._source_key)
        self._base_pixmap = None
        self._source_pixmap = None
        self._source_size = QSizeF()
        self._source_key = None
        self._source_regions.clear()
        self._region_requests.clear()
        self._source_region_failed = False
        self._composite_key = None
        self._backing_pixmaps = [None, None]
        self._zoom_indicator_timer.stop()
        self._zoom_indicator_animation.stop()
        self._zoom_indicator_visible = False
        self._zoom_indicator_opacity = 0.0
        self._zoom_factor = 1.0
        self._pan_offset = QPointF(0, 0)
        self._magnifier_active = False
        self._last_cursor_state = None
        self.unsetCursor()
        super().clear()
        self.viewStateChanged.emit()
        self.displayPixmapChanged.emit(False)

    def wheelEvent(self, event):
        if self._is_panning:
            event.accept()
            return

        if self._magnifier_active:
            self._magnifier_pos = event.position()
            delta = event.angleDelta().y()
            if delta == 0:
                event.ignore()
                return
            if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
                # Scale by wheel distance, including high-resolution partial steps.
                # Clamp the exponent before exponentiation for extreme deltas.
                steps = max(-100, min(delta / 120.0, 100))
                size = self._magnifier_size * (1.1 ** steps)
                size = max(MAGNIFIER_MIN_SIZE, min(size, MAGNIFIER_MAX_SIZE))
                if size != self._magnifier_size:
                    self._magnifier_size = size
                    self.magnifierSizeChanged.emit(size)
            else:
                maximum = self._loupe_max_zoom()
                current = min(max(self._magnifier_zoom, self._magnifier_min_zoom), maximum)
                stepped = current * 1.2 if delta > 0 else current / 1.2
                zoom = min(max(stepped, self._magnifier_min_zoom), maximum)
                if zoom != current:
                    self._magnifier_zoom = zoom
                    self.magnifierZoomChanged.emit(zoom)
            self._request_source_regions()
            self.update()
            event.accept()
            return

        if self._base_pixmap is None or self._base_pixmap.isNull():
            super().wheelEvent(event)
            return

        # A two-finger touchpad gesture moves the image like a drag; Ctrl keeps
        # zooming. Space+drag is unusable on laptops where libinput disables
        # the touchpad while a key is held.
        if (_is_touchpad_gesture(event)
                and not event.modifiers() & Qt.KeyboardModifier.ControlModifier):
            previous = QPointF(self._pan_offset)
            self._pan_offset += _gesture_pan(event)
            self._clamp_pan_offset()
            if self._pan_offset != previous:
                self._begin_interactive_transform()
                self._composite_key = None
                self.update()
                self.viewStateChanged.emit()
            event.accept()
            return

        delta = event.angleDelta().y()
        if delta == 0:
            event.ignore()
            return

        old_zoom = self._zoom_factor
        steps = max(-4.0, min(delta / 120.0, 4.0))
        factor = 1.1 ** steps
        new_zoom = max(self._min_zoom, min(old_zoom * factor, self._view_max_zoom()))

        if new_zoom != old_zoom:
            # The image is centred within the label, so zoom changes its
            # origin as well as its scale. Record the cursor's source point
            # before updating the zoom and pan.
            mouse_pos = event.position()
            base_point = self._map_to_base(mouse_pos)
            # Only anchor on a point that exists. When the cursor is over the
            # empty canvas around a panned image, _map_to_base yields a
            # negative/out-of-range image coordinate; "keeping that point
            # fixed" then drags the whole canvas and the cursor ends up over
            # different content (measured 378 px). Anchor on the image centre
            # instead — that is what the user perceives as "zoom in place".
            pix = self._base_pixmap
            if pix is not None and not pix.isNull():
                if not (0 <= base_point.x() <= self._source_size.width()
                        and 0 <= base_point.y() <= self._source_size.height()):
                    base_point = QPointF(self._source_size.width() / 2.0,
                                         self._source_size.height() / 2.0)
            self._zoom_factor = new_zoom
            # Keep the existing pan bounds for the anchor calculation. The
            # final position below is the only one that needs pixels.
            self._clamp_pan_offset()
            after = self._map_from_base(base_point)
            self._pan_offset = QPointF(
                self._pan_offset.x() + (mouse_pos.x() - after.x()),
                self._pan_offset.y() + (mouse_pos.y() - after.y()),
            )
            # Do NOT clamp here. The pan clamp keeps 40 px of the image on
            # screen; at a zoomed-in edge that constraint and "keep the
            # cursor's point under the cursor" are mutually exclusive, and
            # honouring the clamp made the image slide away from the cursor
            # (measured 378 px). The next pan/zoom-out clamps again, so the
            # image can never be lost.
            # Zooming out until the whole image fits makes the pan
            # meaningless: the clamp then re-centres it and the anchor cannot
            # hold (measured 30 px). Centre explicitly in that case so the
            # result is predictable instead of "almost anchored".
            scaled_w, scaled_h = self._display_size()
            self._begin_interactive_transform()
            if scaled_w <= self.width() and scaled_h <= self.height():
                self._pan_offset = QPointF(0, 0)
                self._clamp_pan_offset()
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
        if self._base_pixmap is not None and not self._base_pixmap.isNull():
            self._clamp_pan_offset()
            if self.isVisible() and event.oldSize().isValid() and event.oldSize() != event.size():
                self._begin_interactive_transform()
            self._composite_key = None
            self.update()
            self.viewStateChanged.emit()

    def keyPressEvent(self, event):
        if self._roi_mode and (event.key() == Qt.Key.Key_Delete or event.key() == Qt.Key.Key_Backspace):
            if self._roi_rect is not None:
                self._roi_rect = None
                self._roi_state = "none"
                self.roiDeleted.emit()
                self.update()
                event.accept()
                return
        if self._align_roi_mode and event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            if self._align_roi_rect is not None:
                self.clear_align_roi()
                event.accept()
                return
        if self._align_roi_mode and event.key() == Qt.Key.Key_Escape:
            self.alignRoiModeExitRequested.emit()
            event.accept()
            return
        super().keyPressEvent(event)

    def mousePressEvent(self, event):
        # Ensure we get keyboard focus when clicked
        self.setFocus(Qt.FocusReason.MouseFocusReason)

        if self._is_panning:
            super().mousePressEvent(event)
            return

        if (
            self._space_pressed
            and event.button() == Qt.MouseButton.LeftButton
            and self._base_pixmap is not None
            and not self._base_pixmap.isNull()
        ):
            self._is_panning = True
            self._pan_button = Qt.MouseButton.LeftButton
            self._last_mouse_pos = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            self.update()
            event.accept()
            return

        if self._align_roi_mode and event.button() == Qt.MouseButton.LeftButton:
            if self._base_pixmap is None:
                return
            pos = event.position()
            base_pos = self._map_to_base(pos)
            if self._align_roi_rect is not None:
                screen_roi = self._roi_in_widget(self._align_roi_rect)
                handles = self._get_handle_rects(screen_roi)
                if "del" in handles and handles["del"].contains(pos):
                    self.clear_align_roi()
                    self.alignRoiModeExitRequested.emit()
                    event.accept()
                    return
                for name, rect in handles.items():
                    if name == "del":
                        continue
                    if rect.contains(pos):
                        self._align_roi_state = f"resizing_{name}"
                        self._align_roi_start_pos = base_pos
                        self._align_roi_original_rect = QRectF(self._align_roi_rect)
                        event.accept()
                        return
                if screen_roi.contains(pos):
                    self._align_roi_state = "moving"
                    self._align_roi_start_pos = base_pos
                    self._align_roi_original_rect = QRectF(self._align_roi_rect)
                    self.setCursor(Qt.CursorShape.SizeAllCursor)
                    event.accept()
                    return
            self._align_roi_state = "creating"
            self._align_roi_start_pos = self._clamp_point_to_source(base_pos)
            self._align_roi_rect = None
            event.accept()
            return

        if self._roi_mode and event.button() == Qt.MouseButton.LeftButton:
            if self._base_pixmap is None:
                return

            pos = event.position()
            base_pos = self._map_to_base(pos)
            
            # Check interactions if ROI exists
            if self._roi_rect is not None:
                screen_roi = self._roi_in_widget(self._roi_rect)
                handles = self._get_handle_rects(screen_roi)
                
                # Check delete button first - emit exit request instead of just deleting
                if "del" in handles and handles["del"].contains(pos):
                    self._roi_rect = None
                    self._roi_state = "none"
                    self.roiModeExitRequested.emit()  # 请求退出ROI模式
                    self.update()
                    event.accept()
                    return

                for name, rect in handles.items():
                    if name == "del": continue
                    if rect.contains(pos):
                        self._roi_state = f"resizing_{name}"
                        self._roi_start_pos = base_pos
                        self._roi_original_rect = self._roi_rect
                        event.accept()
                        return
                
                # Check inside
                if screen_roi.contains(pos):
                    self._roi_state = "moving"
                    self._roi_start_pos = base_pos
                    self._roi_original_rect = self._roi_rect
                    self.setCursor(Qt.CursorShape.SizeAllCursor)
                    event.accept()
                    return
            
            # Start new ROI (only if not clicking delete button)
            self._roi_state = "creating"
            self._roi_start_pos = self._clamp_point_to_source(base_pos)
            self._roi_original_rect = self._roi_rect
            self._roi_rect = None
            event.accept()
            return

        if event.button() == Qt.MouseButton.MiddleButton:
            if self._base_pixmap is not None and not self._base_pixmap.isNull():
                self.reset_view()
                event.accept()
                return

        if event.button() == Qt.MouseButton.RightButton:
            if self._align_roi_mode:
                pos = event.position()
                is_inside = (self._align_roi_rect is not None
                             and self._roi_in_widget(self._align_roi_rect).contains(pos))
                if not is_inside:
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
            
            if (
                self._right_drag_pan_enabled
                and self._base_pixmap is not None
                and not self._base_pixmap.isNull()
            ):
                self._is_panning = True
                self._pan_button = Qt.MouseButton.RightButton
                self._last_mouse_pos = event.position()
                self._right_press_pos = event.position()
                self._right_drag_moved = False
                self._suppress_mouse_context_menu = True
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
                event.accept()
                return
            self._suppress_mouse_context_menu = bool(self._roi_mode or self._align_roi_mode)

        if (
            event.button() == Qt.MouseButton.LeftButton
            and self._base_pixmap is not None
            and not self._base_pixmap.isNull()
        ):
            self._magnifier_active = True
            self._magnifier_pos = event.position()
            self._ensure_native_loupe()
            self._request_source_regions()
            self.setCursor(Qt.CursorShape.CrossCursor)
            self.update()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._is_panning:
            if self._base_pixmap is not None and not self._base_pixmap.isNull():
                if event.buttons() & Qt.MouseButton.LeftButton:
                    if self._magnifier_active:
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
        if self._align_roi_mode:
            pos = event.position()
            if self._align_roi_state != "none":
                self._update_align_roi_drag(pos)
                self.update()
                return
            if self._align_roi_rect is not None:
                screen_roi = self._roi_in_widget(self._align_roi_rect)
                handles = self._get_handle_rects(screen_roi)
                cursor = Qt.CursorShape.CrossCursor
                if handles["del"].contains(pos):
                    self.setCursor(Qt.CursorShape.PointingHandCursor)
                    if self._align_hovering_handle != "del":
                        self._align_hovering_handle = "del"
                        self.update()
                    return
                for name, rect in handles.items():
                    if name == "del":
                        continue
                    if rect.contains(pos):
                        cursor = (Qt.CursorShape.SizeFDiagCursor if name in ("tl", "br")
                                  else Qt.CursorShape.SizeBDiagCursor)
                        break
                else:
                    if screen_roi.contains(pos):
                        cursor = Qt.CursorShape.SizeAllCursor
                self.setCursor(cursor)
                if self._align_hovering_handle is not None:
                    self._align_hovering_handle = None
                    self.update()
            else:
                self.setCursor(Qt.CursorShape.CrossCursor)
            return

        if self._roi_mode:
            pos = event.position()
            if self._roi_state != "none":
                self._update_roi_drag(pos)
                self.update()
                return

            # Update hovering state
            if self._roi_rect:
                screen_roi = self._roi_in_widget(self._roi_rect)
                handles = self._get_handle_rects(screen_roi)
                cursor = Qt.CursorShape.CrossCursor
                
                # Check delete button hover
                if handles["del"].contains(pos):
                    self.setCursor(Qt.CursorShape.PointingHandCursor)
                    if self._hovering_handle != "del":
                        self._hovering_handle = "del"
                        self.update()
                    return

                # Check resize handles
                for name, rect in handles.items():
                    if name == "del": continue
                    if rect.contains(pos):
                        if name in ["tl", "br"]: cursor = Qt.CursorShape.SizeFDiagCursor
                        else: cursor = Qt.CursorShape.SizeBDiagCursor
                        break
                else: 
                     if screen_roi.contains(pos):
                         cursor = Qt.CursorShape.SizeAllCursor
                
                self.setCursor(cursor)
                if self._hovering_handle is not None:
                    self._hovering_handle = None
                    self.update()
            else:
                self.setCursor(Qt.CursorShape.CrossCursor)
                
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

    def _update_align_roi_drag(self, pos: QPointF) -> None:
        base_pos = self._map_to_base(pos)
        if self._align_roi_state == "creating":
            point = self._clamp_point_to_source(base_pos)
            self._align_roi_rect = QRectF(self._align_roi_start_pos, point).normalized()
            return
        delta = base_pos - self._align_roi_start_pos
        rect = self._align_roi_original_rect
        if self._align_roi_state == "moving":
            self._align_roi_rect = self._clamp_roi_rect(rect.translated(delta), preserve_size=True)
            return
        corner = self._align_roi_state.split("_")[1]
        left = rect.left() + (delta.x() if "l" in corner else 0)
        top = rect.top() + (delta.y() if "t" in corner else 0)
        right = rect.right() + (delta.x() if "r" in corner else 0)
        bottom = rect.bottom() + (delta.y() if "b" in corner else 0)
        self._align_roi_rect = self._clamp_roi_rect(QRectF(QPointF(left, top), QPointF(right, bottom)))

    def _update_roi_drag(self, pos: QPointF) -> None:
        base_pos = self._map_to_base(pos)
        if self._roi_state == "creating":
            point = self._clamp_point_to_source(base_pos)
            self._roi_rect = QRectF(self._roi_start_pos, point).normalized()
            return
        delta = base_pos - self._roi_start_pos
        rect = self._roi_original_rect
        if self._roi_state == "moving":
            self._roi_rect = self._clamp_roi_rect(rect.translated(delta), preserve_size=True)
            return
        corner = self._roi_state.split("_")[1]
        left = rect.left() + (delta.x() if "l" in corner else 0)
        top = rect.top() + (delta.y() if "t" in corner else 0)
        right = rect.right() + (delta.x() if "r" in corner else 0)
        bottom = rect.bottom() + (delta.y() if "b" in corner else 0)
        self._roi_rect = self._clamp_roi_rect(QRectF(QPointF(left, top), QPointF(right, bottom)))

    def mouseReleaseEvent(self, event):
        if self._is_panning and event.button() == self._pan_button:
            was_right_click = (
                self._pan_button == Qt.MouseButton.RightButton
                and not self._right_drag_moved
                and self._right_press_pos is not None
                and (event.position() - self._right_press_pos).manhattanLength() <= 4.0
            )
            self._right_press_pos = None
            self._right_drag_moved = False
            self._pan_to(event.position())
            self._reset_interaction()
            self._update_cursor()
            if self._base_pixmap is not None and not self._base_pixmap.isNull():
                self._update_scaled_pixmap(clamp=False)
            event.accept()
            if (
                was_right_click
                and self.contextMenuPolicy() == Qt.ContextMenuPolicy.CustomContextMenu
            ):
                self.customContextMenuRequested.emit(event.position().toPoint())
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
                previous = self._roi_original_rect
                creating_or_resizing = self._roi_state != "moving"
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

        if event.button() == Qt.MouseButton.LeftButton:
            if self._magnifier_active:
                self._magnifier_active = False
                self._update_cursor()
                self.update()

        super().mouseReleaseEvent(event)

    def _roi_context_target(self, position: QPointF) -> bool:
        if self._roi_rect is not None:
            return self._roi_in_widget(self._roi_rect).contains(position)
        return self.visible_image_rect().contains(position.toPoint())

    def event(self, event):
        if event.type() == QEvent.Type.ContextMenu:
            suppress = self._suppress_mouse_context_menu
            self._suppress_mouse_context_menu = False
            if suppress and event.reason() == QContextMenuEvent.Reason.Mouse:
                roi_menu = (self._roi_mode
                            and self._roi_rect is not None
                            and self.contextMenuPolicy() == Qt.ContextMenuPolicy.CustomContextMenu
                            and self._roi_context_target(QPointF(event.pos())))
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
        # Releasing Space only ends a pan that Space started.
        if not pressed and self._pan_button == Qt.MouseButton.LeftButton:
            self._is_panning = False
            self._pan_button = Qt.MouseButton.NoButton
            self._last_mouse_pos = QPointF()
            self._refine_transform()
            
        self._update_cursor()

            
    def _magnifier_rects(self, layout=None):
        """Original pixel sample and widget target, with the cursor at both centres."""
        scale, dx, dy = self._get_layout_params() if layout is None else layout
        zoom = min(max(self._magnifier_zoom, self._magnifier_min_zoom), self._loupe_max_zoom(scale))
        patch = self._magnifier_size / (zoom * scale)
        x, y = self._magnifier_pos.x(), self._magnifier_pos.y()
        source = QRectF((x - dx) / scale - patch / 2, (y - dy) / scale - patch / 2, patch, patch)
        target = QRectF(x - self._magnifier_size / 2, y - self._magnifier_size / 2,
                        self._magnifier_size, self._magnifier_size)
        return source, target

    def paintEvent(self, event):
        # QLabel may inset/align its pixmap for a styled frame. Draw the cached
        # canvas explicitly in widget coordinates, the same domain as events.
        if self._base_pixmap is None or self._base_pixmap.isNull():
            super().paintEvent(event)
            return
        self._update_scaled_pixmap(clamp=False, schedule_update=False)
        painter = QPainter(self)
        painter.drawPixmap(QPointF(0, 0), self._backing_pixmaps[self._backing_index])
        if self.fusion_mask_editor is not None:
            self.fusion_mask_editor.paint_overlay(painter)

        if self._magnifier_active:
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
                native_scale = target.width() / source.width()
                drawn = QRectF(target.x() + (clipped.x() - source.x()) * native_scale,
                               target.y() + (clipped.y() - source.y()) * native_scale,
                               clipped.width() * native_scale, clipped.height() * native_scale)
                sx, sy = pixels.width() / domain.width(), pixels.height() / domain.height()
                sample = QRectF((clipped.x() - domain.x()) * sx, (clipped.y() - domain.y()) * sy,
                                clipped.width() * sx, clipped.height() * sy)
                painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform,
                                      preview or device_scale < 1)
                painter.drawPixmap(drawn, pixels, sample)

            complete = self._source_pixmap is not None or required.isEmpty()
            if self._source_pixmap is not None:
                draw_region(self._source_pixmap, region)
            else:
                usable = []
                density = min(1.0, device_scale)
                for kind in ('view', 'loupe'):
                    cached = self._source_regions.get(kind)
                    if cached is None:
                        continue
                    pixels, domain = cached
                    if (pixels.width() + 0.5 < domain.width() * density
                            or pixels.height() + 0.5 < domain.height() * density):
                        continue
                    usable.append(cached)
                    complete = complete or domain.contains(required)
                if not complete:
                    # Fill gaps with the current preview in source coordinates.
                    draw_region(self._base_pixmap, region, preview=True)
                for pixels, domain in usable:
                    draw_region(pixels, domain)
            painter.setPen(QPen(QColor(255, 255, 255, 220), 2))
            painter.drawRect(target)
            if complete:
                zoom = target.width() / (source.width() * layout[0])
                caption = f"{device_scale * 100:.0f}% ({zoom:.1f}x)"
            else:
                caption = trans.t('label_preview' if self._source_region_failed else 'native_detail_loading')
            font = QFont()
            font.setPointSize(9)
            painter.setFont(font)
            metrics = painter.fontMetrics()
            caption = metrics.elidedText(caption, Qt.TextElideMode.ElideRight, int(target.width() - 20))
            caption_width = metrics.horizontalAdvance(caption) + 12
            text_bg_rect = QRectF(target.x() + 4, target.y() + 4,
                                  caption_width, metrics.height() + 2)
            painter.fillRect(text_bg_rect, QColor(0, 0, 0, 180))
            painter.setPen(QColor(255, 255, 255))
            painter.drawText(text_bg_rect, Qt.AlignmentFlag.AlignCenter, caption)

        if self._roi_mode and self._base_pixmap is not None and not self._base_pixmap.isNull():
            overlay_color = QColor(0, 0, 0, 150)
            
            if self._roi_rect is None:
                painter.fillRect(self.rect(), overlay_color)
                painter.setPen(Qt.GlobalColor.white)
                font = QFont()
                font.setPointSize(12)
                painter.setFont(font)
                painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, trans.t("drag_roi_hint"))
            else:
                scale, dx, dy = self._get_layout_params()
                rx = self._roi_rect.x() * scale + dx
                ry = self._roi_rect.y() * scale + dy
                rw = self._roi_rect.width() * scale
                rh = self._roi_rect.height() * scale
                screen_roi = QRectF(rx, ry, rw, rh)
                
                # Dim outside (using clip region for performance)
                full_region = QRegion(self.rect())
                roi_region = QRegion(screen_roi.toRect())
                dim_region = full_region.subtracted(roi_region)
                
                painter.save()
                painter.setClipRegion(dim_region)
                painter.fillRect(self.rect(), overlay_color)
                painter.restore()
                    
                # Border
                painter.setPen(QPen(QColor(0, 120, 215), 2))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawRect(screen_roi)
                
                # Handles
                painter.setBrush(Qt.GlobalColor.white)
                painter.setPen(Qt.GlobalColor.black)
                handles = self._get_handle_rects(screen_roi)
                
                # Draw resize handles
                for name, rect in handles.items():
                    if name == "del": continue
                    painter.drawRect(rect)
                    
                # Draw delete button
                del_rect = handles["del"]
                if not del_rect.isEmpty():
                    is_hover = (self._hovering_handle == "del")
                    
                    # Background
                    painter.setBrush(QColor(232, 17, 35) if is_hover else QColor(200, 50, 50))
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.drawRect(del_rect)
                    
                    # 'X' symbol
                    painter.setPen(QPen(Qt.GlobalColor.white, 2))
                    painter.drawLine(int(del_rect.left() + 4), int(del_rect.top() + 4), 
                                     int(del_rect.right() - 4), int(del_rect.bottom() - 4))
                    painter.drawLine(int(del_rect.left() + 4), int(del_rect.bottom() - 4), 
                                     int(del_rect.right() - 4), int(del_rect.top() + 4))

                # Draw ROI Info
                font = QFont()
                font.setFamily("Consolas")
                font.setPointSize(9)
                font.setBold(True)
                painter.setFont(font)
                fm = painter.fontMetrics()
                
                # 1. Top-Left: Coordinates (x, y)
                coord_str = f"{int(self._roi_rect.x())}, {int(self._roi_rect.y())}"
                cw = fm.horizontalAdvance(coord_str) + 12
                ch = fm.height() + 4
                
                # Position above-left
                cx = screen_roi.left()
                cy = screen_roi.top() - ch - 2
                if cy < 0: cy = screen_roi.top() + 2 # Flip inside if blocked
                
                coord_bg = QRectF(cx, cy, cw, ch)
                painter.fillRect(coord_bg, QColor(0, 0, 0, 180))
                painter.setPen(QColor(255, 255, 255))
                painter.drawText(coord_bg, Qt.AlignmentFlag.AlignCenter, coord_str)

                # 2. Bottom-Center: Resolution W x H
                res_str = f"{int(self._roi_rect.width())} x {int(self._roi_rect.height())}"
                rw = fm.horizontalAdvance(res_str) + 12
                rh = ch
                
                rx = screen_roi.center().x() - rw / 2
                ry = screen_roi.bottom() + 2
                if ry + rh > self.height(): ry = screen_roi.bottom() - rh - 2 # Flip inside if blocked
                
                res_bg = QRectF(rx, ry, rw, rh)
                painter.fillRect(res_bg, QColor(0, 0, 0, 180))
                painter.drawText(res_bg, Qt.AlignmentFlag.AlignCenter, res_str)

        if (self._align_roi_mode or self._align_roi_rect is not None) and self._base_pixmap is not None and not self._base_pixmap.isNull():
            accent = QColor(0, 120, 215)
            if self._align_roi_rect is None:
                if self._align_roi_mode:
                    painter.fillRect(self.rect(), QColor(0, 0, 0, 100))
                    painter.setPen(QColor(255, 255, 255))
                    font = QFont()
                    font.setPointSize(11)
                    font.setBold(True)
                    painter.setFont(font)
                    painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, trans.t("drag_align_area_hint"))
            else:
                screen_roi = self._roi_in_widget(self._align_roi_rect)
                if self._align_roi_mode:
                    full_region = QRegion(self.rect())
                    dim_region = full_region.subtracted(QRegion(screen_roi.toRect()))
                    painter.save()
                    painter.setClipRegion(dim_region)
                    painter.fillRect(self.rect(), QColor(0, 0, 0, 80))
                    painter.restore()
                # Subtle translucent accent tint inside detection box
                painter.fillRect(screen_roi, QColor(0, 120, 215, 20))
                # Distinct dashed accent border (solid border = Output ROI, dashed = Alignment Detection Area)
                pen = QPen(accent, 2, Qt.PenStyle.DashLine)
                pen.setDashPattern([6, 4])
                painter.setPen(pen)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawRect(screen_roi)

                if self._align_roi_mode:
                    handles = self._get_handle_rects(screen_roi)
                    painter.setBrush(Qt.GlobalColor.white)
                    painter.setPen(QPen(accent, 1.5))
                    for name, rect in handles.items():
                        if name == "del":
                            continue
                        painter.drawRect(rect)
                    del_rect = handles["del"]
                    if not del_rect.isEmpty():
                        is_hover = (self._align_hovering_handle == "del")
                        painter.setBrush(QColor(232, 17, 35) if is_hover else QColor(200, 50, 50))
                        painter.setPen(Qt.PenStyle.NoPen)
                        painter.drawRect(del_rect)
                        painter.setPen(QPen(Qt.GlobalColor.white, 2))
                        painter.drawLine(int(del_rect.left() + 4), int(del_rect.top() + 4),
                                         int(del_rect.right() - 4), int(del_rect.bottom() - 4))
                        painter.drawLine(int(del_rect.left() + 4), int(del_rect.bottom() - 4),
                                         int(del_rect.right() - 4), int(del_rect.top() + 4))

                # Distinct top-left badge so users never confuse with Output ROI
                badge_font = QFont()
                badge_font.setPointSize(9)
                badge_font.setBold(True)
                painter.setFont(badge_font)
                fm = painter.fontMetrics()
                badge_text = (
                    f"{trans.t('align_area_badge')} · "
                    f"{int(self._align_roi_rect.width())}×{int(self._align_roi_rect.height())}"
                )
                bw = fm.horizontalAdvance(badge_text) + 14
                bh = fm.height() + 6
                bx = max(2.0, min(screen_roi.left(), self.width() - bw - 2.0))
                by = screen_roi.top() - bh - 3
                if by < 2.0:
                    by = screen_roi.top() + 3
                badge_rect = QRectF(bx, by, bw, bh)
                painter.setBrush(QColor(24, 24, 28, 215))
                painter.setPen(QPen(accent, 1.5))
                painter.drawRoundedRect(badge_rect, 4, 4)
                painter.setPen(QColor(255, 255, 255))
                painter.drawText(badge_rect, Qt.AlignmentFlag.AlignCenter, badge_text)

        self._draw_zoom_indicator(painter)

    def _draw_zoom_indicator(self, painter: QPainter) -> None:
        if not self._zoom_indicator_visible or self._zoom_indicator_opacity <= 0:
            return

        center_x = self.width() / 2
        center_y = self.height() / 2

        scale, _, _ = self._get_layout_params()
        text = f"{scale * self.devicePixelRatioF() * 100:.0f}% ({self._zoom_factor:.2f}x)"
        font = QFont()
        font.setPointSize(14)
        font.setBold(True)
        painter.setFont(font)

        text_rect = painter.boundingRect(QRectF(), Qt.AlignmentFlag.AlignCenter, text)
        text_width = text_rect.width() + 16
        text_height = text_rect.height() + 8

        bg_rect = QRectF(
            center_x - text_width / 2,
            center_y - text_height / 2,
            text_width,
            text_height,
        )

        bg_color = QColor(0, 0, 0, int(160 * self._zoom_indicator_opacity))
        painter.fillRect(bg_rect, bg_color)

        text_color = QColor(255, 255, 255, int(255 * self._zoom_indicator_opacity))
        painter.setPen(text_color)
        painter.drawText(bg_rect, Qt.AlignmentFlag.AlignCenter, text)

    def _display_size(self):
        """One uniform source-pixel to widget scale, without integer rounding."""
        if self._base_pixmap is None or self._base_pixmap.isNull():
            return 0.0, 0.0
        width, height = self._source_size.width(), self._source_size.height()
        scale = min(max(1, self.width()) / width,
                    max(1, self.height()) / height) * self._zoom_factor
        return width * scale, height * scale

    def _update_scaled_pixmap(self, *, clamp=True, schedule_update=True):
        if self._base_pixmap is None or self._base_pixmap.isNull():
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
        key = (x, y, scaled_w, scaled_h, self.width(), self.height(), dpr,
               self._interactive_transform,
               self._base_pixmap.cacheKey(),
               self._source_regions.get('view', (None,))[0].cacheKey()
               if 'view' in self._source_regions else None,
               self._source_pixmap.cacheKey() if self._source_pixmap is not None else None)
        if self._composite_key == key:
            return

        # Render into the other slot before presenting the new widget-sized canvas.
        physical_width = self.width() * dpr
        physical_height = self.height() * dpr
        pw = max(1, round(physical_width))
        ph = max(1, round(physical_height))
        slot = self._backing_index ^ 1
        result = self._backing_pixmaps[slot]
        if (result is None or result.width() != pw or result.height() != ph
                or result.devicePixelRatio() != dpr):
            result = QPixmap(pw, ph)
            result.setDevicePixelRatio(dpr)
            self._backing_pixmaps[slot] = result
        visible = QRectF(x, y, scaled_w, scaled_h).intersected(QRectF(self.rect()))
        # Fractional DPR can round the buffer beyond the painted rectangle.
        draw_preview = (self._source_pixmap is None
                        or (self._source_pixmap.hasAlphaChannel()
                            and self._source_pixmap.cacheKey() != self._base_pixmap.cacheKey()))
        covering_pixmap = self._base_pixmap if draw_preview else self._source_pixmap
        full_opaque = (not covering_pixmap.hasAlphaChannel()
                       and visible == QRectF(self.rect())
                       and pw <= physical_width and ph <= physical_height)
        if not full_opaque:
            result.fill(Qt.GlobalColor.transparent)
        painter = QPainter(result)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform,
                              not self._interactive_transform)
        if not visible.isEmpty():
            if full_opaque:
                painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
            if draw_preview:
                sx = self._base_pixmap.width() / scaled_w
                sy = self._base_pixmap.height() / scaled_h
                source = QRectF((visible.x() - x) * sx, (visible.y() - y) * sy,
                                visible.width() * sx, visible.height() * sy)
                painter.drawPixmap(visible, self._base_pixmap, source)
                if full_opaque:
                    painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
            pixels = self._source_pixmap
            region = QRectF(0, 0, self._source_size.width(), self._source_size.height())
            if pixels is None and 'view' in self._source_regions:
                pixels, region = self._source_regions['view']
            if pixels is not None:
                scale = scaled_w / self._source_size.width()
                tile_target = QRectF(x + region.x() * scale, y + region.y() * scale,
                                     region.width() * scale, region.height() * scale)
                drawn = tile_target.intersected(visible)
                if not drawn.isEmpty():
                    sx, sy = pixels.width() / tile_target.width(), pixels.height() / tile_target.height()
                    sample = QRectF((drawn.x() - tile_target.x()) * sx, (drawn.y() - tile_target.y()) * sy,
                                    drawn.width() * sx, drawn.height() * sy)
                    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform,
                                          (not self._interactive_transform) and scale * dpr < 1)
                    painter.drawPixmap(drawn, pixels, sample)
        painter.end()
        self._backing_index = slot
        self._composite_key = key
        if schedule_update:
            self.update()

    def _clamp_pan_offset(self, scaled_width: int = None, scaled_height: int = None):
        if self._base_pixmap is None or self._base_pixmap.isNull():
            self._pan_offset = QPointF(0, 0)
            return

        label_width = max(1, self.width())
        label_height = max(1, self.height())

        if scaled_width is None or scaled_height is None:
            scaled_width, scaled_height = self._display_size()

        base_x = (label_width - scaled_width) / 2.0
        base_y = (label_height - scaled_height) / 2.0

        current_x = base_x + self._pan_offset.x()
        current_y = base_y + self._pan_offset.y()

        # Free Panning Logic (Photoshop-like)
        # Allow panning anywhere as long as 'margin' pixels remain visible
        margin = 40 

        # Horizontal Limits
        # Image left edge (current_x) <= label_width - margin
        max_x = label_width - margin
        # Image right edge (current_x + width) >= margin => current_x >= margin - width
        min_x = margin - scaled_width

        if min_x > max_x:
            # Image is narrower than 2*margin? Just centering or clamping safely
            final_x = (label_width - scaled_width) / 2.0
        else:
            final_x = max(min(current_x, max_x), min_x)

        # Vertical Limits
        max_y = label_height - margin
        min_y = margin - scaled_height

        if min_y > max_y:
            final_y = (label_height - scaled_height) / 2.0
        else:
            final_y = max(min(current_y, max_y), min_y)

        self._pan_offset.setX(final_x - base_x)
        self._pan_offset.setY(final_y - base_y)

    def _update_cursor(self):
        if self._base_pixmap is None or self._base_pixmap.isNull():
            new_cursor = None
        elif self._is_panning:
            new_cursor = Qt.CursorShape.ClosedHandCursor
        elif self._space_pressed:
            new_cursor = Qt.CursorShape.OpenHandCursor
        elif self._roi_mode or self._align_roi_mode:
            new_cursor = Qt.CursorShape.CrossCursor
        elif self._magnifier_active:
            new_cursor = Qt.CursorShape.CrossCursor
        else:
            new_cursor = Qt.CursorShape.ArrowCursor

        # Always enforce cursor set if not None to handle external overrides
        self._last_cursor_state = new_cursor
        if new_cursor is None:
            self.unsetCursor()
        else:
            self.setCursor(new_cursor)
