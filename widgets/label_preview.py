"""Live preview of a label configuration on a sample frame."""
from copy import copy, deepcopy
import math

import numpy as np
from PyQt6.QtCore import QEvent, QPointF, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import QApplication, QLabel, QSizePolicy, QStyle

from locales import trans
from utils.design_tokens import FIXED
from ui.frame_pixels import BoundedPreviewWorker, preview_label_config
from utils.validators import LabelAdder, build_label_text

MAX_DEVELOPED_CACHE_BYTES = 512 * 1024 * 1024
DEFAULT_MAGNIFIER_SIZE = 200.0
DEFAULT_MAGNIFIER_ZOOM = 2.5
MIN_MAGNIFIER_SIZE = 100.0
MAX_MAGNIFIER_SIZE = 400.0
MIN_MAGNIFIER_ZOOM = 0.5
MAX_MAGNIFIER_ZOOM = 10.0
FIT_ZOOM_MIN = 0.5
FIT_ZOOM_MAX = 5.0
_LIVE_PREVIEW_WORKERS = set()


class _DraftLabels:
    """Independent single-label fallback for standalone consumers."""

    def __init__(self, config):
        self.config = deepcopy(config)

    def _draw_for(self, image, target, index, source_rect=None):
        config = copy(self.config)
        x, y, width, height = source_rect
        config.x_location -= x
        config.y_location -= y
        adder = LabelAdder()
        adder.config = preview_label_config(config, (height, width), image.shape)
        return adder.add_label_to_image(image, index), adder.last_error


def _bgr_to_qimage(pixels: np.ndarray) -> QImage:
    if pixels.ndim == 2:
        pixels = np.repeat(pixels[:, :, None], 3, axis=2)
    rgb = np.ascontiguousarray(pixels[:, :, :3][:, :, ::-1])
    h, w = rgb.shape[:2]
    return QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()


class LabelPreview(QLabel):
    """A scaled preview of a source frame carrying one label."""

    status_changed = pyqtSignal()
    fit_changed = pyqtSignal()
    position_changed = pyqtSignal(float, float)
    font_size_changed = pyqtSignal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMouseTracking(True)
        self.setMinimumSize(280, 190)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.setObjectName("labelPreview")
        self._adder = LabelAdder()
        self._frame = self._linear_dng_metadata = self._source = self._source_shape = self._source_key = None
        self._developed_source = self._developed_image = self._developed_metadata = None
        self._developed_shape = self._developed_dtype = None
        self._fit_worker = self._region_worker = self._labels = self._native_request = None
        self._drag_start = self._placement_drag = None
        self._press_pos = self._loupe_pos = None
        self._loupe_active = False
        self._loupe_size = DEFAULT_MAGNIFIER_SIZE
        self._loupe_zoom = DEFAULT_MAGNIFIER_ZOOM
        self._fit_zoom = 1.0
        self._fit_pan = QPointF(0, 0)
        self._loupe_hold_timer = QTimer(self)
        self._loupe_hold_timer.setSingleShot(True)
        self._loupe_hold_timer.setInterval(QApplication.startDragTime())
        self._loupe_hold_timer.timeout.connect(self._show_loupe)
        self._icc_profile = b""
        self._status = self.substituted_font = self._fit_error = self._native_error = ""
        self._index = self._generation = self._native_batch = self._native_serial = 0
        self._zoom_mode, self._target = "fit", "input"
        self._rendered, self._native_pixmap = QPixmap(), QPixmap()
        self._pan, self._native_pending = (0, 0), []
        self._fit_loading = self._native_loading = self._closed = False

    def _track_worker(self, worker) -> None:
        _LIVE_PREVIEW_WORKERS.add(worker)
        worker.finished.connect(lambda w=worker: _LIVE_PREVIEW_WORKERS.discard(w))
        worker.finished.connect(worker.deleteLater)
        self.destroyed.connect(worker.request_cancel)

    def _show_fit_pixmap(self) -> None:
        w, h = max(1, self.width() - 8), max(1, self.height() - 8)
        scaled = self._rendered.scaled(w, h, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        self.setPixmap(scaled)

    def _fit_view_active(self) -> bool:
        return self._fit_zoom != 1.0 or self._fit_pan != QPointF(0, 0)

    def _base_fit_scale(self) -> float:
        if self._rendered.isNull():
            return 1.0
        w, h = max(1, self.width() - 8), max(1, self.height() - 8)
        return min(w / self._rendered.width(), h / self._rendered.height())

    def _fit_display_rect(self) -> QRectF:
        """Rect of the rendered image in the fit view, honoring zoom and pan."""
        scale = self._base_fit_scale() * self._fit_zoom
        width, height = self._rendered.width() * scale, self._rendered.height() * scale
        return QRectF(
            (self.width() - width) / 2.0 + self._fit_pan.x(),
            (self.height() - height) / 2.0 + self._fit_pan.y(),
            width, height,
        )

    def _clamp_fit_pan(self) -> None:
        """Bound the pan so at least a quarter of the fit view stays on screen."""
        if self._rendered.isNull():
            return
        widget_w, widget_h = max(1, self.width()), max(1, self.height())
        scale = self._base_fit_scale() * self._fit_zoom
        disp_w, disp_h = self._rendered.width() * scale, self._rendered.height() * scale
        x0, y0 = (widget_w - disp_w) / 2.0, (widget_h - disp_h) / 2.0
        keep_x, keep_y = min(widget_w, disp_w) * 0.25, min(widget_h, disp_h) * 0.25
        self._fit_pan = QPointF(
            max(keep_x - x0 - disp_w, min(self._fit_pan.x(), widget_w - keep_x - x0)),
            max(keep_y - y0 - disp_h, min(self._fit_pan.y(), widget_h - keep_y - y0)),
        )

    def _zoom_fit_view(self, angle, anchor):
        """Zoom the fit view around ``anchor`` in widget coordinates."""
        steps = max(-100.0, min(angle / 120.0, 100.0))
        new_zoom = max(FIT_ZOOM_MIN, min(self._fit_zoom * 1.1 ** steps, FIT_ZOOM_MAX))
        if new_zoom == self._fit_zoom:
            return
        rect = self._fit_display_rect()
        ratio = new_zoom / self._fit_zoom
        self._fit_zoom = new_zoom
        self._fit_pan = QPointF(
            self._fit_pan.x() + anchor.x() - rect.x() - (anchor.x() - rect.x()) * ratio,
            self._fit_pan.y() + anchor.y() - rect.y() - (anchor.y() - rect.y()) * ratio,
        )
        self._clamp_fit_pan()
        self.update()

    def _reset_fit_state(self) -> None:
        self._frame, self._fit_error, self._rendered = None, "", QPixmap()
        self.release_developed_cache()
        if self._fit_worker is not None:
            self._fit_worker.requestInterruption()

    def set_preview(self, frame, config, index, *, linear_dng_metadata=None, labels=None, target="input", icc_profile=b""):
        from core.raw_look import finish_raw_look, preview_profile
        from core.source_frames import PREVIEW_EDGE, SourceFrame

        self._closed, self._generation = False, self._generation + 1
        self._cancel_native()
        shape, dtype = (None, None) if frame is None else (tuple(frame.shape), frame.dtype)
        same = (
            frame is self._source and self._source_key is not None
            and self._source_key[:2] == (shape, dtype)
            and self._same_metadata(self._source_key[2], linear_dng_metadata)
        )
        if not same or self._index != index or self._target != target:
            self.cancel_drag()
        self._source, self._source_shape, self._labels, self._target = frame, shape, labels, target
        self._adder.config.update_config(config)
        self._index, self._linear_dng_metadata = max(0, int(index)), linear_dng_metadata
        self._icc_profile = icc_profile if linear_dng_metadata is None else b""
        if not same:
            self._reset_fit_state()
            self._fit_zoom, self._fit_pan = 1.0, QPointF(0, 0)
            self._source_key = (shape, dtype, linear_dng_metadata)
            pixels = frame.preview if isinstance(frame, SourceFrame) and frame.preview_is_available else (
                None if isinstance(frame, SourceFrame) else frame
            )
            if isinstance(pixels, np.ndarray) and pixels.size and max(pixels.shape[:2]) <= PREVIEW_EDGE:
                self._frame = finish_raw_look(pixels, preview_profile(frame, self._icc_profile))
            self._fit_loading = frame is not None and self._frame is None
            if self._fit_loading:
                self._start_fit()
        self.refresh()

    def _start_fit(self):
        from core.source_frames import PREVIEW_EDGE

        if self._fit_worker is not None:
            return
        worker = self._fit_worker = BoundedPreviewWorker(
            self._source, self._linear_dng_metadata, self._source_key, edge=PREVIEW_EDGE,
            icc_profile=self._icc_profile,
        )
        self._track_worker(worker)
        worker.finished.connect(self._fit_finished)
        worker.start()

    def _fit_finished(self):
        worker, self._fit_worker = self._fit_worker, None
        if self._closed or not self._fit_loading:
            return
        if worker.key is not self._source_key:
            return self._start_fit()
        self._fit_loading, self._fit_error, self._frame = False, worker.error or "", worker.pixels
        self.refresh()
        self.fit_changed.emit()

    def release_developed_cache(self):
        self._developed_source = self._developed_image = self._developed_metadata = None
        self._developed_shape = self._developed_dtype = None

    @staticmethod
    def _same_metadata(first, second):
        if first is second:
            return True
        try:
            return bool(first == second)
        except (TypeError, ValueError, RuntimeError):
            return False

    def _developed_frame(self, metadata):
        frame = self._frame
        if (
            self._developed_image is not None and self._developed_source is frame
            and self._developed_shape == frame.shape and self._developed_dtype == frame.dtype
            and self._same_metadata(self._developed_metadata, metadata)
        ):
            return self._developed_image
        self.release_developed_cache()
        from utils.linear_dng import develop_linear

        developed = develop_linear(frame, metadata)
        if developed.nbytes <= MAX_DEVELOPED_CACHE_BYTES:
            self._developed_source, self._developed_image, self._developed_metadata = frame, developed, metadata
            self._developed_shape, self._developed_dtype = frame.shape, frame.dtype
        return developed

    def set_zoom_mode(self, mode):
        self.cancel_drag()
        self._zoom_mode, self._pan = mode, (0, 0)
        self._fit_zoom, self._fit_pan = 1.0, QPointF(0, 0)
        self._show_rendered()
        self._update_cursor()

    def _cancel_native(self):
        self._native_batch += 1
        self._native_loading, self._native_pending, self._native_request = False, [], None
        self._native_pixmap = QPixmap()
        worker, self._region_worker = self._region_worker, None
        if worker is not None:
            worker.request_cancel()

    def close_preview(self):
        self._closed = True
        self.cancel_drag()
        self._generation += 1
        self._cancel_native()
        self._reset_fit_state()
        self._fit_zoom, self._fit_pan = 1.0, QPointF(0, 0)
        self._fit_loading = False
        self._source = self._source_key = self._source_shape = None

    def _show_rendered(self):
        self._cancel_native()
        if self._rendered.isNull():
            if self._fit_loading or self._fit_error:
                self.setText(self._fit_error or trans.t("native_detail_loading"))
            else:
                self.clear()
            return self.status_changed.emit()
        width, height = max(1, self.width() - 8), max(1, self.height() - 8)
        if self._zoom_mode != "actual" or self._source is None:
            self._native_error = ""
            self.status_changed.emit()
            return self._show_fit_pixmap()
        from core.resource_policy import require_memory
        from core.source_previews import DISPLAY_REGION_MAX_SIDE
        from ui.source_preview_workers import SourceRegionWorker

        dpr, (source_h, source_w) = self.devicePixelRatioF(), self._source_shape[:2]
        view_w, view_h = min(source_w, max(1, math.ceil(width * dpr))), min(source_h, max(1, math.ceil(height * dpr)))
        x, y = max(0, min(self._pan[0], max(0, source_w - view_w))), max(0, min(self._pan[1], max(0, source_h - view_h)))
        self._pan = (x, y)
        try:
            require_memory(view_w * view_h * 12 + 1024 * 1024)
            pixmap = QPixmap(view_w, view_h)
            pixmap.fill(Qt.GlobalColor.transparent)
            painter = QPainter(pixmap)
            rw, rh = self._rendered.width() / source_w, self._rendered.height() / source_h
            painter.drawPixmap(QRectF(0, 0, view_w, view_h), self._rendered, QRectF(x * rw, y * rh, view_w * rw, view_h * rh))
            painter.end()
            self._native_pixmap, self._native_error, self._native_origin, self._native_dpr = pixmap, "", (x, y), dpr
            edge = DISPLAY_REGION_MAX_SIDE - 2
            self._native_pending = [
                (x + col, y + row, min(edge, view_w - col), min(edge, view_h - row))
                for row in range(0, view_h, edge) for col in range(0, view_w, edge)
            ]
            self._native_loading = True
            worker = self._region_worker = SourceRegionWorker(
                self._source, (self._generation, self._native_batch),
                labels=self._labels if self._labels is not None else _DraftLabels(self._adder.config),
                target=self._target, index=self._index, metadata=self._linear_dng_metadata,
                icc_profile=self._icc_profile,
            )
            self._track_worker(worker)
            worker.ready.connect(self._native_ready)
            worker.failed.connect(self._native_failed)
            self._publish_native()
            worker.start()
            self._submit_native()
            self.status_changed.emit()
        except Exception as exc:
            self._native_failed((self._generation, self._native_batch), str(exc))

    def _publish_native(self):
        pixmap = self._native_pixmap.copy()
        pixmap.setDevicePixelRatio(self._native_dpr)
        self.setPixmap(pixmap)

    def _submit_native(self):
        if not self._native_pending or self._region_worker is None:
            self._native_request = None
            if self._native_loading:
                self._native_loading = False
                self.status_changed.emit()
            return
        rect = self._native_pending.pop(0)
        self._native_serial += 1
        self._native_request = ("viewport", self._native_serial, rect, rect[2:])
        self._region_worker.submit(self._native_request)

    def _native_ready(self, key, request, tile, sampled):
        if self._closed or key != (self._generation, self._native_batch) or request != self._native_request:
            return
        if tile is None:
            return self._native_failed(key, "Native preview returned no pixels")
        from core.resource_policy import ResourceLimitError, require_memory
        from utils.image_utils import to_display_uint8

        try:
            native_bytes = self._native_pixmap.width() * self._native_pixmap.height() * 8
            require_memory(tile.shape[0] * tile.shape[1] * 16 + native_bytes + 1024 * 1024)
        except (ResourceLimitError, MemoryError, OSError, RuntimeError, ValueError) as exc:
            return self._native_failed(key, str(exc))
        painter = QPainter(self._native_pixmap)
        rect, (ox, oy) = request[2], self._native_origin
        painter.setClipRect(QRectF(rect[0] - ox, rect[1] - oy, rect[2], rect[3]))
        painter.drawImage(QPointF(sampled[0] - ox, sampled[1] - oy), _bgr_to_qimage(to_display_uint8(tile)))
        painter.end()
        self._publish_native()
        self._submit_native()

    def _native_failed(self, key, error):
        if self._closed or key != (self._generation, self._native_batch):
            return
        self._cancel_native()
        self._native_error = error or "Native preview failed"
        self._show_fit_pixmap()
        self.status_changed.emit()

    def placement_available(self):
        return self._zoom_mode == "fit" and self._frame is not None and not self._status and self._adder.last_bounds is not None

    def _fit_geometry(self, position):
        if not self.placement_available():
            return None
        if self._fit_view_active():
            if self._rendered.isNull():
                return None
            image_rect = self._fit_display_rect()
        else:
            pixmap = self.pixmap()
            if pixmap.isNull():
                return None
            image_rect = QRectF(QStyle.alignedRect(
                self.layoutDirection(), self.alignment(), pixmap.deviceIndependentSize().toSize(), self.contentsRect(),
            ))
        if not image_rect.contains(position):
            return None
        sx, sy = image_rect.width() / self._rendered.width(), image_rect.height() / self._rendered.height()
        x, y, width, height = self._adder.last_bounds
        hit = QRectF(image_rect.x() + x * sx, image_rect.y() + y * sy, width * sx, height * sy).adjusted(-5, -5, 5, 5)
        return image_rect if hit.contains(position) else None

    def _update_cursor(self, position=None):
        if self._loupe_active:
            self.setCursor(Qt.CursorShape.CrossCursor)
        elif self._placement_drag is not None or (position is not None and self._fit_geometry(position) is not None):
            self.setCursor(Qt.CursorShape.SizeAllCursor)
        elif self._zoom_mode == "actual" and self._frame is not None:
            self.setCursor(Qt.CursorShape.ClosedHandCursor if self._drag_start is not None else Qt.CursorShape.OpenHandCursor)
        else:
            self.unsetCursor()

    def cancel_drag(self):
        self._loupe_hold_timer.stop()
        self._press_pos = None
        self._loupe_active = False
        self._drag_start = self._placement_drag = None
        self.unsetCursor()
        self.update()

    def _show_loupe(self) -> None:
        self._press_pos = None
        self._loupe_active = True
        self._update_cursor()
        self.update()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            pos = event.position()
            if self._zoom_mode == "fit" and (image_rect := self._fit_geometry(pos)) is not None:
                cfg = self._adder.config
                self._placement_drag = (pos, image_rect, cfg.x_location, cfg.y_location)
                self._update_cursor(pos)
                return event.accept()
            if self._zoom_mode == "actual" and self._frame is not None:
                self._drag_start = pos
            if not self._rendered.isNull():
                self._press_pos = self._loupe_pos = pos
                self._loupe_hold_timer.start()
                return event.accept()
            if self._drag_start is not None:
                return event.accept()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        pos = event.position()
        if self._placement_drag is not None:
            start, rect, x, y = self._placement_drag
            sh, sw = self._source_shape[:2]
            nx = round(x + (max(rect.left(), min(pos.x(), rect.right() - 1)) - start.x()) * sw / rect.width())
            ny = round(y + (max(rect.top(), min(pos.y(), rect.bottom() - 1)) - start.y()) * sh / rect.height())
            if (nx, ny) != (self._adder.config.x_location, self._adder.config.y_location):
                self.position_changed.emit(nx, ny)
            return event.accept()
        if self._loupe_hold_timer.isActive():
            if event.buttons() & Qt.MouseButton.LeftButton:
                self._loupe_pos = pos
                if (pos - self._press_pos).manhattanLength() >= QApplication.startDragDistance():
                    self._loupe_hold_timer.stop()
                    self._drag_start = self._press_pos
                    self._press_pos = None
                    self.setCursor(Qt.CursorShape.ClosedHandCursor)
            else:
                self._loupe_hold_timer.stop()
        if self._loupe_active:
            self._loupe_pos = pos
            self.update()
            return event.accept()
        if self._drag_start is not None:
            delta = pos - self._drag_start
            if self._zoom_mode == "fit":
                self._fit_pan = QPointF(self._fit_pan.x() + delta.x(), self._fit_pan.y() + delta.y())
                self._drag_start = pos
                self._clamp_fit_pan()
                self.update()
            else:
                dpr = self.devicePixelRatioF()
                self._pan = (self._pan[0] - delta.x() * dpr, self._pan[1] - delta.y() * dpr)
                self._drag_start = pos
                self._show_rendered()
            return event.accept()
        self._update_cursor(pos)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.cancel_drag()
            self._update_cursor(event.position())
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event):  # noqa: N802
        angle = event.angleDelta().y()
        if self._loupe_active:
            if angle != 0:
                if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
                    steps = max(-100.0, min(angle / 120.0, 100.0))
                    self._loupe_size = max(MIN_MAGNIFIER_SIZE, min(self._loupe_size * 1.1 ** steps, MAX_MAGNIFIER_SIZE))
                else:
                    current = min(max(self._loupe_zoom, MIN_MAGNIFIER_ZOOM), MAX_MAGNIFIER_ZOOM)
                    self._loupe_zoom = max(MIN_MAGNIFIER_ZOOM, min(
                        current * 1.2 if angle > 0 else current / 1.2, MAX_MAGNIFIER_ZOOM))
                self.update()
                event.accept()
            return
        config = self._adder.config
        if (
            self._fit_geometry(event.position()) is not None
            and config is not None
            and angle != 0
        ):
            cur = max(1, int(round(float(getattr(config, "font_size", 80)))))
            delta = 1 if angle > 0 else -1
            step = max(1, round(cur * 0.05))
            new_size = max(1, cur + delta * step)
            if new_size != cur:
                self.font_size_changed.emit(new_size)
            event.accept()
            return
        if self._zoom_mode == "fit" and angle != 0 and not self._rendered.isNull():
            self._zoom_fit_view(angle, event.position())
            event.accept()
            return
        super().wheelEvent(event)

    def paintEvent(self, event):
        if self._zoom_mode == "fit" and self._fit_view_active() and not self._rendered.isNull():
            painter = QPainter(self)
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            source = QRectF(0, 0, self._rendered.width(), self._rendered.height())
            painter.drawPixmap(self._fit_display_rect(), self._rendered, source)
            if self._loupe_active:
                self._paint_loupe(painter)
            painter.end()
        else:
            super().paintEvent(event)
            if self._loupe_active and not self._rendered.isNull():
                painter = QPainter(self)
                self._paint_loupe(painter)
                painter.end()

    def _paint_loupe(self, painter: QPainter) -> None:
        """Square press-and-hold magnifier loupe mirroring MagnifierLabel's."""
        if self._zoom_mode == "actual" and not self._native_pixmap.isNull():
            dpr = self.devicePixelRatioF()
            source = self._native_pixmap
            scale = 1.0 / dpr
            origin = QPointF((self.width() - source.width() / dpr) / 2.0,
                             (self.height() - source.height() / dpr) / 2.0)
        else:
            source = self._rendered
            scale = self._base_fit_scale() * self._fit_zoom
            origin = self._fit_display_rect().topLeft()
        zoom = min(max(self._loupe_zoom, MIN_MAGNIFIER_ZOOM), MAX_MAGNIFIER_ZOOM)
        patch = self._loupe_size / (zoom * scale)
        center = QPointF((self._loupe_pos.x() - origin.x()) / scale, (self._loupe_pos.y() - origin.y()) / scale)
        src_dpr = source.devicePixelRatioF()
        src = QRectF((center.x() - patch / 2.0) * src_dpr, (center.y() - patch / 2.0) * src_dpr,
                     patch * src_dpr, patch * src_dpr)
        target = QRectF(self._loupe_pos.x() - self._loupe_size / 2.0,
                        self._loupe_pos.y() - self._loupe_size / 2.0,
                        self._loupe_size, self._loupe_size)
        painter.fillRect(target, QColor(24, 24, 24))
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, zoom * scale < 1.0)
        painter.drawPixmap(target, source, src)
        painter.setPen(QPen(QColor(255, 255, 255, 220), 2))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(target)
        text = f"{zoom:.1f}x"
        font_metrics = painter.fontMetrics()
        badge = QRectF(target.x() + 4, target.y() + 4,
                       font_metrics.horizontalAdvance(text) + 12, font_metrics.height() + 2)
        painter.fillRect(badge, QColor(0, 0, 0, 180))
        painter.setPen(QColor(255, 255, 255))
        painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, text)

    def set_frame(self, frame) -> None:
        self.set_preview(frame, vars(self._adder.config), self._index)

    def set_index(self, index: int) -> None:
        self._index = max(0, int(index))
        self.refresh()

    def set_config(self, config: dict) -> None:
        self._adder.config.update_config(config)
        self.refresh()

    def message(self) -> str:
        return self._status

    def draw_error(self) -> str:
        return self._adder.last_error if not (self._fit_loading or self._fit_error) else ""

    def native_status(self):
        return trans.t("label_preview_native_loading") if self._native_loading else self._native_error

    def _preview_value(self) -> int:
        cfg = self._adder.config
        return int(round(float(cfg.starting_value))) + self._index * int(round(float(cfg.interval)))

    def _canvas(self):
        if self._frame is not None and self._frame.size:
            return self._frame
        canvas = np.full((360, 540, 3), 70, np.uint8)
        canvas[:, ::60] = 88
        canvas[::60, :] = 88
        return canvas

    def _read_exif_meta(self, config):
        if self._labels is None or not hasattr(self._labels, "_exif_meta_for"):
            return None
        out_id = getattr(self._labels, "_snapshot_output_id", None)
        try:
            return self._labels._exif_meta_for(
                self._target, self._index, out_id,
                extract_time_from_filename=bool(getattr(config, "extract_time_from_filename", True)),
            )
        except TypeError:
            pass
        try:
            return self._labels._exif_meta_for(self._target, self._index, out_id)
        except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
            return None

    def refresh(self) -> None:
        from utils.image_utils import to_display_uint8

        if self._fit_loading or self._fit_error:
            self._status, self.substituted_font = ("error" if self._fit_error else ""), ""
            return self._show_rendered()
        self._native_error = ""
        canvas = self._canvas()
        metadata = None if getattr(self._source, "preview_is_display", False) else self._linear_dng_metadata
        is_linear_rgb = canvas.dtype == np.uint16 and canvas.ndim == 3 and canvas.shape[2] == 3
        if metadata is not None and self._frame is not None and is_linear_rgb:
            canvas = self._developed_frame(metadata)
        else:
            self.release_developed_cache()
        if canvas.ndim == 3 and canvas.shape[2] == 4:
            from utils.image_utils import composite_transparent_for_display

            canvas = composite_transparent_for_display(canvas)
        config = self._adder.config
        exif_meta = self._read_exif_meta(config)
        text = build_label_text(config.format, config.text, self._preview_value(), exif_meta=exif_meta)
        try:
            original = self._adder.config
            if self._frame is not None:
                self._adder.config = preview_label_config(original, self._source_shape, canvas.shape)
            try:
                self._adder.exif_meta = exif_meta
                drawn = self._adder.add_label_to_image(canvas, self._index)
            finally:
                self._adder.config = original
            self.substituted_font = self._adder.last_substituted_font
            error, out_of_range = self._adder.last_error, self._adder.last_out_of_range
        except Exception:
            drawn, self.substituted_font, error, out_of_range = canvas, "", "draw_failed", False
        self._status = "error" if error else ("empty" if not text else ("out_of_range" if out_of_range else ""))
        image = _bgr_to_qimage(to_display_uint8(drawn))
        self._rendered = QPixmap.fromImage(image)
        if (bounds := self._adder.last_bounds) is not None:
            painter = QPainter(self._rendered)
            painter.setPen(QPen(QColor(FIXED["calibrationGuide"]), max(1, min(image.width(), image.height()) // 300), Qt.PenStyle.DashLine))
            x, y, tw, th = bounds
            painter.drawRect(x, y, tw, th)
            painter.drawEllipse(x - 3, y + th - 3, 6, 6)
            painter.end()
        self._show_rendered()

    def event(self, event):
        result = super().event(event)
        ratio_events = (
            getattr(QEvent.Type, "DevicePixelRatioChange", None),
            getattr(QEvent.Type, "ScreenChangeInternal", None),
        )
        if getattr(self, "_zoom_mode", None) == "actual" and event.type() in ratio_events and not self._closed:
            self._show_rendered()
        return result

    def resizeEvent(self, event):  # noqa: N802
        fit_view = self._fit_view_active()
        super().resizeEvent(event)
        if fit_view:
            self._clamp_fit_pan()
        self._show_rendered()
