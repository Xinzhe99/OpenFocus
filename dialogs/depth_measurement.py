"""Selection overlays, profile plot, and background jobs for depth measurements."""
import csv
import math
import os
import tempfile

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, QSize, Qt, QThread, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPainterPath, QPen, QPolygonF, QTransform
from PyQt6.QtWidgets import QLabel, QSizePolicy, QStyle, QWidget

from core.depth_measurement import DepthProfile
from locales.depth_measurement_i18n import measurement_text
from utils.file_modes import apply_destination_mode
from utils.layered_tiff import protect_sources
from utils.platform_utils import configure_native_worker_stack


class DepthMeasurementCanvas(QLabel):
    selection_changed = pyqtSignal(str, object)

    def __init__(self, text):
        super().__init__(text)
        self._shape = None
        self.clear_selection()

    def image_rect(self):
        pixmap = self.pixmap()
        if self._shape is None or pixmap is None or pixmap.isNull():
            return QRectF()
        area = self.contentsRect().adjusted(self.margin(), self.margin(), -self.margin(), -self.margin())
        return QRectF(QStyle.alignedRect(self.layoutDirection(), self.alignment(),
                                        pixmap.deviceIndependentSize().toSize(), area))

    def set_domain_shape(self, shape):
        self._shape = shape
        self.update()

    def has_selection(self):
        return self._mode is not None or bool(self._selections)

    def clear_selection(self):
        self._mode = None
        self._drag = None
        self._selections = []
        self.unsetCursor()
        self.update()

    def begin_selection(self, mode):
        self.clear_selection()
        self._mode = mode
        self.setCursor(Qt.CursorShape.CrossCursor)

    def _pixel(self, position, image):
        height, width = self._shape
        x = math.floor((position.x() - image.x()) * width / image.width())
        y = math.floor((position.y() - image.y()) * height / image.height())
        return max(0, min(width - 1, x)), max(0, min(height - 1, y))

    def mousePressEvent(self, event):
        if self._mode is not None and event.button() == Qt.MouseButton.LeftButton:
            image = self.image_rect()
            if not image.isEmpty() and image.contains(event.position()):
                point = self._pixel(event.position(), image)
                self._drag = (point, point)
                self.update()
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._drag is not None:
            image = self.image_rect()
            if not image.isEmpty():
                self._drag = (self._drag[0], self._pixel(event.position(), image))
                self.update()
            event.accept()
            return
        super().mouseMoveEvent(event)

    @staticmethod
    def _rectangle(start, end):
        x, y = start
        ex, ey = end
        return min(x, ex), min(y, ey), abs(ex - x) + 1, abs(ey - y) + 1

    def mouseReleaseEvent(self, event):
        if self._drag is not None and event.button() == Qt.MouseButton.LeftButton:
            start, _ = self._drag
            self._drag = None
            image = self.image_rect()
            if not image.isEmpty():
                end = self._pixel(event.position(), image)
                mode = self._mode
                if mode == 'profile' and start != end:
                    self._selections.append((mode, (start, end)))
                    self._mode = None
                    self.unsetCursor()
                    self.selection_changed.emit(mode, (start, end))
                elif mode == 'step':
                    self._selections.append((mode, self._rectangle(start, end)))
                    if len(self._selections) == 2:
                        self._mode = None
                        self.unsetCursor()
                    self.selection_changed.emit(mode, tuple(value for _, value in self._selections))
            self.update()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def paintEvent(self, event):
        super().paintEvent(event)
        if not self._selections and self._drag is None:
            return
        image = self.image_rect()
        if image.isEmpty():
            return
        from ui.styles import tokens, widget_theme

        colors = tokens(widget_theme(self))
        height, width = self._shape
        sx, sy = image.width() / width, image.height() / height
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setClipRect(image)
        selections = self._selections.copy()
        if self._drag is not None:
            shape = self._drag if self._mode == 'profile' else self._rectangle(*self._drag)
            selections.append((self._mode, shape))
        for i, (kind, shape) in enumerate(selections):
            pen_style = Qt.PenStyle.SolidLine if i == 0 else Qt.PenStyle.DashLine
            painter.setPen(QPen(QColor(colors['inspectionCanvas']), 4, pen_style))
            if kind == 'profile':
                first, last = (QPointF(image.x() + (x + 0.5) * sx, image.y() + (y + 0.5) * sy)
                               for x, y in shape)
                painter.drawLine(first, last)
                painter.setPen(QPen(QColor(colors['accent']), 2))
                painter.drawLine(first, last)
            else:
                x, y, w, h = shape
                rect = QRectF(image.x() + x * sx, image.y() + y * sy, w * sx, h * sy)
                painter.drawRect(rect)
                painter.setPen(QPen(QColor(colors['accent']), 2, pen_style))
                painter.drawRect(rect)
                badge = QRectF(rect.x(), rect.y(), 18, 18)
                painter.fillRect(badge, QColor(colors['accent']))
                painter.setPen(QColor(colors['textOnAccent']))
                painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, 'AB'[i])
        painter.end()


class DepthProfilePlot(QWidget):
    def __init__(self):
        super().__init__()
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.setMinimumHeight(155)
        self.setAccessibleName(measurement_text('height_axis'))
        self.set_profile(None)

    def sizeHint(self):
        return QSize(420, 168)

    def set_profile(self, profile):
        self._path = QPainterPath()
        self._points = QPolygonF()
        self._range = None
        if profile is not None:
            self._distance = profile.distance_um[-1]
            self._build_path(profile)
        self.setVisible(profile is not None)
        self.update()

    def _build_path(self, profile):
        valid = np.isfinite(profile.height_um)
        heights = profile.height_um[valid]
        if not heights.size:
            return
        low, high = float(heights.min()), float(heights.max())
        if low == high:
            margin = max(0.5, abs(low) * 1e-6)
            low, high = low - margin, high + margin
        self._range = low, high
        xs = profile.distance_um[valid] / self._distance
        ys = (high - heights) / (high - low)
        indices = np.flatnonzero(valid)
        split = np.flatnonzero(np.diff(indices) != 1) + 1
        for x, y in zip(np.split(xs, split), np.split(ys, split)):
            if len(x) == 1:
                self._points.append(QPointF(x[0], y[0]))
            else:
                self._path.moveTo(x[0], y[0])
                for px, py in zip(x[1:], y[1:]):
                    self._path.lineTo(px, py)

    def paintEvent(self, event):
        from ui.styles import tokens, widget_theme

        colors = tokens(widget_theme(self))
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(colors['surfaceSunken']))
        painter.setPen(QColor(colors['text']))
        metrics = painter.fontMetrics()
        line = metrics.height()
        painter.drawText(QRectF(8, 4, self.width() - 16, line),
                         Qt.AlignmentFlag.AlignLeft, measurement_text('height_axis'))
        painter.drawText(QRectF(8, self.height() - line - 4, self.width() - 16, line),
                         Qt.AlignmentFlag.AlignHCenter, measurement_text('distance_axis'))
        if self._range is None:
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, measurement_text('profile_missing'))
            painter.end()
            return
        low, high = self._range
        heights = [f'{value:.6g}' for value in (high, low + (high - low) / 2, low)]
        dists = [f'{value:.6g}' for value in (0, self._distance / 2, self._distance)]
        left = 16 + max(map(metrics.horizontalAdvance, heights))
        right = self.width() - metrics.horizontalAdvance(dists[-1]) / 2 - 8
        top, bottom = line + 12, self.height() - line * 2 - 9
        if right > left and bottom > top:
            for i, label in enumerate(heights):
                y = top + (bottom - top) * i / 2
                painter.setPen(QColor(colors['border']))
                painter.drawLine(QPointF(left, y), QPointF(right, y))
                painter.setPen(QColor(colors['textMuted']))
                painter.drawText(QRectF(4, y - line / 2, left - 10, line),
                                 Qt.AlignmentFlag.AlignRight, label)
            painter.setPen(QColor(colors['border']))
            painter.drawLine(QPointF(left, top), QPointF(left, bottom))
            painter.setPen(QColor(colors['textMuted']))
            for i, label in enumerate(dists):
                x = left + (right - left) * i / 2
                width = metrics.horizontalAdvance(label)
                painter.drawText(QRectF(x - width / 2, bottom + 3, width, line),
                                 Qt.AlignmentFlag.AlignCenter, label)
            transform = QTransform().translate(left, top).scale(right - left, bottom - top)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(QPen(QColor(colors['accent']), 2))
            painter.drawPath(transform.map(self._path))
            painter.drawPoints(transform.map(self._points))
        painter.end()


class DepthMeasurementWorker(QThread):
    def __init__(self, job, parent):
        super().__init__(parent)
        configure_native_worker_stack(self)
        self._job = job
        self.result = None
        self.error = None

    def cancel(self):
        self.requestInterruption()

    def run(self):
        try:
            self.result = self._job(should_cancel=self.isInterruptionRequested)
        except InterruptedError as exc:
            if not self.isInterruptionRequested():
                self.error = str(exc)
        except Exception as exc:
            self.error = str(exc)
        finally:
            self._job = None


def write_measurement_csv(path, result, source_paths, *, should_cancel):
    """Write numeric CSV with working-image pixel coordinates and µm values."""
    def checkpoint():
        if should_cancel():
            raise InterruptedError('cancelled')

    checkpoint()
    protect_sources((path,), source_paths)
    fd, temporary = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(path)), suffix='.tmp')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='') as stream:
            writer = csv.writer(stream)
            if isinstance(result, DepthProfile):
                writer.writerow(('distance_um', 'height_um', 'valid', 'x_px', 'y_px'))
                for i, (distance, height, x, y) in enumerate(zip(
                        result.distance_um, result.height_um, result.x_px, result.y_px)):
                    if i % 512 == 0:
                        checkpoint()
                    valid = math.isfinite(height)
                    writer.writerow((distance, height if valid else '', int(valid), x, y))
            else:
                writer.writerow(('region', 'x_px', 'y_px', 'width_px', 'height_px', 'valid_count',
                                 'pixel_count', 'valid_fraction', 'mean_um', 'stddev_um',
                                 'min_um', 'max_um', 'step_b_minus_a_um'))
                for name, region in (('A', result.a), ('B', result.b)):
                    writer.writerow((name, *region.rect, region.valid_count, region.sample_count,
                                     region.valid_count / region.sample_count, region.mean_um,
                                     region.stddev_um, region.min_um, region.max_um, ''))
                writer.writerow(('step', *([''] * 11), result.difference_um))
            stream.flush()
            os.fsync(stream.fileno())
        apply_destination_mode(temporary, path)
        protect_sources((path,), source_paths)
        checkpoint()
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise
    return path
