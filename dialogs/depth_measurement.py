"""Selection overlays, profile plot, and background jobs for depth measurements."""
import csv
import math
import os
import tempfile

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, QSignalBlocker, QSize, Qt, QThread, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPainterPath, QPen, QPolygonF, QTransform
from PyQt6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QSizePolicy, QStyle, QWidget

from core.depth_measurement import DepthProfile
from locales.depth_measurement_i18n import measurement_text
from ui.context_help import register_help_target
from utils.file_modes import apply_destination_mode
from utils.layered_tiff import protect_sources
from utils.platform_utils import configure_native_worker_stack
from widgets.flow_layout import FlowPanel
from widgets.stepper import StepperSpinBox


class DepthMeasurementCanvas(QLabel):
    selection_changed = pyqtSignal(str, object)
    coordinates_changed = pyqtSignal(int, object)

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
        return self._mode is not None

    def has_reference_region(self):
        return self._mode == 'step' and bool(self._selections)

    def _selecting(self):
        return self._mode is not None and len(self._selections) < (1 if self._mode == 'profile' else 2)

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
        if self._selecting() and event.button() == Qt.MouseButton.LeftButton:
            image = self.image_rect()
            if not image.isEmpty() and image.contains(event.position()):
                point = self._pixel(event.position(), image)
                self._drag = (point, point)
                self.coordinates_changed.emit(len(self._selections), self._drag)
                self.update()
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._drag is not None:
            image = self.image_rect()
            if not image.isEmpty():
                self._drag = (self._drag[0], self._pixel(event.position(), image))
                self.coordinates_changed.emit(len(self._selections), self._drag)
                self.update()
            event.accept()
            return
        super().mouseMoveEvent(event)

    @staticmethod
    def _rectangle(start, end):
        x, y = start
        ex, ey = end
        return min(x, ex), min(y, ey), abs(ex - x) + 1, abs(ey - y) + 1

    def set_selection(self, index, start, end):
        if self._mode is None or self._shape is None or index > len(self._selections):
            return
        height, width = self._shape
        points = tuple((max(0, min(width - 1, x)), max(0, min(height - 1, y)))
                       for x, y in (start, end))
        self.coordinates_changed.emit(index, points)
        if self._mode == 'profile' and points[0] == points[1]:
            return
        self._selections[index:index + 1] = [points]
        if not self._selecting():
            self.unsetCursor()
        self.update()
        selection = (points if self._mode == 'profile' else
                     tuple(self._rectangle(*corners) for corners in self._selections))
        self.selection_changed.emit(self._mode, selection)

    def mouseReleaseEvent(self, event):
        if self._drag is not None and event.button() == Qt.MouseButton.LeftButton:
            start, _ = self._drag
            self._drag = None
            image = self.image_rect()
            if not image.isEmpty():
                self.set_selection(len(self._selections), start, self._pixel(event.position(), image))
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
            selections.append(self._drag)
        for i, points in enumerate(selections):
            pen_style = Qt.PenStyle.SolidLine if i == 0 else Qt.PenStyle.DashLine
            painter.setPen(QPen(QColor(colors['inspectionCanvas']), 4, pen_style))
            if self._mode == 'profile':
                first, last = (QPointF(image.x() + (x + 0.5) * sx, image.y() + (y + 0.5) * sy)
                               for x, y in points)
                painter.drawLine(first, last)
                painter.setPen(QPen(QColor(colors['accent']), 2))
                painter.drawLine(first, last)
            else:
                x, y, w, h = self._rectangle(*points)
                rect = QRectF(image.x() + x * sx, image.y() + y * sy, w * sx, h * sy)
                painter.drawRect(rect)
                painter.setPen(QPen(QColor(colors['accent']), 2, pen_style))
                painter.drawRect(rect)
                badge = QRectF(rect.x(), rect.y(), 18, 18)
                painter.fillRect(badge, QColor(colors['accent']))
                painter.setPen(QColor(colors['textOnAccent']))
                painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, 'AB'[i])
        painter.end()


class DepthMeasurementCoordinates(FlowPanel):
    applied = pyqtSignal(int, object, object)

    def __init__(self, index):
        super().__init__(h_spacing=6, v_spacing=4)
        self._index = index
        self._profile = False
        self._region = QLabel('AB'[index])
        self.add(self._region)
        self._fields = []
        tip = measurement_text('coordinate_tip')
        for axis in ('X1', 'Y1', 'X2', 'Y2'):
            label = QLabel(axis)
            field = StepperSpinBox()
            field.setProperty('compactSpin', True)
            field.setToolTip(tip)
            field.valueChanged.connect(self._update_apply)
            register_help_target(field, 'widget_tip')
            label.setBuddy(field)
            self._fields.append((axis, field))
            control = QWidget()
            row = QHBoxLayout(control)
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(4)
            row.addWidget(label)
            row.addWidget(field)
            self.add(control)
        self._apply = QPushButton(measurement_text('use_coordinates'))
        self._apply.setObjectName('secondaryButton')
        self._apply.setAutoDefault(False)
        self._apply.setToolTip(tip)
        self._apply.clicked.connect(self._submit)
        register_help_target(self._apply, 'widget_tip')
        self.add(self._apply)
        self.hide()

    def begin(self, mode, shape):
        self._profile = mode == 'profile'
        self._region.setVisible(not self._profile)
        height, width = shape
        for (axis, field), maximum in zip(self._fields, (width - 1, height - 1) * 2):
            with QSignalBlocker(field):
                field.setMaximum(maximum)
                field.setValue(0)
            field.setAccessibleName(axis if self._profile else f'{self._region.text()} {axis}')
        self._update_apply()

    def set_points(self, points):
        (x1, y1), (x2, y2) = points
        for (_, field), value in zip(self._fields, (x1, y1, x2, y2)):
            with QSignalBlocker(field):
                field.setValue(value)
        self._update_apply()

    def _points(self):
        x1, y1, x2, y2 = (int(field.value()) for _, field in self._fields)
        return (x1, y1), (x2, y2)

    def _update_apply(self):
        start, end = self._points()
        self._apply.setEnabled(not self._profile or start != end)

    def _submit(self):
        self.applied.emit(self._index, *self._points())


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
