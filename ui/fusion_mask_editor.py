"""Paint per-frame fusion exclusions in the source canvas."""

from __future__ import annotations

from dataclasses import dataclass, field

from PyQt6.QtCore import QEvent, QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QPainter, QPen
from PyQt6.QtWidgets import (
    QButtonGroup, QHBoxLayout, QLabel, QPushButton, QSpinBox, QVBoxLayout, QWidget,
)

from locales import trans
from ui.context_help import register_help_target
from utils.design_tokens import SPACE, palette
from widgets.magnifier_label import _is_touchpad_gesture


_BLUE = QColor(palette("light")["accent"])
_MASK_OPACITY = 0.34
_Point = tuple[float, float]
_Brush = tuple[bool, float, float]


@dataclass
class _Drag:
    brush: _Brush
    runs: list[list[_Point]] = field(default_factory=list)
    inside: bool = False


class FusionMaskEditor(QWidget):
    """Edit the selected frame while the owner manages history and persistence."""

    strokesChanged = pyqtSignal(object, object)
    undoRequested = pyqtSignal()
    redoRequested = pyqtSignal()

    def __init__(self, canvas, parent=None):
        super().__init__(parent)
        self.setObjectName("panelControlBar")
        self._canvas = canvas
        self._active = False
        self._has_pixmap = canvas.view_zoom_state()[3]
        self._frame_id = None
        self._shape = None
        self._strokes = ()
        self._can_undo = False
        self._can_redo = False
        self._drag: _Drag | None = None
        self._hover: QPointF | None = None
        self._wheel_delta = 0
        self._overlay: QImage | None = None
        self._overlay_key = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(SPACE["md"], SPACE["xs"], SPACE["md"], SPACE["xs"])
        layout.setSpacing(SPACE["xs"])
        mode_row = QHBoxLayout()
        history_row = QHBoxLayout()
        mode_row.setSpacing(SPACE["xs"])
        history_row.setSpacing(SPACE["xs"])
        layout.addLayout(mode_row)
        layout.addLayout(history_row)

        modes = QButtonGroup(self)
        self._buttons = {}
        for action, row, style in (
            ("paint", mode_row, "panelToggle"),
            ("erase", mode_row, "panelToggle"),
            ("undo", history_row, "secondaryButton"),
            ("redo", history_row, "secondaryButton"),
            ("clear", history_row, "secondaryButton"),
        ):
            button = QPushButton(self)
            button.setObjectName(style)
            button.setProperty("controlId", f"fusion_mask_{action}")
            if row is mode_row:
                button.setCheckable(True)
                modes.addButton(button)
            row.addWidget(button)
            self._buttons[action] = button
            register_help_target(button, "fusion_mask")
        self._buttons["paint"].setChecked(True)
        self._buttons["undo"].clicked.connect(self.undoRequested)
        self._buttons["redo"].clicked.connect(self.redoRequested)
        self._buttons["clear"].clicked.connect(self._clear)

        self._brush_label = QLabel(self)
        self._brush_size = QSpinBox(self)
        self._brush_size.setProperty("controlId", "fusion_mask_brush_size")
        self._brush_size.setRange(6, 256)
        self._brush_size.setValue(40)
        self._brush_size.setSingleStep(4)
        self._brush_size.setKeyboardTracking(False)
        self._brush_size.valueChanged.connect(lambda _value: self._canvas.update())
        self._brush_label.setBuddy(self._brush_size)
        mode_row.addWidget(self._brush_label)
        mode_row.addWidget(self._brush_size)
        mode_row.addStretch()
        history_row.addStretch()
        register_help_target(self, "fusion_mask")
        register_help_target(self._brush_size, "fusion_mask")

        canvas.installEventFilter(self)
        canvas.displayPixmapChanged.connect(self._display_changed)
        canvas.viewStateChanged.connect(self._view_changed)
        self.retranslate()
        self._update_controls()
        self.hide()

    def retranslate(self):
        self.setAccessibleName(trans.t("fusion_mask_tool"))
        for action, button in self._buttons.items():
            key = f"fusion_mask_{action}"
            label = trans.t(key)
            hint = trans.t(f"{key}_hint")
            button.setText(label)
            button.setAccessibleName(label)
            button.setToolTip(hint)
            button.setAccessibleDescription(hint)
        label = trans.t("fusion_mask_brush_size")
        hint = trans.t("fusion_mask_brush_size_hint")
        self._brush_label.setText(label)
        self._brush_size.setAccessibleName(label)
        self._brush_size.setAccessibleDescription(hint)
        self._brush_size.setToolTip(hint)
        self._brush_size.setSuffix(trans.t("fusion_mask_brush_pixels"))

    def set_frame(self, frame_id, shape, strokes):
        """Select a frame with source shape (height, width) and immutable strokes."""
        if (frame_id, shape, strokes) == (self._frame_id, self._shape, self._strokes):
            return
        if frame_id != self._frame_id:
            self._can_undo = self._can_redo = False
        self._frame_id, self._shape, self._strokes = frame_id, shape, strokes
        self._drag = None
        self._overlay_key = None
        self._update_controls()
        self._canvas.update()

    def set_active(self, active: bool):
        if active == self._active:
            return
        self._active = active
        self.setVisible(active)
        self._wheel_delta = 0
        if not active:
            self._drag = None
            self._hover = None
            self._overlay = None
            self._overlay_key = None
        self._update_controls()
        self._canvas.update()

    def set_undo_state(self, can_undo: bool, can_redo: bool):
        self._can_undo, self._can_redo = can_undo, can_redo
        self._update_controls()

    def _ready(self):
        return (self._active and self._has_pixmap and self._frame_id is not None
                and self._shape is not None and min(self._shape) > 0)

    def _update_controls(self):
        ready = self._ready()
        self.setEnabled(ready)
        self._buttons["undo"].setEnabled(ready and self._can_undo)
        self._buttons["redo"].setEnabled(ready and self._can_redo)
        self._buttons["clear"].setEnabled(ready and bool(self._strokes))
        if not ready:
            self._set_hover(None)

    def _display_changed(self, has_pixmap):
        self._has_pixmap = has_pixmap
        self._cancel_drag()
        self._update_controls()

    def _view_changed(self):
        if self._hover is not None and self._normalized_point(self._hover, self._image_rect()) is None:
            self._set_hover(None)

    def _clear(self):
        if self._ready() and self._strokes:
            self._drag = None
            self._overlay_key = None
            self._commit(())
            self._canvas.update()

    def _commit(self, strokes):
        self._strokes = strokes
        self._update_controls()
        self.strokesChanged.emit(self._frame_id, strokes)

    def _cancel_drag(self):
        if self._drag is not None:
            self._drag = None
            self._overlay_key = None
            self._canvas.update()

    def _image_rect(self):
        _, x, y = self._canvas._get_layout_params()
        return QRectF(x, y, *self._canvas._display_size())

    def _normalized_point(self, pos, image_rect):
        if (image_rect.isEmpty() or not 0 <= pos.x() < self._canvas.width()
                or not 0 <= pos.y() < self._canvas.height()):
            return None
        x = (pos.x() - image_rect.left()) / image_rect.width()
        y = (pos.y() - image_rect.top()) / image_rect.height()
        return (x, y) if 0.0 <= x < 1.0 and 0.0 <= y < 1.0 else None

    def _uses_canvas_gesture(self):
        canvas = self._canvas
        return (canvas._space_pressed or canvas._is_panning or canvas._magnifier_active
                or canvas.align_roi_mode or canvas.roi_mode)

    def _brush_rect(self, pos, image_rect):
        if self._drag is None:
            rx = ry = self._brush_size.value() / 2.0
        else:
            _, rx, ry = self._drag.brush
            rx *= image_rect.width()
            ry *= image_rect.height()
        return QRectF(pos.x() - rx, pos.y() - ry, 2.0 * rx, 2.0 * ry)

    def _set_hover(self, pos, image_rect=None):
        canvas = self._canvas
        if self._hover != pos:
            if image_rect is None:
                image_rect = self._image_rect()
            dirty = QRectF()
            if self._hover is not None:
                dirty = self._brush_rect(self._hover, image_rect)
            if pos is not None:
                dirty = dirty.united(self._brush_rect(pos, image_rect))
            self._hover = pos
            self._repaint_rect(dirty)
        if pos is None:
            if canvas.cursor().shape() == Qt.CursorShape.BlankCursor:
                canvas._update_cursor()
        elif canvas.cursor().shape() != Qt.CursorShape.BlankCursor:
            canvas.setCursor(Qt.CursorShape.BlankCursor)

    def _repaint_rect(self, rect):
        if not rect.isEmpty():
            self._canvas.update(rect.adjusted(-3, -3, 3, 3).toAlignedRect())

    def _resize_brush(self, delta):
        # Accumulate partial wheel steps so small deltas work even at minimum size.
        self._wheel_delta += delta
        steps = int(self._wheel_delta / 120)
        self._wheel_delta -= 120 * steps
        if steps:
            steps = max(-32, min(32, steps))
            self._brush_size.setValue(round(self._brush_size.value() * 1.15 ** steps))

    def eventFilter(self, obj, event):
        if obj is not self._canvas or not self._active:
            return False
        kind = event.type()
        if kind in (QEvent.Type.Hide, QEvent.Type.UngrabMouse, QEvent.Type.WindowDeactivate):
            self._cancel_drag()
            self._set_hover(None)
            return False
        if kind == QEvent.Type.CursorChange:
            # MagnifierLabel changes the pointer when Main's Space shortcut runs.
            if self._hover is not None and self._uses_canvas_gesture():
                self._cancel_drag()
                self._set_hover(None)
            return False
        if kind == QEvent.Type.Leave:
            if self._drag is not None:
                self._drag.inside = False
            self._set_hover(None)
            return False
        if not self._ready():
            return False
        if kind == QEvent.Type.Wheel:
            if (self._uses_canvas_gesture() or _is_touchpad_gesture(event)
                    or event.modifiers() & Qt.KeyboardModifier.ControlModifier):
                return False
            delta = event.angleDelta().y() or event.pixelDelta().y() * 4
            if not delta:
                return False
            self._resize_brush(delta)
            return True
        if kind not in (QEvent.Type.Enter, QEvent.Type.MouseMove, QEvent.Type.MouseButtonPress,
                        QEvent.Type.MouseButtonDblClick, QEvent.Type.MouseButtonRelease):
            return False
        if self._uses_canvas_gesture():
            self._cancel_drag()
            self._set_hover(None)
            return False

        image_rect = self._image_rect()
        pos = event.position()
        point = self._normalized_point(pos, image_rect)
        self._set_hover(pos if point is not None else None, image_rect)
        if kind in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonDblClick):
            if event.button() != Qt.MouseButton.LeftButton:
                self._cancel_drag()
                self._set_hover(None, image_rect)
                return False
            self._canvas.setFocus(Qt.FocusReason.MouseFocusReason)
            if point is not None:
                radius = self._brush_size.value() / 2.0
                brush = (self._buttons["erase"].isChecked(), radius / image_rect.width(),
                         radius / image_rect.height())
                self._drag = _Drag(brush)
                self._add_point(point, image_rect)
            return True
        if self._drag is None:
            return False
        if kind == QEvent.Type.MouseMove:
            if not event.buttons() & Qt.MouseButton.LeftButton:
                self._cancel_drag()
                return False
            self._add_point(point, image_rect)
            return True
        if kind == QEvent.Type.MouseButtonRelease and event.button() == Qt.MouseButton.LeftButton:
            self._add_point(point, image_rect)
            drag = self._drag
            self._drag = None
            self._commit(self._strokes + tuple((*drag.brush, tuple(run)) for run in drag.runs))
            if self._hover is not None:
                self._canvas.update()
            return True
        return False

    def _add_point(self, point, image_rect):
        drag = self._drag
        # Reentry starts another run so the stroke cannot bridge an off-image drag.
        if point is None:
            drag.inside = False
            return
        previous = drag.runs[-1][-1] if drag.inside else None
        if point == previous:
            return
        if previous is None:
            drag.runs.append([point])
            drag.inside = True
        else:
            drag.runs[-1].append(point)

        if self._overlay_key == self._geometry_key(image_rect):
            painter = self._buffer_painter(image_rect)
            if previous is None:
                self._draw_run(painter, image_rect, drag.brush, (point,))
            else:
                self._draw_run(painter, image_rect, drag.brush, (previous, point), continuation=True)
            painter.end()
        x = image_rect.x() + point[0] * image_rect.width()
        y = image_rect.y() + point[1] * image_rect.height()
        dirty = self._brush_rect(QPointF(x, y), image_rect)
        if previous is not None:
            x = image_rect.x() + previous[0] * image_rect.width()
            y = image_rect.y() + previous[1] * image_rect.height()
            dirty = dirty.united(self._brush_rect(QPointF(x, y), image_rect))
        self._repaint_rect(dirty)

    def _geometry_key(self, image_rect):
        return image_rect, self._canvas.size(), self._canvas.devicePixelRatioF()

    def _buffer_painter(self, image_rect):
        painter = QPainter(self._overlay)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setClipRect(image_rect)
        return painter

    @staticmethod
    def _draw_run(painter, image_rect, brush, points, *, continuation=False):
        erase, rx, ry = brush
        painter.save()
        # A unit circle becomes the stroke's ellipse under this transform,
        # including the round cap of each line segment.
        painter.translate(image_rect.topLeft())
        painter.scale(rx * image_rect.width(), ry * image_rect.height())
        if erase:
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_DestinationOut)
        points_iter = iter(points)
        x, y = next(points_iter)
        last = QPointF(x / rx, y / ry)
        if not continuation:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(_BLUE)
            painter.drawEllipse(last, 1.0, 1.0)
        if len(points) > 1:
            pen = QPen(_BLUE, 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
            painter.setPen(pen)
            for x, y in points_iter:
                current = QPointF(x / rx, y / ry)
                painter.drawLine(last, current)
                last = current
        painter.restore()

    def _rebuild_overlay(self, key):
        image_rect, size, dpr = key
        width = max(1, round(size.width() * dpr))
        height = max(1, round(size.height() * dpr))
        if (self._overlay is None or self._overlay.width() != width or self._overlay.height() != height
                or self._overlay.devicePixelRatio() != dpr):
            self._overlay = QImage(width, height, QImage.Format.Format_ARGB32_Premultiplied)
            self._overlay.setDevicePixelRatio(dpr)
        self._overlay.fill(Qt.GlobalColor.transparent)
        painter = self._buffer_painter(image_rect)
        for erase, rx, ry, points in self._strokes:
            self._draw_run(painter, image_rect, (erase, rx, ry), points)
        if self._drag is not None:
            for run in self._drag.runs:
                self._draw_run(painter, image_rect, self._drag.brush, run)
        painter.end()
        self._overlay_key = key

    def paint_overlay(self, painter):
        """Draw the source mask and brush preview in canvas coordinates."""
        if not self._ready():
            return
        image_rect = self._image_rect()
        if image_rect.isEmpty():
            return
        painter.save()
        if self._strokes or self._drag is not None:
            key = self._geometry_key(image_rect)
            if key != self._overlay_key:
                self._rebuild_overlay(key)
            painter.setOpacity(painter.opacity() * _MASK_OPACITY)
            painter.drawImage(QPointF(), self._overlay)
        painter.restore()
        if (self._hover is not None and not self._uses_canvas_gesture()
                and self._normalized_point(self._hover, image_rect) is not None):
            painter.save()
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            rect = self._brush_rect(self._hover, image_rect)
            painter.setPen(QPen(QColor(0, 0, 0, 185), 2.6))
            painter.drawEllipse(rect)
            painter.setPen(QPen(QColor(255, 255, 255, 235), 1.1))
            painter.drawEllipse(rect)
            painter.restore()
