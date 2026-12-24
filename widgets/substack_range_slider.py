"""Reusable dual-handle substack range slider shared by Live Preview and Batch Frame Range."""
from __future__ import annotations

from typing import Optional

from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QMouseEvent, QPainter, QPen
from PyQt6.QtWidgets import QSizePolicy, QWidget

from utils.design_tokens import palette


class SubstackRangeSlider(QWidget):
    """Crisp dual-handle range slider aligned with histogram / sharpness curve widgets."""

    rangeChanged = pyqtSignal(int, int)
    handleMoved = pyqtSignal(str, int)
    dragStarted = pyqtSignal()
    dragFinished = pyqtSignal()
    _PAD_X, _HANDLE_R = 10, 7

    def __init__(self, parent: Optional[QWidget] = None, *, theme: str = "light"):
        super().__init__(parent)
        self._theme, self._active_handle, self._hover_handle = theme, None, None
        self._minimum, self._maximum, self._start, self._end, self._min_span = 0, 1, 0, 1, 1
        self.setFixedHeight(26)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def set_theme(self, theme: str) -> None:
        self._theme = theme
        self.update()

    def set_bounds(self, minimum: int, maximum: int, *, min_span: int = 1) -> None:
        self._minimum, self._maximum = int(minimum), max(int(minimum), int(maximum))
        self._min_span = min(max(0, int(min_span)), self._maximum - self._minimum)
        self._start = max(self._minimum, min(self._start, self._maximum - self._min_span))
        self._end = max(self._start + self._min_span, min(self._end, self._maximum))
        self.update()

    def set_range(self, start: int, end: int, *, emit: bool = False) -> None:
        s = max(self._minimum, min(int(start), self._maximum - self._min_span))
        e = max(s + self._min_span, min(int(end), self._maximum))
        if s == self._start and e == self._end:
            return
        self._start, self._end = s, e
        self.update()
        if emit:
            self.rangeChanged.emit(self._start, self._end)

    def start_value(self) -> int:
        return self._start

    def end_value(self) -> int:
        return self._end

    def range_values(self) -> tuple[int, int]:
        return (self._start, self._end)

    def active_handle(self) -> Optional[str]:
        return self._active_handle

    def _track_left(self) -> float:
        return float(self._PAD_X)

    def _track_width(self) -> float:
        return max(1.0, float(self.width() - 2 * self._PAD_X))

    def _x_for_val(self, val: int) -> float:
        return self._track_left() + ((val - self._minimum) / max(1, self._maximum - self._minimum)) * self._track_width()

    def _val_for_x(self, x: float) -> int:
        if (span := self._maximum - self._minimum) <= 0:
            return self._minimum
        return max(self._minimum, min(self._maximum, int(round(self._minimum + ((x - self._track_left()) / self._track_width()) * span))))

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self.isEnabled():
            x = event.position().x()
            self._active_handle = "start" if abs(x - self._x_for_val(self._start)) <= abs(x - self._x_for_val(self._end)) else "end"
            self.dragStarted.emit()
            self._drag_to(x)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        x = event.position().x()
        if self._active_handle is not None:
            self._drag_to(x)
            event.accept()
            return
        hover = "start" if abs(x - self._x_for_val(self._start)) <= self._HANDLE_R + 4 else ("end" if abs(x - self._x_for_val(self._end)) <= self._HANDLE_R + 4 else None)
        if hover != self._hover_handle:
            self._hover_handle = hover
            self.setCursor(Qt.CursorShape.SizeHorCursor if hover else Qt.CursorShape.PointingHandCursor)
            self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self._active_handle is not None:
            self._active_handle = None
            self.update()
            self.dragFinished.emit()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def _drag_to(self, x: float) -> None:
        val = self._val_for_x(x)
        if self._active_handle == "start":
            new_val = max(self._minimum, min(val, self._end - self._min_span))
            changed = new_val != self._start
            self._start = new_val
            moved_val = self._start
        elif self._active_handle == "end":
            new_val = min(self._maximum, max(val, self._start + self._min_span))
            changed = new_val != self._end
            self._end = new_val
            moved_val = self._end
        else:
            return
        self.update()
        if changed:
            self.rangeChanged.emit(self._start, self._end)
        self.handleMoved.emit(self._active_handle, moved_val)

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter, t, cy = QPainter(self), palette(self._theme), self.height() * 0.5
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        left, right, xs, xe = self._track_left(), self._track_left() + self._track_width(), self._x_for_val(self._start), self._x_for_val(self._end)
        painter.setPen(Qt.PenStyle.NoPen)
        for col, rx, rw in ((t["surfaceActive"], left, right - left), (t["accent"] if self.isEnabled() else t["borderStrong"], xs, max(2.0, xe - xs))):
            painter.setBrush(QColor(col))
            painter.drawRoundedRect(QRectF(rx, cy - 2.0, rw, 4.0), 2.0, 2.0)
        for name, hx in (("start", xs), ("end", xe)):
            is_act, is_hov = self._active_handle == name, self._hover_handle == name
            r = self._HANDLE_R + (1.0 if is_act else 0.0)
            painter.setBrush(QColor(t["accentSoft"] if is_act else t["surface"]))
            painter.setPen(QPen(QColor(t["accent"] if (is_act or is_hov) else t["borderStrong"]), 1.8 if (is_act or is_hov) else 1.2))
            painter.drawEllipse(QPointF(hx, cy), r, r)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(t["accent"] if self.isEnabled() else t["textFaint"]))
            painter.drawEllipse(QPointF(hx, cy), 2.2, 2.2)
