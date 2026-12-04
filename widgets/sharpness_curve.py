"""Sharpness curve widget: per-frame focus quality drawn above the source slider.

Displays a normalized Laplacian-variance curve over the frame stack so users
can spot out-of-focus or duplicated frames at a glance and jump to them.
"""
from bisect import bisect_left
from typing import List

from PyQt6.QtCore import QPointF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPen, QPolygonF
from PyQt6.QtWidgets import QWidget

OUTLIER_RATIO = 0.35  # frames below this fraction of the max are flagged


class SharpnessCurveWidget(QWidget):
    frame_clicked = pyqtSignal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._values: List[float] = []
        self._rows: List[int] = []
        self._current = -1
        self.setMinimumHeight(34)
        self.setMaximumHeight(44)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMouseTracking(True)
        self.setToolTip("")
        self._tooltip_base = ""

    def set_tooltip_base(self, text: str) -> None:
        self._tooltip_base = text
        self.setToolTip(text)

    def set_data(self, values: List[float], *, rows: List[int] | None = None) -> None:
        self._values = [max(0.0, float(v)) for v in values]
        self._rows = list(range(len(values))) if rows is None else rows
        self.setToolTip(self._tooltip_base)
        self.setVisible(len(self._values) >= 2)
        self.update()

    def set_current(self, index: int) -> None:
        pos = bisect_left(self._rows, index)
        self._current = pos if pos < len(self._rows) and self._rows[pos] == index else -1
        self.update()

    def clear(self) -> None:
        self._values = []
        self._rows = []
        self._current = -1
        self.setToolTip(self._tooltip_base)
        self.setVisible(False)
        self.update()

    def _index_from_x(self, x: float) -> int:
        n = len(self._values)
        return max(0, min(n - 1, round((x - 1) / max(1, self.width() - 2) * (n - 1))))

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and len(self._values) >= 2:
            self.frame_clicked.emit(self._rows[self._index_from_x(event.position().x())])
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        n = len(self._values)
        if n:
            row = self._rows[self._index_from_x(event.position().x())]
            extra = f" — #{row + 1}" if self._tooltip_base else f"#{row + 1}"
            self.setToolTip(self._tooltip_base + extra)
        super().mouseMoveEvent(event)

    def _theme_colors(self):
        """Read paint colors from the applied theme, independent of the OS."""
        from ui.styles import tokens

        t = tokens()
        return (QColor(t['curveLine']), QColor(t['controlBorder']),
                QColor(t['accent']), QColor(t['danger']))

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = self.width(), self.height()

        line, axis, text, alert = self._theme_colors()

        painter.setPen(QPen(axis, 1))
        painter.drawLine(QPointF(0, h - 4), QPointF(w, h - 4))

        n = len(self._values)
        if n < 2:
            return
        vmax = max(self._values) or 1.0

        flagged = []
        poly = QPolygonF()
        for i, v in enumerate(self._values):
            x = i / (n - 1) * (w - 2) + 1
            y = (h - 8) * (1.0 - v / vmax) + 4
            poly.append(QPointF(x, y))
            if v < vmax * OUTLIER_RATIO:
                flagged.append((x, y))

        painter.setPen(QPen(line, 1.6))
        painter.drawPolyline(poly)

        if flagged and n >= 4:
            painter.setPen(QPen(alert, 1))
            painter.setBrush(alert)
            for x, y in flagged:
                painter.drawEllipse(QPointF(x, y), 2.6, 2.6)
            painter.setBrush(Qt.BrushStyle.NoBrush)

        if 0 <= self._current < n:
            x = self._current / (n - 1) * (w - 2) + 1
            painter.setPen(QPen(text, 1))
            painter.drawLine(QPointF(x, 0), QPointF(x, h - 4))
