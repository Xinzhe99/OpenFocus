"""Sharpness curve widget: per-frame focus quality drawn above the source slider.

Displays a normalized Laplacian-variance curve over the frame stack so users
can spot out-of-focus or duplicated frames at a glance and jump to them.
"""
import csv
import html
import os
import tempfile
import time
from bisect import bisect_left
from typing import List

from PyQt6.QtCore import QPointF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPen, QPolygonF
from PyQt6.QtWidgets import QInputDialog, QMenu, QWidget

from locales import trans
from utils.file_dialogs import FileDialog
from utils.file_modes import apply_destination_mode
from utils.output_share import report_export_saved
from utils.settings_store import get_last_dialog_dir, set_last_dialog_dir
from utils.ui_utils import show_error_box

OUTLIER_RATIO = 0.35


class SharpnessCurveWidget(QWidget):
    frame_clicked = pyqtSignal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._values: List[float] = []
        self._rows: List[int] = []
        self._sources: list[tuple[str, str]] | None = None
        self._peak = 1.0
        self._threshold_percent = round(OUTLIER_RATIO * 100)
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

    def set_data(self, values: List[float], *, rows: List[int] | None = None,
                 sources: list[tuple[str, str]] | None = None) -> None:
        self._values = [max(0.0, float(v)) for v in values]
        self._rows = list(range(len(values))) if rows is None else rows
        self._sources = sources
        self._peak = (max(self._values) if self._values else 0.0) or 1.0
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
        self._sources = None
        self._peak = 1.0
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
        if self._values:
            index = self._index_from_x(event.position().x())
            row = self._rows[index] + 1
            value = self._values[index]
            text = trans.t("sharpness_point").format(row=row, score=format(value, ".8g"))
            if self._sources is not None and self._sources[index][0]:
                text += "\n" + self._sources[index][0]
            if value < self._cutoff():
                text += "\n" + trans.t("sharpness_below_threshold")
            if self._tooltip_base:
                text += "\n" + self._tooltip_base
            self.setToolTip("<qt>" + html.escape(text).replace("\n", "<br>") + "</qt>")
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self.setToolTip(self._tooltip_base)
        super().leaveEvent(event)

    def _cutoff(self) -> float:
        if len(self._values) < 4:
            return 0.0
        return self._peak * (self._threshold_percent / 100)

    def contextMenuEvent(self, event) -> None:  # noqa: N802
        if len(self._values) < 2:
            return
        menu = QMenu(self)
        threshold = menu.addAction(trans.t("sharpness_threshold_action"))
        export = menu.addAction(trans.t("sharpness_export_csv"))
        action = menu.exec(event.globalPos())
        menu.deleteLater()
        if action is threshold:
            self._edit_threshold()
        elif action is export:
            self._export_csv()
        event.accept()

    def _edit_threshold(self) -> None:
        percent, accepted = QInputDialog.getInt(
            self, trans.t("sharpness_threshold_title"), trans.t("sharpness_threshold_percent"),
            self._threshold_percent, 0, 100,
        )
        if accepted:
            self._threshold_percent = percent
            self.update()

    def _export_csv(self) -> None:
        values, rows, sources = self._values, self._rows, self._sources
        cutoff, percent = self._cutoff(), self._threshold_percent
        default_dir = get_last_dialog_dir() or os.path.expanduser("~")
        path, _ = FileDialog.getSaveFileName(
            self, trans.t("sharpness_export_csv"), os.path.join(default_dir, "sharpness.csv"),
            trans.t("sharpness_csv_filter"),
        )
        if not path:
            return
        from utils.feature_telemetry import record_feature_event

        started = time.perf_counter()
        target_path = os.path.abspath(path)
        target_dir = os.path.dirname(target_path) or "."
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                newline="",
                encoding="utf-8-sig",
                dir=target_dir,
                prefix=".openfocus-sharpness-",
                suffix=".tmp",
                delete=False,
            ) as stream:
                tmp_path = stream.name
                writer = csv.writer(stream)
                writer.writerow(("source_row", "source_filename", "source_frame_id",
                                 "sharpness_score", "threshold_percent", "marked_below_threshold"))
                for index, (row, value) in enumerate(zip(rows, values)):
                    name, frame_id = sources[index] if sources is not None else ("", "")
                    writer.writerow((row + 1, name, frame_id, value, percent, int(value < cutoff)))
            apply_destination_mode(tmp_path, target_path)
            os.replace(tmp_path, target_path)
            tmp_path = None
        except (OSError, UnicodeError) as exc:
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
            record_feature_event(feature="sharpness_curve", outcome="failed", source="gui", error_code=exc)
            show_error_box(self, trans.t("msg_save_failed_title"), str(exc))
            return
        record_feature_event(feature="sharpness_curve", outcome="success", source="gui")
        set_last_dialog_dir(target_path)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        report_export_saved(self.window(), (target_path,), elapsed_ms=elapsed_ms)

    def _theme_colors(self):
        """Read paint colors from the applied theme, independent of the OS."""
        from ui.styles import tokens

        t = tokens()
        return (QColor(t['curveLine']), QColor(t['controlBorder']),
                QColor(t['accent']), QColor(t['accentSoftText']))

    def paintEvent(self, event) -> None:  # noqa: N802
        from ui.styles import tokens

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = self.width(), self.height()

        line, axis, text, marker = self._theme_colors()
        marker_fill = QColor(tokens()['surface'])

        painter.setPen(QPen(axis, 1))
        painter.drawLine(QPointF(0, h - 4), QPointF(w, h - 4))

        n = len(self._values)
        if n < 2:
            return
        cutoff = self._cutoff()

        flagged = []
        poly = QPolygonF()
        for i, v in enumerate(self._values):
            x = i / (n - 1) * (w - 2) + 1
            y = (h - 8) * (1.0 - v / self._peak) + 4
            poly.append(QPointF(x, y))
            if v < cutoff:
                flagged.append((x, y))

        painter.setPen(QPen(line, 1.6))
        painter.drawPolyline(poly)

        if flagged:
            painter.setPen(QPen(marker, 1.5))
            painter.setBrush(marker_fill)
            for x, y in flagged:
                painter.drawEllipse(QPointF(x, y), 2.8, 2.8)
            painter.setBrush(Qt.BrushStyle.NoBrush)

        if 0 <= self._current < n:
            x = self._current / (n - 1) * (w - 2) + 1
            painter.setPen(QPen(text, 1))
            painter.drawLine(QPointF(x, 0), QPointF(x, h - 4))
