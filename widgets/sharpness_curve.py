"""Sharpness curve widget: per-frame Laplacian-variance curve above the source slider."""
import csv
import html
import os
import tempfile
import time
from bisect import bisect_left
from typing import List

from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPen, QPolygonF
from PyQt6.QtWidgets import QInputDialog, QMenu, QWidget

from locales import trans
from utils.settings_store import get_last_dialog_dir, set_last_dialog_dir
from ui.ui_utils import show_error_box

OUTLIER_RATIO = 0.35


def report_export_saved(window, paths, **kwargs):
    """Lazy seam: output_share/image_utils stay off the image-panel import path."""
    from ui.output_share import report_export_saved as _report_export_saved
    return _report_export_saved(window, paths, **kwargs)


class SharpnessCurveWidget(QWidget):
    frame_clicked = pyqtSignal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._values: List[float] = []
        self._rows: List[int] = []
        self._sources: list[tuple[str, str]] | None = None
        self._peak, self._threshold_percent, self._current, self._tooltip_base = 1.0, round(OUTLIER_RATIO * 100), -1, ""
        self._highlight_range: tuple[int, int] | None = None
        self._pad_x: float = 1.0
        self.setMinimumHeight(34)
        self.setMaximumHeight(44)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMouseTracking(True)
        self.setToolTip("")

    def set_tooltip_base(self, text: str) -> None:
        self._tooltip_base = text
        self.setToolTip(text)

    def set_data(self, values: List[float], *, rows: List[int] | None = None, sources: list[tuple[str, str]] | None = None) -> None:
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

    def set_highlight_range(self, start: int | None, end: int | None) -> None:
        self._highlight_range = (int(start), int(end)) if start is not None and end is not None else None
        self.update()

    def set_horizontal_padding(self, pad_x: float) -> None:
        self._pad_x = max(1.0, float(pad_x))
        self.update()

    def clear(self) -> None:
        self._values, self._rows, self._sources = [], [], None
        self._peak, self._current, self._highlight_range = 1.0, -1, None
        self.setToolTip(self._tooltip_base)
        self.setVisible(False)
        self.update()

    def _x_for_pos(self, pos: int, count: int) -> float:
        span_w = max(1.0, self.width() - 2.0 * self._pad_x)
        return self._pad_x + (pos / max(1, count - 1)) * span_w

    def _index_from_x(self, x: float) -> int:
        n = len(self._values)
        span_w = max(1.0, self.width() - 2.0 * self._pad_x)
        return max(0, min(n - 1, round((x - self._pad_x) / span_w * (n - 1))))

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and len(self._values) >= 2:
            self.frame_clicked.emit(self._rows[self._index_from_x(event.position().x())])
            return event.accept()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._values:
            idx = self._index_from_x(event.position().x())
            value = self._values[idx]
            lines = [trans.t("sharpness_point").format(row=self._rows[idx] + 1, score=format(value, ".8g"))]
            if self._sources is not None and self._sources[idx][0]:
                lines.append(self._sources[idx][0])
            if value < self._cutoff():
                lines.append(trans.t("sharpness_below_threshold"))
            if self._tooltip_base:
                lines.append(self._tooltip_base)
            self.setToolTip("<qt>" + html.escape("\n".join(lines)).replace("\n", "<br>") + "</qt>")
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self.setToolTip(self._tooltip_base)
        super().leaveEvent(event)

    def _cutoff(self) -> float:
        return 0.0 if len(self._values) < 4 else self._peak * (self._threshold_percent / 100)

    def contextMenuEvent(self, event) -> None:  # noqa: N802
        if len(self._values) < 2:
            return
        menu = QMenu(self)
        threshold, export = menu.addAction(trans.t("sharpness_threshold_action")), menu.addAction(trans.t("sharpness_export_csv"))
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
        from ui.file_dialogs import FileDialog
        default_dir = get_last_dialog_dir() or os.path.expanduser("~")
        path, _ = FileDialog.getSaveFileName(
            self, trans.t("sharpness_export_csv"), os.path.join(default_dir, "sharpness.csv"), trans.t("sharpness_csv_filter"),
        )
        if not path:
            return
        from utils.feature_telemetry import record_feature_event

        started, target_path, tmp_path = time.perf_counter(), os.path.abspath(path), None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", newline="", encoding="utf-8-sig", dir=os.path.dirname(target_path) or ".",
                prefix=".openfocus-sharpness-", suffix=".tmp", delete=False,
            ) as stream:
                tmp_path = stream.name
                writer = csv.writer(stream)
                writer.writerow(("source_row", "source_filename", "source_frame_id",
                                 "sharpness_score", "threshold_percent", "marked_below_threshold"))
                for idx, (row, value) in enumerate(zip(rows, values)):
                    name, frame_id = sources[idx] if sources is not None else ("", "")
                    writer.writerow((row + 1, name, frame_id, value, percent, int(value < cutoff)))
            from utils.file_modes import apply_destination_mode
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
        report_export_saved(self.window(), (target_path,), elapsed_ms=(time.perf_counter() - started) * 1000.0)

    def _theme_colors(self):
        from ui.styles import tokens

        t = tokens()
        return QColor(t["curveLine"]), QColor(t["controlBorder"]), QColor(t["accent"]), QColor(t["accentSoftText"])

    def paintEvent(self, event) -> None:  # noqa: N802
        from ui.styles import tokens

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = self.width(), self.height()
        line, axis, text, marker = self._theme_colors()
        painter.setPen(QPen(axis, 1))
        painter.drawLine(QPointF(self._pad_x - 1.0, h - 4), QPointF(w - self._pad_x + 1.0, h - 4))
        if (n := len(self._values)) < 2:
            return
        if self._highlight_range is not None:
            s_idx = max(0, min(n - 1, self._highlight_range[0]))
            e_idx = max(s_idx, min(n - 1, self._highlight_range[1]))
            xs, xe = self._x_for_pos(s_idx, n), self._x_for_pos(e_idx, n)
            left_x, right_x = self._pad_x, w - self._pad_x
            scrim = QColor(tokens()["text"])
            scrim.setAlpha(28)
            if s_idx > 0 and xs > left_x:
                painter.fillRect(QRectF(left_x, 0.0, xs - left_x, h - 4.0), scrim)
            if e_idx < n - 1 and xe < right_x:
                painter.fillRect(QRectF(xe, 0.0, right_x - xe, h - 4.0), scrim)
        cutoff, flagged, poly = self._cutoff(), [], QPolygonF()
        for i, v in enumerate(self._values):
            pt = QPointF(self._x_for_pos(i, n), (h - 8) * (1.0 - v / self._peak) + 4)
            poly.append(pt)
            if v < cutoff:
                flagged.append(pt)
        painter.setPen(QPen(line, 1.6))
        painter.drawPolyline(poly)
        if self._highlight_range is not None:
            s_idx = max(0, min(n - 1, self._highlight_range[0]))
            e_idx = max(s_idx, min(n - 1, self._highlight_range[1]))
            if s_idx > 0 or e_idx < n - 1:
                painter.setPen(QPen(text, 1.4))
                if s_idx > 0:
                    xs = self._x_for_pos(s_idx, n)
                    painter.drawLine(QPointF(xs, 0.0), QPointF(xs, h - 4.0))
                if e_idx < n - 1:
                    xe = self._x_for_pos(e_idx, n)
                    painter.drawLine(QPointF(xe, 0.0), QPointF(xe, h - 4.0))
        if flagged:
            painter.setPen(QPen(marker, 1.5))
            painter.setBrush(QColor(tokens()["surface"]))
            for pt in flagged:
                painter.drawEllipse(pt, 2.8, 2.8)
            painter.setBrush(Qt.BrushStyle.NoBrush)
        if 0 <= self._current < n:
            x = self._x_for_pos(self._current, n)
            painter.setPen(QPen(text, 1))
            painter.drawLine(QPointF(x, 0), QPointF(x, h - 4))
