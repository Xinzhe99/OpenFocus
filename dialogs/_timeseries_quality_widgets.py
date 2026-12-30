"""Visual timeline distribution strip and dual quality-filter panel widgets."""
from __future__ import annotations

from typing import Optional

from PyQt6.QtCore import QPointF, QRectF, QSignalBlocker, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPen, QPolygonF
from PyQt6.QtWidgets import (
    QCheckBox, QFrame, QLabel, QSizePolicy, QSlider, QSpinBox, QToolButton, QToolTip, QWidget,
)

from core import _timeseries_anomaly as anomaly_mod
from core import stack_motion as motion_mod
from dialogs._timeseries_widgets import _theme_of
from locales import trans
from ui._qt_builders import make_button, make_hbox, make_vbox
from utils.design_tokens import FIXED, palette

_STATE_OUT = 0
_STATE_KEPT = 1
_STATE_INTRA = 2
_STATE_INTER = 3
_STATE_BOTH = 4
_STATE_MANUAL = 5


def _status_color(role: str, theme: str) -> QColor:
    colors = palette(theme)
    if role == "intra":
        return QColor(colors["warning"])
    if role == "inter":
        return QColor(FIXED["calibrationGuide"])
    if role == "manual":
        return QColor(colors["danger"])
    c = QColor(colors["accent"])
    c.setAlpha(155)
    return c


class _SwatchDot(QWidget):
    """Theme-aware painted 9x9 legend swatch (no inline stylesheets or raw hex)."""

    def __init__(self, role: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._role = role
        self.setFixedSize(10, 10)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(_status_color(self._role, _theme_of(self)))
        p.drawRoundedRect(QRectF(0.5, 0.5, 9.0, 9.0), 2.0, 2.0)
        p.end()


class _TimelineDistributionStrip(QWidget):
    """Interactive sequence distribution bar aligned under the timepoint slider.

    Renders kept, out-of-range, intra-stack motion filtered, inter-stack anomaly
    filtered, and manually excluded frames across the full 1..N sequence with
    click/drag scrubbing and per-frame diagnostic hover tooltips.
    """

    timepointSelected = pyqtSignal(int)

    _PAD_X = 7

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("tsTimelineStrip")
        self.setFixedHeight(18)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._total = 0
        self._current = 1
        self._start = 1
        self._end = 1
        self._manual: set[int] = set()
        self._intra: set[int] = set()
        self._inter: set[int] = set()
        self._force_keep: set[int] = set()
        self._names: tuple[str, ...] = ()
        self._intra_scores: dict[int, Optional[float]] = {}
        self._inter_scores: dict[int, Optional[float]] = {}
        self._dragging = False

    def set_state(
        self, *, total: int, current: int, start: int, end: int,
        manual: set[int], intra: set[int], inter: set[int], force_keep: set[int],
        names: tuple[str, ...] = (),
        intra_scores: Optional[dict[int, Optional[float]]] = None,
        inter_scores: Optional[dict[int, Optional[float]]] = None,
    ) -> None:
        self._total = max(0, int(total))
        self._current = max(1, int(current))
        self._start = max(1, int(start))
        self._end = max(self._start, int(end))
        self._manual = set(manual)
        self._intra = set(intra)
        self._inter = set(inter)
        self._force_keep = set(force_keep)
        self._names = names
        if intra_scores is not None:
            self._intra_scores = intra_scores
        if inter_scores is not None:
            self._inter_scores = inter_scores
        self.update()

    def _track_bounds(self) -> tuple[float, float]:
        x0 = float(self._PAD_X)
        w = max(4.0, float(self.width() - 2 * self._PAD_X))
        return x0, w

    def _index_for_x(self, x: float) -> int:
        if self._total <= 1:
            return 1
        x0, w = self._track_bounds()
        ratio = min(1.0, max(0.0, (x - x0) / w))
        return 1 + int(round(ratio * (self._total - 1)))

    def _state_for(self, idx: int) -> int:
        if idx in self._manual:
            return _STATE_MANUAL
        in_intra = idx in self._intra
        in_inter = idx in self._inter
        if in_intra and in_inter:
            return _STATE_BOTH
        if in_inter:
            return _STATE_INTER
        if in_intra:
            return _STATE_INTRA
        if idx < self._start or idx > self._end:
            return _STATE_OUT
        return _STATE_KEPT

    def _tooltip_for(self, idx: int) -> str:
        name = self._names[idx - 1] if 1 <= idx <= len(self._names) else f"#{idx}"
        state = self._state_for(idx)
        status_map = {
            _STATE_MANUAL: "ts_qf_state_manual",
            _STATE_BOTH: "ts_qf_state_both",
            _STATE_INTRA: "ts_qf_state_intra",
            _STATE_INTER: "ts_qf_state_inter",
            _STATE_OUT: "ts_tag_out_of_range",
        }
        if state in status_map:
            status = trans.t(status_map[state])
        elif idx in self._force_keep:
            status = trans.t("ts_qf_state_rescued")
        else:
            status = trans.t("ts_qf_state_kept")
        lines = [f"#{idx}/{self._total} · {name}", status]
        score_parts = []
        if (s_in := self._intra_scores.get(idx)) is not None:
            score_parts.append(f"{trans.t('ts_qf_intra_short')}: {s_in:.1f}")
        if (s_out := self._inter_scores.get(idx)) is not None:
            score_parts.append(f"{trans.t('ts_qf_inter_short')}: {s_out:.1f}")
        if score_parts:
            lines.append(" · ".join(score_parts))
        return "\n".join(lines)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._total > 0:
            self._dragging = True
            self.timepointSelected.emit(self._index_for_x(event.position().x()))
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._total <= 0:
            super().mouseMoveEvent(event)
            return
        idx = self._index_for_x(event.position().x())
        if self._dragging:
            self.timepointSelected.emit(idx)
        QToolTip.showText(event.globalPosition().toPoint(), self._tooltip_for(idx), self)
        event.accept()

    def mouseReleaseEvent(self, event) -> None:
        if self._dragging:
            self._dragging = False
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        theme = _theme_of(self)
        colors = palette(theme)
        x0, w = self._track_bounds()
        bar_y, bar_h = 5.0, 9.0
        bar_rect = QRectF(x0, bar_y, w, bar_h)

        p.setPen(QPen(QColor(colors["border"]), 1))
        p.setBrush(QColor(colors["surfaceSunken"]))
        p.drawRoundedRect(bar_rect, 3.0, 3.0)

        if self._total <= 0:
            p.end()
            return

        state_colors = {
            _STATE_OUT: QColor(colors["surfaceSunken"]),
            _STATE_KEPT: _status_color("kept", theme),
            _STATE_INTRA: _status_color("intra", theme),
            _STATE_INTER: _status_color("inter", theme),
            _STATE_BOTH: _status_color("manual", theme),
            _STATE_MANUAL: _status_color("manual", theme),
        }

        n = self._total
        px_count = max(1, int(w))
        if n <= px_count:
            step = w / float(n)
            for idx in range(1, n + 1):
                st = self._state_for(idx)
                if st == _STATE_OUT:
                    continue
                seg_x = x0 + (idx - 1) * step
                seg_w = max(1.5, step - (0.5 if step >= 3.0 else 0.0))
                p.fillRect(QRectF(seg_x, bar_y + 1.0, seg_w, bar_h - 2.0), state_colors[st])
        else:
            buckets = [_STATE_OUT] * px_count
            for idx in range(1, n + 1):
                col = min(px_count - 1, int(((idx - 1) / float(n)) * px_count))
                st = self._state_for(idx)
                if st > buckets[col]:
                    buckets[col] = st
            for col, st in enumerate(buckets):
                if st != _STATE_OUT:
                    p.fillRect(QRectF(x0 + col, bar_y + 1.0, 1.0, bar_h - 2.0), state_colors[st])

        ratio = 0.0 if n <= 1 else (self._current - 1) / float(n - 1)
        px = x0 + ratio * w
        p.setPen(QPen(QColor(colors["text"]), 1.8))
        p.drawLine(QPointF(px, 2.0), QPointF(px, bar_y + bar_h + 2.0))
        tri = QPolygonF([QPointF(px - 3.5, 1.0), QPointF(px + 3.5, 1.0), QPointF(px, 5.0)])
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(colors["text"]))
        p.drawPolygon(tri)
        p.end()


def _make_swatch(role: str, text: str, parent: QWidget) -> QWidget:
    w = QWidget(parent)
    lay = make_hbox(w, margins=0, spacing=4)
    lbl = QLabel(text, w)
    lbl.setObjectName("mutedLabel")
    lay.addWidget(_SwatchDot(role, w))
    lay.addWidget(lbl)
    return w


class TimeseriesQualityPanel(QWidget):
    """Compact dual quality-filter panel (intra-stack staticity + inter-stack occlusion)."""

    intraToggled = pyqtSignal(bool)
    intraThresholdChanged = pyqtSignal(int)
    intraRescanRequested = pyqtSignal()
    intraStopRequested = pyqtSignal()
    interToggled = pyqtSignal(bool)
    interThresholdChanged = pyqtSignal(int)
    interRescanRequested = pyqtSignal()
    interStopRequested = pyqtSignal()
    prevFlaggedRequested = pyqtSignal()
    nextFlaggedRequested = pyqtSignal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        root = make_vbox(self, margins=(10, 10, 10, 10), spacing=10)

        self.intra_chk = QCheckBox(trans.t("ts_qf_intra_enable"), self)
        self.intra_chk.setToolTip(trans.t("ts_qf_intra_hint"))
        root.addWidget(self.intra_chk)

        self._intra_body = QWidget(self)
        intra_lay = make_vbox(self._intra_body, margins=(14, 0, 0, 0), spacing=6)
        intra_presets = make_hbox(margins=0, spacing=4)
        for label_key, val in (
            ("batch_motion_preset_strict", motion_mod.MOTION_PRESET_STRICT),
            ("batch_motion_preset_balanced", motion_mod.MOTION_PRESET_BALANCED),
            ("batch_motion_preset_relaxed", motion_mod.MOTION_PRESET_RELAXED),
        ):
            btn = QToolButton(self._intra_body, text=trans.t(label_key), objectName="paramDisclosureButton")
            btn.clicked.connect(lambda _c=False, v=val: self.set_intra_threshold(v))
            intra_presets.addWidget(btn)
        intra_presets.addStretch(1)
        intra_lay.addLayout(intra_presets)

        intra_slider_row = make_hbox(margins=0, spacing=6)
        self.intra_slider = QSlider(Qt.Orientation.Horizontal, self._intra_body)
        self.intra_slider.setRange(motion_mod.MOTION_MIN, motion_mod.MOTION_MAX)
        self.intra_slider.setValue(motion_mod.DEFAULT_MAX_MOTION)
        self.intra_slider.setToolTip(trans.t("ts_qf_intra_slider_hint"))
        self.intra_spin = QSpinBox(self._intra_body)
        self.intra_spin.setRange(motion_mod.MOTION_MIN, motion_mod.MOTION_MAX)
        self.intra_spin.setValue(motion_mod.DEFAULT_MAX_MOTION)
        intra_slider_row.addWidget(self.intra_slider, 1)
        intra_slider_row.addWidget(self.intra_spin)
        intra_lay.addLayout(intra_slider_row)

        intra_status_row = make_hbox(margins=0, spacing=6)
        self.intra_status_lbl = QLabel("", self._intra_body)
        self.intra_status_lbl.setObjectName("mutedLabel")
        self.intra_status_lbl.setWordWrap(True)
        self.intra_action_btn = make_button(
            trans.t("ts_qf_rescan_btn"), self._on_intra_action,
            object_name="secondaryButton", auto_default=False, parent=self._intra_body,
        )
        intra_status_row.addWidget(self.intra_status_lbl, 1)
        intra_status_row.addWidget(self.intra_action_btn)
        intra_lay.addLayout(intra_status_row)
        root.addWidget(self._intra_body)

        sep = QFrame(self)
        sep.setFrameShape(QFrame.Shape.HLine)
        root.addWidget(sep)

        self.inter_chk = QCheckBox(trans.t("ts_qf_inter_enable"), self)
        self.inter_chk.setToolTip(trans.t("ts_qf_inter_hint"))
        root.addWidget(self.inter_chk)

        self._inter_body = QWidget(self)
        inter_lay = make_vbox(self._inter_body, margins=(14, 0, 0, 0), spacing=6)
        inter_presets = make_hbox(margins=0, spacing=4)
        for label_key, val in (
            ("batch_motion_preset_strict", anomaly_mod.ANOMALY_PRESET_STRICT),
            ("batch_motion_preset_balanced", anomaly_mod.ANOMALY_PRESET_BALANCED),
            ("batch_motion_preset_relaxed", anomaly_mod.ANOMALY_PRESET_RELAXED),
        ):
            btn = QToolButton(self._inter_body, text=trans.t(label_key), objectName="paramDisclosureButton")
            btn.clicked.connect(lambda _c=False, v=val: self.set_inter_threshold(v))
            inter_presets.addWidget(btn)
        inter_presets.addStretch(1)
        inter_lay.addLayout(inter_presets)

        inter_slider_row = make_hbox(margins=0, spacing=6)
        self.inter_slider = QSlider(Qt.Orientation.Horizontal, self._inter_body)
        self.inter_slider.setRange(anomaly_mod.ANOMALY_MIN, anomaly_mod.ANOMALY_MAX)
        self.inter_slider.setValue(anomaly_mod.DEFAULT_MAX_ANOMALY)
        self.inter_slider.setToolTip(trans.t("ts_qf_inter_slider_hint"))
        self.inter_spin = QSpinBox(self._inter_body)
        self.inter_spin.setRange(anomaly_mod.ANOMALY_MIN, anomaly_mod.ANOMALY_MAX)
        self.inter_spin.setValue(anomaly_mod.DEFAULT_MAX_ANOMALY)
        inter_slider_row.addWidget(self.inter_slider, 1)
        inter_slider_row.addWidget(self.inter_spin)
        inter_lay.addLayout(inter_slider_row)

        inter_status_row = make_hbox(margins=0, spacing=6)
        self.inter_status_lbl = QLabel("", self._inter_body)
        self.inter_status_lbl.setObjectName("mutedLabel")
        self.inter_status_lbl.setWordWrap(True)
        self.inter_action_btn = make_button(
            trans.t("ts_qf_rescan_btn"), self._on_inter_action,
            object_name="secondaryButton", auto_default=False, parent=self._inter_body,
        )
        inter_status_row.addWidget(self.inter_status_lbl, 1)
        inter_status_row.addWidget(self.inter_action_btn)
        inter_lay.addLayout(inter_status_row)
        root.addWidget(self._inter_body)

        sep2 = QFrame(self)
        sep2.setFrameShape(QFrame.Shape.HLine)
        root.addWidget(sep2)

        legend_row = make_hbox(margins=0, spacing=10)
        legend_row.addWidget(_make_swatch("intra", trans.t("ts_qf_legend_intra"), self))
        legend_row.addWidget(_make_swatch("inter", trans.t("ts_qf_legend_inter"), self))
        legend_row.addWidget(_make_swatch("manual", trans.t("ts_qf_legend_manual"), self))
        legend_row.addStretch(1)
        root.addLayout(legend_row)

        nav_row = make_hbox(margins=0, spacing=6)
        self.prev_flagged_btn = make_button(
            trans.t("ts_qf_prev_flagged_btn"), self.prevFlaggedRequested.emit,
            object_name="secondaryButton", tooltip=trans.t("ts_qf_prev_flagged_hint"),
            enabled=False, auto_default=False, parent=self,
        )
        self.next_flagged_btn = make_button(
            trans.t("ts_qf_next_flagged_btn"), self.nextFlaggedRequested.emit,
            object_name="secondaryButton", tooltip=trans.t("ts_qf_next_flagged_hint"),
            enabled=False, auto_default=False, parent=self,
        )
        nav_row.addWidget(self.prev_flagged_btn, 1)
        nav_row.addWidget(self.next_flagged_btn, 1)
        root.addLayout(nav_row)
        root.addStretch(1)

        self._intra_scanning = False
        self._inter_scanning = False
        self._intra_body.setEnabled(False)
        self._inter_body.setEnabled(False)

        self.intra_chk.toggled.connect(self._on_intra_toggled)
        self.intra_slider.valueChanged.connect(self._on_intra_slider)
        self.intra_spin.valueChanged.connect(self._on_intra_spin)
        self.inter_chk.toggled.connect(self._on_inter_toggled)
        self.inter_slider.valueChanged.connect(self._on_inter_slider)
        self.inter_spin.valueChanged.connect(self._on_inter_spin)

    def _on_intra_toggled(self, checked: bool) -> None:
        self._intra_body.setEnabled(checked)
        self.intraToggled.emit(checked)

    def _on_inter_toggled(self, checked: bool) -> None:
        self._inter_body.setEnabled(checked)
        self.interToggled.emit(checked)

    def _on_intra_slider(self, value: int) -> None:
        with QSignalBlocker(self.intra_spin):
            self.intra_spin.setValue(value)
        self.intraThresholdChanged.emit(value)

    def _on_intra_spin(self, value: int) -> None:
        with QSignalBlocker(self.intra_slider):
            self.intra_slider.setValue(value)
        self.intraThresholdChanged.emit(value)

    def _on_inter_slider(self, value: int) -> None:
        with QSignalBlocker(self.inter_spin):
            self.inter_spin.setValue(value)
        self.interThresholdChanged.emit(value)

    def _on_inter_spin(self, value: int) -> None:
        with QSignalBlocker(self.inter_slider):
            self.inter_slider.setValue(value)
        self.interThresholdChanged.emit(value)

    def _on_intra_action(self) -> None:
        (self.intraStopRequested if self._intra_scanning else self.intraRescanRequested).emit()

    def _on_inter_action(self) -> None:
        (self.interStopRequested if self._inter_scanning else self.interRescanRequested).emit()

    def set_intra_threshold(self, value: int) -> None:
        clamped = min(motion_mod.MOTION_MAX, max(motion_mod.MOTION_MIN, int(value)))
        with QSignalBlocker(self.intra_slider), QSignalBlocker(self.intra_spin):
            self.intra_slider.setValue(clamped)
            self.intra_spin.setValue(clamped)
        self.intraThresholdChanged.emit(clamped)

    def set_inter_threshold(self, value: int) -> None:
        clamped = min(anomaly_mod.ANOMALY_MAX, max(anomaly_mod.ANOMALY_MIN, int(value)))
        with QSignalBlocker(self.inter_slider), QSignalBlocker(self.inter_spin):
            self.inter_slider.setValue(clamped)
            self.inter_spin.setValue(clamped)
        self.interThresholdChanged.emit(clamped)

    def set_intra_scanning(self, scanning: bool, status_text: str) -> None:
        self._intra_scanning = bool(scanning)
        self.intra_status_lbl.setText(status_text)
        self.intra_action_btn.setText(trans.t("ts_qf_stop_btn" if scanning else "ts_qf_rescan_btn"))

    def set_inter_scanning(self, scanning: bool, status_text: str) -> None:
        self._inter_scanning = bool(scanning)
        self.inter_status_lbl.setText(status_text)
        self.inter_action_btn.setText(trans.t("ts_qf_stop_btn" if scanning else "ts_qf_rescan_btn"))

    def set_flagged_nav_enabled(self, enabled: bool) -> None:
        self.prev_flagged_btn.setEnabled(bool(enabled))
        self.next_flagged_btn.setEnabled(bool(enabled))
