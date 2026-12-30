"""Batch frame-range / head-tail trim controls and interactive preview dialog."""
from __future__ import annotations

from typing import Any, Optional, Sequence

from PyQt6.QtCore import QSignalBlocker, Qt, pyqtSignal
from PyQt6.QtGui import QKeySequence, QShortcut
from PyQt6.QtWidgets import QCheckBox, QComboBox, QDialog, QLabel, QSizePolicy, QWidget

from core.batch_frame_range import (
    BatchFrameRange,
    MODE_ALL,
    MODE_RANGE,
    MODE_TRIM,
    PreviewStackDescriptor,
)
from dialogs import batch_controls
from dialogs._batch_range_worker import (
    RangePreviewWorker,
    _ORPHAN_RANGE_WORKERS,
    collect_batch_preview_stacks,
    format_range_summary,
    release_orphan_worker,
)
from locales import trans
from ui import styles
from ui._qt_builders import button_bar, labeled_row, make_button, make_group, make_hbox, make_vbox
from ui.context_help import register_help_target
from ui.qt_image_utils import cv2_to_pixmap
from widgets.live_preview_canvas import LivePreviewCanvas
from widgets.sharpness_curve import SharpnessCurveWidget
from widgets.substack_range_slider import SubstackRangeSlider


class BatchFrameRangePreviewDialog(QDialog):
    """Interactive frame-range preview dialog with zoomable canvas, sharpness curve, and dual slider."""

    def __init__(
        self,
        stacks: Sequence[PreviewStackDescriptor],
        initial_range: BatchFrameRange,
        *,
        initial_stack_index: int = 0,
        min_frames: int = 2,
        theme: Optional[str] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._stacks = list(stacks)
        self._min_frames = max(1, int(min_frames))
        self._theme = theme or styles.widget_theme(parent) or styles.CURRENT_THEME
        self._mode = initial_range.mode if initial_range.mode in (MODE_RANGE, MODE_TRIM) else MODE_RANGE
        self._config = (
            initial_range
            if initial_range.mode in (MODE_RANGE, MODE_TRIM)
            else BatchFrameRange(mode=MODE_RANGE, start=1, end=0)
        )
        self._frame_names: list[str] = []
        self._current_index = 0
        self._gen = 0
        self._closing = False

        self.setObjectName("batchFrameRangePreviewDialog")
        self.setWindowTitle(trans.t("batch_range_preview_title"))
        self.setWindowFlags(self.windowFlags() | Qt.WindowType.WindowMaximizeButtonHint)
        self.resize(940, 680)
        self.setMinimumSize(640, 480)
        self._build_ui()

        self._worker = RangePreviewWorker(self)
        self._worker.stackListed.connect(self._on_stack_listed)
        self._worker.frameReady.connect(self._on_frame_ready)
        self._worker.sharpnessUpdated.connect(self._on_sharpness_updated)
        self._worker.failed.connect(self._on_worker_failed)
        self._worker.finished.connect(lambda w=self._worker: release_orphan_worker(w))
        self._worker.start()

        if self._stacks:
            idx = max(0, min(len(self._stacks) - 1, int(initial_stack_index)))
            with QSignalBlocker(self.stack_combo):
                self.stack_combo.setCurrentIndex(idx)
            self._load_stack(idx)

    def _build_ui(self) -> None:
        root = make_vbox(self, margins=0, spacing=0)
        body = QWidget(self)
        body_lay = make_vbox(body, margins=(14, 12, 14, 10), spacing=10)
        root.addWidget(body, 1)

        top = make_hbox(spacing=8)
        self.stack_combo = QComboBox(body)
        self.stack_combo.setProperty("controlId", "batch_range_preview_stack_combo")
        for s in self._stacks:
            self.stack_combo.addItem(s.label)
        self.stack_combo.currentIndexChanged.connect(self._load_stack)
        top.addWidget(QLabel(trans.t("batch_range_sample_stack"), body))
        top.addWidget(self.stack_combo, 1)

        self.btn_first_stack = make_button(
            trans.t("batch_range_jump_first"), lambda: self._jump_stack(0),
            object_name="secondaryButton", control_id="batch_range_jump_first", parent=body,
        )
        self.btn_mid_stack = make_button(
            trans.t("batch_range_jump_middle"), lambda: self._jump_stack(len(self._stacks) // 2),
            object_name="secondaryButton", control_id="batch_range_jump_middle", parent=body,
        )
        self.btn_last_stack = make_button(
            trans.t("batch_range_jump_last"), lambda: self._jump_stack(len(self._stacks) - 1),
            object_name="secondaryButton", control_id="batch_range_jump_last", parent=body,
        )
        show_jumps = len(self._stacks) >= 3
        for b in (self.btn_first_stack, self.btn_mid_stack, self.btn_last_stack):
            b.setVisible(show_jumps)
            top.addWidget(b)

        self.mode_combo = QComboBox(body)
        self.mode_combo.setProperty("controlId", "batch_range_preview_mode")
        self.mode_combo.addItem(trans.t("batch_range_mode_fixed"), MODE_RANGE)
        self.mode_combo.addItem(trans.t("batch_range_mode_trim"), MODE_TRIM)
        self.mode_combo.setCurrentIndex(self.mode_combo.findData(self._mode))
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        top.addWidget(self.mode_combo)
        body_lay.addLayout(top)

        self.canvas = LivePreviewCanvas(body, theme=self._theme)
        self.canvas.setProperty("controlId", "batch_range_preview_canvas")
        self.canvas.set_placeholder(trans.t("batch_range_loading_stack"))
        body_lay.addWidget(self.canvas, 1)

        deck = make_vbox(margins=0, spacing=4)
        curve_head = make_hbox(spacing=8)
        self.lbl_sharpness_status = batch_controls.label("", visible=False)
        self.lbl_sharpness_status.setProperty("controlId", "batch_range_sharpness_status")
        curve_head.addWidget(self.lbl_sharpness_status)
        curve_head.addStretch()
        self.btn_fit = make_button(
            trans.t("live_preview_zoom_fit"), self.canvas.fit_to_window,
            object_name="secondaryButton", control_id="batch_range_zoom_fit", parent=body,
        )
        self.btn_100 = make_button(
            trans.t("live_preview_zoom_100"), self.canvas.set_actual_size,
            object_name="secondaryButton", control_id="batch_range_zoom_100", parent=body,
        )
        curve_head.addWidget(self.btn_fit)
        curve_head.addWidget(self.btn_100)
        deck.addLayout(curve_head)

        self.sharpness_curve = SharpnessCurveWidget(body)
        self.sharpness_curve.setProperty("controlId", "batch_range_sharpness_curve")
        self.sharpness_curve.set_horizontal_padding(SubstackRangeSlider._PAD_X)
        self.sharpness_curve.setMinimumHeight(46)
        self.sharpness_curve.setMaximumHeight(56)
        self.sharpness_curve.setVisible(False)
        self.sharpness_curve.frame_clicked.connect(self._select_preview_frame)
        deck.addWidget(self.sharpness_curve)

        self.range_slider = SubstackRangeSlider(body, theme=self._theme)
        self.range_slider.setProperty("controlId", "batch_range_slider")
        self.range_slider.setEnabled(False)
        self.range_slider.rangeChanged.connect(self._on_slider_range_changed)
        self.range_slider.handleMoved.connect(self._on_slider_handle_moved)
        deck.addWidget(self.range_slider)

        ctrl_row = make_hbox(spacing=8)
        self.btn_prev = make_button("◀", lambda: self._step_frame(-1), object_name="secondaryButton", control_id="batch_range_prev_frame", parent=body)
        self.btn_next = make_button("▶", lambda: self._step_frame(1), object_name="secondaryButton", control_id="batch_range_next_frame", parent=body)
        self.btn_prev.setFixedWidth(34)
        self.btn_next.setFixedWidth(34)
        self.lbl_frame = QLabel(body)
        self.lbl_frame.setProperty("controlId", "batch_range_frame_label")
        ctrl_row.addWidget(self.btn_prev)
        ctrl_row.addWidget(self.btn_next)
        ctrl_row.addWidget(self.lbl_frame)
        ctrl_row.addStretch()

        self.lbl_start = QLabel(body)
        self.spin_a = batch_controls.make_spin(1, 99999, 1, slot=self._on_spins_changed)
        self.spin_a.setProperty("controlId", "batch_range_preview_spin_a")
        self.lbl_end = QLabel(body)
        self.spin_b = batch_controls.make_spin(0, 99999, 0, slot=self._on_spins_changed)
        self.spin_b.setProperty("controlId", "batch_range_preview_spin_b")
        self.btn_reset = make_button(
            trans.t("batch_range_reset"), self._reset_range,
            object_name="secondaryButton", control_id="batch_range_reset", parent=body,
        )
        for w in (self.lbl_start, self.spin_a, self.lbl_end, self.spin_b, self.btn_reset):
            ctrl_row.addWidget(w)
        deck.addLayout(ctrl_row)

        self.lbl_summary = batch_controls.label("", wrap=True)
        self.lbl_summary.setProperty("controlId", "batch_range_preview_summary")
        deck.addWidget(self.lbl_summary)
        body_lay.addLayout(deck)

        btn_lay, (_cancel, self.btn_apply) = button_bar((
            (trans.t("btn_cancel"), self.reject),
            (trans.t("batch_range_apply"), self.accept, {"object_name": "primaryButton", "control_id": "btn_batch_range_apply"}),
        ), margins=(14, 8, 14, 10))
        bar = QWidget(self)
        bar.setLayout(btn_lay)
        bar.setObjectName("dialogButtonBar")
        bar.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        bar.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        root.addWidget(bar, 0)

        for key, delta in ((Qt.Key.Key_Left, -1), (Qt.Key.Key_Right, 1)):
            sc = QShortcut(QKeySequence(key), self)
            sc.activated.connect(lambda d=delta: self._step_frame(d))
        for w in (self.range_slider, self.sharpness_curve, self.mode_combo):
            register_help_target(w, "batch_frame_range")
        self._sync_spin_labels_and_values()

    def result_range(self) -> BatchFrameRange:
        return self._config

    def _jump_stack(self, idx: int) -> None:
        if 0 <= idx < self.stack_combo.count():
            self.stack_combo.setCurrentIndex(idx)

    def _load_stack(self, stack_idx: int) -> None:
        if not (0 <= stack_idx < len(self._stacks)):
            return
        self._gen += 1
        self._frame_names = []
        self._current_index = 0
        self.range_slider.setEnabled(False)
        self.sharpness_curve.clear()
        self.canvas.set_pixmap(None)
        self.canvas.set_overlay_badge("")
        self.canvas.set_placeholder(trans.t("batch_range_loading_stack"))
        self.lbl_frame.setText("")
        self.lbl_sharpness_status.setText(trans.t("batch_range_loading_stack"))
        self.lbl_sharpness_status.show()
        self._worker.request_stack(self._gen, self._stacks[stack_idx])

    def _on_stack_listed(self, gen: int, names: list) -> None:
        if gen != self._gen or self._closing:
            return
        self._frame_names = list(names)
        total = len(self._frame_names)
        if total == 0:
            self.canvas.set_placeholder(trans.t("batch_range_empty_stack"))
            self.lbl_sharpness_status.hide()
            self._update_summary()
            return
        self.range_slider.setEnabled(total >= 2)
        self.range_slider.set_bounds(0, max(0, total - 1), min_span=max(0, min(self._min_frames - 1, total - 1)))
        lo_idx, hi_idx, _, _ = self._config.preview_indices(total, min_frames=self._min_frames)
        self.range_slider.set_range(lo_idx, hi_idx, emit=False)
        self._sync_spin_labels_and_values()
        if total >= 2:
            self.lbl_sharpness_status.setText(trans.t("batch_range_sharpness_progress").format(done=0, total=total))
            self.lbl_sharpness_status.show()
        else:
            self.lbl_sharpness_status.hide()
        self._select_preview_frame(lo_idx)
        self._update_summary()

    def _on_frame_ready(self, gen: int, index: int, image: Any, name: str) -> None:
        if gen != self._gen or self._closing or index != self._current_index:
            return
        if image is None:
            self.canvas.set_pixmap(None)
            self.canvas.set_placeholder(trans.t("converter_no_preview"))
        else:
            self.canvas.set_pixmap(cv2_to_pixmap(image))
        self._refresh_frame_badge(name)

    def _on_sharpness_updated(self, gen: int, scores: list, done: int, total: int) -> None:
        if gen != self._gen or self._closing or len(scores) != len(self._frame_names):
            return
        sources = [(name, "") for name in self._frame_names]
        self.sharpness_curve.set_data(scores, sources=sources)
        self.sharpness_curve.set_current(self._current_index)
        lo_idx, hi_idx = self.range_slider.range_values()
        self.sharpness_curve.set_highlight_range(lo_idx, hi_idx)
        if done >= total:
            self.lbl_sharpness_status.hide()
        else:
            self.lbl_sharpness_status.setText(trans.t("batch_range_sharpness_progress").format(done=done, total=total))
            self.lbl_sharpness_status.show()

    def _on_worker_failed(self, gen: int, error: str) -> None:
        if gen != self._gen or self._closing:
            return
        self.canvas.set_pixmap(None)
        self.canvas.set_placeholder(error)
        self.lbl_sharpness_status.hide()

    def _select_preview_frame(self, index: int) -> None:
        total = len(self._frame_names)
        if total == 0:
            return
        idx = max(0, min(total - 1, int(index)))
        self._current_index = idx
        self.sharpness_curve.set_current(idx)
        self.lbl_frame.setText(trans.t("batch_range_frame_counter").format(i=idx + 1, n=total))
        self.btn_prev.setEnabled(idx > 0)
        self.btn_next.setEnabled(idx < total - 1)
        self._refresh_frame_badge(self._frame_names[idx])
        self._worker.request_frame(self._gen, idx)

    def _step_frame(self, delta: int) -> None:
        if self._frame_names:
            self._select_preview_frame(self._current_index + delta)

    def _refresh_frame_badge(self, name: str) -> None:
        total = len(self._frame_names)
        if total == 0:
            return
        lo, hi = self._config.raw_bounds(total)
        idx = self._current_index
        if idx < lo or idx >= hi:
            state = trans.t("batch_range_badge_excluded")
        elif idx == lo:
            state = trans.t("batch_range_badge_start")
        elif idx == min(total, hi) - 1:
            state = trans.t("batch_range_badge_end")
        else:
            state = trans.t("batch_range_badge_kept")
        self.canvas.set_overlay_badge(f"#{idx + 1}/{total} · {name} · {state}")

    def _on_mode_changed(self) -> None:
        new_mode = self.mode_combo.currentData()
        if new_mode == self._mode or new_mode not in (MODE_RANGE, MODE_TRIM):
            return
        self._mode = new_mode
        if self._frame_names:
            lo, hi = self.range_slider.range_values()
            self._config = BatchFrameRange.from_slider_bounds(self._mode, lo, hi, len(self._frame_names))
        elif self._mode == MODE_TRIM:
            self._config = BatchFrameRange(mode=MODE_TRIM, trim_start=0, trim_end=0)
        else:
            self._config = BatchFrameRange(mode=MODE_RANGE, start=1, end=0)
        self._sync_spin_labels_and_values()
        self._update_summary()

    def _sync_spin_labels_and_values(self) -> None:
        with QSignalBlocker(self.spin_a), QSignalBlocker(self.spin_b):
            if self._mode == MODE_TRIM:
                self.lbl_start.setText(trans.t("batch_range_trim_start"))
                self.lbl_end.setText(trans.t("batch_range_trim_end"))
                self.spin_a.setRange(0, 99999)
                self.spin_b.setRange(0, 99999)
                self.spin_b.setSpecialValueText("")
                self.spin_a.setValue(self._config.trim_start)
                self.spin_b.setValue(self._config.trim_end)
            else:
                self.lbl_start.setText(trans.t("batch_range_start"))
                self.lbl_end.setText(trans.t("batch_range_end"))
                self.spin_a.setRange(1, 99999)
                self.spin_b.setRange(0, 99999)
                self.spin_b.setSpecialValueText(trans.t("batch_range_end_last"))
                self.spin_a.setValue(self._config.start)
                self.spin_b.setValue(self._config.end)

    def _on_slider_range_changed(self, lo: int, hi: int) -> None:
        if not self._frame_names:
            return
        self._config = BatchFrameRange.from_slider_bounds(self._mode, lo, hi, len(self._frame_names))
        self.sharpness_curve.set_highlight_range(lo, hi)
        self._sync_spin_labels_and_values()
        self._update_summary()
        self._refresh_frame_badge(self._frame_names[self._current_index])

    def _on_slider_handle_moved(self, _handle: str, val: int) -> None:
        self._select_preview_frame(val)

    def _on_spins_changed(self) -> None:
        a, b = self.spin_a.value(), self.spin_b.value()
        if self._mode == MODE_RANGE:
            if b > 0 and b < a:
                with QSignalBlocker(self.spin_b):
                    b = a
                    self.spin_b.setValue(b)
            self._config = BatchFrameRange(mode=MODE_RANGE, start=a, end=b)
        else:
            self._config = BatchFrameRange(mode=MODE_TRIM, trim_start=a, trim_end=b)
        if self._frame_names:
            lo_idx, hi_idx, _, _ = self._config.preview_indices(len(self._frame_names), min_frames=self._min_frames)
            self.range_slider.set_range(lo_idx, hi_idx, emit=False)
            self.sharpness_curve.set_highlight_range(lo_idx, hi_idx)
            self._refresh_frame_badge(self._frame_names[self._current_index])
        self._update_summary()

    def _reset_range(self) -> None:
        total = len(self._frame_names)
        if self._mode == MODE_TRIM:
            self._config = BatchFrameRange(mode=MODE_TRIM, trim_start=0, trim_end=0)
        else:
            self._config = BatchFrameRange(mode=MODE_RANGE, start=1, end=0)
        self._sync_spin_labels_and_values()
        if total > 0:
            self.range_slider.set_range(0, total - 1, emit=False)
            self.sharpness_curve.set_highlight_range(0, total - 1)
            self._refresh_frame_badge(self._frame_names[self._current_index])
        self._update_summary()

    def _update_summary(self) -> None:
        total = len(self._frame_names) or None
        self.lbl_summary.setText(format_range_summary(self._config, total=total, min_frames=self._min_frames))

    def _stop_worker(self) -> None:
        self._closing = True
        worker = getattr(self, "_worker", None)
        if worker is not None and not worker.stop():
            worker.setParent(None)
            _ORPHAN_RANGE_WORKERS.add(worker)

    def done(self, result: int) -> None:
        self._stop_worker()
        super().done(result)

    def closeEvent(self, event) -> None:  # noqa: N802
        self._stop_worker()
        super().closeEvent(event)


class BatchFrameRangeControls(QWidget):
    """Compact progressive-disclosure card embedded in BatchProcessingDialog's Options tab."""

    changed = pyqtSignal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._has_sources = False
        outer = make_vbox(self, margins=0, spacing=0)
        self.card, card_lay = make_group(trans.t("batch_range_group"), spacing=8)
        outer.addWidget(self.card)

        self.chk_enable = batch_controls.make_checkable(
            QCheckBox, "batch_range_enable", self._on_toggled, checked=False, tooltip_key="batch_range_enable_hint",
        )
        self.chk_enable.setProperty("controlId", "chk_batch_frame_range")
        card_lay.addWidget(self.chk_enable)

        self.body = QWidget(self.card)
        body_lay = make_vbox(self.body, margins=(20, 0, 0, 0), spacing=6)
        self.mode_combo = QComboBox(self.body)
        self.mode_combo.setProperty("controlId", "batch_frame_range_mode")
        self.mode_combo.addItem(trans.t("batch_range_mode_fixed"), MODE_RANGE)
        self.mode_combo.addItem(trans.t("batch_range_mode_trim"), MODE_TRIM)
        self.mode_combo.setToolTip(trans.t("batch_range_mode_hint"))
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        mode_row, _ = labeled_row(trans.t("batch_range_mode_label"), self.mode_combo)
        body_lay.addLayout(mode_row)

        self.range_row = QWidget(self.body)
        r_lay = make_hbox(self.range_row, margins=0, spacing=6)
        self.start_spin = batch_controls.make_spin(1, 99999, 1, slot=self._on_range_spin_changed, tooltip_key="batch_range_start_hint")
        self.start_spin.setProperty("controlId", "batch_frame_range_start")
        self.end_spin = batch_controls.make_spin(0, 99999, 0, slot=self._on_range_spin_changed, tooltip_key="batch_range_end_hint")
        self.end_spin.setSpecialValueText(trans.t("batch_range_end_last"))
        self.end_spin.setProperty("controlId", "batch_frame_range_end")
        r_lay.addWidget(QLabel(trans.t("batch_range_start"), self.range_row))
        r_lay.addWidget(self.start_spin)
        r_lay.addWidget(QLabel(trans.t("batch_range_end"), self.range_row))
        r_lay.addWidget(self.end_spin)
        r_lay.addStretch()
        body_lay.addWidget(self.range_row)

        self.trim_row = QWidget(self.body)
        t_lay = make_hbox(self.trim_row, margins=0, spacing=6)
        self.trim_start_spin = batch_controls.make_spin(0, 99999, 0, slot=self._emit_changed, tooltip_key="batch_range_trim_start_hint")
        self.trim_start_spin.setProperty("controlId", "batch_frame_trim_start")
        self.trim_end_spin = batch_controls.make_spin(0, 99999, 0, slot=self._emit_changed, tooltip_key="batch_range_trim_end_hint")
        self.trim_end_spin.setProperty("controlId", "batch_frame_trim_end")
        t_lay.addWidget(QLabel(trans.t("batch_range_trim_start"), self.trim_row))
        t_lay.addWidget(self.trim_start_spin)
        t_lay.addWidget(QLabel(trans.t("batch_range_trim_end"), self.trim_row))
        t_lay.addWidget(self.trim_end_spin)
        t_lay.addStretch()
        self.trim_row.hide()
        body_lay.addWidget(self.trim_row)

        action_row = make_hbox(spacing=8)
        self.btn_preview = make_button(
            trans.t("batch_range_preview_btn"),
            object_name="secondaryButton",
            control_id="btn_batch_frame_range_preview",
            tooltip=trans.t("batch_range_preview_hint"),
            parent=self.body,
        )
        self.summary_label = batch_controls.label("", wrap=True)
        self.summary_label.setProperty("controlId", "batch_frame_range_summary")
        action_row.addWidget(self.btn_preview)
        action_row.addWidget(self.summary_label, 1)
        body_lay.addLayout(action_row)

        self.body.hide()
        card_lay.addWidget(self.body)
        for w in (self.card, self.chk_enable, self.mode_combo, self.btn_preview):
            register_help_target(w, "batch_frame_range")
        self.sync_sources_available(False)
        self._refresh_summary()

    def frame_range(self) -> BatchFrameRange:
        if not self.chk_enable.isChecked():
            return BatchFrameRange()
        if self.mode_combo.currentData() == MODE_TRIM:
            return BatchFrameRange(
                mode=MODE_TRIM,
                trim_start=self.trim_start_spin.value(),
                trim_end=self.trim_end_spin.value(),
            )
        return BatchFrameRange(
            mode=MODE_RANGE,
            start=self.start_spin.value(),
            end=self.end_spin.value(),
        )

    def frame_range_dict(self) -> Optional[dict[str, Any]]:
        cfg = self.frame_range()
        return cfg.to_dict() if cfg.is_active else None

    def set_frame_range(self, cfg: BatchFrameRange) -> None:
        if cfg.mode == MODE_ALL:
            self.chk_enable.setChecked(False)
            return
        with QSignalBlocker(self.chk_enable), QSignalBlocker(self.mode_combo), \
                QSignalBlocker(self.start_spin), QSignalBlocker(self.end_spin), \
                QSignalBlocker(self.trim_start_spin), QSignalBlocker(self.trim_end_spin):
            self.chk_enable.setChecked(True)
            self.mode_combo.setCurrentIndex(self.mode_combo.findData(cfg.mode))
            if cfg.mode == MODE_TRIM:
                self.trim_start_spin.setValue(cfg.trim_start)
                self.trim_end_spin.setValue(cfg.trim_end)
            else:
                self.start_spin.setValue(cfg.start)
                self.end_spin.setValue(cfg.end)
        self._sync_visibility()
        self._emit_changed()

    def sync_for_dialog(self, batch_dialog) -> None:
        mode = batch_dialog.get_import_mode()
        has_sources = (
            bool(batch_dialog._folder_paths) if mode == "multiple_folders"
            else (bool(batch_dialog.single_folder_stacks) and not batch_dialog._adaptive_busy) if mode == "single_folder"
            else batch_dialog._ome_ready()
        )
        self.sync_sources_available(has_sources)
        from dialogs.batch_motion import sync_dialog_motion_sources
        sync_dialog_motion_sources(batch_dialog)

    def sync_sources_available(self, has_sources: bool) -> None:
        self._has_sources = bool(has_sources)
        self.btn_preview.setEnabled(self._has_sources)
        self.btn_preview.setToolTip(
            trans.t("batch_range_preview_hint") if self._has_sources else trans.t("batch_range_preview_no_sources")
        )

    def open_preview(self, batch_dialog) -> None:
        stacks, initial_idx = collect_batch_preview_stacks(batch_dialog)
        if not stacks:
            return
        fusion_off = (batch_dialog.fusion_combo.currentData() or "none") == "none"
        min_frames = 1 if fusion_off else 2
        preview = BatchFrameRangePreviewDialog(
            stacks,
            self.frame_range(),
            initial_stack_index=initial_idx,
            min_frames=min_frames,
            theme=styles.widget_theme(batch_dialog),
            parent=batch_dialog,
        )
        try:
            if preview.exec() == QDialog.DialogCode.Accepted:
                self.set_frame_range(preview.result_range())
        finally:
            preview.deleteLater()

    def _sync_visibility(self) -> None:
        enabled = self.chk_enable.isChecked()
        self.body.setVisible(enabled)
        is_trim = self.mode_combo.currentData() == MODE_TRIM
        self.range_row.setVisible(not is_trim)
        self.trim_row.setVisible(is_trim)

    def _on_toggled(self, _checked: bool) -> None:
        self._sync_visibility()
        self._emit_changed()

    def _on_mode_changed(self) -> None:
        self._sync_visibility()
        self._emit_changed()

    def _on_range_spin_changed(self) -> None:
        end_val = self.end_spin.value()
        if end_val > 0 and end_val < self.start_spin.value():
            with QSignalBlocker(self.end_spin):
                self.end_spin.setValue(self.start_spin.value())
        self._emit_changed()

    def _refresh_summary(self) -> None:
        self.summary_label.setText(format_range_summary(self.frame_range()))

    def _emit_changed(self) -> None:
        self._refresh_summary()
        self.changed.emit()
