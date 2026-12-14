"""Non-modal Watch Folder Monitor dialog for OpenFocus."""
from __future__ import annotations

import datetime
import os
from typing import Optional

from PyQt6.QtCore import QSignalBlocker, QSize, Qt
from PyQt6.QtGui import QColor, QFont, QFontMetrics, QPalette
import PyQt6.QtWidgets as _qt_widgets
from PyQt6.QtWidgets import (
    QAbstractItemView, QComboBox, QDialog, QFrame, QGridLayout, QHeaderView, QLabel,
    QLineEdit, QScrollArea, QSizePolicy, QSplitter, QStyledItemDelegate, QTableWidget,
    QTableWidgetItem, QWidget,
)

from constants import AI_BATCH_SIZE, REG_DOWNSCALE_WIDTH, TILE_BLOCK_SIZE, TILE_OVERLAP, TILE_THRESHOLD
from controllers.render_manager import _base_frame
from core.algorithms import FUSION_DEFAULT, fusion_algorithms, get_fusion
from core.capture_review import CaptureReport, compile_step_pattern
from core.raw_develop import load_raw_develop_settings
from core.watch_folder import FolderMonitorEngine, WatchFolderConfig
from locales import trans
from ui import styles as ui_styles
from ui._qt_builders import button_bar, make_button, make_group, make_hbox, make_vbox
from ui.algorithm_combo import apply_method_availability, desktop_alignment_lock_reason, fill_alignment_combo, fill_fusion_combo
from ui.context_help import register_help_target
from utils.design_tokens import WEIGHT, palette, ui_font_sizes
from utils.file_dialogs import FileDialog
from utils.logging_setup import get_logger
from utils.output_sharpen import DEFAULT_SHARPEN_STRENGTH
from utils.settings_store import get_settings, get_watch_folder_methods, save_watch_folder_methods, watch_folder_pair
from widgets.stepper import StepperSpinBox

logger = get_logger(__name__)

WATCH_INPUT_DIR_KEY = "watch_folder/input_dir"
WATCH_OUTPUT_DIR_KEY = "watch_folder/output_dir"
WATCH_SETTLE_KEY = "watch_folder/settle_seconds"
WATCH_FORMAT_KEY = "watch_folder/output_format"
WATCH_STEP_PATTERN_KEY = "watch_folder/capture_step_pattern"
WATCH_EXPECTED_FRAMES_KEY = "watch_folder/expected_frames"


class _WatchStatusDelegate(QStyledItemDelegate):
    def initStyleOption(self, option, index) -> None:
        super().initStyleOption(option, index)
        if (foreground := index.data(Qt.ItemDataRole.ForegroundRole)) is not None:
            colors = option.palette
            colors.setBrush(QPalette.ColorRole.HighlightedText, foreground)
            option.palette = colors


class WatchFolderDialog(QDialog):
    """Non-modal dialog to configure and monitor a watched capture folder."""

    def __init__(self, parent: Optional[QWidget] = None, *, engine: Optional[FolderMonitorEngine] = None, theme: Optional[str] = None) -> None:
        super().__init__(parent)
        self.parent_window = parent
        self.setModal(False)
        self.setObjectName("watchFolderDialog")
        self.resize(860, 740)
        self.setMinimumSize(680, 540)

        access = getattr(parent, "_desktop_access", None)
        self.engine = engine if engine is not None else FolderMonitorEngine(self, can_start_job=access.workspace_available if access is not None else None)
        self._theme = theme or ui_styles.widget_theme(parent) or ui_styles.CURRENT_THEME
        self._status_code, self._log_rows_meta, self._capture_findings, self._methods_pair = "idle", [], (), ""

        self._build_ui()
        self._wire_engine()
        self._load_preferences()
        self.watch_dir_edit.textChanged.connect(self._restore_pair_methods)
        self.output_dir_edit.textChanged.connect(self._restore_pair_methods)
        self.apply_theme(self._theme)
        self._sync_controls()

    def _build_ui(self) -> None:
        root = make_vbox(self, margins=(18, 16, 18, 16), spacing=12)
        header = make_hbox(spacing=12)
        title_col = make_vbox(spacing=2)
        self.lbl_title = QLabel()
        title_font = QFont(self.lbl_title.font())
        title_font.setPointSize(ui_font_sizes(ui_styles.CURRENT_FONT_SIZE)["title"])
        title_font.setBold(True)
        self.lbl_title.setFont(title_font)
        self.lbl_title.setObjectName("watchTitleLabel")
        self.lbl_subtitle = QLabel()
        self.lbl_subtitle.setObjectName("mutedLabel")
        self.lbl_subtitle.setWordWrap(True)
        self.lbl_subtitle.hide()
        title_col.addWidget(self.lbl_title)
        title_col.addWidget(self.lbl_subtitle)
        header.addLayout(title_col, 1)

        badges = make_hbox(spacing=8)
        self.lbl_processed, self.lbl_status_badge = QLabel(), QLabel()
        self.lbl_processed.setObjectName("watchCountBadge")
        self.lbl_status_badge.setObjectName("watchStatusBadge")
        for lbl in (self.lbl_processed, self.lbl_status_badge):
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            badges.addWidget(lbl)
        header.addLayout(badges)
        root.addLayout(header)

        self._main_splitter = QSplitter(Qt.Orientation.Vertical)
        self._main_splitter.setChildrenCollapsible(False)
        self._upper_scroll = QScrollArea()
        self._upper_scroll.setObjectName("watchConfigScroll")
        self._upper_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._upper_scroll.setWidgetResizable(True)
        self._upper_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._upper_content = QWidget()
        self._upper_content.setObjectName("watchConfigContent")
        upper_layout = make_vbox(self._upper_content, margins=(0, 0, 2, 0), spacing=10)

        self.dirs_group, dirs_grid = make_group("", QGridLayout, margins=12)
        dirs_grid.setHorizontalSpacing(10)
        dirs_grid.setVerticalSpacing(8)
        dirs_grid.setColumnStretch(1, 1)
        self.lbl_watch_dir, self.watch_dir_edit, self.btn_browse_watch = self._add_dir_row(dirs_grid, 0, "watch_dir_edit", self._browse_watch_dir)
        self.lbl_output_dir, self.output_dir_edit, self.btn_browse_output = self._add_dir_row(dirs_grid, 1, "watch_output_dir_edit", self._browse_output_dir)
        upper_layout.addWidget(self.dirs_group)

        self.settings_group, settings_grid = make_group("", QGridLayout, margins=12)
        settings_grid.setHorizontalSpacing(12)
        settings_grid.setVerticalSpacing(8)
        settings_grid.setColumnStretch(1, 1)
        settings_grid.setColumnStretch(3, 1)

        self.lbl_fusion, self.fusion_combo = QLabel(), self._method_combo("watch_fusion_combo")
        self._fill_fusion_combo()
        if (idx := self.fusion_combo.findData(FUSION_DEFAULT)) >= 0:
            self.fusion_combo.setCurrentIndex(idx)
        self.lbl_align, self.align_combo = QLabel(), self._method_combo("watch_align_combo")
        self.refresh_alignment_choices()
        self.lbl_format, self.format_combo = QLabel(), QComboBox()
        self.format_combo.setProperty("controlId", "watch_format_combo")
        self.format_combo.addItems(["PNG", "TIFF", "JPG", "BMP", "DNG"])
        self.format_combo.setCurrentText("PNG")

        self.lbl_settle, self.lbl_settle_unit = QLabel(), QLabel()
        settle_row = make_hbox(margins=0, spacing=6)
        self.settle_spin = StepperSpinBox(minimum=0.5, maximum=60.0, step=0.5, decimals=1, value=2.0)
        self.settle_spin.setProperty("controlId", "watch_settle_spin")
        settle_row.addWidget(self.settle_spin, 1)
        settle_row.addWidget(self.lbl_settle_unit)

        self.lbl_step_pattern, self.step_pattern_edit = QLabel(), QLineEdit()
        self.step_pattern_edit.setProperty("controlId", "watch_step_pattern_edit")
        self.step_pattern_edit.setPlaceholderText("capture_{step}.jpg")
        self.step_pattern_edit.setMaxLength(255)
        self.lbl_step_pattern.setBuddy(self.step_pattern_edit)

        self.lbl_expected_frames, self.expected_frames_spin = QLabel(), StepperSpinBox(maximum=999_999)
        self.expected_frames_spin.setProperty("controlId", "watch_expected_frames_spin")
        self.lbl_expected_frames.setBuddy(self.expected_frames_spin)

        for r, c, lbl, w in ((0, 0, self.lbl_fusion, self.fusion_combo), (0, 2, self.lbl_align, self.align_combo),
                             (1, 0, self.lbl_format, self.format_combo), (2, 0, self.lbl_step_pattern, self.step_pattern_edit),
                             (2, 2, self.lbl_expected_frames, self.expected_frames_spin)):
            settings_grid.addWidget(lbl, r, c)
            settings_grid.addWidget(w, r, c + 1)
        settings_grid.addWidget(self.lbl_settle, 1, 2)
        settings_grid.addLayout(settle_row, 1, 3)

        self._apply_method_availability()
        self._seed_methods_from_parent()
        upper_layout.addWidget(self.settings_group)

        controls, left_btns = button_bar((
            ("", self.start_monitoring, {"object_name": "primaryButton", "control_id": "watch_btn_start"}),
            ("", self.toggle_pause, {"control_id": "watch_btn_pause"}),
            ("", self.stop_monitoring, {"control_id": "watch_btn_stop"}),
        ), stretch_before=False)
        self.btn_start, self.btn_pause, self.btn_stop = left_btns
        controls.addStretch(1)
        self.btn_open_output = make_button("", self._open_output_folder, control_id="watch_btn_open_output")
        self.btn_clear_log = make_button("", self.clear_log, control_id="watch_btn_clear_log")
        controls.addWidget(self.btn_open_output)
        controls.addWidget(self.btn_clear_log)
        upper_layout.addLayout(controls)

        self.capture_group, capture_layout = make_group("", margins=(10, 8, 10, 10), spacing=6)
        self.capture_status = QLabel()
        self.capture_status.setTextFormat(Qt.TextFormat.PlainText)
        self.capture_status.setObjectName("mutedLabel")
        self.capture_status.setWordWrap(True)
        capture_layout.addWidget(self.capture_status)

        self.capture_table = QTableWidget(0, 3)
        self._configure_table(self.capture_table, "watch_capture_table", row_height=27,
                              modes=(QHeaderView.ResizeMode.Interactive, QHeaderView.ResizeMode.ResizeToContents, QHeaderView.ResizeMode.Stretch),
                              widths={0: 165})
        self.capture_table.setMaximumHeight(140)
        self.capture_table.setVisible(False)
        capture_layout.addWidget(self.capture_table)
        upper_layout.addWidget(self.capture_group)

        self._upper_scroll.setWidget(self._upper_content)
        self._upper_scroll.setMinimumHeight(200)
        self._upper_scroll.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self._main_splitter.addWidget(self._upper_scroll)

        self.log_group, log_layout = make_group("", margins=10, spacing=8)
        self.log_group.setMinimumHeight(200)
        self.activity_table = QTableWidget(0, 4)
        self._configure_table(self.activity_table, "watch_activity_table", row_height=30,
                              modes=(QHeaderView.ResizeMode.Fixed, QHeaderView.ResizeMode.Interactive,
                                     QHeaderView.ResizeMode.ResizeToContents, QHeaderView.ResizeMode.Stretch),
                              widths={0: 82, 1: 165})
        self.activity_table.setItemDelegateForColumn(2, _WatchStatusDelegate(self.activity_table))
        log_layout.addWidget(self.activity_table, 1)

        log_actions, (self.btn_retry,) = button_bar((("", self._retry_selected, {"control_id": "watch_btn_retry"}),),
                                                     stretch_before=False, stretch_after=True)
        self.activity_table.itemSelectionChanged.connect(self._sync_retry_action)
        log_layout.addLayout(log_actions)

        self._main_splitter.addWidget(self.log_group)
        self._main_splitter.setStretchFactor(0, 0)
        self._main_splitter.setStretchFactor(1, 1)
        root.addWidget(self._main_splitter, 1)

        for widget in (self.dirs_group, self.settings_group, self.step_pattern_edit, self.capture_table, self.activity_table):
            register_help_target(widget, "watch_folder")
        register_help_target(self.fusion_combo, "batch_methods")
        register_help_target(self.align_combo, "batch_methods")
        register_help_target(self.format_combo, "batch_output_format")
        register_help_target(self.settle_spin, "watch_settle")
        self._apply_static_texts()

    @staticmethod
    def _add_dir_row(grid: QGridLayout, row: int, control_id: str, slot):
        lbl, edit, btn = QLabel(), QLineEdit(), make_button("", slot)
        edit.setProperty("controlId", control_id)
        grid.addWidget(lbl, row, 0)
        grid.addWidget(edit, row, 1)
        grid.addWidget(btn, row, 2)
        return lbl, edit, btn

    @staticmethod
    def _method_combo(control_id: str) -> QComboBox:
        combo = QComboBox()
        combo.setProperty("controlId", control_id)
        combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        combo.setMinimumContentsLength(14)
        return combo

    @staticmethod
    def _configure_table(table: QTableWidget, control_id: str, *, row_height: int, modes, widths: dict[int, int]) -> None:
        table.setProperty("controlId", control_id)
        table.setMinimumHeight(96)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        table.setAlternatingRowColors(True)
        table.setWordWrap(False)
        table.setShowGrid(False)
        table.verticalHeader().setVisible(False)
        table.verticalHeader().setDefaultSectionSize(row_height)
        hdr = table.horizontalHeader()
        for col, mode in enumerate(modes):
            hdr.setSectionResizeMode(col, mode)
        for col, width in widths.items():
            table.setColumnWidth(col, width)

    def _fill_fusion_combo(self) -> None:
        fill_fusion_combo(self.fusion_combo, none_label="radio_no_fusion", none_hint="radio_no_fusion_hint", window=self.parent_window)

    def refresh_alignment_choices(self) -> None:
        fill_alignment_combo(self.align_combo, self.parent_window)

    def _apply_method_availability(self) -> None:
        try:
            from core.multi_focus_fusion import is_ai_fusion_available
            ai_available = bool(is_ai_fusion_available())
        except Exception:
            ai_available = False
        apply_method_availability(self.fusion_combo, fusion_algorithms(), self.parent_window, ai_available=ai_available)

    def _seed_methods_from_parent(self) -> None:
        if (w := self.parent_window) is None:
            return
        if callable(getter := getattr(w, 'current_fusion_method', None)) and (idx := self.fusion_combo.findData(getter())) >= 0:
            self.fusion_combo.setCurrentIndex(idx)
        if callable(getter := getattr(w, 'current_alignment_method', None)):
            self._select_alignment(getter())

    def _select_alignment(self, method: str) -> None:
        fill_alignment_combo(self.align_combo, self.parent_window, include_current=method)
        if (index := self.align_combo.findData(method)) >= 0:
            self.align_combo.setCurrentIndex(index)

    def _load_preferences(self) -> None:
        store = get_settings()
        for key, edit in ((WATCH_INPUT_DIR_KEY, self.watch_dir_edit), (WATCH_OUTPUT_DIR_KEY, self.output_dir_edit)):
            if val := str(store.value(key, "") or "").strip():
                edit.setText(val)
        try:
            self.settle_spin.setValue(max(0.5, min(60.0, float(store.value(WATCH_SETTLE_KEY, 2.0)))))
        except (TypeError, ValueError):
            self.settle_spin.setValue(2.0)
        try:
            self.expected_frames_spin.setValue(int(store.value(WATCH_EXPECTED_FRAMES_KEY, 0)))
        except (TypeError, ValueError, OverflowError):
            self.expected_frames_spin.setValue(0)
        fmt = str(store.value(WATCH_FORMAT_KEY, "PNG") or "PNG").upper()
        if self.format_combo.findText(fmt) >= 0:
            self.format_combo.setCurrentText(fmt)
        self.step_pattern_edit.setText(str(store.value(WATCH_STEP_PATTERN_KEY, "") or ""))
        self._restore_pair_methods()

    def _restore_pair_methods(self) -> None:
        pair = watch_folder_pair(self.watch_dir_edit.text().strip(), self.output_dir_edit.text().strip())
        if pair == self._methods_pair:
            return
        if self._methods_pair:
            self.fusion_combo.setCurrentIndex(self.fusion_combo.findData(FUSION_DEFAULT))
            self.align_combo.setCurrentIndex(0)
            self._seed_methods_from_parent()
            self.refresh_alignment_choices()
        self._methods_pair = pair
        if pair:
            methods = get_watch_folder_methods(get_settings(), pair)
            if isinstance(method := methods.get('fusion'), str):
                if (index := self.fusion_combo.findData(method)) >= 0 and self.fusion_combo.model().item(index).isEnabled():
                    self.fusion_combo.setCurrentIndex(index)
            if isinstance(method := methods.get('registration'), str):
                self._select_alignment(method)

    def _save_preferences(self) -> None:
        store = get_settings()
        for key, val in (
            (WATCH_INPUT_DIR_KEY, self.watch_dir_edit.text().strip()),
            (WATCH_OUTPUT_DIR_KEY, self.output_dir_edit.text().strip()),
            (WATCH_SETTLE_KEY, float(self.settle_spin.value())),
            (WATCH_EXPECTED_FRAMES_KEY, int(self.expected_frames_spin.value())),
            (WATCH_FORMAT_KEY, self.format_combo.currentText().upper()),
            (WATCH_STEP_PATTERN_KEY, self.step_pattern_edit.text().strip()),
        ):
            store.setValue(key, val)
        save_watch_folder_methods(store, self._methods_pair, self.fusion_combo.currentData(), self.align_combo.currentData())

    def _wire_engine(self) -> None:
        for sig, slot in (
            (self.engine.started, self._on_engine_started),
            (self.engine.stopped, self._on_engine_stopped),
            (self.engine.paused_changed, self._on_paused_changed),
            (self.engine.status_changed, self._on_status_changed),
            (self.engine.waiting_frames_changed, self._refresh_status_badge),
            (self.engine.stack_detected, self._on_stack_detected),
            (self.engine.stack_completed, self._on_stack_completed),
            (self.engine.stack_failed, self._on_stack_failed),
            (self.engine.stack_partial, self._on_stack_partial),
            (self.engine.stack_retry_resolved, self._on_stack_retry_resolved),
            (self.engine.retry_changed, self._sync_retry_action),
            (self.engine.capture_review.changed, self._show_capture_report),
        ):
            sig.connect(slot)

    def _browse_watch_dir(self) -> None:
        if path := FileDialog.getExistingDirectory(self, trans.t("watch_folder_input_label"), self.watch_dir_edit.text().strip()):
            self.watch_dir_edit.setText(path)
            if not self.output_dir_edit.text().strip():
                self.output_dir_edit.setText(os.path.join(path, "OpenFocus_Output"))

    def _browse_output_dir(self) -> None:
        start = self.output_dir_edit.text().strip() or self.watch_dir_edit.text().strip()
        if path := FileDialog.getExistingDirectory(self, trans.t("watch_folder_output_label"), start):
            self.output_dir_edit.setText(path)

    def build_config(self) -> WatchFolderConfig:
        w = self.parent_window
        fusion_method, alignment_method = str(self.fusion_combo.currentData() or FUSION_DEFAULT), str(self.align_combo.currentData() or "none")
        fusion_params, reg_params = getattr(w, "fusion_parameters_for", None), getattr(w, "registration_parameters_for", None)
        bright_opt = getattr(w, "brightness_option_for", None)
        base_correct = bright_opt("base_correct", fusion_method) if callable(bright_opt) else getattr(w, "base_frame_correct", False)
        exposure_match = bright_opt("exposure_match", fusion_method) if callable(bright_opt) else getattr(w, "exposure_match", True)
        output_dir = self.output_dir_edit.text().strip()
        fusion_spec = get_fusion(fusion_method) if fusion_method and fusion_method != "none" else None
        return WatchFolderConfig(
            watch_dir=self.watch_dir_edit.text().strip(), output_dir=output_dir,
            fusion_method=fusion_method, alignment_method=alignment_method,
            output_format=self.format_combo.currentText().lower(),
            settle_seconds=float(self.settle_spin.value()), expected_frames=int(self.expected_frames_spin.value()),
            filename_template=str(getattr(w, "output_filename_template", "") or ""),
            output_name_prefix=str(getattr(w, "output_name_prefix", "") or ""),
            play_sound=bool(getattr(w, "render_complete_sound", False)),
            ledger_path=os.path.join(output_dir, ".openfocus_watch_ledger.json") if output_dir else None,
            thread_count=int(getattr(w, "thread_count", 0) or 0),
            resource_preference=str(getattr(w, "resource_preference", "balanced") or "balanced"),
            use_gpu=bool(getattr(w, "use_gpu", True)),
            capture_step_pattern=self.step_pattern_edit.text().strip(),
            fusion_parameters=dict(fusion_params(fusion_method)) if callable(fusion_params) else {},
            registration_parameters=dict(reg_params(alignment_method)) if callable(reg_params) else {},
            reg_downscale_width=getattr(w, "reg_downscale_width", REG_DOWNSCALE_WIDTH),
            base_frame=_base_frame(fusion_method, base_correct),
            sort_mode="desc" if getattr(w, "stack_reverse_order", False) else "asc",
            exposure_match=bool(exposure_match), exposure_reference_index=getattr(w, "exposure_reference_index", None),
            exposure_match_rgb=bool(getattr(w, "exposure_match_rgb", False)),
            tile_enabled=((fusion_spec is None or fusion_spec.manual_tiling_supported) and bool(getattr(w, "tile_enabled", True))),
            tile_block_size=getattr(w, "tile_block_size", TILE_BLOCK_SIZE),
            tile_overlap=getattr(w, "tile_overlap", TILE_OVERLAP), tile_threshold=getattr(w, "tile_threshold", TILE_THRESHOLD),
            ai_batch_size=getattr(w, "ai_batch_size", AI_BATCH_SIZE),
            sharpen_output=bool(getattr(w, "sharpen_output", False)),
            sharpen_strength=getattr(w, "sharpen_strength", DEFAULT_SHARPEN_STRENGTH),
            defect_mask_path=str(getattr(w, "defect_mask_path", "") or ""),
            sensor_denoise=bool(getattr(w, "sensor_denoise", False)),
            auto_defect_repair=bool(getattr(w, "auto_defect_repair", False)),
            raw_develop=load_raw_develop_settings().to_dict(),
        )

    def start_monitoring(self) -> bool:
        watch_dir, output_dir = self.watch_dir_edit.text().strip(), self.output_dir_edit.text().strip()
        for invalid, err_key in (
            (not watch_dir or not os.path.isdir(watch_dir), "watch_folder_err_input"),
            (not output_dir, "watch_folder_err_output"),
            (bool(watch_dir and output_dir) and os.path.normcase(os.path.realpath(watch_dir)) == os.path.normcase(os.path.realpath(output_dir)), "watch_folder_err_same_dir"),
        ):
            if invalid:
                _qt_widgets.QMessageBox.warning(self, trans.t("watch_folder_title"), trans.t(err_key))
                return False
        if reason := desktop_alignment_lock_reason(self.parent_window, self.align_combo.currentData()):
            _qt_widgets.QMessageBox.warning(self, trans.t('watch_folder_title'), reason)
            return False
        config = self.build_config()
        try:
            compile_step_pattern(config.capture_step_pattern)
        except ValueError:
            _qt_widgets.QMessageBox.warning(self, trans.t("watch_folder_title"), trans.t("watch_capture_pattern_invalid"))
            return False
        self._save_preferences()
        try:
            self.engine.start(config)
        except Exception as exc:
            _qt_widgets.QMessageBox.critical(self, trans.t("msg_error"), str(exc))
            return False
        self._sync_controls()
        return True

    def toggle_pause(self) -> None:
        if self.engine.is_running:
            (self.engine.resume if self.engine.is_paused else self.engine.pause)()
            self._sync_controls()

    def stop_monitoring(self) -> None:
        self.engine.stop()
        self._sync_controls()

    def _open_output_folder(self) -> None:
        target = self.output_dir_edit.text().strip()
        if not target:
            return
        if not os.path.isdir(target):
            try:
                os.makedirs(target, exist_ok=True)
            except OSError:
                return
        try:
            from PyQt6.QtCore import QUrl
            from PyQt6.QtGui import QDesktopServices
            QDesktopServices.openUrl(QUrl.fromLocalFile(target))
        except Exception:
            logger.debug("Failed to open output folder", exc_info=True)

    def clear_log(self) -> None:
        retained = set()
        with QSignalBlocker(self.activity_table):
            for row in reversed(range(self.activity_table.rowCount())):
                job = self._log_rows_meta[row][2]
                if job is not None and job not in retained and self.engine.has_retry_job(job):
                    retained.add(job)
                    continue
                self._log_rows_meta.pop(row)
                self.activity_table.removeRow(row)
        self._sync_retry_action()

    def _selected_retry_job(self):
        selected = self.activity_table.selectionModel().selectedRows()
        return self._log_rows_meta[selected[0].row()][2] if selected else None

    def _sync_retry_action(self) -> None:
        job = self._selected_retry_job()
        self.btn_retry.setEnabled(job is not None and self.engine.can_retry(job))

    def _retry_selected(self) -> None:
        if (job := self._selected_retry_job()) is not None and self.engine.retry(job):
            self.add_log_entry(job.candidate.name, "watch_folder_event_retry_queued", "")

    def add_log_entry(
        self, stack_name: str, status_key: str, details: str, *, level: str = "info",
        job=None, skipped: int = 0, detail_key: str = "", count: int = 0,
        elapsed: float | None = None, timestamp: Optional[str] = None,
    ) -> None:
        ts = timestamp or datetime.datetime.now().strftime("%H:%M:%S")
        row = self.activity_table.rowCount()
        self.activity_table.insertRow(row)
        self._log_rows_meta.append((level, status_key, job, skipped))
        detail_data = (details, detail_key, count, elapsed)
        items = (QTableWidgetItem(ts), QTableWidgetItem(stack_name),
                 QTableWidgetItem(trans.t(status_key)), QTableWidgetItem(self._log_details(detail_data, skipped)))
        items[3].setData(Qt.ItemDataRole.UserRole, detail_data)
        items[3].setToolTip(items[3].text())
        items[0].setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        items[2].setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        for col, item in enumerate(items):
            self.activity_table.setItem(row, col, item)
        self._style_log_row(row, level)
        self.activity_table.scrollToBottom()
        if job is not None:
            selected = self._selected_retry_job()
            if selected is job or selected is None or not self.engine.can_retry(selected):
                self.activity_table.selectRow(row)
        self._sync_retry_action()

    @staticmethod
    def _log_details(detail_data: tuple[str, str, int, float | None], skipped: int) -> str:
        details, key, count, elapsed = detail_data
        if key:
            translated = trans.t(key).format(count=count)
            details = f"{details} · {translated}" if details else translated
        if elapsed is not None:
            details = f"{details} ({elapsed:.1f}s)"
        return f'{details} · {trans.t("watch_folder_skipped_inputs").format(count=skipped)}' if skipped else details

    def _style_log_row(self, row: int, level: str) -> None:
        tokens = palette(self._theme)
        color_key = {"success": "success", "error": "danger", "partial": "warning", "detected": "accent", "info": "textMuted"}.get(level, "text")
        if (status_item := self.activity_table.item(row, 2)) is not None:
            status_item.setForeground(QColor(tokens[color_key]))
            font = status_item.font()
            font.setBold(level in ("success", "error", "partial", "detected"))
            status_item.setFont(font)
            status_item.setSizeHint(QSize(QFontMetrics(font).horizontalAdvance(status_item.text()) + 24,
                                          self.activity_table.verticalHeader().defaultSectionSize()))

    def _on_engine_started(self, watch_dir: str) -> None:
        self.add_log_entry("—", "watch_folder_status_watching", watch_dir, level="info")
        self._sync_controls()

    def _on_engine_stopped(self) -> None:
        self.add_log_entry("—", "watch_folder_status_idle", "", detail_key="watch_folder_btn_stop", level="info")
        self._sync_controls()

    def _on_paused_changed(self, paused: bool) -> None:
        self.add_log_entry("—", "watch_folder_status_paused" if paused else "watch_folder_status_watching", "", level="info")
        self._sync_controls()

    def _on_status_changed(self, state: str) -> None:
        self._status_code = state
        self._refresh_status_badge()

    def _on_stack_detected(self, stack_name: str, frame_count: int) -> None:
        self.add_log_entry(stack_name, "watch_folder_event_detected", "", detail_key="render_queue_frames_count", count=frame_count, level="detected")

    def _on_stack_completed(self, stack_name: str, output_path: str, elapsed: float, file_count: int) -> None:
        self.lbl_processed.setText(trans.t("watch_folder_processed_count").format(count=self.engine.processed_count))
        config = self.engine.config
        writes_files = config is not None and config.fusion_method in (None, "", "none")
        self.add_log_entry(stack_name, "watch_folder_event_completed", os.path.basename(output_path),
                           detail_key="watch_folder_files_written" if writes_files else "", count=file_count, elapsed=elapsed, level="success")

    def _on_stack_retry_resolved(self, stack_name: str) -> None:
        self.add_log_entry(stack_name, "watch_folder_event_completed", "", level="success")

    def _on_stack_partial(self, job, output_path: str, elapsed: float, skipped: int) -> None:
        self.add_log_entry(job.candidate.name, "watch_folder_event_partial", f"{os.path.basename(output_path)} ({elapsed:.1f}s)", level="partial", job=job, skipped=skipped)

    def _on_stack_failed(self, stack_name: str, error_message: str, job) -> None:
        self.add_log_entry(stack_name, "watch_folder_event_failed", error_message, level="error", job=job)

    def _show_capture_report(self, report: CaptureReport, *, retranslate: bool = False) -> None:
        summary = [trans.t(
            "watch_capture_idle" if not self.engine.is_running else
            "watch_capture_paused" if self.engine.is_paused else
            "watch_capture_waiting" if not report.checked and not report.failed and not report.findings else
            "watch_capture_progress"
        ).format(checked=report.checked, total=report.selected_files)]
        for cond, text in (
            (report.failed, trans.t("watch_capture_failed")),
            (report.unavailable, trans.t("watch_capture_unavailable").format(count=report.unavailable)),
            (report.unnumbered_groups, trans.t("watch_capture_unnumbered").format(count=report.unnumbered_groups)),
            (report.selected_files < report.total_files or report.selected_groups < report.total_groups,
             trans.t("watch_capture_limit").format(frames=report.selected_files, total=report.total_files,
                                                 groups=report.selected_groups, all_groups=report.total_groups)),
            (report.hidden_findings, trans.t("watch_capture_more").format(count=report.hidden_findings)),
        ):
            if cond:
                summary.append(text)
        self.capture_status.setText(" ".join(summary))
        has_findings = bool(report.findings)
        if self.capture_table.isVisible() != has_findings:
            self.capture_table.setVisible(has_findings)
            self._sync_splitter_sizes()
        if self._capture_findings == report.findings and not retranslate:
            return
        self._capture_findings = report.findings
        self.capture_table.setRowCount(len(report.findings))
        for row, finding in enumerate(report.findings):
            detail = ((str(finding.first) if finding.first == finding.second else f"{finding.first}–{finding.second}")
                      if finding.kind == "gap" else f"{finding.first}  ↔  {finding.second}")
            for column, value in enumerate((finding.group, trans.t(f"watch_capture_{finding.kind}"), detail)):
                item = QTableWidgetItem(value)
                item.setToolTip(value)
                self.capture_table.setItem(row, column, item)

    def _sync_splitter_sizes(self) -> None:
        self._upper_content.ensurePolished()
        if self._upper_content.layout() is not None:
            self._upper_content.layout().activate()
        upper_hint = self._upper_content.sizeHint().height() + 4
        total_h = max(self.height() - 64, 460)
        upper_h = min(upper_hint, max(220, total_h - 210))
        self._main_splitter.setSizes([upper_h, max(210, total_h - upper_h)])

    def _sync_controls(self) -> None:
        running, paused = self.engine.is_running, self.engine.is_paused
        self.btn_start.setEnabled(not running)
        self.btn_pause.setEnabled(running)
        self.btn_pause.setText(trans.t("watch_folder_btn_resume" if paused else "watch_folder_btn_pause"))
        pause_hint = trans.t("watch_folder_pause_hint") if not paused else ""
        self.btn_pause.setToolTip(pause_hint)
        self.btn_pause.setAccessibleDescription(pause_hint)
        self.btn_stop.setEnabled(running)
        self._sync_retry_action()
        for widget in (self.watch_dir_edit, self.output_dir_edit, self.btn_browse_watch, self.btn_browse_output,
                       self.fusion_combo, self.align_combo, self.format_combo, self.settle_spin,
                       self.expected_frames_spin, self.step_pattern_edit):
            widget.setEnabled(not running)
        self._refresh_status_badge()
        self._show_capture_report(self.engine.capture_review.report)

    def _refresh_status_badge(self) -> None:
        tokens = palette(self._theme)
        key_map = {
            "idle": ("watch_folder_status_idle", tokens["textMuted"], tokens["surfaceActive"], tokens["border"]),
            "watching": ("watch_folder_status_watching", tokens["accentSoftText"], tokens["accentSoft"], tokens["accent"]),
            "paused": ("watch_folder_status_paused", tokens["textMuted"], tokens["surfaceActive"], tokens["border"]),
            "processing": ("watch_folder_status_processing", tokens["accentSoftText"], tokens["accentSoft"], tokens["accent"]),
        }
        t_key, fg, bg, border = key_map.get(self._status_code, key_map["idle"])
        count = self.engine.waiting_frames
        if self._status_code == "watching" and count:
            config = self.engine.config
            text = trans.t("watch_folder_wait_expected_frames").format(count=count, expected=max(config.min_frames, config.expected_frames))
            _, fg, bg, border = key_map["idle"]
        else:
            text = trans.t(t_key)
        self.lbl_status_badge.setText(text)
        self.lbl_status_badge.setStyleSheet(
            f"QLabel#watchStatusBadge {{ color: {fg}; background-color: {bg};"
            f" border: 1px solid {border}; border-radius: 10px; padding: 4px 12px; font-weight: 600; }}"
        )

    def apply_theme(self, theme: str = "light") -> None:
        """Apply Light, Dark, or Gray palette styling to this dialog."""
        self._theme = theme if theme in ("light", "dark", "gray") else "light"
        t, f = palette(self._theme), ui_font_sizes(ui_styles.CURRENT_FONT_SIZE)
        title_font = QFont(self.lbl_title.font())
        title_font.setPointSize(f["title"])
        title_font.setBold(True)
        self.lbl_title.setFont(title_font)
        self.setStyleSheet(f"""
            QDialog#watchFolderDialog {{ background-color: {t['bg']}; color: {t['text']}; }}
            QDialog#watchFolderDialog QScrollArea#watchConfigScroll,
            QDialog#watchFolderDialog QWidget#watchConfigContent {{ background: transparent; border: none; }}
            QDialog#watchFolderDialog QLabel#watchTitleLabel {{
                color: {t['text']}; font-size: {f['title']}pt; font-weight: {WEIGHT['semibold']}; background: transparent;
            }}
            QDialog#watchFolderDialog QLabel#watchCountBadge {{
                color: {t['textMuted']}; background-color: {t['surfaceSunken']};
                border: 1px solid {t['border']}; border-radius: 10px; padding: 4px 12px; font-weight: 500;
            }}
        """)
        self.settle_spin.reapply_theme()
        self.expected_frames_spin.reapply_theme()
        self._refresh_status_badge()
        self._sync_splitter_sizes()
        for row, (level, *_) in enumerate(self._log_rows_meta):
            self._style_log_row(row, level)

    def _apply_static_texts(self) -> None:
        self.setWindowTitle(trans.t("watch_folder_title"))
        for widget, key in (
            (self.lbl_title, "watch_folder_title"), (self.lbl_subtitle, "watch_folder_subtitle"),
            (self.lbl_watch_dir, "watch_folder_input_label"), (self.lbl_output_dir, "watch_folder_output_label"),
            (self.btn_browse_watch, "batch_btn_browse"), (self.btn_browse_output, "batch_btn_browse"),
            (self.lbl_fusion, "group_fusion"), (self.lbl_align, "group_registration"),
            (self.lbl_format, "watch_folder_format_label"), (self.lbl_settle, "watch_folder_settle_label"),
            (self.lbl_settle_unit, "watch_folder_settle_unit"), (self.lbl_step_pattern, "watch_capture_pattern"),
            (self.lbl_expected_frames, "watch_folder_expected_frames_label"), (self.btn_start, "watch_folder_btn_start"),
            (self.btn_stop, "watch_folder_btn_stop"), (self.btn_open_output, "watch_folder_btn_open_output"),
            (self.btn_clear_log, "watch_folder_btn_clear_log"), (self.btn_retry, "watch_folder_btn_retry"),
        ):
            widget.setText(trans.t(key))
        for box, key in ((self.dirs_group, "watch_folder_dirs_group"), (self.settings_group, "watch_folder_settings_group"),
                         (self.capture_group, "watch_capture_title"), (self.log_group, "watch_folder_log_group")):
            box.setTitle(trans.t(key))
        self.watch_dir_edit.setPlaceholderText(trans.t("watch_folder_input_placeholder"))
        self.output_dir_edit.setPlaceholderText(trans.t("watch_folder_output_placeholder"))
        self.expected_frames_spin.setSpecialValueText(trans.t("watch_folder_expected_frames_off"))
        self.lbl_title.setToolTip(trans.t("watch_folder_subtitle"))
        self.capture_group.setToolTip(trans.t("watch_capture_hint"))
        for widgets, hint_key in (((self.lbl_settle, self.settle_spin), "watch_folder_settle_hint"),
                                  ((self.lbl_step_pattern, self.step_pattern_edit), "watch_capture_pattern_hint"),
                                  ((self.lbl_expected_frames, self.expected_frames_spin), "watch_folder_expected_frames_hint")):
            hint = trans.t(hint_key)
            for w in widgets:
                w.setToolTip(hint)
        self.capture_table.setHorizontalHeaderLabels([
            trans.t("watch_folder_col_stack"), trans.t("watch_capture_col_finding"), trans.t("watch_folder_col_details"),
        ])
        self.activity_table.setHorizontalHeaderLabels([
            trans.t("watch_folder_col_time"), trans.t("watch_folder_col_stack"),
            trans.t("watch_folder_col_status"), trans.t("watch_folder_col_details"),
        ])
        self.lbl_processed.setText(trans.t("watch_folder_processed_count").format(count=self.engine.processed_count))

    def retranslate_ui(self) -> None:
        with QSignalBlocker(self.fusion_combo), QSignalBlocker(self.align_combo):
            self._fill_fusion_combo()
            self.refresh_alignment_choices()
            self._apply_method_availability()
        self._apply_static_texts()
        self._show_capture_report(self.engine.capture_review.report, retranslate=True)
        for row, (level, status_key, _, skipped) in enumerate(self._log_rows_meta):
            self.activity_table.item(row, 2).setText(trans.t(status_key))
            self._style_log_row(row, level)
            item = self.activity_table.item(row, 3)
            detail_data = item.data(Qt.ItemDataRole.UserRole)
            if skipped or detail_data[1]:
                details = self._log_details(detail_data, skipped)
                item.setText(details)
                item.setToolTip(details)
        self._sync_controls()

    def shutdown_running(self) -> bool:
        self.engine.stop()
        return self.engine.has_running_workers

    def closeEvent(self, event) -> None:
        self._save_preferences()
        self.engine.stop()
        super().closeEvent(event)
