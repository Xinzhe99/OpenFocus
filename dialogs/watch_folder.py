"""Non-modal Watch Folder Monitor dialog for OpenFocus."""
from __future__ import annotations

import datetime
import os
from typing import Optional

from PyQt6.QtCore import QSignalBlocker, QSize, Qt
from PyQt6.QtGui import QColor, QFont, QFontMetrics, QPalette
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QStyledItemDelegate,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from constants import AI_BATCH_SIZE, REG_DOWNSCALE_WIDTH, TILE_BLOCK_SIZE, TILE_OVERLAP, TILE_THRESHOLD
from controllers.render_manager import _base_frame
from core.algorithms import (
    FUSION_DEFAULT,
    fusion_algorithms,
    get_fusion,
    registration_algorithms,
)
from core.capture_review import CaptureReport, compile_step_pattern
from core.watch_folder import FolderMonitorEngine, WatchFolderConfig
from locales import trans
from ui.algorithm_combo import apply_method_availability, fill_fusion_combo
from ui.context_help import register_help_target
from utils.design_tokens import RADIUS, palette
from utils.file_dialogs import FileDialog
from utils.settings_store import (
    get_settings,
    get_watch_folder_methods,
    save_watch_folder_methods,
    watch_folder_pair,
)
from utils.output_sharpen import DEFAULT_SHARPEN_STRENGTH
from widgets.stepper import StepperSpinBox

WATCH_INPUT_DIR_KEY = "watch_folder/input_dir"
WATCH_OUTPUT_DIR_KEY = "watch_folder/output_dir"
WATCH_SETTLE_KEY = "watch_folder/settle_seconds"
WATCH_FORMAT_KEY = "watch_folder/output_format"
WATCH_STEP_PATTERN_KEY = "watch_folder/capture_step_pattern"
WATCH_EXPECTED_FRAMES_KEY = "watch_folder/expected_frames"


class _WatchStatusDelegate(QStyledItemDelegate):
    def initStyleOption(self, option, index) -> None:
        super().initStyleOption(option, index)
        foreground = index.data(Qt.ItemDataRole.ForegroundRole)
        if foreground is not None:
            colors = option.palette
            colors.setBrush(QPalette.ColorRole.HighlightedText, foreground)
            option.palette = colors


class WatchFolderDialog(QDialog):
    """Non-modal dialog to configure and monitor a watched capture folder."""

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        *,
        engine: Optional[FolderMonitorEngine] = None,
        theme: Optional[str] = None,
    ) -> None:
        super().__init__(parent)
        self.parent_window = parent
        self.setModal(False)
        self.setObjectName("watchFolderDialog")
        self.setWindowTitle(trans.t("watch_folder_title"))
        self.resize(780, 720)
        self.setMinimumSize(640, 500)

        access = getattr(parent, "_desktop_access", None)
        self.engine = engine if engine is not None else FolderMonitorEngine(
            self, can_start_job=access.workspace_available if access is not None else None)
        self._theme = theme or getattr(parent, "ui_theme", None) or "light"
        self._status_code = "idle"
        self._log_rows_meta: list[tuple[str, str, object, int]] = []
        self._capture_findings = ()
        self._methods_pair = ""

        self._build_ui()
        self._wire_engine()
        self._load_preferences()
        self.watch_dir_edit.textChanged.connect(self._restore_pair_methods)
        self.output_dir_edit.textChanged.connect(self._restore_pair_methods)
        self.apply_theme(self._theme)
        self._sync_controls()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(12)

        # ---- Header banner -----------------------------------------------
        header = QHBoxLayout()
        header.setSpacing(12)

        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        self.lbl_title = QLabel(trans.t("watch_folder_title"))
        title_font = QFont(self.lbl_title.font())
        title_font.setPointSize(13)
        title_font.setBold(True)
        self.lbl_title.setFont(title_font)
        self.lbl_title.setObjectName("watchTitleLabel")
        self.lbl_title.setToolTip(trans.t("watch_folder_subtitle"))
        title_col.addWidget(self.lbl_title)

        self.lbl_subtitle = QLabel(trans.t("watch_folder_subtitle"))
        self.lbl_subtitle.setObjectName("mutedLabel")
        self.lbl_subtitle.setWordWrap(True)
        self.lbl_subtitle.hide()
        title_col.addWidget(self.lbl_subtitle)
        header.addLayout(title_col, 1)

        badges = QHBoxLayout()
        badges.setSpacing(8)
        self.lbl_processed = QLabel(
            trans.t("watch_folder_processed_count").format(count=0)
        )
        self.lbl_processed.setObjectName("watchCountBadge")
        self.lbl_processed.setAlignment(Qt.AlignmentFlag.AlignCenter)
        badges.addWidget(self.lbl_processed)

        self.lbl_status_badge = QLabel(trans.t("watch_folder_status_idle"))
        self.lbl_status_badge.setObjectName("watchStatusBadge")
        self.lbl_status_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        badges.addWidget(self.lbl_status_badge)
        header.addLayout(badges)
        root.addLayout(header)

        # ---- Folders group -----------------------------------------------
        self.dirs_group = QGroupBox(trans.t("watch_folder_dirs_group"))
        dirs_grid = QGridLayout(self.dirs_group)
        dirs_grid.setContentsMargins(12, 12, 12, 12)
        dirs_grid.setHorizontalSpacing(10)
        dirs_grid.setVerticalSpacing(8)
        dirs_grid.setColumnStretch(1, 1)

        self.lbl_watch_dir = QLabel(trans.t("watch_folder_input_label"))
        self.watch_dir_edit = QLineEdit()
        self.watch_dir_edit.setPlaceholderText(
            trans.t("watch_folder_input_placeholder")
        )
        self.watch_dir_edit.setProperty("controlId", "watch_dir_edit")
        self.btn_browse_watch = QPushButton(trans.t("batch_btn_browse"))
        self.btn_browse_watch.clicked.connect(self._browse_watch_dir)
        dirs_grid.addWidget(self.lbl_watch_dir, 0, 0)
        dirs_grid.addWidget(self.watch_dir_edit, 0, 1)
        dirs_grid.addWidget(self.btn_browse_watch, 0, 2)

        self.lbl_output_dir = QLabel(trans.t("watch_folder_output_label"))
        self.output_dir_edit = QLineEdit()
        self.output_dir_edit.setPlaceholderText(
            trans.t("watch_folder_output_placeholder")
        )
        self.output_dir_edit.setProperty("controlId", "watch_output_dir_edit")
        self.btn_browse_output = QPushButton(trans.t("batch_btn_browse"))
        self.btn_browse_output.clicked.connect(self._browse_output_dir)
        dirs_grid.addWidget(self.lbl_output_dir, 1, 0)
        dirs_grid.addWidget(self.output_dir_edit, 1, 1)
        dirs_grid.addWidget(self.btn_browse_output, 1, 2)

        root.addWidget(self.dirs_group)

        # ---- Processing settings group -----------------------------------
        self.settings_group = QGroupBox(trans.t("watch_folder_settings_group"))
        settings_grid = QGridLayout(self.settings_group)
        settings_grid.setContentsMargins(12, 12, 12, 12)
        settings_grid.setHorizontalSpacing(12)
        settings_grid.setVerticalSpacing(8)
        settings_grid.setColumnStretch(1, 1)
        settings_grid.setColumnStretch(3, 1)

        self.lbl_fusion = QLabel(trans.t("group_fusion"))
        self.fusion_combo = QComboBox()
        self.fusion_combo.setProperty("controlId", "watch_fusion_combo")
        self._fill_fusion_combo()
        idx = self.fusion_combo.findData(FUSION_DEFAULT)
        if idx >= 0:
            self.fusion_combo.setCurrentIndex(idx)
        settings_grid.addWidget(self.lbl_fusion, 0, 0)
        settings_grid.addWidget(self.fusion_combo, 0, 1)

        self.lbl_align = QLabel(trans.t("group_registration"))
        self.align_combo = QComboBox()
        self.align_combo.setProperty("controlId", "watch_align_combo")
        for spec in registration_algorithms():
            self.align_combo.addItem(trans.t(spec.label_key), spec.id)
            if spec.hint_key:
                self.align_combo.setItemData(
                    self.align_combo.count() - 1,
                    trans.t(spec.hint_key),
                    Qt.ItemDataRole.ToolTipRole,
                )
        settings_grid.addWidget(self.lbl_align, 0, 2)
        settings_grid.addWidget(self.align_combo, 0, 3)

        self.lbl_format = QLabel(trans.t("watch_folder_format_label"))
        self.format_combo = QComboBox()
        self.format_combo.setProperty("controlId", "watch_format_combo")
        self.format_combo.addItems(["PNG", "TIFF", "JPG", "BMP", "DNG"])
        self.format_combo.setCurrentText("PNG")
        settings_grid.addWidget(self.lbl_format, 1, 0)
        settings_grid.addWidget(self.format_combo, 1, 1)

        self.lbl_settle = QLabel(trans.t("watch_folder_settle_label"))
        self.lbl_settle.setToolTip(trans.t("watch_folder_settle_hint"))
        settle_row = QHBoxLayout()
        settle_row.setContentsMargins(0, 0, 0, 0)
        settle_row.setSpacing(6)
        self.settle_spin = StepperSpinBox(
            minimum=0.5, maximum=60.0, step=0.5, decimals=1, value=2.0
        )
        self.settle_spin.setProperty("controlId", "watch_settle_spin")
        self.settle_spin.setToolTip(trans.t("watch_folder_settle_hint"))
        settle_row.addWidget(self.settle_spin, 1)
        self.lbl_settle_unit = QLabel(trans.t("watch_folder_settle_unit"))
        settle_row.addWidget(self.lbl_settle_unit)
        settings_grid.addWidget(self.lbl_settle, 1, 2)
        settings_grid.addLayout(settle_row, 1, 3)

        self.lbl_step_pattern = QLabel(trans.t("watch_capture_pattern"))
        self.step_pattern_edit = QLineEdit()
        self.step_pattern_edit.setProperty("controlId", "watch_step_pattern_edit")
        self.step_pattern_edit.setPlaceholderText("capture_{step}.jpg")
        self.step_pattern_edit.setMaxLength(255)
        self.lbl_step_pattern.setBuddy(self.step_pattern_edit)
        pattern_hint = trans.t("watch_capture_pattern_hint")
        self.lbl_step_pattern.setToolTip(pattern_hint)
        self.step_pattern_edit.setToolTip(pattern_hint)
        settings_grid.addWidget(self.lbl_step_pattern, 2, 0)
        settings_grid.addWidget(self.step_pattern_edit, 2, 1, 1, 3)

        self.lbl_expected_frames = QLabel()
        self.expected_frames_spin = StepperSpinBox(maximum=999_999)
        self.expected_frames_spin.setProperty("controlId", "watch_expected_frames_spin")
        self.lbl_expected_frames.setBuddy(self.expected_frames_spin)
        self._translate_expected_frames_control()
        settings_grid.addWidget(self.lbl_expected_frames, 3, 0)
        settings_grid.addWidget(self.expected_frames_spin, 3, 1)

        self._apply_method_availability()
        self._seed_methods_from_parent()
        root.addWidget(self.settings_group)

        # ---- Controls bar ------------------------------------------------
        controls = QHBoxLayout()
        controls.setSpacing(8)

        self.btn_start = QPushButton(trans.t("watch_folder_btn_start"))
        self.btn_start.setObjectName("primaryButton")
        self.btn_start.setProperty("controlId", "watch_btn_start")
        self.btn_start.clicked.connect(self.start_monitoring)
        controls.addWidget(self.btn_start)

        self.btn_pause = QPushButton(trans.t("watch_folder_btn_pause"))
        self.btn_pause.setProperty("controlId", "watch_btn_pause")
        self.btn_pause.clicked.connect(self.toggle_pause)
        controls.addWidget(self.btn_pause)

        self.btn_stop = QPushButton(trans.t("watch_folder_btn_stop"))
        self.btn_stop.setProperty("controlId", "watch_btn_stop")
        self.btn_stop.clicked.connect(self.stop_monitoring)
        controls.addWidget(self.btn_stop)

        controls.addStretch(1)

        self.btn_open_output = QPushButton(trans.t("watch_folder_btn_open_output"))
        self.btn_open_output.setProperty("controlId", "watch_btn_open_output")
        self.btn_open_output.clicked.connect(self._open_output_folder)
        controls.addWidget(self.btn_open_output)

        self.btn_clear_log = QPushButton(trans.t("watch_folder_btn_clear_log"))
        self.btn_clear_log.setProperty("controlId", "watch_btn_clear_log")
        self.btn_clear_log.clicked.connect(self.clear_log)
        controls.addWidget(self.btn_clear_log)

        root.addLayout(controls)

        self.capture_group = QGroupBox(trans.t("watch_capture_title"))
        self.capture_group.setToolTip(trans.t("watch_capture_hint"))
        capture_layout = QVBoxLayout(self.capture_group)
        capture_layout.setContentsMargins(10, 8, 10, 10)
        self.capture_status = QLabel()
        self.capture_status.setTextFormat(Qt.TextFormat.PlainText)
        self.capture_status.setObjectName("mutedLabel")
        self.capture_status.setWordWrap(True)
        capture_layout.addWidget(self.capture_status)

        self.capture_table = QTableWidget(0, 3)
        self.capture_table.setProperty("controlId", "watch_capture_table")
        self._translate_capture_headers()
        self.capture_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.capture_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.capture_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.capture_table.setAlternatingRowColors(True)
        self.capture_table.setWordWrap(False)
        self.capture_table.setShowGrid(False)
        self.capture_table.verticalHeader().hide()
        self.capture_table.verticalHeader().setDefaultSectionSize(27)
        capture_header = self.capture_table.horizontalHeader()
        capture_header.setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
        capture_header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        capture_header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.capture_table.setColumnWidth(0, 165)
        self.capture_table.setFixedHeight(140)
        capture_layout.addWidget(self.capture_table)
        root.addWidget(self.capture_group)

        # ---- Activity Log Table ------------------------------------------
        self.log_group = QGroupBox(trans.t("watch_folder_log_group"))
        log_layout = QVBoxLayout(self.log_group)
        log_layout.setContentsMargins(10, 10, 10, 10)

        self.activity_table = QTableWidget(0, 4)
        self.activity_table.setProperty("controlId", "watch_activity_table")
        self.activity_table.setHorizontalHeaderLabels([
            trans.t("watch_folder_col_time"),
            trans.t("watch_folder_col_stack"),
            trans.t("watch_folder_col_status"),
            trans.t("watch_folder_col_details"),
        ])
        self.activity_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.activity_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.activity_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.activity_table.setItemDelegateForColumn(2, _WatchStatusDelegate(self.activity_table))
        self.activity_table.setAlternatingRowColors(True)
        self.activity_table.setWordWrap(False)
        self.activity_table.verticalHeader().setVisible(False)
        self.activity_table.verticalHeader().setDefaultSectionSize(30)
        self.activity_table.setShowGrid(False)
        hdr = self.activity_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Interactive)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.activity_table.setColumnWidth(0, 82)
        self.activity_table.setColumnWidth(1, 165)

        log_layout.addWidget(self.activity_table, 1)
        log_actions = QHBoxLayout()
        self.btn_retry = QPushButton(trans.t("watch_folder_btn_retry"))
        self.btn_retry.setProperty("controlId", "watch_btn_retry")
        self.btn_retry.clicked.connect(self._retry_selected)
        self.activity_table.itemSelectionChanged.connect(self._sync_retry_action)
        log_actions.addWidget(self.btn_retry)
        log_actions.addStretch(1)
        log_layout.addLayout(log_actions)
        root.addWidget(self.log_group, 1)
        register_help_target(self.dirs_group, "watch_folder")
        register_help_target(self.settings_group, "watch_folder")
        register_help_target(self.fusion_combo, "batch_methods")
        register_help_target(self.align_combo, "batch_methods")
        register_help_target(self.format_combo, "batch_output_format")
        register_help_target(self.settle_spin, "watch_settle")
        register_help_target(self.step_pattern_edit, "watch_folder")
        register_help_target(self.capture_table, "watch_folder")
        register_help_target(self.activity_table, "watch_folder")

    def _fill_fusion_combo(self) -> None:
        fill_fusion_combo(
            self.fusion_combo,
            none_label="radio_no_fusion",
            none_hint="radio_no_fusion_hint",
            window=self.parent_window,
        )

    def _apply_method_availability(self) -> None:
        try:
            from core.multi_focus_fusion import is_ai_fusion_available
            ai_available = bool(is_ai_fusion_available())
        except Exception:
            ai_available = False
        apply_method_availability(
            self.fusion_combo,
            fusion_algorithms(),
            self.parent_window,
            ai_available=ai_available,
        )
        apply_method_availability(
            self.align_combo,
            registration_algorithms(),
            self.parent_window,
            alignment=True,
        )

    def _seed_methods_from_parent(self) -> None:
        w = self.parent_window
        if w is None:
            return
        get_f = getattr(w, "current_fusion_method", None)
        if callable(get_f):
            idx = self.fusion_combo.findData(get_f())
            if idx >= 0:
                self.fusion_combo.setCurrentIndex(idx)
        get_a = getattr(w, "current_alignment_method", None)
        if callable(get_a):
            idx = self.align_combo.findData(get_a())
            if idx >= 0:
                self.align_combo.setCurrentIndex(idx)

    def _load_preferences(self) -> None:
        store = get_settings()
        watch_dir = str(store.value(WATCH_INPUT_DIR_KEY, "") or "").strip()
        output_dir = str(store.value(WATCH_OUTPUT_DIR_KEY, "") or "").strip()
        if watch_dir:
            self.watch_dir_edit.setText(watch_dir)
        if output_dir:
            self.output_dir_edit.setText(output_dir)
        try:
            settle = float(store.value(WATCH_SETTLE_KEY, 2.0))
            self.settle_spin.setValue(max(0.5, min(60.0, settle)))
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
        self._methods_pair = pair
        if pair:
            methods = get_watch_folder_methods(get_settings(), pair)
            for combo, name in ((self.fusion_combo, "fusion"), (self.align_combo, "registration")):
                method = methods.get(name)
                if isinstance(method, str):
                    index = combo.findData(method)
                    if index >= 0 and combo.model().item(index).isEnabled():
                        combo.setCurrentIndex(index)

    def _save_preferences(self) -> None:
        store = get_settings()
        store.setValue(WATCH_INPUT_DIR_KEY, self.watch_dir_edit.text().strip())
        store.setValue(WATCH_OUTPUT_DIR_KEY, self.output_dir_edit.text().strip())
        store.setValue(WATCH_SETTLE_KEY, float(self.settle_spin.value()))
        store.setValue(WATCH_EXPECTED_FRAMES_KEY, int(self.expected_frames_spin.value()))
        store.setValue(WATCH_FORMAT_KEY, self.format_combo.currentText().upper())
        store.setValue(WATCH_STEP_PATTERN_KEY, self.step_pattern_edit.text().strip())
        save_watch_folder_methods(
            store, self._methods_pair, self.fusion_combo.currentData(), self.align_combo.currentData(),
        )

    def _wire_engine(self) -> None:
        self.engine.started.connect(self._on_engine_started)
        self.engine.stopped.connect(self._on_engine_stopped)
        self.engine.paused_changed.connect(self._on_paused_changed)
        self.engine.status_changed.connect(self._on_status_changed)
        self.engine.waiting_frames_changed.connect(self._refresh_status_badge)
        self.engine.stack_detected.connect(self._on_stack_detected)
        self.engine.stack_completed.connect(self._on_stack_completed)
        self.engine.stack_failed.connect(self._on_stack_failed)
        self.engine.stack_partial.connect(self._on_stack_partial)
        self.engine.stack_retry_resolved.connect(self._on_stack_retry_resolved)
        self.engine.retry_changed.connect(self._sync_retry_action)
        self.engine.capture_review.changed.connect(self._show_capture_report)

    def _browse_watch_dir(self) -> None:
        path = FileDialog.getExistingDirectory(
            self,
            trans.t("watch_folder_input_label"),
            self.watch_dir_edit.text().strip(),
        )
        if path:
            self.watch_dir_edit.setText(path)
            if not self.output_dir_edit.text().strip():
                self.output_dir_edit.setText(os.path.join(path, "OpenFocus_Output"))

    def _browse_output_dir(self) -> None:
        path = FileDialog.getExistingDirectory(
            self,
            trans.t("watch_folder_output_label"),
            self.output_dir_edit.text().strip() or self.watch_dir_edit.text().strip(),
        )
        if path:
            self.output_dir_edit.setText(path)

    def build_config(self) -> WatchFolderConfig:
        w = self.parent_window
        fusion_method = str(self.fusion_combo.currentData() or FUSION_DEFAULT)
        alignment_method = str(self.align_combo.currentData() or "none")
        fusion_parameters = getattr(w, "fusion_parameters_for", None)
        registration_parameters = getattr(w, "registration_parameters_for", None)
        brightness_option = getattr(w, "brightness_option_for", None)
        base_correct = (brightness_option("base_correct", fusion_method) if callable(brightness_option)
                        else getattr(w, "base_frame_correct", False))
        exposure_match = (brightness_option("exposure_match", fusion_method) if callable(brightness_option)
                          else getattr(w, "exposure_match", True))
        output_dir = self.output_dir_edit.text().strip()
        ledger = os.path.join(output_dir, ".openfocus_watch_ledger.json") if output_dir else None
        fusion_spec = (
            get_fusion(fusion_method)
            if fusion_method and fusion_method != "none"
            else None
        )
        return WatchFolderConfig(
            watch_dir=self.watch_dir_edit.text().strip(),
            output_dir=output_dir,
            fusion_method=fusion_method,
            alignment_method=alignment_method,
            output_format=self.format_combo.currentText().lower(),
            settle_seconds=float(self.settle_spin.value()),
            expected_frames=int(self.expected_frames_spin.value()),
            filename_template=str(getattr(w, "output_filename_template", "") or ""),
            output_name_prefix=str(getattr(w, "output_name_prefix", "") or ""),
            play_sound=bool(getattr(w, "render_complete_sound", False)),
            ledger_path=ledger,
            thread_count=int(getattr(w, "thread_count", 0) or 0),
            resource_preference=str(getattr(w, "resource_preference", "balanced") or "balanced"),
            use_gpu=bool(getattr(w, "use_gpu", True)),
            capture_step_pattern=self.step_pattern_edit.text().strip(),
            fusion_parameters=dict(fusion_parameters(fusion_method)) if callable(fusion_parameters) else {},
            registration_parameters=(dict(registration_parameters(alignment_method))
                                     if callable(registration_parameters) else {}),
            reg_downscale_width=getattr(w, "reg_downscale_width", REG_DOWNSCALE_WIDTH),
            base_frame=_base_frame(fusion_method, base_correct),
            sort_mode="desc" if getattr(w, "stack_reverse_order", False) else "asc",
            exposure_match=bool(exposure_match),
            exposure_reference_index=getattr(w, "exposure_reference_index", None),
            exposure_match_rgb=bool(getattr(w, "exposure_match_rgb", False)),
            tile_enabled=((fusion_spec is None or fusion_spec.manual_tiling_supported)
                          and bool(getattr(w, "tile_enabled", True))),
            tile_block_size=getattr(w, "tile_block_size", TILE_BLOCK_SIZE),
            tile_overlap=getattr(w, "tile_overlap", TILE_OVERLAP),
            tile_threshold=getattr(w, "tile_threshold", TILE_THRESHOLD),
            ai_batch_size=getattr(w, "ai_batch_size", AI_BATCH_SIZE),
            sharpen_output=bool(getattr(w, "sharpen_output", False)),
            sharpen_strength=getattr(w, "sharpen_strength", DEFAULT_SHARPEN_STRENGTH),
            defect_mask_path=str(getattr(w, "defect_mask_path", "") or ""),
            sensor_denoise=bool(getattr(w, "sensor_denoise", False)),
            auto_defect_repair=bool(getattr(w, "auto_defect_repair", False)),
        )

    def start_monitoring(self) -> bool:
        watch_dir = self.watch_dir_edit.text().strip()
        output_dir = self.output_dir_edit.text().strip()
        if not watch_dir or not os.path.isdir(watch_dir):
            QMessageBox.warning(
                self,
                trans.t("watch_folder_title"),
                trans.t("watch_folder_err_input"),
            )
            return False
        if not output_dir:
            QMessageBox.warning(
                self,
                trans.t("watch_folder_title"),
                trans.t("watch_folder_err_output"),
            )
            return False
        if os.path.normcase(os.path.realpath(watch_dir)) == os.path.normcase(
            os.path.realpath(output_dir)
        ):
            QMessageBox.warning(
                self,
                trans.t("watch_folder_title"),
                trans.t("watch_folder_err_same_dir"),
            )
            return False
        config = self.build_config()
        try:
            compile_step_pattern(config.capture_step_pattern)
        except ValueError:
            QMessageBox.warning(self, trans.t("watch_folder_title"), trans.t("watch_capture_pattern_invalid"))
            return False
        self._save_preferences()
        try:
            self.engine.start(config)
        except Exception as exc:
            QMessageBox.critical(self, trans.t("msg_error"), str(exc))
            return False
        self._sync_controls()
        return True

    def toggle_pause(self) -> None:
        if not self.engine.is_running:
            return
        if self.engine.is_paused:
            self.engine.resume()
        else:
            self.engine.pause()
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
            pass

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
        job = self._selected_retry_job()
        if job is not None and self.engine.retry(job):
            self.add_log_entry(job.candidate.name, "watch_folder_event_retry_queued", "")

    def add_log_entry(
        self,
        stack_name: str,
        status_key: str,
        details: str,
        *,
        level: str = "info",
        job=None,
        skipped: int = 0,
        detail_key: str = "",
        count: int = 0,
        elapsed: float | None = None,
        timestamp: Optional[str] = None,
    ) -> None:
        ts = timestamp or datetime.datetime.now().strftime("%H:%M:%S")
        row = self.activity_table.rowCount()
        self.activity_table.insertRow(row)
        self._log_rows_meta.append((level, status_key, job, skipped))
        detail_data = (details, detail_key, count, elapsed)

        items = (
            QTableWidgetItem(ts),
            QTableWidgetItem(stack_name),
            QTableWidgetItem(trans.t(status_key)),
            QTableWidgetItem(self._log_details(detail_data, skipped)),
        )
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
        if skipped:
            return f'{details} · {trans.t("watch_folder_skipped_inputs").format(count=skipped)}'
        return details

    def _style_log_row(self, row: int, level: str) -> None:
        tokens = palette(self._theme)
        color_key = {
            "success": "success",
            "error": "danger",
            "partial": "warning",
            "detected": "accent",
            "info": "textMuted",
        }.get(level, "text")
        status_item = self.activity_table.item(row, 2)
        if status_item is not None:
            status_item.setForeground(QColor(tokens[color_key]))
            font = status_item.font()
            font.setBold(level in ("success", "error", "partial", "detected"))
            status_item.setFont(font)
            status_item.setSizeHint(QSize(QFontMetrics(font).horizontalAdvance(status_item.text()) + 24,
                                          self.activity_table.verticalHeader().defaultSectionSize()))

    def _on_engine_started(self, watch_dir: str) -> None:
        self.add_log_entry(
            "—",
            "watch_folder_status_watching",
            watch_dir,
            level="info",
        )
        self._sync_controls()

    def _on_engine_stopped(self) -> None:
        self.add_log_entry(
            "—",
            "watch_folder_status_idle",
            "",
            detail_key="watch_folder_btn_stop",
            level="info",
        )
        self._sync_controls()

    def _on_paused_changed(self, paused: bool) -> None:
        self.add_log_entry(
            "—",
            "watch_folder_status_paused" if paused else "watch_folder_status_watching",
            "",
            level="info",
        )
        self._sync_controls()

    def _on_status_changed(self, state: str) -> None:
        self._status_code = state
        self._refresh_status_badge()

    def _on_stack_detected(self, stack_name: str, frame_count: int) -> None:
        self.add_log_entry(
            stack_name,
            "watch_folder_event_detected",
            "",
            detail_key="render_queue_frames_count",
            count=frame_count,
            level="detected",
        )

    def _on_stack_completed(self, stack_name: str, output_path: str, elapsed: float, file_count: int) -> None:
        self.lbl_processed.setText(
            trans.t("watch_folder_processed_count").format(
                count=self.engine.processed_count
            )
        )
        config = self.engine.config
        writes_files = config is not None and config.fusion_method in (None, '', 'none')
        self.add_log_entry(
            stack_name,
            "watch_folder_event_completed",
            os.path.basename(output_path),
            detail_key="watch_folder_files_written" if writes_files else "",
            count=file_count,
            elapsed=elapsed,
            level="success",
        )

    def _on_stack_retry_resolved(self, stack_name: str) -> None:
        self.add_log_entry(stack_name, "watch_folder_event_completed", "", level="success")

    def _on_stack_partial(self, job, output_path: str, elapsed: float, skipped: int) -> None:
        self.add_log_entry(
            job.candidate.name,
            "watch_folder_event_partial",
            f"{os.path.basename(output_path)} ({elapsed:.1f}s)",
            level="partial",
            job=job,
            skipped=skipped,
        )

    def _on_stack_failed(self, stack_name: str, error_message: str, job) -> None:
        self.add_log_entry(
            stack_name,
            "watch_folder_event_failed",
            error_message,
            level="error",
            job=job,
        )

    def _translate_capture_headers(self) -> None:
        self.capture_table.setHorizontalHeaderLabels([
            trans.t("watch_folder_col_stack"),
            trans.t("watch_capture_col_finding"),
            trans.t("watch_folder_col_details"),
        ])

    def _show_capture_report(self, report: CaptureReport, *, retranslate: bool = False) -> None:
        if not self.engine.is_running:
            summary = [trans.t("watch_capture_idle")]
        elif self.engine.is_paused:
            summary = [trans.t("watch_capture_paused")]
        elif not report.checked and not report.failed and not report.findings:
            summary = [trans.t("watch_capture_waiting")]
        else:
            summary = [trans.t("watch_capture_progress").format(checked=report.checked, total=report.selected_files)]
        if report.failed:
            summary.append(trans.t("watch_capture_failed"))
        if report.unavailable:
            summary.append(trans.t("watch_capture_unavailable").format(count=report.unavailable))
        if report.unnumbered_groups:
            summary.append(trans.t("watch_capture_unnumbered").format(count=report.unnumbered_groups))
        if report.selected_files < report.total_files or report.selected_groups < report.total_groups:
            summary.append(trans.t("watch_capture_limit").format(
                frames=report.selected_files, total=report.total_files,
                groups=report.selected_groups, all_groups=report.total_groups))
        if report.hidden_findings:
            summary.append(trans.t("watch_capture_more").format(count=report.hidden_findings))
        self.capture_status.setText(" ".join(summary))
        if self._capture_findings == report.findings and not retranslate:
            return
        self._capture_findings = report.findings
        self.capture_table.setRowCount(len(report.findings))
        for row, finding in enumerate(report.findings):
            if finding.kind == "gap":
                detail = str(finding.first) if finding.first == finding.second else f"{finding.first}–{finding.second}"
            else:
                detail = f"{finding.first}  ↔  {finding.second}"
            values = (finding.group, trans.t(f"watch_capture_{finding.kind}"), detail)
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setToolTip(value)
                self.capture_table.setItem(row, column, item)

    def _sync_controls(self) -> None:
        running = self.engine.is_running
        paused = self.engine.is_paused
        self.btn_start.setEnabled(not running)
        self.btn_pause.setEnabled(running)
        self.btn_pause.setText(
            trans.t("watch_folder_btn_resume" if paused else "watch_folder_btn_pause")
        )
        pause_hint = trans.t("watch_folder_pause_hint") if not paused else ""
        self.btn_pause.setToolTip(pause_hint)
        self.btn_pause.setAccessibleDescription(pause_hint)
        self.btn_stop.setEnabled(running)
        self._sync_retry_action()

        editable = not running
        for widget in (
            self.watch_dir_edit,
            self.output_dir_edit,
            self.btn_browse_watch,
            self.btn_browse_output,
            self.fusion_combo,
            self.align_combo,
            self.format_combo,
            self.settle_spin,
            self.expected_frames_spin,
            self.step_pattern_edit,
        ):
            widget.setEnabled(editable)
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
            target = max(config.min_frames, config.expected_frames)
            text = trans.t("watch_folder_wait_expected_frames").format(count=count, expected=target)
            _, fg, bg, border = key_map["idle"]
        else:
            text = trans.t(t_key)
        self.lbl_status_badge.setText(text)
        self.lbl_status_badge.setStyleSheet(
            f"QLabel#watchStatusBadge {{"
            f" color: {fg}; background-color: {bg};"
            f" border: 1px solid {border};"
            f" border-radius: {RADIUS['pill']}px;"
            f" padding: 4px 12px; font-weight: 600; }}"
        )

    def apply_theme(self, theme: str = "light") -> None:
        """Apply Light, Dark, or Gray palette styling to this dialog."""
        self._theme = theme if theme in ("light", "dark", "gray") else "light"
        t = palette(self._theme)
        r = RADIUS
        self.setStyleSheet(f"""
            QDialog#watchFolderDialog {{
                background-color: {t['bg']};
                color: {t['text']};
            }}
            QDialog#watchFolderDialog QGroupBox {{
                background-color: {t['surface']};
                color: {t['text']};
                border: 1px solid {t['border']};
                border-radius: {r['md']}px;
                margin-top: 12px;
                padding-top: 10px;
                font-weight: 600;
            }}
            QDialog#watchFolderDialog QGroupBox::title {{
                subcontrol-origin: margin;
                subcontrol-position: top left;
                left: 12px;
                top: 2px;
                padding: 0 6px;
                background-color: {t['bg']};
                color: {t['text']};
            }}
            QDialog#watchFolderDialog QLabel {{
                color: {t['text']};
                background: transparent;
            }}
            QDialog#watchFolderDialog QLabel#mutedLabel {{
                color: {t['textMuted']};
            }}
            QDialog#watchFolderDialog QLabel#watchCountBadge {{
                color: {t['textMuted']};
                background-color: {t['surfaceSunken']};
                border: 1px solid {t['border']};
                border-radius: {r['pill']}px;
                padding: 4px 12px;
                font-weight: 500;
            }}
            QDialog#watchFolderDialog QLineEdit,
            QDialog#watchFolderDialog QComboBox,
            QDialog#watchFolderDialog QDoubleSpinBox {{
                background-color: {t['controlBg']};
                color: {t['text']};
                border: 1px solid {t['controlBorder']};
                border-radius: {r['sm']}px;
                padding: 5px 8px;
                min-height: 22px;
            }}
            QDialog#watchFolderDialog QLineEdit:focus,
            QDialog#watchFolderDialog QComboBox:focus,
            QDialog#watchFolderDialog QDoubleSpinBox:focus {{
                border: 1px solid {t['borderFocus']};
            }}
            QDialog#watchFolderDialog QPushButton {{
                background-color: {t['surface']};
                color: {t['text']};
                border: 1px solid {t['controlBorder']};
                border-radius: {r['sm']}px;
                padding: 6px 14px;
                font-weight: 500;
            }}
            QDialog#watchFolderDialog QPushButton:hover {{
                background-color: {t['surfaceHover']};
            }}
            QDialog#watchFolderDialog QPushButton:disabled {{
                background-color: {t['controlDisabled']};
                color: {t['textFaint']};
                border-color: {t['border']};
            }}
            QDialog#watchFolderDialog QPushButton#primaryButton {{
                background-color: {t['accent']};
                color: {t['textOnAccent']};
                border: 1px solid {t['accent']};
                font-weight: 600;
            }}
            QDialog#watchFolderDialog QPushButton#primaryButton:hover {{
                background-color: {t['accentHover']};
            }}
            QDialog#watchFolderDialog QPushButton#primaryButton:disabled {{
                background-color: {t['controlDisabled']};
                color: {t['textFaint']};
                border-color: {t['border']};
            }}
            QDialog#watchFolderDialog QTableWidget {{
                background-color: {t['surfaceSunken']};
                alternate-background-color: {t['surface']};
                color: {t['text']};
                border: 1px solid {t['border']};
                border-radius: {r['sm']}px;
                selection-background-color: {t['accentSoft']};
                selection-color: {t['text']};
            }}
            QDialog#watchFolderDialog QTableWidget::item:selected {{
                background: {t['accentSoft']};
            }}
            QDialog#watchFolderDialog QHeaderView::section {{
                background-color: {t['surfaceHover']};
                color: {t['textMuted']};
                border: none;
                border-bottom: 1px solid {t['border']};
                padding: 6px 8px;
                font-weight: 600;
            }}
        """)
        self.settle_spin.reapply_theme()
        self.expected_frames_spin.reapply_theme()
        self._refresh_status_badge()
        for row, (level, *_) in enumerate(self._log_rows_meta):
            self._style_log_row(row, level)

    def _translate_expected_frames_control(self) -> None:
        self.lbl_expected_frames.setText(trans.t("watch_folder_expected_frames_label"))
        self.expected_frames_spin.setSpecialValueText(trans.t("watch_folder_expected_frames_off"))
        hint = trans.t("watch_folder_expected_frames_hint")
        self.lbl_expected_frames.setToolTip(hint)
        self.expected_frames_spin.setToolTip(hint)

    def retranslate_ui(self) -> None:
        self.setWindowTitle(trans.t("watch_folder_title"))
        self.lbl_title.setText(trans.t("watch_folder_title"))
        self.lbl_subtitle.setText(trans.t("watch_folder_subtitle"))
        self.dirs_group.setTitle(trans.t("watch_folder_dirs_group"))
        self.lbl_watch_dir.setText(trans.t("watch_folder_input_label"))
        self.watch_dir_edit.setPlaceholderText(trans.t("watch_folder_input_placeholder"))
        self.lbl_output_dir.setText(trans.t("watch_folder_output_label"))
        self.output_dir_edit.setPlaceholderText(trans.t("watch_folder_output_placeholder"))
        self.btn_browse_watch.setText(trans.t("batch_btn_browse"))
        self.btn_browse_output.setText(trans.t("batch_btn_browse"))
        self.settings_group.setTitle(trans.t("watch_folder_settings_group"))
        self.lbl_fusion.setText(trans.t("group_fusion"))
        self.lbl_align.setText(trans.t("group_registration"))
        with QSignalBlocker(self.fusion_combo), QSignalBlocker(self.align_combo):
            self._fill_fusion_combo()
            self._apply_method_availability()
        self.lbl_format.setText(trans.t("watch_folder_format_label"))
        self.lbl_settle.setText(trans.t("watch_folder_settle_label"))
        self.lbl_settle_unit.setText(trans.t("watch_folder_settle_unit"))
        self._translate_expected_frames_control()
        settle_hint = trans.t("watch_folder_settle_hint")
        self.lbl_settle.setToolTip(settle_hint)
        self.settle_spin.setToolTip(settle_hint)
        self.lbl_step_pattern.setText(trans.t("watch_capture_pattern"))
        pattern_hint = trans.t("watch_capture_pattern_hint")
        self.lbl_step_pattern.setToolTip(pattern_hint)
        self.step_pattern_edit.setToolTip(pattern_hint)
        self.capture_group.setTitle(trans.t("watch_capture_title"))
        self.capture_group.setToolTip(trans.t("watch_capture_hint"))
        self._translate_capture_headers()
        self._show_capture_report(self.engine.capture_review.report, retranslate=True)
        self.btn_start.setText(trans.t("watch_folder_btn_start"))
        self.btn_stop.setText(trans.t("watch_folder_btn_stop"))
        self.btn_open_output.setText(trans.t("watch_folder_btn_open_output"))
        self.btn_clear_log.setText(trans.t("watch_folder_btn_clear_log"))
        self.btn_retry.setText(trans.t("watch_folder_btn_retry"))
        self.log_group.setTitle(trans.t("watch_folder_log_group"))
        self.activity_table.setHorizontalHeaderLabels([
            trans.t("watch_folder_col_time"),
            trans.t("watch_folder_col_stack"),
            trans.t("watch_folder_col_status"),
            trans.t("watch_folder_col_details"),
        ])
        for row, (level, status_key, _, skipped) in enumerate(self._log_rows_meta):
            self.activity_table.item(row, 2).setText(trans.t(status_key))
            self._style_log_row(row, level)
            item = self.activity_table.item(row, 3)
            detail_data = item.data(Qt.ItemDataRole.UserRole)
            if skipped or detail_data[1]:
                details = self._log_details(detail_data, skipped)
                item.setText(details)
                item.setToolTip(details)
        self.lbl_processed.setText(
            trans.t("watch_folder_processed_count").format(count=self.engine.processed_count)
        )
        self._sync_controls()

    def shutdown_running(self) -> bool:
        self.engine.stop()
        return self.engine.has_running_workers

    def closeEvent(self, event) -> None:
        self._save_preferences()
        self.engine.stop()
        super().closeEvent(event)
