"""Batch processing dialogs."""

import logging
import os
import tempfile
from typing import Any, Optional, Tuple

from PyQt6.QtCore import QSignalBlocker, QSize, Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QIcon, QKeySequence, QShortcut
import PyQt6.QtWidgets as _qt_widgets
from PyQt6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QDialog, QFrame, QLabel, QLineEdit,
    QListView, QListWidget, QListWidgetItem, QRadioButton, QScrollArea,
    QSizePolicy, QSplitter, QTabWidget, QTreeWidget,
    QTreeWidgetItem, QWidget,
)

from core.algorithms import (
    alignment_steps, default_base_frame, desktop_registration_parameters,
    fusion_algorithms, get_fusion,
    registration_parameter_specs, resolve_fusion_parameters,
)
from core.video_import import SUPPORTED_VIDEO_FORMATS, is_video_file
from dialogs import batch_controls
from locales import trans
from ui._qt_builders import button_bar, labeled_row, make_button, make_group, make_hbox, make_vbox
from ui.algorithm_combo import apply_method_availability, fill_alignment_combo, fill_fusion_combo, selected_item_enabled
from ui.algorithm_parameters import AlgorithmParameterPanel
from ui.context_help import register_help_target
from ui.sensor_cleanup import SensorCleanupControls
from utils.file_dialogs import FileDialog
from utils.output_sharpen import DEFAULT_SHARPEN_STRENGTH, MAX_SHARPEN_STRENGTH
from utils.settings_store import get_settings
from utils.logging_setup import get_logger
from widgets.stepper import StepperSpinBox
from widgets.workspace import WorkspaceSplitter

_logger = get_logger(__name__)
BATCH_PICK_DIR_KEY = "batch/last_pick_dir"
_TRACKED_IMPORT_WORKERS: set = set()
_SPLIT_METHODS: tuple[tuple[str, str], ...] = (
    ('batch_split_adaptive', 'adaptive'), ('batch_split_fixed', 'count'),
    ('batch_split_time', 'time_threshold'), ('batch_split_exposure', 'exposure'),
)
_SPLIT_PARAM_SPECS: dict[str, tuple[str, int, float, float, float, float, str]] = {
    'count': ('batch_images_per_stack', 0, 1, 2, 1000, 5, 'batch_unit_images'),
    'time_threshold': ('batch_time_threshold', 0, 1, 1, 3600, 5, 'batch_unit_seconds'),
    'exposure': ('batch_ev_step', 2, 0.33, 0.10, 3.00, 0.33, 'batch_unit_ev'),
}
_SCALE_BAR_ATTRS: tuple[tuple[str, str, Any], ...] = (
    ("position", "scale_bar_position", "bottom-right"), ("color", "scale_bar_color", "auto"),
    ("font_family", "scale_bar_font_family", ""), ("font_size", "scale_bar_font_size", 0),
    ("font_bold", "scale_bar_font_bold", False), ("text_align", "scale_bar_text_align", "auto"),
    ("custom_x", "scale_bar_custom_x", None), ("custom_y", "scale_bar_custom_y", None),
    ("target", "scale_bar_target", "all"),
)
_CONTROL_IDS: tuple[str, ...] = (
    "rb_multiple_folders", "rb_single_folder", "rb_ome_tiff", "split_method_combo",
    "btn_add_ome", "btn_remove_ome", "ome_list", "btn_add_folder", "btn_add_videos",
    "btn_add_single_folder", "folder_list", "format_combo", "rb_subfolder", "subfolder_name",
    "rb_same_folder", "rb_custom_folder", "custom_folder_path", "fusion_combo", "align_combo",
    "chk_reverse_order", "chk_exposure_match", "chk_base_correct", "chk_grouping",
    "chk_sharpen_output", "sharpen_strength_spin", "group_size_spin", "group_overlap_spin", "btn_start",
)


def _is_batch_source(path: str) -> bool:
    return bool(path) and (os.path.isdir(path) or (os.path.isfile(path) and is_video_file(path)))


def _save_last_pick_dir(path: str) -> None:
    if path:
        get_settings().setValue(BATCH_PICK_DIR_KEY, os.path.dirname(os.path.abspath(path)))


def _set_checked_silent(widget, checked: bool) -> None:
    if widget.isChecked() != (checked := bool(checked)):
        with QSignalBlocker(widget):
            widget.setChecked(checked)


def _write_error(target: str) -> str:
    return f"{trans.t('msg_save_failed_info_write')}\n{target}"


def _add_all(layout, *widgets) -> None:
    for w in widgets:
        layout.addWidget(w)


def _track_import_worker(worker) -> None:
    _TRACKED_IMPORT_WORKERS.add(worker)

    def release(w=worker):
        _TRACKED_IMPORT_WORKERS.discard(w)
        if isinstance(w, QThread):
            w.wait()
        w.deleteLater()

    worker.finished.connect(release, Qt.ConnectionType.QueuedConnection)


class _OmePreviewWorker(QThread):
    inspected = pyqtSignal(str, object, str)

    def __init__(self, paths):
        super().__init__()
        self.paths = tuple(paths)

    def run(self):
        from core.ome_tiff import inspect_ome_tiff
        for path in self.paths:
            if self.isInterruptionRequested():
                return
            try:
                series = inspect_ome_tiff(path, self.isInterruptionRequested)
            except Exception as exc:
                if not self.isInterruptionRequested():
                    self.inspected.emit(path, (), str(exc))
            else:
                self.inspected.emit(path, series, '')


class BatchProcessingDialog(QDialog):
    """批处理设置对话框"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle(trans.t('batch_title'))
        self._folder_paths, self.folder_thumbnails = [], []
        self.single_folder_stacks, self.single_folder_images_with_times = [], []
        self._ome_paths, self._ome_series = [], {}
        self._ome_preview_worker = None
        self._ome_focused = self._ome_format_active = False
        self._ome_format, self._folder_format = 'TIFF', 'PNG'
        self.ome_open_as_regular = False
        self.parent_window = parent
        self.load_scale_factor = float(getattr(parent, 'current_scale_factor', 1.0))
        self._runtime_settings = {
            k: getattr(parent, k, d)
            for k, d in (
                ('reg_downscale_width', None), ('tile_enabled', True), ('tile_block_size', None),
                ('tile_overlap', None), ('tile_threshold', None), ('thread_count', 4),
                ('resource_preference', 'balanced'), ('ai_batch_size', 2), ('use_gpu', True),
                ('exposure_match_rgb', False),
            )
        }
        self._import_worker = self._import_mode = self._adaptive_worker = self._last_split_method = None
        self._import_generation = self._thumbnail_done = self._adaptive_generation = 0
        self._import_busy = self._adaptive_busy = False
        self._import_callbacks, self._adaptive_descriptor_cache = {}, {}
        self._pending_thumbnails, self._active_thumbnail_paths = [], ()
        self._invalid_thumbnail_paths, self._applied_thumbnail_paths = set(), set()
        self._adaptive_progress = (0, 0)
        self.init_ui()

    def _add_checkables(self, layout, cls, specs) -> None:
        for attr, key, slot, checked, tip in specs:
            w = batch_controls.make_checkable(cls, key, slot, checked=checked, tooltip_key=tip)
            setattr(self, attr, w)
            layout.addWidget(w)

    @staticmethod
    def _indented_row(parent_layout, *widgets, visible: bool = True, stretch: bool = False) -> QWidget:
        row_w = QWidget()
        row = make_hbox(row_w, margins=(20, 0, 0, 0))
        _add_all(row, *widgets)
        if stretch:
            row.addStretch()
        if not visible:
            row_w.hide()
        parent_layout.addWidget(row_w)
        return row_w

    @staticmethod
    def _settings_page(content):
        page = QScrollArea()
        page.setFrameShape(QFrame.Shape.NoFrame)
        page.setWidgetResizable(True)
        host = QWidget()
        layout = make_vbox(host, margins=(0, 0, 4, 0))
        layout.addWidget(content)
        layout.addStretch()
        page.setWidget(host)
        return page

    def init_ui(self):
        """初始化UI"""
        outer = make_vbox(self, margins=0, spacing=0)
        split = WorkspaceSplitter()
        outer.addWidget(split, 1)
        sources = QWidget()
        layout = make_vbox(sources, margins=(14, 10, 10, 10))
        split.addWidget(self._settings_page(sources))
        settings_tabs = self.settings_tabs = QTabWidget()
        split.addWidget(settings_tabs)
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 1)

        # Left-hand source selection panes
        self.import_mode_group, mode_lay = make_group(trans.t('batch_import_mode'), spacing=6)
        self._add_checkables(mode_lay, QRadioButton, (
            ('rb_multiple_folders', 'batch_mode_multi', self._on_import_mode_selected, True, None),
            ('rb_single_folder', 'batch_mode_single', self._on_import_mode_selected, False, None),
            ('rb_ome_tiff', 'batch_ome_mode', self._on_import_mode_selected, False, 'batch_ome_grouping_hint'),
        ))
        self.import_mode_group.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        layout.addWidget(self.import_mode_group)

        self.folder_group, folder_lay = make_group(trans.t('batch_stack_folders'))
        self.path_input = QLineEdit()
        self.path_input.setPlaceholderText(trans.t('batch_path_placeholder'))
        self.path_input.setClearButtonEnabled(True)
        self.path_input.returnPressed.connect(self.add_path_from_field)
        self.btn_add_folder = make_button(trans.t('batch_btn_add'), self.add_folders)
        self.btn_add_videos = make_button(trans.t('batch_btn_add_videos'), self.add_videos)
        self.path_input.setAccessibleName(trans.t('batch_stack_folders'))
        folder_lay.addWidget(self.path_input)
        add_row = make_hbox()
        _add_all(add_row, self.btn_add_folder, self.btn_add_videos)
        folder_lay.addLayout(add_row)
        self.folder_list = QListWidget()
        self.folder_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.folder_list.setIconSize(QSize(60, 60))
        self.folder_list.setAcceptDrops(False)
        self.setAcceptDrops(True)
        self._folder_list_placeholder = batch_controls.label(trans.t('batch_no_folders'), wrap=True)
        self._folder_list_placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._folder_list_placeholder.setContentsMargins(12, 12, 12, 12)
        self._folder_list_placeholder.setObjectName('batchDropArea')
        self._folder_list_placeholder.setMinimumHeight(96)
        self._folder_list_placeholder.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        _add_all(folder_lay, self.folder_list, self._folder_list_placeholder)
        self._update_folder_placeholder()
        self.remove_folder_btn = make_button(trans.t('batch_btn_remove'), self.remove_selected_folders, enabled=False)
        self._remove_shortcuts = [QShortcut(QKeySequence(k), self.folder_list) for k in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace)]
        for sc in self._remove_shortcuts:
            sc.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            sc.activated.connect(self.remove_folder_btn.click)
        self.folder_list.itemSelectionChanged.connect(lambda: self.remove_folder_btn.setEnabled(bool(self.folder_list.selectedItems())))
        self._thumbnail_status_label = batch_controls.label(visible=False)
        remove_row = make_hbox()
        remove_row.addWidget(self._thumbnail_status_label)
        remove_row.addStretch()
        remove_row.addWidget(self.remove_folder_btn)
        folder_lay.addLayout(remove_row)

        self.single_folder_group, single_lay = make_group(trans.t('batch_single_split_settings'))
        self.single_folder_group.setVisible(False)
        self.single_folder_path_label = batch_controls.label(trans.t('batch_folder_none'), wrap=True)
        single_lay.addWidget(self.single_folder_path_label)
        self.split_method_combo = QComboBox()
        for label_key, mode_id in _SPLIT_METHODS:
            self.split_method_combo.addItem(trans.t(label_key), mode_id)
        self.split_method_combo.setToolTip(trans.t('batch_adaptive_hint'))
        self.split_method_combo.currentIndexChanged.connect(self.on_split_method_changed)
        split_row, _ = labeled_row(trans.t('batch_split_method'), self.split_method_combo)
        single_lay.addLayout(split_row)
        self.adaptive_hint_label = batch_controls.label(trans.t('batch_adaptive_hint'), wrap=True, visible=False)
        self.param_row_widget = QWidget()
        param_lay = make_hbox(self.param_row_widget, margins=0)
        self.param_label = QLabel(trans.t('batch_images_per_stack'))
        self.param_spinbox = StepperSpinBox(minimum=2, maximum=1000, decimals=0, step=1, value=5)
        self.param_spinbox.setRange(2, 1000)
        self.param_spinbox.setValue(5)
        self.param_spinbox.valueChanged.connect(self.update_single_folder_preview)
        self.param_unit_label = QLabel(trans.t('batch_unit_images'))
        _add_all(param_lay, self.param_label, self.param_spinbox, self.param_unit_label)
        param_lay.addStretch()
        self.preview_label = batch_controls.label(trans.t('batch_preview_default'), wrap=True)
        self._stack_import_status_label = batch_controls.label(visible=False)
        self.btn_add_single_folder = make_button(trans.t('batch_btn_select_split'), self.add_single_folder)
        _add_all(single_lay, self.adaptive_hint_label, self.param_row_widget, self.preview_label, self._stack_import_status_label, self.btn_add_single_folder)

        self.ome_group, ome_lay = make_group(trans.t('batch_ome_sources'))
        self.ome_group.hide()
        self.ome_group.setToolTip(trans.t('batch_ome_grouping_hint'))
        self.ome_summary = batch_controls.label(trans.t('batch_ome_empty'), wrap=True)
        self.ome_list = QTreeWidget()
        self.ome_list.setHeaderLabels((trans.t('batch_ome_source_column'), trans.t('batch_ome_group_column')))
        self.ome_list.setColumnWidth(0, 175)
        self.ome_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.ome_list.setUniformRowHeights(True)
        self.ome_list.setAcceptDrops(False)
        self.ome_list.setMinimumHeight(155)
        self.ome_list.itemSelectionChanged.connect(self._update_ome_controls)
        ome_btns, (self.btn_add_ome, self.btn_remove_ome) = button_bar(
            ((trans.t('batch_ome_add'), self._pick_ome_tiffs), (trans.t('batch_btn_remove'), self._remove_ome_sources, {"enabled": False})),
            stretch_before=False, stretch_after=True,
        )
        self.ome_regular_btn = make_button(trans.t('batch_ome_open_regular'), self._open_ome_as_regular, tooltip=trans.t('batch_ome_open_regular_hint'))
        self.ome_regular_btn.hide()
        _add_all(ome_lay, self.ome_summary, self.ome_list)
        ome_lay.addLayout(ome_btns)
        ome_lay.addWidget(self.ome_regular_btn, alignment=Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(self.folder_group, 1)
        layout.addWidget(self.single_folder_group)
        layout.addWidget(self.ome_group, 1)
        layout.addStretch()

        # Right-hand tabs: Method, Output, Advanced
        output_group = QWidget()
        output_lay = make_vbox(output_group, margins=10, spacing=12)
        format_card, fmt_card_lay = make_group(trans.t('batch_output_format'), spacing=8)
        self.format_combo = QComboBox()
        self.format_combo.addItems(["JPG", "PNG", "BMP", "TIFF", "DNG"])
        self.format_combo.setCurrentText('PNG')
        self.format_combo.setToolTip(trans.t('export_depth_hint'))
        self.format_combo.currentTextChanged.connect(self.on_format_changed)
        self.quality_label = QLabel(trans.t('batch_quality_label'))
        self.quality_slider, self.quality_value_label = batch_controls.percent_slider(0, 100, 100, width=150)
        self.quality_value_label.setFixedWidth(40)
        self.quality_layout = make_hbox()
        for w in (self.quality_label, self.quality_slider, self.quality_value_label):
            self.quality_layout.addWidget(w)
            w.setVisible(False)
        self.quality_layout.addStretch()
        fmt_row = make_hbox()
        _add_all(fmt_row, QLabel(trans.t('batch_format_label')), self.format_combo)
        fmt_row.addLayout(self.quality_layout)
        fmt_row.addStretch()
        fmt_card_lay.addLayout(fmt_row)
        self.depth_hint = batch_controls.label(trans.t('export_depth_hint'), wrap=True, visible=False)
        fmt_card_lay.addWidget(self.depth_hint)

        location_card, loc_lay = make_group(trans.t('batch_output_location'), spacing=8)
        self.rb_subfolder = batch_controls.make_checkable(QRadioButton, 'batch_out_subfolder', self.on_output_option_changed, checked=True)
        loc_lay.addWidget(self.rb_subfolder)
        self.subfolder_name = QLineEdit("OpenFocus_Output")
        self.subfolder_controls = self._indented_row(loc_lay, QLabel(trans.t('batch_subfolder_name')), self.subfolder_name)
        self._add_checkables(loc_lay, QRadioButton, (
            ('rb_same_folder', 'batch_out_same', self.on_output_option_changed, False, None),
            ('rb_custom_folder', 'batch_out_custom', self.on_output_option_changed, False, None),
        ))
        self.custom_folder_path = QLineEdit()
        self.browse_btn = make_button(trans.t('batch_btn_browse'), self.browse_output_folder)
        self.custom_folder_controls = self._indented_row(loc_lay, self.custom_folder_path, self.browse_btn, visible=False)
        self._save_aligned_pref = False
        self.save_aligned_cb = batch_controls.make_checkable(QCheckBox, 'batch_save_aligned', self._remember_save_aligned, tooltip_key='batch_save_aligned_hint')
        self.save_aligned_note = batch_controls.label(wrap=True, visible=False)
        _add_all(loc_lay, self.save_aligned_cb, self.save_aligned_note)
        _add_all(output_lay, format_card, location_card)

        self.options_group = QWidget()
        opts_lay = make_vbox(self.options_group, margins=10, spacing=10)
        method_card, m_lay = make_group(trans.t('batch_section_method'), spacing=10)
        self.fusion_combo = QComboBox()
        fill_fusion_combo(self.fusion_combo, none_label="radio_no_fusion", none_hint="radio_no_fusion_hint", window=self.parent_window)
        if self.fusion_combo.currentData() is None:
            self.fusion_combo.setCurrentIndex(self.fusion_combo.findData('none'))
        self.align_combo = QComboBox()
        fill_alignment_combo(self.align_combo, self.parent_window)
        for key, combo in (('group_fusion', self.fusion_combo), ('group_registration', self.align_combo)):
            r, _ = labeled_row(trans.t(key), combo)
            m_lay.addLayout(r)
        self.params_rule = batch_controls.label(trans.t('batch_section_params'), obj="sectionRule")
        f = self.params_rule.font()
        f.setBold(True)
        self.params_rule.setFont(f)
        self._fusion_drafts, self._exposure_drafts, self._registration_drafts = {}, {}, {}
        self._editing_method = self._editing_alignment = None
        self.fusion_parameter_panel = AlgorithmParameterPanel(self)
        self.registration_parameter_panel = AlgorithmParameterPanel(self)
        _add_all(opts_lay, method_card, self.params_rule, self.fusion_parameter_panel, self.registration_parameter_panel)
        self._build_legacy_controls()

        advanced = QWidget()
        adv_lay = make_vbox(advanced, margins=10, spacing=12)
        self.fusion_parameter_panel.valuesChanged.connect(lambda v: self._fusion_drafts.__setitem__(self._editing_method, dict(v)))
        self.registration_parameter_panel.valuesChanged.connect(lambda v: self._registration_drafts.__setitem__(self._editing_alignment, dict(v)))
        order_card, order_lay = make_group(trans.t('batch_options_order_brightness'), spacing=8)
        self._add_checkables(order_lay, QCheckBox, (
            ('chk_reverse_order', 'chk_reverse_order', None, False, 'chk_reverse_order_hint'),
            ('chk_exposure_match', 'chk_exposure_match', None, True, 'chk_exposure_match_hint'),
            ('chk_base_correct', 'chk_base_correct', None, False, 'chk_base_correct_hint'),
        ))
        post_card, post_lay = make_group(trans.t('batch_options_postprocess'), spacing=8)
        self.chk_sharpen_output = batch_controls.make_checkable(QCheckBox, 'chk_sharpen_output', self._sync_sharpen_strength, tooltip_key='chk_sharpen_output_hint')
        post_lay.addWidget(self.chk_sharpen_output)
        self.sharpen_strength_spin = batch_controls.make_spin(0, MAX_SHARPEN_STRENGTH, DEFAULT_SHARPEN_STRENGTH, suffix='%')
        strength_label = QLabel(trans.t('render_sharpen_strength'))
        strength_label.setBuddy(self.sharpen_strength_spin)
        self.sharpen_strength_row = self._indented_row(post_lay, strength_label, self.sharpen_strength_spin, stretch=True)
        _add_all(adv_lay, order_card, post_card)

        if last_dir := self._last_pick_dir():
            self.path_input.setText(last_dir)
        self._apply_fusion_availability()
        self._seed_from_parent()
        self.fusion_combo.currentIndexChanged.connect(self._sync_method_controls)
        self.align_combo.currentIndexChanged.connect(self._sync_registration_controls)
        self._fusion_has_specs = self._registration_has_specs = False
        self._sync_registration_controls()
        self._sync_method_controls()
        settings_tabs.addTab(self._settings_page(self.options_group), trans.t('batch_section_method'))
        self.output_page = self._settings_page(output_group)
        settings_tabs.addTab(self.output_page, trans.t('batch_output_group'))
        settings_tabs.addTab(self._settings_page(advanced), trans.t('batch_section_options'))

        btn_lay, (_cancel_btn, self.btn_start) = button_bar((
            (trans.t('batch_btn_cancel'), self.reject),
            (trans.t('batch_btn_start'), self.start_batch_processing, {"object_name": "primaryButton"}),
        ), margins=(14, 8, 14, 10), stretch_before=False)
        from ui.right_panel import ElidingButton
        self.output_summary = ElidingButton()
        self.output_summary.setAutoDefault(False)
        self.output_summary._auto_tooltip = False
        self.output_summary.setProperty('controlId', 'batch_output_summary')
        self.output_summary.clicked.connect(self._show_output_settings)
        btn_lay.insertWidget(0, self.output_summary, 1)
        # Lambdas keep the settings alive: bound-slot receivers of this method were
        # collected once the method returned, so later edits never reached the summary.
        for signal in (self.format_combo.currentTextChanged, self.subfolder_name.textChanged,
                       self.custom_folder_path.textChanged, self.rb_subfolder.toggled,
                       self.rb_same_folder.toggled, self.rb_custom_folder.toggled):
            signal.connect(lambda *_args: self._refresh_output_summary())
        self._refresh_output_summary()
        bar_w = QWidget()
        bar_w.setLayout(btn_lay)
        bar_w.setObjectName("dialogButtonBar")
        bar_w.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        bar_w.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        outer.addWidget(bar_w, 0)
        self.on_format_changed(self.format_combo.currentText())
        self._sync_split_method_controls()
        for widget, topic in (
            (self.rb_ome_tiff, 'batch_ome'), (self.ome_group, 'batch_ome'),
            (self.split_method_combo, "batch_split"), (self.single_folder_group, "batch_split"),
            (self.folder_group, "batch_folders"), (self.format_combo, "batch_output_format"),
            (self.output_summary, "batch_output_format"),
            (format_card, "batch_output_format"), (location_card, "batch_output_format"),
            (self.save_aligned_cb, "batch_output_format"), (method_card, "batch_methods"),
            (self.fusion_combo, "batch_methods"), (self.align_combo, "batch_methods"), (self.chk_grouping, "batch_grouping"),
        ):
            register_help_target(widget, topic)
        for cid in _CONTROL_IDS:
            if (w := getattr(self, cid, None)) is not None:
                w.setProperty("controlId", cid)
        split.fit_dialog(960, 620)

    def _build_legacy_controls(self) -> None:
        self._hidden_legacy_controls = QWidget(self)
        self._hidden_legacy_controls.hide()
        leg_lay = make_vbox(self._hidden_legacy_controls)
        self.downscale_label = batch_controls.label(trans.t('batch_downscale'), obj=None, tip_key='batch_downscale_hint')
        self.downscale_slider, self.downscale_value = batch_controls.percent_slider(20, 100, 100, step=5, page=10, tip_key='batch_downscale_hint')
        self._grouping_pref, self._group_overlap_preference = False, 1
        self.chk_grouping = batch_controls.make_checkable(QCheckBox, 'batch_group_enable', self._grouping_changed, tooltip_key='batch_group_hint')
        self.group_controls = QWidget()
        grp_row = make_hbox(self.group_controls, margins=0)
        grp_lbl = batch_controls.label(trans.t('batch_group_size'), obj=None, tip_key='batch_group_hint')
        self.group_size_spin = batch_controls.make_spin(2, 9999, 4, slot=self._group_size_changed, tooltip_key='batch_group_hint')
        self.group_overlap_spin = batch_controls.make_spin(0, 2, 1, slot=lambda v: setattr(self, '_group_overlap_preference', v))
        _add_all(grp_row, grp_lbl, self.group_size_spin, QLabel(trans.t('batch_group_overlap')), self.group_overlap_spin)
        grp_row.addStretch()
        self.group_controls.hide()
        self.group_note = batch_controls.label(wrap=True, visible=False)
        self.flat_field_group = QWidget()
        make_hbox(self.flat_field_group, margins=0).addWidget(batch_controls.label(f"{trans.t('dust_from_file')} ({trans.t('development_label')})", obj=None, tip_key='development_unavailable_hint'))
        self.flat_field_group.setEnabled(False)
        self.sensor_cleanup = SensorCleanupControls('', False, show_scope=False)
        self.sensor_cleanup.path.textChanged.connect(lambda: self.update_single_folder_preview())
        self.finished.connect(lambda _res: self.sensor_cleanup.stop_inspection())
        _add_all(leg_lay, self.downscale_label, self.downscale_slider, self.downscale_value, self.chk_grouping, self.group_controls, self.group_note, self.flat_field_group, self.sensor_cleanup)

    # ------------------------------------------------------------------
    # Drag & drop and folder/video picking
    # ------------------------------------------------------------------
    def _fit_folder_list(self) -> None:
        queue = self.folder_list
        if rows := min(queue.count(), 6):
            queue.setFixedHeight(sum(queue.sizeHintForRow(r) for r in range(rows)) + 2 * queue.frameWidth() + queue.horizontalScrollBar().sizeHint().height())

    def _update_folder_placeholder(self) -> None:
        if (placeholder := getattr(self, "_folder_list_placeholder", None)) is None:
            return
        empty = self.folder_list.count() == 0
        placeholder.setVisible(empty)
        self.folder_list.setVisible(not empty)
        self._fit_folder_list()

    def dragEnterEvent(self, event) -> None:
        event.acceptProposedAction() if self._dragged_folders(event) else event.ignore()

    dragMoveEvent = dragEnterEvent

    def dropEvent(self, event) -> None:
        self._drop_event(event)

    @staticmethod
    def _dragged_folders(event) -> list:
        mime = event.mimeData()
        return [os.path.normpath(p) for url in mime.urls() if _is_batch_source(p := url.toLocalFile())] if (mime is not None and mime.hasUrls()) else []

    def _drop_event(self, event) -> None:
        if self._ome_focused or not (folders := self._dragged_folders(event)):
            event.ignore()
            return
        event.acceptProposedAction()
        if not self.rb_multiple_folders.isChecked():
            self.rb_multiple_folders.setChecked(True)
            self.on_import_mode_changed()
        self.add_folders_to_list(folders)

    def showEvent(self, event):
        super().showEvent(event)
        if not getattr(self, "_import_module_ready", False):
            self._import_module_ready = True
            QTimer.singleShot(0, self._warm_import_module)

    @staticmethod
    def _warm_import_module() -> None:
        try:
            from core.workers import BatchImportWorker  # noqa: F401
        except Exception as exc:
            _logger.debug("BatchImportWorker warm import skipped: %s", exc)

    def add_path_from_field(self) -> None:
        if not (raw := self.path_input.text().strip()):
            return
        added, rejected = 0, []
        for chunk in raw.replace('\n', ';').split(';'):
            if not (candidate := chunk.strip().strip('"').strip("'")):
                continue
            expanded = os.path.expandvars(os.path.expanduser(candidate))
            if _is_batch_source(expanded):
                if (norm := os.path.normpath(expanded)) not in self.folder_paths:
                    self.add_folder_to_list(norm)
                    added += 1
            else:
                rejected.append(candidate)
        if added:
            self.path_input.clear()
            _save_last_pick_dir(self.folder_paths[-1])
        if rejected:
            self.path_input.setText("; ".join(rejected))
            self.path_input.setToolTip(trans.t('batch_path_invalid'))

    def add_folders(self):
        dialog = FileDialog.for_directories(self, trans.t('batch_pick_title'), self._last_pick_dir(), multiple=True)
        self._fit_picker_sidebar(dialog)
        if dialog.exec() and (selected := [d for d in dialog.selectedFiles() if os.path.isdir(d)]):
            self.add_folders_to_list(selected)
            _save_last_pick_dir(selected[-1])

    def add_videos(self):
        exts = " ".join(f"*{ext}" for ext in sorted(SUPPORTED_VIDEO_FORMATS))
        selected, _ = FileDialog.getOpenFileNames(self, trans.t('batch_pick_videos_title'), self._last_pick_dir(), f"Video Files ({exts});;All Files (*)")
        if videos := [os.path.normpath(p) for p in selected if os.path.isfile(p) and is_video_file(p)]:
            self.add_folders_to_list(videos)
            _save_last_pick_dir(videos[-1])

    def _fit_picker_sidebar(self, dialog) -> None:
        splitter = dialog.findChild(QSplitter) if hasattr(dialog, "findChild") else None
        if splitter is None or splitter.count() < 2 or not isinstance(sidebar := splitter.widget(0), QListView) or sidebar.model() is None:
            return
        metrics, model = sidebar.fontMetrics(), sidebar.model()
        width = max(120, min(230, max((metrics.horizontalAdvance(str(model.index(r, 0).data() or "")) for r in range(model.rowCount())), default=0) + 58))
        sidebar.setMaximumWidth(width)
        if len(sizes := splitter.sizes()) >= 2 and sizes[0] != width:
            splitter.setSizes([width, max(1, sum(sizes) - width), *sizes[2:]])

    # ------------------------------------------------------------------
    # OME-TIFF preview
    # ------------------------------------------------------------------
    def preload_ome_tiffs(self, paths, scale_factor=1.0, *, focused=False) -> None:
        self.load_scale_factor, self._ome_focused = scale_factor, focused
        if focused:
            self.setWindowTitle(trans.t('batch_ome_title'))
            for w in (self.import_mode_group, self.btn_add_ome, self.btn_remove_ome):
                w.hide()
        self.rb_ome_tiff.setChecked(True)
        self._add_ome_sources(paths)

    def _pick_ome_tiffs(self) -> None:
        paths, _ = FileDialog.getOpenFileNames(self, trans.t('batch_ome_add'), self._last_pick_dir(), trans.t('batch_ome_filter'))
        if paths:
            _save_last_pick_dir(paths[-1])
            self._add_ome_sources(paths)

    def _add_ome_sources(self, paths) -> None:
        if self._ome_preview_worker is not None:
            return
        identities = {os.path.normcase(os.path.realpath(p)) for p in self._ome_paths}
        pending = []
        for path in paths:
            full = os.path.abspath(os.fspath(path))
            if (ident := os.path.normcase(os.path.realpath(full))) in identities:
                continue
            identities.add(ident)
            pending.append(full)
            self._ome_paths.append(full)
            row = QTreeWidgetItem((os.path.basename(full), trans.t('batch_ome_reading')))
            row.setToolTip(0, full)
            self.ome_list.addTopLevelItem(row)
        if pending:
            worker = self._ome_preview_worker = _OmePreviewWorker(pending)
            worker.inspected.connect(self._on_ome_metadata)
            worker.finished.connect(self._on_ome_preview_finished)
            _track_import_worker(worker)
            worker.start()
        self._update_ome_controls()

    def _on_ome_metadata(self, path, series, error) -> None:
        if self.sender() is not self._ome_preview_worker:
            return
        self._ome_series[path] = series
        row = self.ome_list.topLevelItem(self._ome_paths.index(path))
        if error:
            row.setText(1, trans.t('batch_ome_failed'))
            row.setToolTip(1, error)
            row.addChild(QTreeWidgetItem((error,)))
        else:
            row.setText(1, trans.t('batch_ome_summary').format(files=1, series=len(series), groups=sum(i.group_count for i in series)))
            for item in series:
                s_row = QTreeWidgetItem((item.name or trans.t('batch_ome_series').format(index=item.index + 1), trans.t('batch_ome_series_detail').format(times=item.times, channels=len(item.channels), depth=item.depth)))
                row.addChild(s_row)
                vals = [trans.t('batch_ome_calibration').format(axis=ax, **q.as_dict()) for ax, q in item.physical_sizes.items()]
                if item.time_increment is not None:
                    vals.append(trans.t('batch_ome_interval').format(**item.time_increment.as_dict()))
                if vals:
                    s_row.addChild(QTreeWidgetItem(('', ' · '.join(vals))))
                names = ', '.join(ch or trans.t('batch_ome_channel').format(index=idx + 1) for idx, ch in enumerate(item.channels))
                s_row.addChild(QTreeWidgetItem((trans.t('batch_ome_group_column'), names)))
                s_row.addChild(QTreeWidgetItem((trans.t('batch_ome_example'), next(item.groups()).name)))
                s_row.setExpanded(len(series) == 1)
        row.setExpanded(True)

    def _on_ome_preview_finished(self) -> None:
        if self.sender() is self._ome_preview_worker:
            self._ome_preview_worker = None
            self._update_ome_controls()

    def _remove_ome_sources(self) -> None:
        if self._ome_preview_worker is not None:
            return
        rows = set()
        for item in self.ome_list.selectedItems():
            while item.parent() is not None:
                item = item.parent()
            rows.add(self.ome_list.indexOfTopLevelItem(item))
        for index in sorted(rows, reverse=True):
            self._ome_series.pop(self._ome_paths.pop(index))
            self.ome_list.takeTopLevelItem(index)
        self._update_ome_controls()

    def _ome_ready(self):
        return self._ome_preview_worker is None and bool(self._ome_paths) and all(self._ome_series.get(p) for p in self._ome_paths)

    def _can_open_ome_as_regular(self):
        return self._ome_focused and self._ome_ready() and len(self._ome_paths) == 1 and len(s := self._ome_series[self._ome_paths[0]]) == 1 and s[0].regular_stack

    def _open_ome_as_regular(self) -> None:
        if self._can_open_ome_as_regular():
            self.ome_open_as_regular = True
            self.reject()

    def _update_ome_controls(self) -> None:
        busy = self._ome_preview_worker is not None
        self.btn_add_ome.setEnabled(not busy)
        self.btn_remove_ome.setEnabled(not busy and bool(self.ome_list.selectedItems()))
        self.ome_regular_btn.setVisible(self._can_open_ome_as_regular())
        if self.rb_ome_tiff.isChecked():
            self.btn_start.setEnabled(self._ome_ready())
        if busy:
            summary = trans.t('batch_ome_reading')
        elif not self._ome_paths:
            summary = trans.t('batch_ome_empty')
        else:
            series = [item for items in self._ome_series.values() for item in items]
            summary = trans.t('batch_ome_summary').format(files=len(self._ome_paths), series=len(series), groups=sum(i.group_count for i in series))
        self.ome_summary.setText(summary)

    def _last_pick_dir(self) -> str:
        val = str(get_settings().value(BATCH_PICK_DIR_KEY, "") or "")
        return val if val and os.path.isdir(val) else ""

    # ------------------------------------------------------------------
    # Import & thumbnail workers
    # ------------------------------------------------------------------
    def _start_import(self, mode: str, on_thumbnails=None, on_stack=None, folder_paths=None, folder_path=None, sort_by: str = 'filename', scale_factor=None) -> bool:
        if mode == 'stack' and self.chk_grouping.isChecked():
            return bool(self._warn(trans.t('batch_group_split_error')))
        if self._import_busy:
            if not (mode == 'stack' and self._import_mode == 'thumbnails'):
                return False
            pending = [p for p in self._active_thumbnail_paths if p in self._folder_paths and p not in self._invalid_thumbnail_paths and p not in self._applied_thumbnail_paths] + self._pending_thumbnails
            self.cancel_imports()
            self._pending_thumbnails = pending
        from core.workers import BatchImportWorker
        self._import_generation += 1
        mask_path = self.sensor_cleanup.path.text().strip()
        worker = BatchImportWorker(
            mode, folder_paths=folder_paths, folder_path=folder_path,
            scale_factor=self.load_scale_factor if scale_factor is None else scale_factor,
            sort_by=sort_by, exclude_paths=[mask_path] if mode == 'thumbnails' and mask_path else [],
            thread_count=self._runtime_settings.get('thread_count', 0),
            resource_preference=self._runtime_settings.get('resource_preference', 'balanced'),
        )
        worker.import_generation = self._import_generation
        self._import_worker, self._import_busy, self._import_mode = worker, True, mode
        self._applied_thumbnail_paths, self._active_thumbnail_paths = set(), (tuple(folder_paths or ()) if mode == 'thumbnails' else ())
        self._thumbnail_done, self._import_callbacks = 0, {'thumbnails': on_thumbnails, 'stack': on_stack}
        _track_import_worker(worker)
        self._set_import_busy(True)
        if mode == 'stack':
            worker.stack_loaded.connect(self._on_import_stack_ready)
        else:
            if hasattr(worker, 'folder_loaded'):
                worker.folder_loaded.connect(self._on_import_folder_ready)
            worker.folders_loaded.connect(self._on_import_folders_ready)
        worker.finished.connect(self._on_import_finished)
        worker.start()
        return True

    def _active_import_sender(self):
        worker = self.sender()
        return worker is not None and worker is self._import_worker and getattr(worker, 'import_generation', None) == self._import_generation

    def _on_import_folder_ready(self, folder_path, image) -> None:
        if not self._active_import_sender() or folder_path in self._applied_thumbnail_paths:
            return
        self._applied_thumbnail_paths.add(folder_path)
        self._thumbnail_done += 1
        self._update_import_status_labels()
        if (cb := self._import_callbacks.get('thumbnails')) is not None and folder_path not in self._invalid_thumbnail_paths:
            cb([(folder_path, image)])

    def _on_import_folders_ready(self, results) -> None:
        if self._active_import_sender() and (cb := self._import_callbacks.pop('thumbnails', None)) is not None:
            if remaining := [(p, img) for p, img in results if p not in self._invalid_thumbnail_paths and p not in self._applied_thumbnail_paths]:
                self._applied_thumbnail_paths.update(p for p, _ in remaining)
                cb(remaining)

    def _on_import_stack_ready(self, folder, entries, message) -> None:
        if self._active_import_sender() and (cb := self._import_callbacks.pop('stack', None)) is not None:
            cb(folder, entries, message)

    def _on_import_finished(self) -> None:
        if self._active_import_sender():
            self._reset_import_state()
            self._pump_folder_thumbnails()
            self._set_import_busy(self._import_busy)

    def _reset_import_state(self) -> None:
        self._import_worker = self._import_mode = None
        self._import_callbacks, self._import_busy = {}, False
        self._invalid_thumbnail_paths.clear()
        self._applied_thumbnail_paths.clear()
        self._active_thumbnail_paths, self._thumbnail_done = (), 0

    def _update_import_status_labels(self) -> None:
        if (tl := getattr(self, '_thumbnail_status_label', None)) is not None:
            if self._import_busy and self._import_mode == 'thumbnails' and self._active_thumbnail_paths:
                total = len(self._active_thumbnail_paths)
                tl.setText(trans.t('batch_loading_thumbnails').format(done=min(self._thumbnail_done, total), total=total))
                tl.show()
            else:
                tl.clear()
                tl.hide()
        if (sl := getattr(self, '_stack_import_status_label', None)) is not None:
            if self._import_busy and self._import_mode == 'stack':
                sl.setText(trans.t('msg_loading_stack'))
                sl.show()
            elif self._adaptive_busy:
                sl.setText(trans.t('batch_preview_adaptive_analyzing').format(done=self._adaptive_progress[0], total=self._adaptive_progress[1]))
                sl.show()
            else:
                sl.clear()
                sl.hide()

    def _set_import_busy(self, busy: bool) -> None:
        stack_import_busy = bool(busy and self._import_mode == 'stack')
        stack_busy = bool(stack_import_busy or self._adaptive_busy)
        if hasattr(self, 'chk_grouping'):
            self._sync_option_states()
        if (btn_start := getattr(self, "btn_start", None)) is not None:
            self._update_ome_controls() if self.get_import_mode() == 'ome_tiff' else btn_start.setEnabled(not stack_busy)
        if (btn_single := getattr(self, "btn_add_single_folder", None)) is not None:
            btn_single.setEnabled(not stack_import_busy)
        self._update_import_status_labels()

    def _cancel_adaptive_split(self) -> None:
        worker = self._adaptive_worker
        self._adaptive_generation += 1
        self._adaptive_worker, self._adaptive_busy, self._adaptive_progress = None, False, (0, 0)
        if worker is not None:
            worker.cancel()
        self._set_import_busy(self._import_busy)

    def cancel_imports(self) -> None:
        worker = self._import_worker
        self._import_generation += 1
        self._reset_import_state()
        self._pending_thumbnails.clear()
        self._cancel_adaptive_split()
        if worker is not None:
            worker.cancel()

    def _stop_workers(self) -> None:
        if self._ome_preview_worker is not None:
            self._ome_preview_worker.requestInterruption()
            self._ome_preview_worker = None
        self.cancel_imports()

    def done(self, result):
        self._stop_workers()
        super().done(result)

    def closeEvent(self, event):
        self._stop_workers()
        super().closeEvent(event)

    def reject(self):
        self._stop_workers()
        super().reject()

    def accept(self):
        if (self._import_busy and self._import_mode == 'stack') or self._adaptive_busy:
            _qt_widgets.QMessageBox.information(self, trans.t('batch_title'), trans.t('batch_import_in_progress'))
            return
        if self.get_import_mode() == 'ome_tiff' and not self._ome_ready():
            return
        self.cancel_imports()
        super().accept()

    def add_folders_to_list(self, folder_paths) -> None:
        for fp in folder_paths:
            if fp not in self._folder_paths:
                self._folder_paths.append(fp)
                self.folder_list.addItem(QListWidgetItem(f"{os.path.basename(os.path.normpath(fp))}\n{fp}"))
                self.folder_thumbnails.append(None)
                self._update_folder_placeholder()
                self._pending_thumbnails.append(fp)
        self._pump_folder_thumbnails()

    def _pump_folder_thumbnails(self):
        if self._import_busy:
            return
        pending = [p for p in self._pending_thumbnails if p in self._folder_paths]
        self._pending_thumbnails.clear()
        if pending:
            self._start_import('thumbnails', folder_paths=pending, on_thumbnails=self._apply_thumbnails)

    def _apply_thumbnails(self, results) -> None:
        from core.image_loader import ImageStackLoader
        loader = ImageStackLoader()
        for folder_path, first in results:
            if folder_path not in self._folder_paths:
                continue
            idx = self._folder_paths.index(folder_path)
            item = self.folder_list.item(idx)
            if first is None:
                if item is not None:
                    item.setToolTip(trans.t('converter_no_preview'))
                continue
            thumb = loader.create_thumbnails([first], thumb_size=60)[0]
            if idx < len(self.folder_thumbnails):
                self.folder_thumbnails[idx] = thumb
            if item is not None:
                item.setIcon(QIcon(thumb))
        self._fit_folder_list()

    def add_folder_to_list(self, folder_path: str) -> None:
        if folder_path not in self._folder_paths:
            self.add_folders_to_list([folder_path])

    def remove_selected_folders(self):
        if not (selected := self.folder_list.selectedItems()):
            return
        for row in sorted((self.folder_list.row(it) for it in selected), reverse=True):
            self.folder_list.takeItem(row)
            path = self._folder_paths.pop(row)
            self._pending_thumbnails = [p for p in self._pending_thumbnails if p != path]
            if self._import_busy:
                self._invalid_thumbnail_paths.add(path)
            if row < len(self.folder_thumbnails):
                self.folder_thumbnails.pop(row)
        self._update_folder_placeholder()

    # ------------------------------------------------------------------
    # Mode & format switching
    # ------------------------------------------------------------------
    def on_output_option_changed(self):
        self.subfolder_controls.setVisible(self.rb_subfolder.isChecked())
        self.custom_folder_controls.setVisible(self.rb_custom_folder.isChecked())
        self._refresh_output_summary()

    def _on_import_mode_selected(self, checked):
        if checked:
            self.on_import_mode_changed()

    def on_import_mode_changed(self):
        mode = self.get_import_mode()
        ome = mode == 'ome_tiff'
        self.folder_group.setVisible(mode == 'multiple_folders')
        self.single_folder_group.setVisible(mode == 'single_folder')
        self.ome_group.setVisible(ome)
        self.format_combo.model().item(self.format_combo.findText('DNG')).setEnabled(not ome)
        if ome != self._ome_format_active:
            if ome:
                self._folder_format = self.format_combo.currentText()
                self.format_combo.setCurrentText(self._ome_format)
            else:
                self._ome_format = self.format_combo.currentText()
                self.format_combo.setCurrentText(self._folder_format)
            self._ome_format_active = ome
        self._refresh_output_summary()
        self.btn_start.setText(trans.t('batch_ome_start') if ome else trans.t('batch_btn_start'))
        self._set_import_busy(self._import_busy)

    def _current_split_method(self) -> str:
        data = self.split_method_combo.currentData()
        if data in ('adaptive', 'count', 'time_threshold', 'exposure'):
            return data
        return ('adaptive', 'count', 'time_threshold', 'exposure')[min(max(self.split_method_combo.currentIndex(), 0), 3)]

    def _sync_split_method_controls(self) -> None:
        method = self._current_split_method()
        self.param_row_widget.setVisible(method != 'adaptive')
        self.adaptive_hint_label.hide()
        if method != self._last_split_method:
            if (spec := _SPLIT_PARAM_SPECS.get(method)) is not None:
                lbl_key, dec, step, lo, hi, val, unit_key = spec
                with QSignalBlocker(self.param_spinbox):
                    self.param_label.setText(trans.t(lbl_key))
                    self.param_spinbox.setDecimals(dec)
                    self.param_spinbox.setSingleStep(step)
                    self.param_spinbox.setRange(lo, hi)
                    self.param_spinbox.setValue(val)
                    self.param_unit_label.setText(trans.t(unit_key))
            self._last_split_method = method

    def on_split_method_changed(self, _index=None):
        self._sync_split_method_controls()
        self.update_single_folder_preview()

    def on_format_changed(self, format_text):
        is_jpg = format_text.upper() == "JPG"
        for w in (self.quality_label, self.quality_slider, self.quality_value_label):
            w.setVisible(is_jpg)
        self.depth_hint.hide()

    # ------------------------------------------------------------------
    # Single-folder split preview & adaptive split worker
    # ------------------------------------------------------------------
    def _effective_single_folder_entries(self):
        from utils.path_identity import same_path
        mask = self.sensor_cleanup.path.text().strip()
        return [e for e in self.single_folder_images_with_times if not mask or not same_path(e[0], mask)]

    @staticmethod
    def _adaptive_entry_key(entry) -> tuple:
        path, frame = (entry[0] if len(entry) > 0 else ""), (entry[1] if len(entry) > 1 else None)
        export_name = entry[3] if len(entry) > 3 else path
        return (os.path.normcase(os.path.normpath(str(path))), export_name, getattr(frame, 'page', None), id(frame) if frame is not None else 0)

    @staticmethod
    def _format_adaptive_preview(total_images: int, stacks: list) -> str:
        if (group_count := len(stacks)) <= 1:
            return trans.t('batch_preview_fmt_adaptive').format(total_images, group_count)
        sizes = [str(len(s)) for s in stacks]
        summary = (" / ".join(sizes[:5]) + " / …") if len(sizes) > 6 else " / ".join(sizes)
        return trans.t('batch_preview_fmt_adaptive_groups').format(total_images, group_count, summary)

    def _active_adaptive_sender(self) -> bool:
        worker = self.sender()
        return worker is not None and worker is self._adaptive_worker and getattr(worker, 'adaptive_generation', None) == self._adaptive_generation

    def _start_adaptive_split(self, entries: list) -> None:
        from core.workers import AdaptiveSplitWorker
        self._cancel_adaptive_split()
        self._adaptive_generation += 1
        worker = AdaptiveSplitWorker(entries, thread_count=self._runtime_settings.get('thread_count', 0))
        worker.adaptive_generation, worker.adaptive_entries = self._adaptive_generation, list(entries)
        self._adaptive_worker, self._adaptive_busy, self._adaptive_progress = worker, True, (0, len(entries))
        self.single_folder_stacks = []
        self.preview_label.setText(trans.t('batch_preview_adaptive_analyzing').format(done=0, total=len(entries)))
        self._set_import_busy(self._import_busy)
        worker.progress.connect(self._on_adaptive_progress)
        worker.split_ready.connect(self._on_adaptive_split_ready)
        worker.failed.connect(self._on_adaptive_split_failed)
        worker.finished.connect(self._on_adaptive_split_finished)
        _track_import_worker(worker)
        worker.start()

    def _on_adaptive_progress(self, done: int, total: int) -> None:
        if not self._active_adaptive_sender():
            return
        self._adaptive_progress = (done, total)
        self.preview_label.setText(trans.t('batch_preview_adaptive_analyzing').format(done=done, total=total))
        self._update_import_status_labels()

    def _finish_adaptive_split(self, entries, stacks) -> None:
        self.single_folder_stacks = list(stacks or [])
        self.preview_label.setText(self._format_adaptive_preview(len(entries), self.single_folder_stacks))
        self._adaptive_busy, self._adaptive_progress = False, (0, 0)
        self._set_import_busy(self._import_busy)

    def _on_adaptive_split_ready(self, stacks, descriptors) -> None:
        if not self._active_adaptive_sender():
            return
        entries = getattr(self._adaptive_worker, 'adaptive_entries', ())
        if descriptors is not None and len(descriptors) == len(entries):
            for entry, desc in zip(entries, descriptors):
                self._adaptive_descriptor_cache[self._adaptive_entry_key(entry)] = desc
        self._finish_adaptive_split(entries, stacks)

    def _on_adaptive_split_failed(self, _message: str) -> None:
        if self._active_adaptive_sender():
            entries = list(getattr(self._adaptive_worker, 'adaptive_entries', ()))
            self._finish_adaptive_split(entries, [entries] if entries else [])

    def _on_adaptive_split_finished(self) -> None:
        if self._active_adaptive_sender():
            self._adaptive_worker, self._adaptive_busy, self._adaptive_progress = None, False, (0, 0)
            self._set_import_busy(self._import_busy)

    def update_single_folder_preview(self):
        self._cancel_adaptive_split()
        if not self.single_folder_images_with_times:
            self.single_folder_stacks = []
            self.preview_label.setText(trans.t('batch_preview_no_folder'))
            return
        split_method = self._current_split_method()
        from core.image_loader import ImageStackLoader
        from utils.sorting import natural_sort_key
        loader, entries = ImageStackLoader(), self._effective_single_folder_entries()
        entries.sort(
            key=(lambda i: (i[2] is None, i[2] or 0, natural_sort_key(i[3] if len(i) > 3 else i[0])))
            if split_method == 'time_threshold'
            else (lambda i: natural_sort_key(i[3] if len(i) > 3 else i[0]))
        )
        if split_method == 'adaptive':
            if len(entries) <= 1:
                self.single_folder_stacks = [entries] if entries else []
                self.preview_label.setText(self._format_adaptive_preview(len(entries), self.single_folder_stacks))
                return
            keys = [self._adaptive_entry_key(e) for e in entries]
            if all(k in self._adaptive_descriptor_cache for k in keys):
                from core.adaptive_split import split_entries_adaptive
                stacks, _d, _s = split_entries_adaptive(entries, descriptors=[self._adaptive_descriptor_cache[k] for k in keys])
                self.single_folder_stacks = stacks
                self.preview_label.setText(self._format_adaptive_preview(len(entries), stacks))
                return
            self._start_adaptive_split(entries)
            return
        if split_method == 'count':
            p = int(self.param_spinbox.value())
            stacks, label = loader.split_by_count(entries, p), trans.t('batch_preview_fmt_count').format(len(entries), 0, p)
            label = trans.t('batch_preview_fmt_count').format(len(entries), len(stacks), p)
        elif split_method == 'time_threshold':
            p = float(self.param_spinbox.value())
            stacks = loader.split_by_time_threshold(entries, p)
            label = trans.t('batch_preview_fmt_time').format(len(entries), len(stacks), p)
        else:
            from core.exposure_split import read_exposure_infos, split_by_exposure
            ev_step, paths = float(self.param_spinbox.value()), tuple(i[0] for i in entries)
            cache = getattr(self, '_exposure_info_cache', None)
            if cache is None or cache[0] != paths:
                cache = self._exposure_info_cache = (paths, read_exposure_infos(paths))
            stacks = split_by_exposure(entries, ev_step=ev_step, exposure_map=cache[1])
            label = trans.t('batch_preview_fmt_exposure').format(len(entries), len(stacks), f"{ev_step:g}")
        self.preview_label.setText(label)
        self.single_folder_stacks = stacks

    def add_single_folder(self):
        if fp := FileDialog.getExistingDirectory(self, trans.t('batch_btn_select_split'), ""):
            self._start_import('stack', folder_path=fp, on_stack=self._apply_single_folder_import)

    def _apply_single_folder_import(self, folder_path, entries, message):
        if not entries:
            _qt_widgets.QMessageBox.warning(self, trans.t("msg_load_failed"), trans.t("msg_load_images_failed_text").format(message=message))
            return
        self._adaptive_descriptor_cache.clear()
        self.single_folder_images_with_times, self.single_folder_folder_path = entries, folder_path
        self.single_folder_path_label.setText(trans.t('import_folder_display').format(os.path.basename(folder_path)))
        self.single_folder_path_label.setToolTip(folder_path)
        self.update_single_folder_preview()

    # ------------------------------------------------------------------
    # Accessors & method/option synchronization
    # ------------------------------------------------------------------
    @property
    def folder_paths(self):
        return self._ome_paths if self.rb_ome_tiff.isChecked() else self._folder_paths

    @folder_paths.setter
    def folder_paths(self, paths):
        self._folder_paths = paths

    def get_import_mode(self):
        return 'ome_tiff' if self.rb_ome_tiff.isChecked() else ("single_folder" if self.rb_single_folder.isChecked() else "multiple_folders")

    def get_split_settings(self):
        if not self.rb_single_folder.isChecked():
            return None, None
        if (method := self._current_split_method()) == 'adaptive':
            return 'adaptive', None
        val = self.param_spinbox.value()
        return (method, int(val)) if method == 'count' else (method, float(val))

    def browse_output_folder(self):
        if fp := FileDialog.getExistingDirectory(self, trans.t('batch_out_custom'), ""):
            self.custom_folder_path.setText(fp)

    def _show_output_settings(self):
        self.settings_tabs.setCurrentWidget(self.output_page)
        self.format_combo.setFocus()

    def _update_output_summary(self, destination: str | None = None, supplied_path: str | None = None):
        if destination is None:
            destination, supplied_path = self.get_output_settings()
        # Ampersands are literal here: text() escapes QRadioButton mnemonics, so read the source keys.
        path = supplied_path or ''
        if destination == 'same':
            location = trans.t('batch_out_same')
        elif destination == 'subfolder':
            location = f"{path}  ·  {trans.t('batch_out_subfolder')}"
        else:
            location = path or trans.t('batch_out_custom')
        text = f"{trans.t('batch_output_group')}  ·  {self.format_combo.currentText()}  ·  {location}"
        summary = self.output_summary
        summary.setText(text)
        summary.setAccessibleName(text)
        summary.setToolTip(text)

    def get_output_settings(self):
        if self.rb_subfolder.isChecked():
            return "subfolder", self.subfolder_name.text()
        return ("same", None) if self.rb_same_folder.isChecked() else ("custom", self.custom_folder_path.text())

    def _refresh_output_summary(self) -> None:
        # Stored output avoids recursion if a change handler reads the summary back.
        destination, path = self.get_output_settings()
        self._update_output_summary(destination, path)

    def _seed_from_parent(self):
        if (window := self.parent_window) is None:
            return
        method, alignment = window.current_fusion_method(), window.current_alignment_method()
        if method != 'none':
            get_fusion(method)
        alignment_steps(alignment)
        self.fusion_combo.setCurrentIndex(self.fusion_combo.findData(method))
        fill_alignment_combo(self.align_combo, window, include_current=alignment)
        self.align_combo.setCurrentIndex(self.align_combo.findData(alignment))
        self.chk_reverse_order.setChecked(bool(getattr(window, 'stack_reverse_order', False)))
        self.chk_sharpen_output.setChecked(bool(getattr(window, 'sharpen_output', False)))
        self.sharpen_strength_spin.setValue(getattr(window, 'sharpen_strength', DEFAULT_SHARPEN_STRENGTH))
        if callable(getter := getattr(window, 'brightness_option_for', None)):
            if (cur := self.fusion_combo.currentData()) != 'none':
                self.chk_exposure_match.setChecked(bool(getter('exposure_match', cur)))
            self.chk_base_correct.setChecked(bool(getter('base_correct', cur)))

    def _apply_fusion_availability(self) -> None:
        from core.multi_focus_fusion import is_ai_fusion_available
        apply_method_availability(self.fusion_combo, fusion_algorithms(), self.parent_window, ai_available=bool(is_ai_fusion_available()))
        fill_alignment_combo(self.align_combo, self.parent_window)

    def _method_lock_reason(self):
        self._apply_fusion_availability()
        return next((c.currentData(Qt.ItemDataRole.ToolTipRole) or trans.t('msg_error') for c in (self.fusion_combo, self.align_combo) if not selected_item_enabled(c)), '')

    def _sync_registration_controls(self):
        if (method := self.align_combo.currentData()) is None:
            return
        if method not in self._registration_drafts:
            getter = getattr(self.parent_window, 'registration_parameters_for', None)
            self._registration_drafts[method] = getter(method) if callable(getter) else desktop_registration_parameters(method)
        self._editing_alignment = method
        self.registration_parameter_panel.set_parameters(
            registration_parameter_specs(method), self._registration_drafts[method],
            visible_parameters=('failure_policy',) if method == 'openfocus' else None,
        )
        self._registration_has_specs = bool(self.registration_parameter_panel.editors)
        self.registration_parameter_panel.setVisible(self._registration_has_specs)
        self.params_rule.setVisible(self._fusion_has_specs or self._registration_has_specs)

    def _grouping_changed(self, enabled):
        if self.chk_grouping.isEnabled():
            self._grouping_pref = bool(enabled)
        self._sync_option_states()

    def _group_size_changed(self, value):
        with QSignalBlocker(self.group_overlap_spin):
            maximum = value - 2
            self.group_overlap_spin.setMaximum(maximum)
            self.group_overlap_spin.setValue(min(self._group_overlap_preference, maximum))

    def _remember_save_aligned(self, checked: bool) -> None:
        if self.save_aligned_cb.isEnabled():
            self._save_aligned_pref = bool(checked)
        self._sync_option_states()

    def _sync_option_states(self) -> None:
        method = self.fusion_combo.currentData()
        fusion_off = method in (None, 'none')
        spec = None if fusion_off else get_fusion(method)
        if self.rb_ome_tiff.isChecked():
            grouping_reason = trans.t('batch_ome_grouping_hint')
        elif not self.rb_multiple_folders.isChecked():
            grouping_reason = trans.t('batch_group_split_error')
        elif fusion_off or self._save_aligned_pref:
            grouping_reason = trans.t('batch_group_output_error')
        else:
            grouping_reason = ''
        stack_busy = bool(self._import_busy and self._import_mode == 'stack')
        if grouping_reason:
            if self.chk_grouping.isChecked():
                self._grouping_pref = True
            _set_checked_silent(self.chk_grouping, False)
        elif not stack_busy and self._grouping_pref and not self.chk_grouping.isChecked():
            _set_checked_silent(self.chk_grouping, True)
        grouping_on = self.chk_grouping.isChecked()
        self.chk_grouping.setEnabled(not grouping_reason and not stack_busy)
        self.group_controls.setVisible(grouping_on)
        self.group_controls.setEnabled(not stack_busy)
        self.chk_grouping.setToolTip(grouping_reason or trans.t('batch_group_hint'))
        self.group_note.setText(grouping_reason)
        self.group_note.setVisible(bool(grouping_reason) and not self.rb_ome_tiff.isChecked())

        if method == 'none':
            sa_en, sa_chk, sa_tip, note_vis = False, True, trans.t('batch_save_aligned_forced'), False
        elif grouping_on:
            sa_en, sa_chk, sa_tip, note_vis = False, False, trans.t('batch_group_output_error'), True
        else:
            sa_en, sa_chk, sa_tip, note_vis = True, self._save_aligned_pref, trans.t('batch_save_aligned_hint'), False
        self.save_aligned_cb.setEnabled(sa_en)
        _set_checked_silent(self.save_aligned_cb, sa_chk)
        self.save_aligned_cb.setToolTip(sa_tip)
        if note_vis:
            self.save_aligned_note.setText(sa_tip)
        self.save_aligned_note.setVisible(note_vis)

        fusion_only_hint = trans.t('radio_no_fusion_hint')
        for box, hint_key in (('chk_exposure_match', 'chk_exposure_match_hint'), ('chk_base_correct', 'chk_base_correct_hint'), ('chk_sharpen_output', 'chk_sharpen_output_hint')):
            w = getattr(self, box)
            w.setEnabled(not fusion_off)
            w.setToolTip(fusion_only_hint if fusion_off else trans.t(hint_key))
        self._sync_sharpen_strength()
        locked = bool(spec is not None and spec.order_sensitive)
        self.chk_reverse_order.setEnabled(not fusion_off and not locked)
        self.chk_reverse_order.setToolTip(fusion_only_hint if fusion_off else trans.t('chk_reverse_order_locked_hint' if locked else 'chk_reverse_order_hint'))

    def _sync_sharpen_strength(self) -> None:
        self.sharpen_strength_row.setEnabled(self.chk_sharpen_output.isEnabled() and self.chk_sharpen_output.isChecked())

    def _sync_method_controls(self) -> None:
        method, previous = self.fusion_combo.currentData(), self._editing_method
        if previous not in (None, 'none'):
            self._exposure_drafts[previous] = self.chk_exposure_match.isChecked()
        if method not in (None, 'none'):
            if method not in self._exposure_drafts:
                getter = getattr(self.parent_window, 'brightness_option_for', None)
                self._exposure_drafts[method] = bool(getter('exposure_match', method)) if callable(getter) else get_fusion(method).default_exposure_match
            self.chk_exposure_match.setChecked(self._exposure_drafts[method])
        self._editing_method = method
        specs = () if method in (None, 'none') else get_fusion(method).parameters
        if method not in self._fusion_drafts:
            getter = getattr(self.parent_window, 'fusion_parameters_for', None)
            self._fusion_drafts[method] = getter(method) if callable(getter) and specs else (resolve_fusion_parameters(method) if specs else {})
        self.fusion_parameter_panel.set_parameters(specs, self._fusion_drafts[method])
        self.fusion_parameter_panel.setVisible(bool(specs))
        self._fusion_has_specs = bool(specs)
        self.params_rule.setVisible(self._fusion_has_specs or self._registration_has_specs)
        self._sync_option_states()

    # ------------------------------------------------------------------
    # Settings collection & validation
    # ------------------------------------------------------------------
    def get_processing_settings(self):
        if reason := self._method_lock_reason():
            raise ValueError(reason)
        format_str, fusion_method, align_method = self.format_combo.currentText().lower(), (self.fusion_combo.currentData() or "none"), (self.align_combo.currentData() or "none")
        runtime = {
            **self._runtime_settings,
            'base_frame': default_base_frame(fusion_method, self.chk_base_correct.isChecked()),
            'exposure_match': self.chk_exposure_match.isChecked(),
            'exposure_reference_index': getattr(self.parent_window, 'exposure_reference_index', None),
            'sharpen_output': self.chk_sharpen_output.isChecked(),
            'sharpen_strength': self.sharpen_strength_spin.value(),
            'sort_mode': 'desc' if self.chk_reverse_order.isChecked() else 'asc',
        }
        scale_cfg = None
        if self.parent_window and getattr(self.parent_window, "scale_bar_enabled", False):
            manual = float(getattr(self.parent_window, "scale_um_per_px_manual", 0.0) or 0.0)
            scale_cfg = {"manual_px_um": manual if manual > 0 else None, **{k: getattr(self.parent_window, a, d) for k, a, d in _SCALE_BAR_ATTRS}}
        from utils import watermark
        return {
            "format": format_str, "jpg_quality": self.quality_slider.value() if format_str == "jpg" else 100,
            "fusion_method": fusion_method, "fusion_params": self.fusion_parameter_panel.values(),
            "reg_methods": list(alignment_steps(align_method)), 'alignment': align_method,
            'registration_parameters': self.registration_parameter_panel.values(),
            "reg_scale_percent": int(self.downscale_slider.value()),
            'group_size': self.group_size_spin.value() if self.chk_grouping.isChecked() else 0,
            'group_overlap': self.group_overlap_spin.value(),
            "save_aligned": True if fusion_method == "none" else self.save_aligned_cb.isChecked(),
            "scale_bar": scale_cfg, 'strip_exif': bool(getattr(self.parent_window, 'strip_exif_on_export', False)),
            "watermark": watermark.settings_from_window(self.parent_window) if self.parent_window is not None else None,
            'defect_mask_path': self.sensor_cleanup.path.text().strip(),
            'sensor_denoise': self.sensor_cleanup.denoise.isChecked(), 'load_scale_factor': self.load_scale_factor,
            'runtime_settings': runtime,
            'output_filename_template': str(getattr(self.parent_window, 'output_filename_template', '') or ''),
            'output_name_prefix': str(getattr(self.parent_window, 'output_name_prefix', '') or ''),
            'frozen_stacks': [list(s) for s in self.single_folder_stacks],
        }

    def preload_single_folder(self, folder_path: str, scale_factor: float = 1.0) -> None:
        self.rb_single_folder.setChecked(True)
        self.on_import_mode_changed()
        idx = self.split_method_combo.findData('adaptive')
        self.split_method_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self._sync_split_method_controls()
        self.load_scale_factor = scale_factor
        self._start_import('stack', folder_path=folder_path, scale_factor=scale_factor, on_stack=self._apply_single_folder_import)

    def preload_multiple_folders(self, folder_paths: list[str], scale_factor: float = 1.0) -> None:
        self.rb_multiple_folders.setChecked(True)
        self.on_import_mode_changed()
        self.load_scale_factor = scale_factor
        self.add_folders_to_list(folder_paths)

    def _warn(self, msg: str, title_key: str = 'msg_error') -> None:
        _qt_widgets.QMessageBox.warning(self, trans.t(title_key), msg)

    def start_batch_processing(self):
        if reason := self._method_lock_reason():
            self._warn(reason)
            return
        if sensor_error := self.sensor_cleanup.validate():
            self._warn(sensor_error)
            return
        import_mode, (split_method, _) = self.get_import_mode(), self.get_split_settings()
        group_size = self.group_size_spin.value() if self.chk_grouping.isChecked() else 0
        if group_size:
            for cond, key in (
                (import_mode != 'multiple_folders', 'batch_group_split_error'),
                (group_size < 2 or self.group_overlap_spin.value() > group_size - 2, 'batch_group_range_error'),
                (self.fusion_combo.currentData() in (None, 'none') or self.save_aligned_cb.isChecked(), 'batch_group_output_error'),
            ):
                if cond:
                    self._warn(trans.t(key))
                    return
        if import_mode == "multiple_folders":
            if not self.folder_paths:
                self._warn(trans.t("msg_no_folders_text"), "msg_no_folders_title")
                return
            if any(os.path.isfile(p) and is_video_file(p) for p in self.folder_paths):
                for cond, key in (
                    (group_size, 'batch_video_group_error'),
                    (self.format_combo.currentText().upper() == 'DNG', 'batch_video_dng_error'),
                    (self.sensor_cleanup.path.text().strip(), 'batch_video_defect_mask_error'),
                ):
                    if cond:
                        self._warn(trans.t(key))
                        return
        elif import_mode == 'ome_tiff':
            if not self._ome_ready():
                return None
            if self.format_combo.currentText().upper() == 'DNG':
                self._warn(trans.t('batch_ome_format_error'))
                return
        elif not self.single_folder_images_with_times:
            self._warn(trans.t("msg_no_folder_text"), "msg_no_folder_title")
            return
        if problem := self._validate_output_target(*self.get_output_settings()):
            self._show_output_settings()
            self._warn(problem)
            if not self.rb_same_folder.isChecked():
                (self.subfolder_name if self.rb_subfolder.isChecked() else self.custom_folder_path).setFocus()
            return
        if import_mode == 'single_folder':
            if not self._adaptive_busy and (split_method != 'adaptive' or not self.single_folder_stacks):
                self.update_single_folder_preview()
            if self._adaptive_busy:
                _qt_widgets.QMessageBox.information(self, trans.t('batch_title'), trans.t('batch_import_in_progress'))
                return
            entries = self._effective_single_folder_entries()
            if not entries or not self.single_folder_stacks:
                self._warn(trans.t('msg_no_folder_text'), 'msg_no_folder_title')
                return
            if split_method == 'time_threshold':
                from core.image_loader import ImageStackLoader
                if missing := ImageStackLoader.missing_timestamps(entries):
                    self._warn(trans.t('batch_missing_times').format(n=missing))
                    return
            if (self.fusion_combo.currentData() or 'none') != 'none' and any(len(s) < 2 for s in self.single_folder_stacks):
                self._warn(trans.t('depth_need_two_frames').format(n=1))
                return
        self.accept()
        return None

    def _source_output_folders(self) -> list:
        mode = self.get_import_mode()
        if mode == "single_folder":
            return [getattr(self, "single_folder_folder_path", "") or ""]
        if mode == 'ome_tiff':
            return list(dict.fromkeys(os.path.dirname(p) for p in self._ome_paths))
        return list(dict.fromkeys(os.path.dirname(os.path.abspath(p)) if os.path.isfile(p) else p for p in self.folder_paths))

    def _validate_output_target(self, output_type: str, output_path: str):
        if output_type in ("custom", "subfolder") and not (target := (output_path or "").strip()):
            return trans.t("msg_no_folder_text")
        if output_type == "custom":
            if (os.path.exists(target) and not os.path.isdir(target)) or not _is_writable_dir(target if os.path.isdir(target) else os.path.dirname(os.path.abspath(target))):
                return _write_error(target)
            return self._existing_result_input(output_type, output_path)
        from utils.export_paths import resolve_output_subfolder
        for folder in self._source_output_folders():
            if not os.path.isdir(folder):
                return _write_error(folder)
            try:
                resolved = resolve_output_subfolder(folder, output_path) if output_type == 'subfolder' else folder
            except ValueError:
                return _write_error(os.path.realpath(os.path.join(folder, output_path)))
            if (os.path.exists(resolved) and not os.path.isdir(resolved)) or not _is_writable_dir(resolved if os.path.isdir(resolved) else folder):
                return _write_error(resolved)
        return self._existing_result_input(output_type, output_path)

    def _existing_result_input(self, output_type: str, output_path):
        if self.get_import_mode() == 'ome_tiff' or (self.fusion_combo.currentData() or 'none') == 'none':
            return None
        from utils.export_paths import batch_result_among_inputs
        split, window = self.get_import_mode() == 'single_folder', getattr(self, 'parent_window', None)
        try:
            existing = batch_result_among_inputs(
                () if split else self.folder_paths, [[e[0] for e in s] for s in self.single_folder_stacks] if split else None,
                output_type, output_path, self.format_combo.currentText(),
                exclude_paths=(self.sensor_cleanup.path.text().strip(),),
                prefix=str(getattr(window, 'output_name_prefix', '') or ''),
                template=str(getattr(window, 'output_filename_template', '') or ''),
            )
        except OSError as exc:
            return str(exc)
        return trans.t('batch_result_is_input').format(path=existing) if existing else None


def _is_writable_dir(path: str) -> bool:
    if not path or not os.path.isdir(path):
        return False
    try:
        with tempfile.NamedTemporaryFile(dir=path, prefix=".openfocus_probe_", suffix=".tmp"):
            return True
    except OSError:
        return False


def _inspect_folder_import_counts(folder_path: str, excluded_path: str = "") -> Optional[Tuple[int, int]]:
    if not folder_path or not os.path.isdir(folder_path):
        return None
    from core.image_loader import ImageStackLoader
    from utils.path_identity import same_path
    loader, files, subfolders = ImageStackLoader(), [], 0
    try:
        with os.scandir(folder_path) as entries:
            for entry in entries:
                if entry.is_file():
                    if os.path.splitext(entry.name)[1].lower() in loader.SUPPORTED_FORMATS and not (excluded_path and same_path(entry.path, excluded_path)):
                        files.append((entry.name, entry.path))
                elif entry.is_dir() and not entry.name.startswith("."):
                    subfolders += 1
    except OSError:
        return None
    return len(loader._drop_derived_aligned_copies(files)), subfolders


class FolderImportDialog(QDialog):
    """文件夹导入选择对话框 - 让用户选择是单组图像栈还是多组图像栈"""

    def __init__(self, folder_path: str, parent=None, *, image_count: Optional[int] = None, subfolder_count: Optional[int] = None):
        super().__init__(parent)
        self.folder_path, self.parent_window = folder_path, parent
        self.setWindowTitle(trans.t('import_folder_title'))
        layout = make_vbox(self)
        path = QLineEdit(folder_path)
        path.setReadOnly(True)
        path.setToolTip(folder_path)
        path.setAccessibleName(trans.t('import_folder_display').format(os.path.basename(folder_path)))
        if image_count is None and (counts := _inspect_folder_import_counts(folder_path, excluded_path=getattr(parent, "defect_mask_path", "") or "")) is not None:
            image_count, scanned_subfolders = counts
            if subfolder_count is None:
                subfolder_count = scanned_subfolders
        self.image_count, self.subfolder_count = image_count, subfolder_count
        self.summary_label = batch_controls.label(wrap=True)
        self.rb_single = QRadioButton(trans.t('import_option_single'))
        self.rb_single.setChecked(True)
        self.rb_single.setFocus()
        self.rb_batch = QRadioButton(trans.t('import_option_batch'))
        btn_layout, (self.cancel_button, self.ok_button) = button_bar((
            (trans.t('btn_cancel'), self.reject),
            (trans.t('btn_ok'), self.accept, {"object_name": "primaryButton"}),
        ))
        self.ok_button.setDefault(True)
        _add_all(layout, QLabel(trans.t('import_choice_label')), path, self.summary_label, self.rb_single, self.rb_batch)
        layout.addLayout(btn_layout)
        self.rb_single.toggled.connect(self._update_summary)
        self._update_summary()

    def _update_summary(self):
        single, img, sub = self.is_single_stack(), self.image_count, self.subfolder_count or 0
        nested_only = single and img == 0 and bool(sub)
        self.ok_button.setEnabled(not nested_only)
        if single and img is not None:
            text = trans.t("single_stack_folder_count").format(count=img)
            self.summary_label.setText(f"{text}\n{trans.t('single_stack_folder_nested')}" if nested_only else text)
        elif img is None:
            self.summary_label.hide()
        elif img > 0 and sub > 0:
            self.summary_label.setText(trans.t('import_folder_summary_images_and_subfolders').format(images=img, subfolders=sub))
        elif img > 0:
            self.summary_label.setText(trans.t('import_folder_summary_images').format(images=img))
        else:
            self.summary_label.setText(trans.t('import_folder_summary_subfolders_only').format(subfolders=sub) if sub > 0 else trans.t('import_folder_summary_empty'))

    def accept(self):
        if self.ok_button.isEnabled():
            super().accept()

    def is_single_stack(self) -> bool:
        return self.rb_single.isChecked()
