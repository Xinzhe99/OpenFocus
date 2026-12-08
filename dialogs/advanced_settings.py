"""Application preferences, grouped by task and applied together on OK."""
from __future__ import annotations

import os
import threading

from PyQt6.QtCore import QEvent, QPoint, QRect, QThreadPool, Qt, pyqtSignal
from PyQt6.QtGui import QKeySequence, QShortcut
import PyQt6.QtWidgets as _qt_widgets
from PyQt6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QFrame, QGridLayout,
    QLabel, QLineEdit, QProxyStyle, QPushButton, QScrollArea, QStyle, QTabWidget,
    QToolButton, QWidget,
)

from constants import (
    RETOUCH_UNDO_DEFAULT_MIB, RETOUCH_UNDO_DEFAULT_STROKES, RETOUCH_UNDO_MAX_MIB,
    RETOUCH_UNDO_MAX_STROKES, TILE_BLOCK_MAX, TILE_BLOCK_MIN, TILE_BLOCK_SIZE,
    TILE_OVERLAP, TILE_OVERLAP_MAX, TILE_THRESHOLD_MAX, TILE_THRESHOLD_MIN,
)
from core.algorithms import (
    FUSION_DEFAULT, desktop_registration_parameters, get_fusion,
    get_registration, registration_parameter_specs,
)
from core.experimental import alignment_is_experimental
from core.frame_storage import configure_storage_directory, restore_storage_directory
from core.multi_focus_fusion import _DEFAULT_TILE_THRESHOLD
from dialogs.advanced_settings_filter import SettingsFilter
from dialogs.advanced_settings_profile import (
    PORTABLE_FIELDS, REG_WIDTH_MAX, REG_WIDTH_MIN, ProfileError,
    ProfileIO, ProfileSignals, validate_tile_values,
)
from locales import trans
from ui._qt_builders import make_button, make_hbox, make_vbox
from ui.algorithm_parameters import AlgorithmParameterPanel
from ui.context_help import register_help_target
from ui.parameter_help import add_help_row
from utils.export_paths import prefix_output_name, valid_output_prefix
from utils.file_dialogs import FileDialog
from utils.logging_setup import get_logger
from widgets.stepper import StepperSpinBox

logger = get_logger(__name__)

_DANMAKU_KEYS = (
    "danmaku_enabled", "danmaku_position", "danmaku_font_size",
    "danmaku_opacity_pct", "danmaku_density", "danmaku_translation_mode",
)
_EXTRA_APPLY_KEYS = (
    "auto_download", "include_beta", "share_usage", "dev_community_enabled",
    "gallery_download_dir", "gallery_cache_dir", "gallery_cache_max_mb",
    "raw_dng_converter_path", *_DANMAKU_KEYS,
)
_NON_PROCESSING_KEYS = {
    "experimental_features", "legacy_features", "auto_error_reports", "restore_last_stack",
    "ask_load_scale", "output_name_prefix", "output_filename_template",
    "render_complete_sound", "storage_directory", "export_copy_path",
    "retouch_undo_strokes", "retouch_undo_mib",
}
_FIELD_SPECS = (
    ("experimental_features", "chk_experimental_features", "chk"),
    ("legacy_features", "chk_legacy_features", "chk"),
    ("auto_error_reports", "chk_auto_error_reports", "chk"),
    ("tile_enabled", "chk_tile", "chk"),
    ("resource_preference", "combo_resources", "combo"),
    ("thread_count", "spin_threads", "int"),
    ("ai_batch_size", "spin_batch_size", "int"),
    ("reg_downscale_width", "spin_reg_width", "int"),
    ("output_name_prefix", "output_prefix", "raw_text"),
    ("strip_exif_on_export", "chk_strip_exif_on_export", "chk"),
    ("export_copy_path", "combo_export_copy_path", "combo"),
    ("enable_ui_icc_preview", "chk_ui_icc_preview", "chk"),
    ("output_filename_template", "output_template", "text"),
    ("render_complete_sound", "chk_render_complete_sound", "chk"),
    ("restore_last_stack", "chk_restore", "chk"),
    ("ask_load_scale", "chk_ask_scale", "chk"),
    ("retouch_undo_strokes", "spin_retouch_undo_strokes", "int"),
    ("retouch_undo_mib", "spin_retouch_undo_mib", "int"),
    ("storage_directory", "storage_directory", "text"),
    ("auto_download", "chk_auto_update", "chk"),
    ("include_beta", "chk_include_beta", "chk"),
    ("share_usage", "chk_usage", "chk"),
    ("danmaku_enabled", "chk_danmaku_enabled", "chk"),
    ("danmaku_position", "combo_danmaku_position", "combo"),
    ("danmaku_font_size", "spin_danmaku_font_size", "int"),
    ("danmaku_opacity_pct", "spin_danmaku_opacity", "int"),
    ("danmaku_density", "combo_danmaku_density", "combo"),
    ("danmaku_translation_mode", "combo_danmaku_translation", "combo"),
    ("gallery_download_dir", "gallery_download_dir", "text"),
    ("gallery_cache_dir", "gallery_cache_dir", "text"),
    ("gallery_cache_max_mb", "spin_gallery_cache_limit", "int"),
    ("dev_community_enabled", "chk_dev_community", "chk"),
    ("raw_dng_converter_path", "raw_dng_converter_path", "text"),
)


def _section(parent_layout, title=None) -> QFormLayout:
    if title:
        head = QLabel(title)
        font = head.font()
        font.setBold(True)
        head.setFont(font)
        parent_layout.addWidget(head)
    form = QFormLayout()
    form.setFormAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
    form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
    form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
    form.setHorizontalSpacing(16)
    form.setVerticalSpacing(6)
    parent_layout.addLayout(form)
    if title:
        head._settings_filter_section = form
    return form


def _note(parent_layout, text: str) -> QLabel:
    note = QLabel(text)
    note.setWordWrap(True)
    note.setObjectName("mutedLabel")
    parent_layout.addWidget(note)
    return note


def _disclosure(layout, title, control_id, content):
    button = QToolButton()
    button.setText(title)
    button.setProperty("controlId", control_id)
    button.setCheckable(True)
    button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
    button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
    button._settings_filter_content = content
    button.toggled.connect(lambda opened: (button.setArrowType(Qt.ArrowType.DownArrow if opened else Qt.ArrowType.RightArrow), content.setVisible(opened)))
    button.setArrowType(Qt.ArrowType.RightArrow)
    content.setVisible(False)
    layout.addWidget(button, 0, Qt.AlignmentFlag.AlignLeft)
    layout.addWidget(content)
    return button


class _CancelPrimaryButtonBoxStyle(QProxyStyle):
    """Force [Cancel] [Primary] right-aligned order on QDialogButtonBox across platforms."""

    def styleHint(self, hint, option=None, widget=None, returnData=None):  # noqa: N802
        if hint == QStyle.StyleHint.SH_DialogButtonLayout:
            return QDialogButtonBox.ButtonLayout.GnomeLayout.value
        return super().styleHint(hint, option, widget, returnData)


class AdvancedSettingsDialog(QDialog):
    """Edit a single draft across independently scrollable preference pages."""

    _gallery_cache_usage_ready = pyqtSignal(int, int)
    _gallery_cache_cleared = pyqtSignal(int, int, int)
    _dev_key_verify_finished = pyqtSignal(int, object)

    def __init__(self, window, parent=None):
        super().__init__(parent or window)
        self.window_main = window
        self._gallery_cache_usage_bytes: int | None = None
        self._gallery_cache_scanned = self._filtering = self._dev_verifying = False
        self._gallery_cache_scan_seq = self._dev_verify_seq = 0
        self._gallery_tab_index = self._gallery_scroll_page = self._developer_scroll_page = None
        self._dev_key_verifier = self._profile_request = None
        self._filters, self._filter_matches, self._profile_tile_fields = {}, {}, set()
        self._profile_signals = ProfileSignals()
        self._profile_signals.finished.connect(self._on_profile_finished, Qt.ConnectionType.QueuedConnection)
        self.finished.connect(self._discard_profile_request)
        self._gallery_cache_usage_ready.connect(self._on_gallery_cache_usage_ready, Qt.ConnectionType.QueuedConnection)
        self._gallery_cache_cleared.connect(self._on_gallery_cache_cleared, Qt.ConnectionType.QueuedConnection)
        self._dev_key_verify_finished.connect(self._on_dev_key_verify_finished, Qt.ConnectionType.QueuedConnection)
        self.setWindowTitle(trans.t("advanced_settings_title"))
        self.resize(min(700, self.screen().availableGeometry().width()), 400)

        root = make_vbox(self)
        self.settings_search = QLineEdit()
        self.settings_search.setProperty("controlId", "advanced_settings_search")
        self.settings_search.setAccessibleName(trans.t("settings_search"))
        self.settings_search.setPlaceholderText(trans.t("settings_search"))
        self.settings_search.setMaxLength(256)
        self.settings_search.setClearButtonEnabled(True)
        self.settings_search.installEventFilter(self)
        QShortcut(QKeySequence.StandardKey.Find, self).activated.connect(self.settings_search.setFocus)
        root.addWidget(self.settings_search)

        self.tabs = QTabWidget()
        self.tabs.setProperty("controlId", "advanced_settings_tabs")
        root.addWidget(self.tabs, 1)

        def _make_scroll_page(build_fn):
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QFrame.Shape.NoFrame)
            page = QWidget()
            layout = make_vbox(page, margins=(14, 10, 14, 10), spacing=10)
            build_fn(layout)
            layout.addStretch()
            scroll.setWidget(page)
            return scroll

        for key, build in (("advanced_tab_general", self._build_general), ("group_fusion", self._build_fusion),
                           ("advanced_tab_registration", self._build_registration), ("advanced_tab_other", self._build_startup)):
            self.tabs.addTab(_make_scroll_page(build), trans.t(key))

        from core.developer_options import is_community_enabled
        self._gallery_scroll_page = _make_scroll_page(self._build_gallery)
        if is_community_enabled():
            self._gallery_tab_index = self.tabs.addTab(self._gallery_scroll_page, trans.t("gallery_settings_tab"))
        else:
            self._gallery_scroll_page.setParent(self)
            self._gallery_scroll_page.hide()

        self._developer_scroll_page = _make_scroll_page(self._build_developer_options)
        self.tabs.addTab(self._developer_scroll_page, trans.t("developer_options_tab"))
        self._initial_fields = self._field_values()

        self._no_search_results = QLabel(trans.t("settings_search_empty"), self.tabs)
        self._no_search_results.setObjectName("mutedLabel")
        self._no_search_results.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._no_search_results.setWordWrap(True)
        self._no_search_results.hide()

        spec_map = {k: getattr(self, attr) for k, attr, _ in _FIELD_SPECS if k in PORTABLE_FIELDS}
        self._profile_controls = {
            **spec_map,
            "tile_block_size": self.spin_block, "tile_overlap": self.spin_overlap, "tile_threshold": self.spin_threshold,
            "ecc_iterations": self.ecc_registration_panel.editors["iterations"],
            "ecc_epsilon": self.ecc_registration_panel.editors["epsilon"],
        }

        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        root.addWidget(self.status)
        self.status.hide()

        footer_row = make_hbox(margins=(0, 4, 0, 0), spacing=8)
        self._profile_import = make_button(trans.t("settings_profile_import"), self._import_profile,
                                           object_name="secondaryButton", control_id="advanced_settings_import_profile")
        self._profile_export = make_button(trans.t("settings_profile_export"), self._export_profile,
                                           object_name="secondaryButton", control_id="advanced_settings_export_profile")
        footer_row.addWidget(self._profile_import)
        footer_row.addWidget(self._profile_export)
        footer_row.addStretch(1)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        box_style = _CancelPrimaryButtonBoxStyle()
        box_style.setParent(buttons)
        buttons.setStyle(box_style)
        ok_btn = self._settings_ok = buttons.button(QDialogButtonBox.StandardButton.Ok)
        ok_btn.setText(trans.t("btn_ok"))
        ok_btn.setObjectName("primaryButton")
        cancel_btn = self._settings_cancel = buttons.button(QDialogButtonBox.StandardButton.Cancel)
        cancel_btn.setText(trans.t("btn_cancel"))
        cancel_btn.setObjectName("secondaryButton")
        buttons.accepted.connect(self._apply)
        buttons.rejected.connect(self.reject)
        footer_row.addWidget(buttons)

        register_help_target(self._gallery_scroll_page, "adv_gallery")
        register_help_target(self._developer_scroll_page, "adv_developer")
        root.addLayout(footer_row)
        ok_btn.setDefault(True)
        self.tabs.currentChanged.connect(self._on_tab_changed)
        for sig in (self.manual_tile_disclosure.toggled, self.sensor_cleanup_disclosure.toggled,
                    self.registration_options_disclosure.toggled, self.ecc_registration_disclosure.toggled,
                    self.chk_ask_scale.toggled):
            sig.connect(self._fit_page)
        self.settings_search.textChanged.connect(self._refresh_filter)
        self.chk_ask_scale.toggled.connect(self._refresh_active_filter)
        self.chk_experimental_features.toggled.connect(self._refresh_active_filter)

    @staticmethod
    def _checkbox(text_key: str, *, checked: bool = False, control_id: str | None = None,
                  object_name: str | None = None, tooltip_key: str | None = None,
                  help_topic: str | None = None, form=None, layout=None) -> QCheckBox:
        chk = QCheckBox(trans.t(text_key))
        if object_name:
            chk.setObjectName(object_name)
        if control_id:
            chk.setProperty("controlId", control_id)
        chk.setChecked(bool(checked))
        if tooltip_key:
            chk.setToolTip(trans.t(tooltip_key))
        if help_topic:
            register_help_target(chk, help_topic)
        if form is not None:
            form.addRow(chk)
        elif layout is not None:
            layout.addWidget(chk)
        return chk

    @staticmethod
    def _combo(options, current, *, control_id: str | None = None, tooltip_key: str | None = None,
               help_topic: str | None = None, form=None, label_key: str | None = None) -> QComboBox:
        combo = QComboBox()
        if control_id:
            combo.setProperty("controlId", control_id)
        for value, text_key in options:
            combo.addItem(trans.t(text_key), value)
        combo.setCurrentIndex(max(0, combo.findData(current)))
        if tooltip_key:
            combo.setToolTip(trans.t(tooltip_key))
        if help_topic:
            register_help_target(combo, help_topic)
        if form is not None and label_key:
            form.addRow(trans.t(label_key), combo)
        return combo

    @staticmethod
    def _path_row(value: str, *, placeholder: str = "", control_id: str | None = None, tooltip: str | None = None,
                  buttons=(), form=None, label_key: str | None = None, help_topic: str | None = None):
        row = QWidget()
        lay = make_hbox(row, margins=0)
        edit = QLineEdit(value)
        if control_id:
            edit.setProperty("controlId", control_id)
        if placeholder:
            edit.setPlaceholderText(placeholder)
        if tooltip:
            edit.setToolTip(tooltip)
        lay.addWidget(edit, 1)
        created = []
        for btn_key, slot, btn_cid in buttons:
            btn = make_button(trans.t(btn_key), slot, tooltip=tooltip, control_id=btn_cid)
            lay.addWidget(btn)
            created.append(btn)
        if help_topic:
            register_help_target(row, help_topic)
        if form is not None and label_key:
            form.addRow(trans.t(label_key), row)
        return edit, created

    @staticmethod
    def _spin(minimum: int, maximum: int, step: int, value: int, *, control_id: str | None = None,
              help_topic: str | None = None, tooltip_key: str | None = None,
              form=None, label_key: str | None = None) -> StepperSpinBox:
        spin = StepperSpinBox(minimum=minimum, maximum=maximum, step=step, decimals=0, value=int(value))
        spin.setMaximumWidth(160)
        if control_id:
            spin.setProperty("controlId", control_id)
        if tooltip_key:
            spin.setToolTip(trans.t(tooltip_key))
        if help_topic:
            register_help_target(spin, help_topic)
        if form is not None and label_key:
            form.addRow(trans.t(label_key), spin)
        return spin

    @staticmethod
    def _set_ids(widget, object_name: str | None = None, control_id: str | None = None):
        if object_name:
            widget.setObjectName(object_name)
        if control_id:
            widget.setProperty("controlId", control_id)
        return widget

    def eventFilter(self, watched, event):
        if (watched is self.settings_search and event.type() == QEvent.Type.KeyPress
                and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)):
            return True
        return super().eventFilter(watched, event)

    def _refresh_active_filter(self, *_args):
        if self._filters:
            self._refresh_filter()

    def _refresh_filter(self):
        query = self.settings_search.text().strip()
        self._filtering = True
        try:
            if query:
                for index in range(self.tabs.count()):
                    page = self.tabs.widget(index)
                    if page not in self._filters:
                        self._filters[page] = SettingsFilter(page.widget())
                    self._filter_matches[page] = self._filters[page].apply(query, self.tabs.tabText(index))
            else:
                for page_filter in self._filters.values():
                    page_filter.apply("", "")
                self._filters.clear()
                self._filter_matches.clear()
        finally:
            self._filtering = False
        self._sync_search_feedback()
        self._fit_page()

    def _sync_search_feedback(self):
        page = self.tabs.currentWidget()
        empty = page in self._filter_matches and not self._filter_matches[page]
        self._no_search_results.setVisible(empty)
        if empty:
            self._position_no_search_results()

    def _position_no_search_results(self):
        if not self._no_search_results.isVisible() or (page := self.tabs.currentWidget()) is None:
            return
        area = QRect(page.mapTo(self.tabs, QPoint(0, 0)), page.size())
        if area.width() > 0 and area.height() > 0:
            self._no_search_results.setGeometry(area.adjusted(16, 12, -16, -12))
            self._no_search_results.raise_()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._position_no_search_results()

    def _import_profile(self):
        path, _ = FileDialog.getOpenFileName(self, trans.t("settings_profile_import"), "", "JSON (*.json)")
        if path:
            self._start_profile_io(path, None)

    def _export_profile(self):
        path, _ = FileDialog.getSaveFileName(self, trans.t("settings_profile_export"), "OpenFocus-settings.json", "JSON (*.json)")
        if path:
            draft = self._field_values()
            draft.update((key, int(editor.value())) for key, (editor, _) in self._tile_fields.items())
            ecc = self.ecc_registration_panel.values()
            draft["ecc_iterations"], draft["ecc_epsilon"] = int(ecc["iterations"]), float(ecc["epsilon"])
            self._start_profile_io(path, {key: draft[key] for key in PORTABLE_FIELDS})

    def _set_profile_status(self, key, **details):
        self.status.setText(trans.t(key).format(**details))
        self.status.show()

    def _start_profile_io(self, path, snapshot):
        self._profile_request = request = object()
        self._set_profile_controls_enabled(False)
        self._set_profile_status("settings_profile_working")
        QThreadPool.globalInstance().start(ProfileIO(self._profile_signals, request, path, snapshot))

    def _set_profile_controls_enabled(self, enabled):
        for btn in (self._profile_import, self._profile_export, self._settings_ok):
            btn.setEnabled(enabled)

    def _discard_profile_request(self, *_args):
        self._profile_request = None
        self._set_profile_controls_enabled(True)

    def _on_profile_finished(self, request, fields, error):
        if request is not self._profile_request:
            return
        self._discard_profile_request()
        if error is not None:
            self._set_profile_status(error.key, **error.details)
            return
        if fields is None:
            self._set_profile_status("settings_profile_exported")
            return
        if not fields:
            self._set_profile_status("settings_profile_empty")
            return
        try:
            validate_tile_values(fields.get("tile_block_size", int(self.spin_block.value())),
                                 fields.get("tile_overlap", int(self.spin_overlap.value())))
        except ProfileError as exc:
            self._set_profile_status(exc.key, **exc.details)
            return
        self.status.hide()
        mb = _qt_widgets.QMessageBox
        confirmation = mb(mb.Icon.Question, trans.t("settings_profile_import"),
                          trans.t("settings_profile_confirm").format(count=len(fields)),
                          mb.StandardButton.Yes | mb.StandardButton.No, self)
        confirmation.setTextFormat(Qt.TextFormat.PlainText)
        confirmation.button(mb.StandardButton.Yes).setText(trans.t("btn_ok"))
        confirmation.button(mb.StandardButton.No).setText(trans.t("btn_cancel"))
        confirmation.setDefaultButton(mb.StandardButton.No)
        choice = confirmation.exec()
        confirmation.deleteLater()
        if choice != mb.StandardButton.Yes:
            return
        for key, value in fields.items():
            ctrl = self._profile_controls[key]
            if isinstance(ctrl, QCheckBox):
                ctrl.setChecked(value)
            elif isinstance(ctrl, QComboBox):
                ctrl.setCurrentIndex(ctrl.findData(value))
            elif isinstance(ctrl, QLineEdit):
                ctrl.setText(value)
            else:
                ctrl.setValue(value)
        self._profile_tile_fields.update(fields.keys() & self._tile_fields.keys())
        self._set_profile_status("settings_profile_staged")

    def showEvent(self, event):
        super().showEvent(event)
        self._fit_page()
        self._maybe_scan_gallery_cache(self.tabs.currentIndex())

    def _on_tab_changed(self, index: int) -> None:
        self._sync_search_feedback()
        self._fit_page()
        self._maybe_scan_gallery_cache(index)

    def _maybe_scan_gallery_cache(self, index: int) -> None:
        if self._gallery_tab_index is not None and index == self._gallery_tab_index and not self._gallery_cache_scanned:
            self._refresh_gallery_cache_usage()

    def _fit_page(self):
        if self._filtering or not self.isVisible() or (scroll := self.tabs.currentWidget()) is None:
            return
        self.layout().activate()
        page, viewport = scroll.widget().layout(), scroll.viewport()
        page.activate()
        if self._filters and not self._filter_matches.get(scroll, True):
            content = 96
        else:
            content = page.totalHeightForWidth(viewport.width()) if page.hasHeightForWidth() else page.sizeHint().height()
            content = max(96, content) if self._filters else content
        available = self.screen().availableGeometry()
        frame_height = self.frameGeometry().height() - self.height()
        self.resize(self.width(), min(self.height() - viewport.height() + content, available.height() - frame_height))
        self._position_no_search_results()
        if (overflow := self.frameGeometry().bottom() - available.bottom()) > 0:
            self.move(self.x(), max(available.top(), self.y() - overflow))

    def _build_general(self, page_lay):
        w = self.window_main
        analytics = getattr(w, "usage_analytics", None)
        for attr, key, default, cid, tip, topic in (
            ("chk_experimental_features", "experimental_features", getattr(w, "experimental_features", False),
             "chk_experimental_features", "experimental_features_hint", "adv_experimental"),
            ("chk_legacy_features", "legacy_features", getattr(w, "legacy_features", False),
             "chk_legacy_features", "legacy_features_hint", "adv_legacy"),
        ):
            setattr(self, attr, self._checkbox(key, checked=default, control_id=cid, tooltip_key=tip,
                                               help_topic=topic, layout=page_lay))

        privacy = _section(page_lay, trans.t("advanced_privacy"))
        self.chk_auto_error_reports = self._checkbox(
            "report_auto_setting", checked=getattr(w, "auto_error_reports", True),
            control_id="chk_auto_error_reports", tooltip_key="report_auto_hint", help_topic="adv_privacy", form=privacy,
        )
        self._reports_choice_touched = False
        self.chk_auto_error_reports.toggled.connect(lambda _c: setattr(self, "_reports_choice_touched", True))
        self.chk_usage = self._checkbox(
            "usage_enabled", checked=analytics.enabled() if analytics is not None else True,
            control_id="chk_usage", tooltip_key="usage_disclosure", help_topic="adv_privacy", form=privacy,
        )

        storage = _section(page_lay, trans.t("advanced_working_storage"))
        self.storage_directory, _ = self._path_row(
            getattr(w, "storage_directory", ""), placeholder=trans.t("advanced_storage_default"),
            buttons=(("advanced_storage_browse", self._browse_storage_directory, None),),
            form=storage, label_key="advanced_storage_directory", help_topic="adv_storage",
        )

        output = _section(page_lay, trans.t("output_prefix_section"))
        self.output_prefix = QLineEdit(getattr(w, "output_name_prefix", "") or "")
        self.output_prefix.setMaxLength(40)
        self.output_prefix.setToolTip(trans.t("output_prefix_hint"))
        register_help_target(self.output_prefix, "adv_naming")
        output.addRow(trans.t("output_prefix_label"), self.output_prefix)

        from core.filename_template import DEFAULT_FILENAME_TEMPLATE, TEMPLATE_TOKENS
        template_row = QWidget()
        template_lay = make_hbox(template_row, margins=0, spacing=6)
        self.output_template = self._set_ids(QLineEdit(getattr(w, "output_filename_template", "") or ""),
                                             control_id="edit_output_template")
        self.output_template.setMaxLength(160)
        self.output_template.setPlaceholderText(DEFAULT_FILENAME_TEMPLATE)
        self.output_template.setToolTip(trans.t("output_template_hint"))
        self.btn_reset_template = make_button(trans.t("output_template_clear"), self.output_template.clear)
        template_lay.addWidget(self.output_template, 1)
        template_lay.addWidget(self.btn_reset_template)
        register_help_target(template_row, "adv_naming")
        output.addRow(trans.t("output_template_label"), template_row)

        chips_host = QWidget()
        chips_grid = QGridLayout(chips_host)
        chips_grid.setContentsMargins(0, 0, 0, 0)
        chips_grid.setHorizontalSpacing(4)
        chips_grid.setVerticalSpacing(4)
        self.template_token_buttons: dict[str, QPushButton] = {}
        for idx, token in enumerate(TEMPLATE_TOKENS):
            chip = make_button(token, lambda _checked=False, tok=token: self._insert_template_token(tok),
                               tooltip=token, object_name="macroChipButton",
                               control_id=f"token_chip_{token.strip('[]').lower()}")
            chip.setFocusPolicy(Qt.FocusPolicy.TabFocus)
            chips_grid.addWidget(chip, idx // 4, idx % 4)
            self.template_token_buttons[token] = chip
        register_help_target(chips_host, "adv_naming")
        output.addRow(trans.t("output_template_tokens_label"), chips_host)

        self.output_prefix_preview = QLabel()
        self.output_prefix_preview.setWordWrap(True)
        register_help_target(self.output_prefix_preview, "adv_naming")
        output.addRow(trans.t("output_prefix_preview"), self.output_prefix_preview)
        self.output_prefix.textChanged.connect(self._update_output_prefix_preview)
        self.output_template.textChanged.connect(self._update_output_prefix_preview)
        self._update_output_prefix_preview()

        self.chk_render_complete_sound = self._checkbox(
            "render_complete_sound_label", checked=getattr(w, "render_complete_sound", True),
            control_id="chk_render_complete_sound", tooltip_key="render_complete_sound_hint",
            help_topic="adv_naming", form=output,
        )

        export_color = _section(page_lay, trans.t("advanced_export_color_section"))
        for attr, key, default, cid, tip in (
            ("chk_strip_exif_on_export", "export_strip_exif", getattr(w, "strip_exif_on_export", False),
             "chk_strip_exif_on_export", "export_strip_exif_hint"),
            ("chk_ui_icc_preview", "ui_icc_preview_setting", getattr(w, "enable_ui_icc_preview", True),
             "chk_ui_icc_preview", "ui_icc_preview_setting_hint"),
        ):
            setattr(self, attr, self._checkbox(key, checked=default, control_id=cid, tooltip_key=tip,
                                               help_topic="adv_export_color", form=export_color))
        self.combo_export_copy_path = self._combo(
            ((m, f"export_copy_path_{m}") for m in ("default", "always", "never")),
            getattr(w, "export_copy_path", "default"), control_id="combo_export_copy_path",
            tooltip_key="export_copy_path_hint", help_topic="adv_export_color",
            form=export_color, label_key="export_copy_path_preference",
        )

        from core.raw_develop import load_raw_develop_settings
        raw_section = _section(page_lay, trans.t("raw_develop_section"))
        dng_hint = trans.t("raw_develop_dng_hint")
        self.raw_dng_converter_path, _ = self._path_row(
            load_raw_develop_settings().external_dng_converter_path,
            placeholder=trans.t("raw_develop_dng_placeholder"), control_id="edit_advanced_dng_path", tooltip=dng_hint,
            buttons=(("raw_develop_dng_browse", self._browse_dng_converter, "btn_advanced_dng_browse"),
                     ("raw_develop_dng_detect", self._detect_dng_converter, "btn_advanced_dng_detect")),
            form=raw_section, label_key="raw_develop_dng_path", help_topic="adv_raw_decode",
        )
        self.btn_open_raw_develop = make_button(
            trans.t("raw_develop_open_button"), self._open_raw_develop_dialog,
            tooltip=dng_hint, control_id="btn_advanced_open_raw_develop",
        )
        register_help_target(self.btn_open_raw_develop, "adv_raw_decode")
        raw_section.addRow("", self.btn_open_raw_develop)

    def _build_fusion(self, page_lay):
        w = self.window_main
        perf = _section(page_lay)
        self.combo_resources = self._combo(
            ((m, f"advanced_resource_{m}") for m in ("balanced", "responsive", "maximum")),
            getattr(w, "resource_preference", "balanced"), tooltip_key="advanced_resource_hint",
            help_topic="adv_resources", form=perf, label_key="advanced_resource_mode",
        )
        self.spin_threads = self._spin(
            0, 256, 1, getattr(w, "thread_count", 0), control_id="spin_threads",
            help_topic="adv_resources", form=perf, label_key="advanced_threads",
        )
        self.spin_batch_size = self._spin(
            1, 16, 1, getattr(w, "ai_batch_size", 2), control_id="spin_batch_size",
            help_topic="adv_resources", form=perf, label_key="action_ai_batch_settings",
        )
        self.tile_status = _note(page_lay, "")
        self.tile_status.setProperty("controlId", "effective_tiling_status")
        register_help_target(self.tile_status, "tiles")

        self.manual_tile_panel = QWidget()
        register_help_target(self.manual_tile_panel, "tiles")
        tile_layout = make_vbox(self.manual_tile_panel, margins=0)
        self.manual_tile_disclosure = _disclosure(
            page_lay, trans.t("advanced_tile_manual"), "manual_tile_disclosure", self.manual_tile_panel,
        )
        register_help_target(self.manual_tile_disclosure, "tiles")
        self.manual_tile_scope_note = _note(tile_layout, trans.t("advanced_tile_experimental_only_note"))

        tiles = _section(tile_layout)
        self.chk_tile = self._checkbox("advanced_tile_enabled", checked=getattr(w, "tile_enabled", True), help_topic="tiles", form=tiles)
        self.spin_block = self._spin(TILE_BLOCK_MIN, TILE_BLOCK_MAX, 128, getattr(w, "tile_block_size", TILE_BLOCK_SIZE),
                                     help_topic="tiles", form=tiles, label_key="advanced_tile_block")
        self.spin_overlap = self._spin(0, TILE_OVERLAP_MAX, 32, getattr(w, "tile_overlap", TILE_OVERLAP))
        add_help_row(tiles, trans.t("advanced_tile_overlap"), self.spin_overlap, "tiles", "parameter_help_tiles")
        self.spin_block.valueChanged.connect(self._sync_overlap_limit)
        self._sync_overlap_limit(self.spin_block.value())
        self.spin_threshold = self._spin(TILE_THRESHOLD_MIN, TILE_THRESHOLD_MAX, 256,
                                         getattr(w, "tile_threshold", _DEFAULT_TILE_THRESHOLD),
                                         help_topic="tiles", form=tiles, label_key="advanced_tile_threshold")

        self._tile_fields = {
            "tile_block_size": (self.spin_block, self.spin_block.value()),
            "tile_overlap": (self.spin_overlap, self.spin_overlap.value()),
            "tile_threshold": (self.spin_threshold, self.spin_threshold.value()),
        }
        method = getattr(w, "current_fusion_method", lambda: FUSION_DEFAULT)()
        spec = None if method == "none" else get_fusion(method)
        supported = spec is not None and spec.external_tiling_supported and spec.manual_tiling_supported
        self.manual_tile_scope_note.setVisible(not supported)

        def update_tile_controls(*_args):
            enabled, threshold = self.chk_tile.isChecked(), int(self.spin_threshold.value())
            spatial = enabled and supported and (spec.external_tiling_default or threshold != _DEFAULT_TILE_THRESHOLD)
            self.spin_threshold.setEnabled(enabled and (spec is None or spec.tile_threshold_configurable))
            self.spin_block.setEnabled(enabled)
            self.spin_overlap.setEnabled(enabled)
            key = ("advanced_tile_alignment_only" if spec is None else
                   "advanced_tile_memory_status" if enabled and supported and not spec.tile_threshold_configurable else
                   "advanced_tile_neural_status" if spatial and spec.neural else
                   "advanced_tile_threshold_status" if spatial else "advanced_tile_full_frame_status")
            self.tile_status.setText(trans.t(key).format(
                method=spec.display_name if spec else "", threshold=threshold, block=int(self.spin_block.value()),
            ))

        for sig in (self.chk_tile.toggled, self.spin_block.valueChanged, self.spin_threshold.valueChanged):
            sig.connect(update_tile_controls)
        update_tile_controls()

        from ui.sensor_cleanup import SensorCleanupControls
        self.sensor_cleanup = SensorCleanupControls(getattr(w, "defect_mask_path", ""), getattr(w, "sensor_denoise", False))
        self.sensor_cleanup_disclosure = _disclosure(page_lay, trans.t("sensor_section"), "sensor_cleanup_disclosure", self.sensor_cleanup)
        register_help_target(self.sensor_cleanup_disclosure, "sensor_cleanup")
        self.finished.connect(lambda _result: self.sensor_cleanup.stop_inspection())

    def _build_registration(self, page_lay):
        w = self.window_main
        reg = _section(page_lay)
        self.spin_reg_width = self._spin(REG_WIDTH_MIN, REG_WIDTH_MAX, 64, getattr(w, "reg_downscale_width", 1024),
                                         tooltip_key="parameter_help_registration_width")
        self.spin_reg_width.setMinimumWidth(max(126, self.spin_reg_width.minimumSizeHint().width()))
        add_help_row(reg, trans.t("advanced_reg_width"), self.spin_reg_width, "registration_width", "parameter_help_registration_width")

        getter, memory = getattr(w, "registration_parameters_for", None), getattr(w, "_registration_parameters_by_method", {})
        current_method = getattr(w, "current_alignment_method", None)
        method = self._ecc_registration_method = ("both" if callable(current_method) and current_method() == "both" else "ecc")
        values = getter(method) if callable(getter) else desktop_registration_parameters(method, memory.get(method))
        specs = tuple(s for s in registration_parameter_specs(method) if s.key in ("iterations", "epsilon"))
        self.ecc_registration_panel = AlgorithmParameterPanel()
        self.ecc_registration_panel.setProperty("controlId", "ecc_registration_panel")
        self.ecc_registration_panel.set_parameters(specs, {s.key: values[s.key] for s in specs})
        self._initial_ecc_fields = self.ecc_registration_panel.values()
        self.ecc_registration_disclosure = _disclosure(page_lay, trans.t(get_registration(method).label_key),
                                                       "ecc_registration_disclosure", self.ecc_registration_panel)
        register_help_target(self.ecc_registration_disclosure, "registration")
        register_help_target(self.ecc_registration_panel, "registration")

        self._initial_openfocus = getter("openfocus") if callable(getter) else desktop_registration_parameters("openfocus", memory.get("openfocus"))
        self.openfocus_registration_panel = AlgorithmParameterPanel()
        self.openfocus_registration_panel.setProperty("controlId", "openfocus_registration_panel")
        self.openfocus_registration_panel.set_parameters(registration_parameter_specs("openfocus"), self._initial_openfocus)
        reg_title = trans.t(get_registration("openfocus").label_key)
        if alignment_is_experimental("openfocus"):
            reg_title = f"{reg_title} ({trans.t('experimental_label')})"
        self.registration_options_disclosure = _disclosure(page_lay, reg_title, "registration_options_disclosure", self.openfocus_registration_panel)
        register_help_target(self.registration_options_disclosure, "registration")
        register_help_target(self.openfocus_registration_panel, "registration")
        self._initial_registration_fields = self.openfocus_registration_panel.values()
        self._sync_experimental_controls()
        self.chk_experimental_features.toggled.connect(self._sync_experimental_controls)

    def _sync_experimental_controls(self, *_args):
        enabled = self.chk_experimental_features.isChecked()
        self.registration_options_disclosure.setEnabled(enabled)
        self.openfocus_registration_panel.setEnabled(enabled)
        self.registration_options_disclosure.setToolTip("" if enabled else trans.t("experimental_locked_hint"))
        if not enabled and self.registration_options_disclosure.isChecked():
            self.registration_options_disclosure.setChecked(False)

    def _build_startup(self, page_lay):
        w, manager = self.window_main, getattr(self.window_main, "update_manager", None)
        other = _section(page_lay)
        self.chk_restore = self._checkbox("action_restore_last_stack", checked=getattr(w, "restore_last_stack", False),
                                          help_topic="adv_startup", form=other)
        self.chk_ask_scale = self._checkbox("action_ask_load_scale", checked=getattr(w, "ask_load_scale", True),
                                            tooltip_key="action_ask_load_scale_hint", help_topic="adv_startup", form=other)
        self.lbl_load_scale = QLabel(f"{float(getattr(w, 'load_scale_default', 1.0)) * 100:g}%")
        register_help_target(self.lbl_load_scale, "adv_startup")
        other.addRow(trans.t("ds_title"), self.lbl_load_scale)
        self.lbl_load_scale._settings_filter_available = lambda: not self.chk_ask_scale.isChecked()
        self.chk_ask_scale.toggled.connect(lambda checked: other.setRowVisible(self.lbl_load_scale, not checked))
        other.setRowVisible(self.lbl_load_scale, not self.chk_ask_scale.isChecked())

        self.chk_auto_update = self._checkbox("action_auto_download", checked=getattr(manager, "auto_download", True),
                                              tooltip_key="action_auto_download_hint", help_topic="adv_startup", form=other)
        self.chk_include_beta = self._checkbox("action_include_beta_with_hint", checked=getattr(manager, "include_beta", False),
                                               control_id="chk_include_beta", help_topic="adv_startup", form=other)

        undo = _section(page_lay, trans.t("retouch_title"))
        for attr, hi, val, label_key in (
            ("spin_retouch_undo_strokes", RETOUCH_UNDO_MAX_STROKES,
             getattr(w, "retouch_undo_strokes", RETOUCH_UNDO_DEFAULT_STROKES), "retouch_undo_strokes"),
            ("spin_retouch_undo_mib", RETOUCH_UNDO_MAX_MIB,
             getattr(w, "retouch_undo_mib", RETOUCH_UNDO_DEFAULT_MIB), "retouch_undo_mib"),
        ):
            setattr(self, attr, self._spin(1, hi, 1, val, control_id=attr.removeprefix("spin_"),
                                           help_topic="retouch_toolbar", tooltip_key="retouch_undo_settings_hint",
                                           form=undo, label_key=label_key))

    def _build_gallery(self, page_lay):
        from controllers.gallery_controller import load_danmaku_settings, read_cache_max_mb
        from core.gallery_cache import (
            GALLERY_CACHE_DIR_KEY, GALLERY_DOWNLOAD_DIR_KEY,
            default_gallery_cache_dir, default_gallery_download_dir,
        )
        from utils.settings_store import get_settings

        gallery, store = getattr(self.window_main, "gallery_controller", None), get_settings()
        danmaku_cfg = gallery.danmaku_settings() if gallery is not None else load_danmaku_settings(store)
        danmaku = _section(page_lay, trans.t("gallery_danmaku_settings"))
        self.chk_danmaku_enabled = self._checkbox("gallery_danmaku_enable", checked=danmaku_cfg.enabled,
                                                  control_id="chk_danmaku_enabled", form=danmaku)
        self.combo_danmaku_position = self._combo(
            ((k, f"gallery_danmaku_pos_{k}") for k in ("top", "middle", "bottom", "full")),
            danmaku_cfg.position, control_id="combo_danmaku_position", form=danmaku, label_key="gallery_danmaku_position",
        )
        self.spin_danmaku_font_size = self._spin(12, 32, 1, int(danmaku_cfg.font_size), control_id="spin_danmaku_font_size",
                                                 form=danmaku, label_key="gallery_danmaku_font_size")
        self.spin_danmaku_opacity = self._spin(10, 100, 5, int(round(float(danmaku_cfg.opacity) * 100)),
                                               control_id="spin_danmaku_opacity", form=danmaku, label_key="gallery_danmaku_opacity")
        self.combo_danmaku_density = self._combo(
            ((k, f"gallery_danmaku_density_{k}") for k in ("low", "medium", "high")),
            danmaku_cfg.density, control_id="combo_danmaku_density", form=danmaku, label_key="gallery_danmaku_density",
        )
        self.combo_danmaku_translation = self._combo(
            (("auto", "gallery_danmaku_translate_auto"), ("original", "gallery_danmaku_translate_original"),
             ("same_language", "gallery_danmaku_translate_same_lang")),
            getattr(danmaku_cfg, "translation_mode", "auto"), control_id="combo_danmaku_translation",
            form=danmaku, label_key="gallery_danmaku_translation",
        )

        storage = _section(page_lay, trans.t("gallery_settings_storage_section"))
        for edit_attr, btn_attr, store_key, default_fn, label_key, edit_cid, btn_cid in (
            ("gallery_download_dir", "btn_browse_gallery_download_dir", GALLERY_DOWNLOAD_DIR_KEY,
             default_gallery_download_dir, "gallery_settings_download_dir", "edit_gallery_download_dir", "btn_browse_gallery_download_dir"),
            ("gallery_cache_dir", "btn_browse_gallery_cache_dir", GALLERY_CACHE_DIR_KEY,
             default_gallery_cache_dir, "gallery_settings_cache_dir", "edit_gallery_cache_dir", "btn_browse_gallery_cache_dir"),
        ):
            edit, btns = self._path_row(
                str(store.value(store_key, "") or "").strip(), placeholder=str(default_fn()), control_id=edit_cid,
                buttons=(("advanced_storage_browse", lambda _c=False, k=label_key, a=edit_attr: self._browse_dir(getattr(self, a), k, use_placeholder=True), btn_cid),),
                form=storage, label_key=label_key,
            )
            setattr(self, edit_attr, edit)
            setattr(self, btn_attr, btns[0])
        self.spin_gallery_cache_limit = self._spin(
            10, 2048, 10, int(gallery.cache_max_mb() if gallery is not None else read_cache_max_mb(store)),
            control_id="spin_gallery_cache_limit", form=storage, label_key="gallery_settings_cache_limit",
        )
        self.spin_gallery_cache_limit.valueChanged.connect(self._update_gallery_cache_usage_label)

        usage_row = QWidget()
        usage_lay = make_hbox(usage_row, margins=0)
        self.lbl_gallery_cache_usage = self._set_ids(QLabel(), "mutedLabel", "lbl_gallery_cache_usage")
        self.btn_clear_gallery_cache = make_button(trans.t("gallery_settings_clear_cache"), self._clear_gallery_cache,
                                                   control_id="btn_clear_gallery_cache")
        usage_lay.addWidget(self.lbl_gallery_cache_usage, 1)
        usage_lay.addWidget(self.btn_clear_gallery_cache)
        storage.addRow("", usage_row)
        self._update_gallery_cache_usage_label()

    def _build_developer_options(self, page_lay):
        self.dev_status_card = self._set_ids(QFrame(), "devStatusCard", "dev_status_card")
        self.dev_status_card.setToolTip(trans.t("dev_options_intro"))
        card_lay = make_vbox(self.dev_status_card, margins=(12, 10, 12, 10), spacing=6)

        badge_row = make_hbox(margins=0, spacing=8)
        self.lbl_dev_status_badge = self._set_ids(QLabel(), "devStatusBadge", "lbl_developer_status_badge")
        badge_row.addWidget(self.lbl_dev_status_badge, 0, Qt.AlignmentFlag.AlignLeft)
        badge_row.addStretch(1)
        card_lay.addLayout(badge_row)

        self.lbl_dev_status_detail = self._set_ids(QLabel(), "devStatusDetail", "lbl_developer_status_detail")
        self.lbl_dev_status_detail.setWordWrap(True)
        card_lay.addWidget(self.lbl_dev_status_detail)
        page_lay.addWidget(self.dev_status_card)

        key_form = _section(page_lay, trans.t("dev_key_section"))
        key_row = QWidget()
        key_lay = make_hbox(key_row, margins=0, spacing=6)
        self.edit_dev_key = self._set_ids(QLineEdit(), "edit_developer_key", "edit_developer_key")
        self.edit_dev_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.edit_dev_key.setPlaceholderText(trans.t("dev_key_placeholder"))
        self.edit_dev_key.returnPressed.connect(self._start_dev_key_verify)
        self.btn_dev_key_toggle = make_button(trans.t("dev_key_show"), checkable=True,
                                              object_name="btn_developer_key_toggle", control_id="btn_developer_key_toggle")
        self.btn_dev_key_toggle.toggled.connect(self._toggle_dev_key_visibility)
        key_lay.addWidget(self.edit_dev_key, 1)
        key_lay.addWidget(self.btn_dev_key_toggle)
        key_form.addRow(trans.t("dev_key_label"), key_row)

        actions = QWidget()
        actions_lay = make_hbox(actions, margins=0, spacing=8)
        self.btn_dev_verify = make_button(trans.t("dev_key_verify_btn"), self._start_dev_key_verify,
                                          object_name="primaryButton", control_id="btn_developer_verify")
        self.btn_dev_lock = make_button(trans.t("dev_key_lock_btn"), self._lock_and_clear_dev_key,
                                        object_name="btn_developer_lock", control_id="btn_developer_lock")
        actions_lay.addWidget(self.btn_dev_verify)
        actions_lay.addWidget(self.btn_dev_lock)
        actions_lay.addStretch(1)
        key_form.addRow("", actions)

        self.lbl_dev_feedback = self._set_ids(QLabel(), "lbl_developer_feedback", "lbl_developer_feedback")
        self.lbl_dev_feedback.setWordWrap(True)
        self.lbl_dev_feedback.setTextFormat(Qt.TextFormat.PlainText)
        self.lbl_dev_feedback.setProperty("settingsFilterLiveStatus", True)
        self.lbl_dev_feedback.hide()
        page_lay.addWidget(self.lbl_dev_feedback)

        features = _section(page_lay, trans.t("dev_features_section"))
        self.chk_dev_community = self._checkbox("dev_feature_community", object_name="chk_developer_community",
                                                control_id="chk_developer_community", tooltip_key="dev_feature_community_hint", form=features)
        self.chk_dev_community.toggled.connect(self._on_dev_community_toggled)
        self._refresh_developer_ui(sync_checkbox=True)

    def _current_theme_palette(self) -> dict[str, str]:
        from ui import styles
        from utils.design_tokens import palette
        return palette(str(getattr(self.window_main, "ui_theme", None) or styles.CURRENT_THEME or "light"))

    def _toggle_dev_key_visibility(self, visible: bool) -> None:
        self.edit_dev_key.setEchoMode(QLineEdit.EchoMode.Normal if visible else QLineEdit.EchoMode.Password)
        self.btn_dev_key_toggle.setText(trans.t("dev_key_hide" if visible else "dev_key_show"))

    def _set_dev_feedback(self, text: str, *, tone: str = "muted") -> None:
        if not text:
            self.lbl_dev_feedback.clear()
            self.lbl_dev_feedback.hide()
            return
        p = self._current_theme_palette()
        self.lbl_dev_feedback.setStyleSheet(f"color: {p.get({'success': 'success', 'danger': 'danger'}.get(tone, 'textMuted'), p['textMuted'])};")
        self.lbl_dev_feedback.setText(text)
        self.lbl_dev_feedback.show()

    def _is_gallery_tab_visible(self) -> bool:
        return self._gallery_scroll_page is not None and self.tabs.indexOf(self._gallery_scroll_page) >= 0

    def _sync_gallery_tab_visibility(self, visible: bool) -> None:
        if self._gallery_scroll_page is None:
            return
        current_widget, existing_idx = self.tabs.currentWidget(), self.tabs.indexOf(self._gallery_scroll_page)
        if visible:
            if existing_idx < 0:
                dev_idx = self.tabs.indexOf(self._developer_scroll_page) if self._developer_scroll_page is not None else self.tabs.count()
                self._gallery_tab_index = self.tabs.insertTab(dev_idx if dev_idx >= 0 else self.tabs.count(),
                                                              self._gallery_scroll_page, trans.t("gallery_settings_tab"))
            else:
                self._gallery_tab_index = existing_idx
        else:
            if existing_idx >= 0:
                self.tabs.removeTab(existing_idx)
                self._gallery_scroll_page.setParent(self)
                self._gallery_scroll_page.hide()
            self._gallery_tab_index = None
        if current_widget is not None and self.tabs.indexOf(current_widget) >= 0:
            self.tabs.setCurrentWidget(current_widget)
        self._refresh_active_filter()

    def _refresh_developer_ui(self, *, sync_checkbox: bool = False) -> None:
        from core.developer_options import FEATURE_COMMUNITY, is_community_enabled, load_developer_grant

        grant = load_developer_grant()
        unlocked = grant is not None and grant.is_active()
        has_community = grant is not None and grant.has_feature(FEATURE_COMMUNITY)
        p = self._current_theme_palette()
        self.dev_status_card.setStyleSheet(
            f"QFrame#devStatusCard {{ background-color: {p['surfaceSunken']}; border: 1px solid {p['border']}; border-radius: 8px; }}"
        )
        if unlocked:
            self.lbl_dev_status_badge.setText(trans.t("dev_status_unlocked"))
            bg, fg, bd, detail_color = p["successSoft"], p["success"], p["success"], p["text"]
            fmt_key = "dev_status_unlocked_expires" if grant.expires_at else "dev_status_unlocked_detail"
            detail = trans.t(fmt_key).format(prefix=grant.key_prefix or "—", label=grant.label or "Developer",
                                             features=", ".join(grant.features), expires=grant.expires_at)
        else:
            self.lbl_dev_status_badge.setText(trans.t("dev_status_locked"))
            bg, fg, bd, detail_color = p["surfaceHover"], p["textMuted"], p["borderStrong"], p["textMuted"]
            detail = trans.t("dev_status_locked_detail")
        self.lbl_dev_status_badge.setStyleSheet(
            f"QLabel#devStatusBadge {{ background-color: {bg}; color: {fg}; border: 1px solid {bd}; border-radius: 6px; padding: 2px 10px; font-weight: 600; }}"
        )
        self.lbl_dev_status_detail.setText(detail)
        self.lbl_dev_status_detail.setStyleSheet(f"color: {detail_color};")

        for w in (self.btn_dev_verify, self.edit_dev_key, self.btn_dev_key_toggle):
            w.setEnabled(not self._dev_verifying)
        self.btn_dev_lock.setEnabled(unlocked and not self._dev_verifying)
        self.chk_dev_community.setEnabled(has_community and not self._dev_verifying)
        self.chk_dev_community.setToolTip("" if has_community else trans.t("dev_feature_requires_unlock"))
        if sync_checkbox or (not has_community and self.chk_dev_community.isChecked()):
            self.chk_dev_community.blockSignals(True)
            self.chk_dev_community.setChecked(bool(has_community and is_community_enabled()) if sync_checkbox else False)
            self.chk_dev_community.blockSignals(False)
        self._sync_gallery_tab_visibility(has_community and self.chk_dev_community.isChecked())

    def _on_dev_community_toggled(self, checked: bool) -> None:
        from core.developer_options import FEATURE_COMMUNITY, has_developer_grant
        self._sync_gallery_tab_visibility(bool(checked) and has_developer_grant(FEATURE_COMMUNITY))
        self._fit_page()

    def _start_dev_key_verify(self) -> None:
        if self._dev_verifying:
            return
        if not (raw_key := self.edit_dev_key.text().strip()):
            self._set_dev_feedback(trans.t("dev_key_err_empty"), tone="danger")
            self.edit_dev_key.setFocus()
            self._fit_page()
            return
        self._dev_verify_seq += 1
        seq, self._dev_verifying = self._dev_verify_seq, True
        self._set_dev_feedback(trans.t("dev_key_verifying"), tone="muted")
        self._refresh_developer_ui(sync_checkbox=False)
        self._fit_page()

        bearer = None
        client = getattr(self.window_main, "_account_client", None)
        if client is not None and hasattr(client, "is_signed_in"):
            try:
                if client.is_signed_in() and hasattr(client, "token"):
                    bearer = client.token()
            except Exception:
                bearer = None
        verifier = self._dev_key_verifier

        def _worker() -> None:
            from core import developer_options as _dev_opts
            fn = verifier or _dev_opts.verify_developer_key_remote
            try:
                result = fn(raw_key, bearer_token=bearer)
            except TypeError:
                result = fn(raw_key)
            except Exception:
                result = _dev_opts.DeveloperKeyVerificationResult(ok=False, valid=False, status="unreachable",
                                                                  error_code="network_error", network_error=True)
            try:
                self._dev_key_verify_finished.emit(seq, (raw_key, result))
            except RuntimeError:
                logger.debug("Dialog closed before dev key verification finished", exc_info=True)

        threading.Thread(target=_worker, daemon=True, name="openfocus-dev-verify").start()

    def _on_dev_key_verify_finished(self, seq: int, payload: object) -> None:
        if seq != self._dev_verify_seq:
            return
        self._dev_verifying = False
        raw_key, result = payload
        if getattr(result, "valid", False) and getattr(result, "grant", None) is not None:
            from core.developer_options import save_developer_grant
            save_developer_grant(result.grant, key=raw_key)
            self.edit_dev_key.clear()
            self._set_dev_feedback(trans.t("dev_key_verified_ok"), tone="success")
        else:
            status_name = str(getattr(result, "status", "") or "").lower()
            err_code = str(getattr(result, "error_code", "") or "").lower()
            key = ("dev_key_err_expired" if status_name == "expired" or "expired" in err_code else
                   "dev_key_err_rate_limited" if status_name == "rate_limited" or err_code == "rate_limited" else
                   "dev_key_err_network" if status_name == "unreachable" or getattr(result, "network_error", False) else
                   "dev_key_err_invalid")
            self._set_dev_feedback(trans.t(key), tone="danger")
        self._refresh_developer_ui(sync_checkbox=False)
        self._fit_page()

    def _lock_and_clear_dev_key(self) -> None:
        if self._dev_verifying:
            return
        from core.developer_options import clear_developer_grant
        clear_developer_grant()
        self.edit_dev_key.clear()
        self._set_dev_feedback(trans.t("dev_key_locked_msg"), tone="muted")
        self._refresh_developer_ui(sync_checkbox=True)
        if isinstance(getattr(self, "_initial_fields", None), dict):
            self._initial_fields["dev_community_enabled"] = False
        if callable(apply_community := getattr(self.window_main, "apply_community_feature_state", None)):
            apply_community(start_remote=False)
        self._fit_page()

    def _browse_dir(self, edit: QLineEdit, title_key: str, *, use_placeholder: bool = False) -> None:
        start = edit.text().strip() or edit.placeholderText() if use_placeholder else edit.text()
        if path := FileDialog.getExistingDirectory(self, trans.t(title_key), start):
            edit.setText(path)

    def _browse_storage_directory(self):
        self._browse_dir(self.storage_directory, "advanced_storage_browse")

    def _update_gallery_cache_usage_label(self, *_args):
        used_mb = f"{self._gallery_cache_usage_bytes / (1024 * 1024):.1f}" if self._gallery_cache_usage_bytes is not None else "..."
        self.lbl_gallery_cache_usage.setText(
            trans.t("gallery_settings_cache_usage").format(used_mb=used_mb, limit_mb=int(self.spin_gallery_cache_limit.value()))
        )

    def _spawn_gallery_task(self, work_fn, signal) -> None:
        self._gallery_cache_scan_seq += 1
        seq, gallery = self._gallery_cache_scan_seq, getattr(self.window_main, "gallery_controller", None)

        def _run():
            args = work_fn(gallery)
            try:
                signal.emit(seq, *args)
            except RuntimeError:
                logger.debug("Dialog closed before gallery cache task completed", exc_info=True)

        threading.Thread(target=_run, daemon=True).start()

    def _refresh_gallery_cache_usage(self, *_args):
        def _scan(gallery):
            try:
                if gallery is not None:
                    return (int(gallery.cache_usage_bytes() or 0),)
                from core.gallery_cache import GalleryDiskCache
                from utils.settings_store import get_settings
                return (int(GalleryDiskCache(settings=get_settings()).usage_bytes() or 0),)
            except Exception:
                logger.debug("Gallery cache usage scan failed", exc_info=True)
                return (0,)

        self._spawn_gallery_task(_scan, self._gallery_cache_usage_ready)

    def _on_gallery_cache_usage_ready(self, seq: int, used_bytes: int) -> None:
        if seq == self._gallery_cache_scan_seq:
            self._gallery_cache_usage_bytes, self._gallery_cache_scanned = max(0, int(used_bytes)), True
            self._update_gallery_cache_usage_label()

    def _clear_gallery_cache(self):
        self.btn_clear_gallery_cache.setEnabled(False)

        def _clear(gallery):
            try:
                if gallery is not None:
                    removed, freed = gallery.clear_disk_cache()
                else:
                    from core.gallery_cache import GalleryDiskCache
                    from utils.settings_store import get_settings
                    removed, freed = GalleryDiskCache(settings=get_settings()).clear()
                return int(removed), int(freed)
            except Exception:
                logger.debug("Gallery cache clear failed", exc_info=True)
                return 0, 0

        self._spawn_gallery_task(_clear, self._gallery_cache_cleared)

    def _on_gallery_cache_cleared(self, seq: int, removed_files: int, freed_bytes: int) -> None:
        self.btn_clear_gallery_cache.setEnabled(True)
        if seq != self._gallery_cache_scan_seq:
            return
        self._gallery_cache_usage_bytes, self._gallery_cache_scanned = 0, True
        self._update_gallery_cache_usage_label()
        self.status.setText(trans.t("gallery_settings_cache_cleared").format(files=removed_files, size_mb=freed_bytes / (1024 * 1024)))
        self.status.show()

    def _browse_dng_converter(self):
        current = self.raw_dng_converter_path.text().strip()
        flt = "Executable (*.exe);;All Files (*)" if os.name == "nt" else "All Files (*)"
        chosen, _ = FileDialog.getOpenFileName(self, trans.t("raw_develop_dng_browse_title"), os.path.dirname(current) if current else "", flt)
        if chosen:
            self.raw_dng_converter_path.setText(chosen)

    def _detect_dng_converter(self):
        from core.raw_develop import detect_external_dng_converter
        detected = detect_external_dng_converter()
        self.raw_dng_converter_path.setText(detected) if detected else None
        self.status.setText(trans.t("raw_develop_dng_detected").format(path=detected) if detected else trans.t("raw_develop_dng_not_found"))
        self.status.show()

    def _open_raw_develop_dialog(self):
        from core.raw_develop import load_raw_develop_settings
        from dialogs.raw_develop import RawDevelopDialog
        current = load_raw_develop_settings()
        current.external_dng_converter_path = self.raw_dng_converter_path.text().strip()
        dialog = RawDevelopDialog(self.window_main, initial_settings=current, theme=getattr(self.window_main, "ui_theme", None))
        if dialog.exec() == QDialog.DialogCode.Accepted and dialog.applied_settings is not None:
            self.raw_dng_converter_path.setText(dialog.applied_settings.external_dng_converter_path)
            self._initial_fields["raw_dng_converter_path"] = dialog.applied_settings.external_dng_converter_path

    def _sync_overlap_limit(self, block: float) -> None:
        self.spin_overlap.setMaximum(min(TILE_OVERLAP_MAX, max(0, int(block)) // 2))

    def _insert_template_token(self, token: str) -> None:
        current, pos = self.output_template.text(), self.output_template.cursorPosition()
        before, after = current[:pos], current[pos:]
        insert_text = ("_" if before and not before.endswith(("_", "-", " ", "/")) else "") + token
        if after and not after.startswith(("_", "-", " ", "/")):
            insert_text += "_"
        self.output_template.setText(before + insert_text + after)
        self.output_template.setCursorPosition(len(before + insert_text))
        self.output_template.setFocus()

    def _update_output_prefix_preview(self):
        prefix = self.output_prefix.text()
        if not valid_output_prefix(prefix):
            self.output_prefix_preview.setText(trans.t("output_prefix_hint"))
            return
        if template := (self.output_template.text().strip() if hasattr(self, "output_template") else ""):
            from core.filename_template import example_template_context, format_output_filename
            rendered = format_output_filename(template, example_template_context())
            self.output_prefix_preview.setText(prefix_output_name(prefix, f"{rendered}.png"))
        else:
            self.output_prefix_preview.setText(prefix_output_name(prefix, "OpenFocus_20261015_120000_Method_Align.png"))

    def _show_error(self, message, field):
        self.settings_search.clear()
        for panel, disclosure in (
            (self.manual_tile_panel, self.manual_tile_disclosure), (self.sensor_cleanup, self.sensor_cleanup_disclosure),
            (self.ecc_registration_panel, self.ecc_registration_disclosure),
            (self.openfocus_registration_panel, self.registration_options_disclosure),
        ):
            if panel is field or panel.isAncestorOf(field):
                disclosure.setChecked(True)
        for index in range(self.tabs.count()):
            page = self.tabs.widget(index)
            if page.isAncestorOf(field):
                self.tabs.setCurrentIndex(index)
                page.widget().layout().activate()
                page.ensureWidgetVisible(field)
                break
        self.status.setText(message)
        self.status.show()
        self._fit_page()
        field.setFocus()

    def _field_values(self):
        values = {
            "defect_mask_path": self.sensor_cleanup.path.text().strip(),
            "sensor_denoise": self.sensor_cleanup.denoise.isChecked(),
        }
        for key, attr, kind in _FIELD_SPECS:
            w = getattr(self, attr)
            values[key] = (w.isChecked() if kind == "chk" else w.currentData() if kind == "combo" else
                           int(w.value()) if kind == "int" else w.text() if kind == "raw_text" else w.text().strip())
        return values

    def _validate_and_collect_draft(self, w) -> dict | None:
        spins = [e for k, (e, _) in self._tile_fields.items() if e.isEnabled() or k in self._profile_tile_fields]
        spins.extend([self.spin_threads, self.spin_batch_size, self.spin_reg_width,
                      self.spin_retouch_undo_strokes, self.spin_retouch_undo_mib])
        spins.extend(self.ecc_registration_panel.editors.values())
        if self._is_gallery_tab_visible():
            spins.extend([self.spin_danmaku_font_size, self.spin_danmaku_opacity, self.spin_gallery_cache_limit])
        if self.chk_experimental_features.isChecked():
            spins.extend(e for e in self.openfocus_registration_panel.editors.values() if isinstance(e, StepperSpinBox))
        for spin in spins:
            if not spin.lineEdit().hasAcceptableInput():
                self._show_error(trans.t("msg_error"), spin.lineEdit())
                spin.lineEdit().selectAll()
                return None
            spin.interpretText()
        if not valid_output_prefix(self.output_prefix.text()):
            self._show_error(trans.t("output_prefix_hint"), self.output_prefix)
            return None
        if sensor_error := self.sensor_cleanup.validate(w):
            self._show_error(sensor_error, self.sensor_cleanup.path)
            return None
        if raw_dng := self.raw_dng_converter_path.text().strip():
            from core.raw_develop import validate_dng_converter_path
            if not validate_dng_converter_path(raw_dng)[0]:
                self._show_error(trans.t("raw_develop_dng_invalid"), self.raw_dng_converter_path)
                return None

        draft = {k: v for k, v in self._field_values().items() if v != self._initial_fields[k]}
        for k, (editor, initial) in self._tile_fields.items():
            if (editor.isEnabled() or k in self._profile_tile_fields) and editor.value() != initial:
                draft[k] = int(editor.value())
        if self.chk_experimental_features.isChecked():
            try:
                of_vals = self.openfocus_registration_panel.values()
            except (TypeError, ValueError) as exc:
                self._show_error(str(exc), self.openfocus_registration_panel)
                return None
            if reg_edits := {k: v for k, v in of_vals.items() if v != self._initial_registration_fields[k]}:
                draft["_registration_parameters_by_method"] = {
                    **getattr(w, "_registration_parameters_by_method", {}), "openfocus": {**self._initial_openfocus, **reg_edits},
                }
        try:
            ecc_vals = self.ecc_registration_panel.values()
        except (TypeError, ValueError) as exc:
            self._show_error(str(exc), self.ecc_registration_panel)
            return None
        if ecc_edits := {k: v for k, v in ecc_vals.items() if v != self._initial_ecc_fields[k]}:
            memory = draft.setdefault("_registration_parameters_by_method", dict(getattr(w, "_registration_parameters_by_method", {})))
            for m in ("ecc", "both"):
                memory[m] = desktop_registration_parameters(m, {**memory.get(m, {}), **ecc_edits})
        return draft

    def _apply(self):
        if self._profile_request is not None:
            return
        w = self.window_main
        if (draft := self._validate_and_collect_draft(w)) is None:
            return
        if not draft and not self._reports_choice_touched:
            self.accept()
            return

        extra = {k: draft.pop(k, None) for k in _EXTRA_APPLY_KEYS}
        danmaku_changed = any(extra[k] is not None for k in _DANMAKU_KEYS)
        gallery_storage_changed = any(extra[k] is not None for k in ("gallery_download_dir", "gallery_cache_dir", "gallery_cache_max_mb"))

        missing = object()
        previous = {key: getattr(w, key, missing) for key in draft}
        manager = getattr(w, "update_manager", None)
        previous_auto = manager.auto_download if manager is not None else None
        previous_beta = getattr(manager, "include_beta", False)
        previous_storage = getattr(w, "storage_directory", "") or ""
        if "storage_directory" in draft:
            try:
                configure_storage_directory(draft["storage_directory"])
            except OSError as exc:
                self._show_error(trans.t("advanced_storage_invalid").format(error=str(exc)), self.storage_directory)
                return

        from utils.settings_store import REPORTS_CHOICE_KEY, get_settings
        settings = get_settings() if self._reports_choice_touched else None
        previous_choice = settings.value(REPORTS_CHOICE_KEY) if settings is not None and settings.contains(REPORTS_CHOICE_KEY) else None
        enabling_reports = False
        if settings is not None and self.chk_auto_error_reports.isChecked():
            from utils.settings_store import automatic_reports_allowed
            enabling_reports = not self._initial_fields["auto_error_reports"] or not automatic_reports_allowed(settings)
        if enabling_reports:
            try:
                from utils.app_paths import user_data_dir
                from utils.report_client import ReportClient
                ReportClient(user_data_dir() / "reports").enable_automatic()
            except Exception:
                if "storage_directory" in draft:
                    restore_storage_directory(previous_storage)
                self._show_error(trans.t("report_cleanup_failed"), self.chk_auto_error_reports)
                return

        try:
            for key, setter_name, err_key in (
                ("auto_download", "set_auto_download", "action_auto_download"),
                ("include_beta", "set_include_beta", "action_include_beta"),
            ):
                if manager is not None and (val := extra[key]) is not None:
                    getattr(manager, setter_name)(val)
                    if getattr(manager, key) != val:
                        raise RuntimeError(trans.t(err_key))
            if settings is not None:
                settings.setValue(REPORTS_CHOICE_KEY, "chosen")
            for key, value in draft.items():
                setattr(w, key, value)
            if "enable_ui_icc_preview" in draft and callable(setter := getattr(w, "set_ui_icc_preview", None)):
                setter(draft["enable_ui_icc_preview"])
            if "_registration_parameters_by_method" in draft and callable(refresh := getattr(w, "refresh_registration_parameters", None)):
                refresh()
            if hasattr(w, "persist_settings"):
                w.persist_settings()
            if settings is not None:
                settings.sync()
                from PyQt6.QtCore import QSettings
                if settings.status() != QSettings.Status.NoError:
                    raise OSError("Could not write OpenFocus settings")
        except Exception as exc:
            if enabling_reports:
                from utils.report_client import revoke_automatic
                revoke_automatic(user_data_dir() / "reports")
            if settings is not None:
                settings.remove(REPORTS_CHOICE_KEY) if previous_choice is None else settings.setValue(REPORTS_CHOICE_KEY, previous_choice)
            if "storage_directory" in draft:
                restore_storage_directory(previous_storage)
            for key, value in previous.items():
                delattr(w, key) if value is missing and hasattr(w, key) else (setattr(w, key, value) if value is not missing else None)
            if "_registration_parameters_by_method" in draft and callable(refresh := getattr(w, "refresh_registration_parameters", None)):
                refresh()
            try:
                if manager is not None and manager.auto_download != previous_auto:
                    manager.set_auto_download(previous_auto)
                if manager is not None and getattr(manager, "include_beta", False) != previous_beta:
                    manager.set_include_beta(previous_beta)
                if hasattr(w, "persist_settings"):
                    w.persist_settings()
            except Exception:
                logger.debug("Settings rollback failed", exc_info=True)
            self.status.setText(str(exc))
            self.status.show()
            self._fit_page()
            return

        if "experimental_features" in draft and callable(apply_exp := getattr(w, "apply_experimental_features", None)):
            apply_exp(fallback_to_stable=self._initial_fields["experimental_features"] and not draft["experimental_features"])
        if "legacy_features" in draft and callable(apply_leg := getattr(w, "apply_legacy_features", None)):
            apply_leg(fallback_to_modern=self._initial_fields["legacy_features"] and not draft["legacy_features"])
        if draft.get("auto_error_reports") is False:
            from ui.report_retry import discard_automatic_reports
            discard_automatic_reports()
        if (analytics := getattr(w, "usage_analytics", None)) is not None and extra["share_usage"] is not None:
            analytics.set_enabled(extra["share_usage"])
        if extra["dev_community_enabled"] is not None:
            from core.developer_options import FEATURE_COMMUNITY, set_developer_feature_enabled
            set_developer_feature_enabled(FEATURE_COMMUNITY, bool(extra["dev_community_enabled"]))
            if callable(apply_community := getattr(w, "apply_community_feature_state", None)):
                apply_community()
        gallery = getattr(w, "gallery_controller", None)
        if danmaku_changed:
            from controllers.gallery_controller import persist_danmaku_settings
            from widgets.danmaku_overlay import DanmakuSettings
            new_danmaku = DanmakuSettings(
                enabled=self.chk_danmaku_enabled.isChecked(),
                position=str(self.combo_danmaku_position.currentData() or "top"),
                font_size=int(self.spin_danmaku_font_size.value()),
                opacity=int(self.spin_danmaku_opacity.value()) / 100.0,
                density=str(self.combo_danmaku_density.currentData() or "medium"),
                translation_mode=str(self.combo_danmaku_translation.currentData() or "auto"),
            ).normalized()
            gallery.apply_danmaku_settings(new_danmaku, persist=True) if gallery is not None else persist_danmaku_settings(new_danmaku)
        if extra["raw_dng_converter_path"] is not None:
            from core.raw_develop import load_raw_develop_settings, save_raw_develop_settings
            updated_raw = load_raw_develop_settings()
            updated_raw.external_dng_converter_path = extra["raw_dng_converter_path"]
            w.raw_develop_settings = save_raw_develop_settings(updated_raw)
        if gallery_storage_changed:
            storage_kwargs = dict(download_dir=extra["gallery_download_dir"], cache_dir=extra["gallery_cache_dir"],
                                  cache_max_mb=extra["gallery_cache_max_mb"])
            if gallery is not None:
                gallery.apply_storage_settings(**storage_kwargs)
            else:
                from controllers.gallery_controller import persist_gallery_storage_settings
                persist_gallery_storage_settings(**storage_kwargs)
        from utils.logging_setup import log_action
        log_action("settings.applied", changed=sorted(key for key in draft if previous[key] != draft[key]),
                   usage_enabled=self.chk_usage.isChecked())
        if any(previous[key] != draft[key] for key in (set(draft) - _NON_PROCESSING_KEYS)):
            if (mark_dirty := getattr(w, "_mark_project_dirty", None)) is not None:
                mark_dirty()
        self.accept()
