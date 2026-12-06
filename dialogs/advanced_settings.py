"""Application preferences, grouped by task and applied together on OK."""
import threading
from PyQt6.QtCore import QEvent, QPoint, QRect, QThreadPool, Qt, pyqtSignal
from PyQt6.QtGui import QKeySequence, QShortcut
from utils.file_dialogs import FileDialog
from PyQt6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QFrame,
    QGridLayout, QHBoxLayout, QLabel, QLineEdit, QProxyStyle, QPushButton, QScrollArea,
    QMessageBox, QStyle, QTabWidget, QToolButton, QVBoxLayout, QWidget,
)

from constants import (
    RETOUCH_UNDO_DEFAULT_MIB, RETOUCH_UNDO_DEFAULT_STROKES,
    RETOUCH_UNDO_MAX_MIB, RETOUCH_UNDO_MAX_STROKES,
    TILE_BLOCK_MAX, TILE_BLOCK_MIN, TILE_BLOCK_SIZE, TILE_OVERLAP, TILE_OVERLAP_MAX,
    TILE_THRESHOLD_MAX, TILE_THRESHOLD_MIN,
)
from dialogs.advanced_settings_filter import SettingsFilter
from dialogs.advanced_settings_profile import (
    PORTABLE_FIELDS, REG_WIDTH_MAX, REG_WIDTH_MIN, ProfileError, ProfileIO,
    ProfileSignals, validate_tile_values,
)
from core.algorithms import (FUSION_DEFAULT, get_fusion, get_registration, registration_parameter_specs,
                             desktop_registration_parameters)
from core.experimental import alignment_is_experimental
from core.multi_focus_fusion import _DEFAULT_TILE_THRESHOLD
from core.frame_storage import configure_storage_directory, restore_storage_directory
from locales import trans
from utils.export_paths import prefix_output_name, valid_output_prefix
from ui.algorithm_parameters import AlgorithmParameterPanel
from ui.context_help import register_help_target
from ui.parameter_help import add_help_row
from widgets.stepper import StepperSpinBox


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
    button.setProperty('controlId', control_id)
    button.setCheckable(True)
    button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
    button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
    button._settings_filter_content = content

    def expand(opened):
        button.setArrowType(Qt.ArrowType.DownArrow if opened else Qt.ArrowType.RightArrow)
        content.setVisible(opened)

    layout.addWidget(button, 0, Qt.AlignmentFlag.AlignLeft)
    layout.addWidget(content)
    button.toggled.connect(expand)
    expand(False)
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
        self._gallery_cache_scanned = False
        self._gallery_cache_scan_seq = 0
        self._gallery_tab_index: int | None = None
        self._gallery_scroll_page: QScrollArea | None = None
        self._developer_scroll_page: QScrollArea | None = None
        self._dev_verify_seq = 0
        self._dev_verifying = False
        self._dev_key_verifier = None
        self._filters = {}
        self._filter_matches = {}
        self._filtering = False
        self._profile_request = None
        self._profile_tile_fields = set()
        self._profile_signals = ProfileSignals()
        self._profile_signals.finished.connect(
            self._on_profile_finished, Qt.ConnectionType.QueuedConnection)
        self.finished.connect(self._discard_profile_request)
        self._gallery_cache_usage_ready.connect(
            self._on_gallery_cache_usage_ready, Qt.ConnectionType.QueuedConnection
        )
        self._gallery_cache_cleared.connect(
            self._on_gallery_cache_cleared, Qt.ConnectionType.QueuedConnection
        )
        self._dev_key_verify_finished.connect(
            self._on_dev_key_verify_finished, Qt.ConnectionType.QueuedConnection
        )
        self.setWindowTitle(trans.t("advanced_settings_title"))
        self.resize(min(700, self.screen().availableGeometry().width()), 400)

        root = QVBoxLayout(self)
        self.settings_search = QLineEdit()
        self.settings_search.setProperty('controlId', 'advanced_settings_search')
        self.settings_search.setAccessibleName(trans.t('settings_search'))
        self.settings_search.setPlaceholderText(trans.t('settings_search'))
        self.settings_search.setMaxLength(256)
        self.settings_search.setClearButtonEnabled(True)
        self.settings_search.installEventFilter(self)
        find = QShortcut(QKeySequence.StandardKey.Find, self)
        find.activated.connect(self.settings_search.setFocus)
        root.addWidget(self.settings_search)
        self.tabs = QTabWidget()
        self.tabs.setProperty('controlId', 'advanced_settings_tabs')
        root.addWidget(self.tabs, 1)

        def _make_scroll_page(build_fn):
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QFrame.Shape.NoFrame)
            page = QWidget()
            layout = QVBoxLayout(page)
            layout.setContentsMargins(14, 10, 14, 10)
            layout.setSpacing(10)
            build_fn(layout)
            layout.addStretch()
            scroll.setWidget(page)
            return scroll

        for key, build in (("advanced_tab_general", self._build_general),
                           ("group_fusion", self._build_fusion),
                           ("advanced_tab_registration", self._build_registration),
                           ("advanced_tab_other", self._build_startup)):
            self.tabs.addTab(_make_scroll_page(build), trans.t(key))

        from core.developer_options import is_community_enabled
        self._gallery_scroll_page = _make_scroll_page(self._build_gallery)
        if is_community_enabled():
            self._gallery_tab_index = self.tabs.addTab(
                self._gallery_scroll_page, trans.t("gallery_settings_tab")
            )
        else:
            self._gallery_scroll_page.setParent(self)
            self._gallery_scroll_page.hide()

        self._developer_scroll_page = _make_scroll_page(self._build_developer_options)
        self.tabs.addTab(self._developer_scroll_page, trans.t("developer_options_tab"))
        self._initial_fields = self._field_values()
        self._no_search_results = QLabel(trans.t('settings_search_empty'), self.tabs)
        self._no_search_results.setObjectName('mutedLabel')
        self._no_search_results.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._no_search_results.setWordWrap(True)
        self._no_search_results.hide()
        self._profile_controls = {
            'experimental_features': self.chk_experimental_features,
            'legacy_features': self.chk_legacy_features,
            'resource_preference': self.combo_resources,
            'tile_enabled': self.chk_tile,
            'tile_block_size': self.spin_block,
            'tile_overlap': self.spin_overlap,
            'tile_threshold': self.spin_threshold,
            'reg_downscale_width': self.spin_reg_width,
            'output_name_prefix': self.output_prefix,
            'output_filename_template': self.output_template,
            'render_complete_sound': self.chk_render_complete_sound,
            'strip_exif_on_export': self.chk_strip_exif_on_export,
            'export_copy_path': self.combo_export_copy_path,
            'enable_ui_icc_preview': self.chk_ui_icc_preview,
            'restore_last_stack': self.chk_restore,
            'ask_load_scale': self.chk_ask_scale,
            'retouch_undo_strokes': self.spin_retouch_undo_strokes,
            'retouch_undo_mib': self.spin_retouch_undo_mib,
            'ecc_iterations': self.ecc_registration_panel.editors['iterations'],
            'ecc_epsilon': self.ecc_registration_panel.editors['epsilon'],
        }

        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        root.addWidget(self.status)
        self.status.hide()

        footer_row = QHBoxLayout()
        footer_row.setContentsMargins(0, 4, 0, 0)
        footer_row.setSpacing(8)
        self._profile_import = QPushButton(trans.t('settings_profile_import'))
        self._profile_import.setObjectName('secondaryButton')
        self._profile_import.setProperty('controlId', 'advanced_settings_import_profile')
        self._profile_import.clicked.connect(self._import_profile)
        footer_row.addWidget(self._profile_import)

        self._profile_export = QPushButton(trans.t('settings_profile_export'))
        self._profile_export.setObjectName('secondaryButton')
        self._profile_export.setProperty('controlId', 'advanced_settings_export_profile')
        self._profile_export.clicked.connect(self._export_profile)
        footer_row.addWidget(self._profile_export)

        footer_row.addStretch(1)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        box_style = _CancelPrimaryButtonBoxStyle()
        box_style.setParent(buttons)
        buttons.setStyle(box_style)
        ok_btn = self._settings_ok = buttons.button(QDialogButtonBox.StandardButton.Ok)
        ok_btn.setText(trans.t('btn_ok'))
        ok_btn.setObjectName('primaryButton')
        cancel_btn = self._settings_cancel = buttons.button(QDialogButtonBox.StandardButton.Cancel)
        cancel_btn.setText(trans.t('btn_cancel'))
        cancel_btn.setObjectName('secondaryButton')
        buttons.accepted.connect(self._apply)
        buttons.rejected.connect(self.reject)
        footer_row.addWidget(buttons)

        if self._gallery_scroll_page is not None:
            register_help_target(self._gallery_scroll_page, "adv_gallery")
        if hasattr(self, "_developer_scroll_page") and self._developer_scroll_page is not None:
            register_help_target(self._developer_scroll_page, "adv_developer")
        root.addLayout(footer_row)
        ok_btn.setDefault(True)
        self.tabs.currentChanged.connect(self._on_tab_changed)
        self.manual_tile_disclosure.toggled.connect(self._fit_page)
        self.sensor_cleanup_disclosure.toggled.connect(self._fit_page)
        self.registration_options_disclosure.toggled.connect(self._fit_page)
        self.ecc_registration_disclosure.toggled.connect(self._fit_page)
        self.chk_ask_scale.toggled.connect(self._fit_page)
        self.settings_search.textChanged.connect(self._refresh_filter)
        self.chk_ask_scale.toggled.connect(self._refresh_active_filter)
        self.chk_experimental_features.toggled.connect(self._refresh_active_filter)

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
                    self._filter_matches[page] = self._filters[page].apply(
                        query, self.tabs.tabText(index))
            else:
                for page_filter in self._filters.values():
                    page_filter.apply('', '')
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
        if not self._no_search_results.isVisible():
            return
        page = self.tabs.currentWidget()
        if page is None:
            return
        top_left = page.mapTo(self.tabs, QPoint(0, 0))
        area = QRect(top_left, page.size())
        if area.width() <= 0 or area.height() <= 0:
            return
        self._no_search_results.setGeometry(area.adjusted(16, 12, -16, -12))
        self._no_search_results.raise_()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._position_no_search_results()

    def _import_profile(self):
        path, _ = FileDialog.getOpenFileName(
            self, trans.t('settings_profile_import'), '', 'JSON (*.json)')
        if path:
            self._start_profile_io(path, None)

    def _export_profile(self):
        path, _ = FileDialog.getSaveFileName(
            self, trans.t('settings_profile_export'), 'OpenFocus-settings.json', 'JSON (*.json)')
        if path:
            draft = self._field_values()
            draft.update((key, int(editor.value())) for key, (editor, _) in self._tile_fields.items())
            ecc = self.ecc_registration_panel.values()
            draft['ecc_iterations'] = int(ecc['iterations'])
            draft['ecc_epsilon'] = float(ecc['epsilon'])
            self._start_profile_io(path, {key: draft[key] for key in PORTABLE_FIELDS})

    def _set_profile_status(self, key, **details):
        self.status.setText(trans.t(key).format(**details))
        self.status.show()

    def _start_profile_io(self, path, snapshot):
        self._profile_request = request = object()
        self._set_profile_controls_enabled(False)
        self._set_profile_status('settings_profile_working')
        QThreadPool.globalInstance().start(ProfileIO(self._profile_signals, request, path, snapshot))

    def _set_profile_controls_enabled(self, enabled):
        self._profile_import.setEnabled(enabled)
        self._profile_export.setEnabled(enabled)
        self._settings_ok.setEnabled(enabled)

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
            self._set_profile_status('settings_profile_exported')
            return
        if not fields:
            self._set_profile_status('settings_profile_empty')
            return
        try:
            validate_tile_values(fields.get('tile_block_size', int(self.spin_block.value())),
                                 fields.get('tile_overlap', int(self.spin_overlap.value())))
        except ProfileError as exc:
            self._set_profile_status(exc.key, **exc.details)
            return
        self.status.hide()
        confirmation = QMessageBox(QMessageBox.Icon.Question, trans.t('settings_profile_import'),
                                   trans.t('settings_profile_confirm').format(count=len(fields)),
                                   QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, self)
        confirmation.setTextFormat(Qt.TextFormat.PlainText)
        confirmation.button(QMessageBox.StandardButton.Yes).setText(trans.t('btn_ok'))
        confirmation.button(QMessageBox.StandardButton.No).setText(trans.t('btn_cancel'))
        confirmation.setDefaultButton(QMessageBox.StandardButton.No)
        choice = confirmation.exec()
        confirmation.deleteLater()
        if choice != QMessageBox.StandardButton.Yes:
            return
        # The codec returns allowlist order, so block size updates the overlap
        # editor's range before a supplied overlap is set.
        for key, value in fields.items():
            control = self._profile_controls[key]
            if isinstance(control, QCheckBox):
                control.setChecked(value)
            elif isinstance(control, QComboBox):
                control.setCurrentIndex(control.findData(value))
            elif isinstance(control, QLineEdit):
                control.setText(value)
            else:
                control.setValue(value)
        self._profile_tile_fields.update(fields.keys() & self._tile_fields.keys())
        self._set_profile_status('settings_profile_staged')

    def showEvent(self, event):
        super().showEvent(event)
        self._fit_page()
        if (
            self._gallery_tab_index is not None
            and self.tabs.currentIndex() == self._gallery_tab_index
            and not self._gallery_cache_scanned
        ):
            self._refresh_gallery_cache_usage()

    def _on_tab_changed(self, index: int) -> None:
        self._sync_search_feedback()
        self._fit_page()
        if (
            self._gallery_tab_index is not None
            and index == self._gallery_tab_index
            and not self._gallery_cache_scanned
        ):
            self._refresh_gallery_cache_usage()

    def _fit_page(self):
        if self._filtering or not self.isVisible():
            return
        self.layout().activate()
        scroll = self.tabs.currentWidget()
        if scroll is None:
            return
        page = scroll.widget().layout()
        page.activate()
        viewport = scroll.viewport()
        if self._filters and not self._filter_matches.get(scroll, True):
            content = 96
        else:
            content = page.totalHeightForWidth(viewport.width()) if page.hasHeightForWidth() else page.sizeHint().height()
            if self._filters:
                content = max(96, content)
        available = self.screen().availableGeometry()
        frame_height = self.frameGeometry().height() - self.height()
        height = self.height() - viewport.height() + content
        self.resize(self.width(), min(height, available.height() - frame_height))
        self._position_no_search_results()
        overflow = self.frameGeometry().bottom() - available.bottom()
        if overflow > 0:
            self.move(self.x(), max(available.top(), self.y() - overflow))

    def _build_general(self, page_lay):
        w = self.window_main
        self.chk_experimental_features = QCheckBox(trans.t("experimental_features"))
        self.chk_experimental_features.setProperty("controlId", "chk_experimental_features")
        self.chk_experimental_features.setChecked(bool(getattr(w, "experimental_features", False)))
        self.chk_experimental_features.setToolTip(trans.t("experimental_features_hint"))
        register_help_target(self.chk_experimental_features, "adv_experimental")
        page_lay.addWidget(self.chk_experimental_features)

        self.chk_legacy_features = QCheckBox(trans.t("legacy_features"))
        self.chk_legacy_features.setProperty("controlId", "chk_legacy_features")
        self.chk_legacy_features.setChecked(bool(getattr(w, "legacy_features", False)))
        self.chk_legacy_features.setToolTip(trans.t("legacy_features_hint"))
        register_help_target(self.chk_legacy_features, "adv_legacy")
        page_lay.addWidget(self.chk_legacy_features)

        privacy = _section(page_lay, trans.t('advanced_privacy'))
        self.chk_auto_error_reports = QCheckBox(trans.t('report_auto_setting'))
        self.chk_auto_error_reports.setProperty('controlId', 'chk_auto_error_reports')
        self.chk_auto_error_reports.setChecked(bool(getattr(w, 'auto_error_reports', True)))
        self._reports_choice_touched = False
        self.chk_auto_error_reports.toggled.connect(
            lambda _checked: setattr(self, '_reports_choice_touched', True))
        self.chk_auto_error_reports.setToolTip(trans.t('report_auto_hint'))
        register_help_target(self.chk_auto_error_reports, "adv_privacy")
        privacy.addRow(self.chk_auto_error_reports)
        self.chk_usage = QCheckBox(trans.t('usage_enabled'))
        self.chk_usage.setProperty('controlId', 'chk_usage')
        analytics = getattr(w, 'usage_analytics', None)
        self.chk_usage.setChecked(analytics.enabled() if analytics is not None else True)
        self.chk_usage.setToolTip(trans.t('usage_disclosure'))
        register_help_target(self.chk_usage, "adv_privacy")
        privacy.addRow(self.chk_usage)

        storage = _section(page_lay, trans.t('advanced_working_storage'))
        storage_row = QWidget()
        storage_layout = QHBoxLayout(storage_row)
        storage_layout.setContentsMargins(0, 0, 0, 0)
        self.storage_directory = QLineEdit(getattr(w, "storage_directory", ""))
        self.storage_directory.setPlaceholderText(trans.t("advanced_storage_default"))
        storage_layout.addWidget(self.storage_directory, 1)
        browse = QPushButton(trans.t("advanced_storage_browse"))
        browse.clicked.connect(self._browse_storage_directory)
        storage_layout.addWidget(browse)
        register_help_target(storage_row, "adv_storage")
        storage.addRow(trans.t("advanced_storage_directory"), storage_row)

        output = _section(page_lay, trans.t("output_prefix_section"))
        self.output_prefix = QLineEdit(getattr(w, "output_name_prefix", "") or "")
        self.output_prefix.setMaxLength(40)
        self.output_prefix.setToolTip(trans.t("output_prefix_hint"))
        register_help_target(self.output_prefix, "adv_naming")
        output.addRow(trans.t("output_prefix_label"), self.output_prefix)

        from core.filename_template import DEFAULT_FILENAME_TEMPLATE, TEMPLATE_TOKENS
        template_row = QWidget()
        template_row_lay = QHBoxLayout(template_row)
        template_row_lay.setContentsMargins(0, 0, 0, 0)
        template_row_lay.setSpacing(6)
        self.output_template = QLineEdit(getattr(w, "output_filename_template", "") or "")
        self.output_template.setProperty("controlId", "edit_output_template")
        self.output_template.setMaxLength(160)
        self.output_template.setPlaceholderText(DEFAULT_FILENAME_TEMPLATE)
        self.output_template.setToolTip(trans.t("output_template_hint"))
        template_row_lay.addWidget(self.output_template, 1)
        self.btn_reset_template = QPushButton(trans.t("output_template_clear"))
        self.btn_reset_template.clicked.connect(self.output_template.clear)
        template_row_lay.addWidget(self.btn_reset_template)
        register_help_target(template_row, "adv_naming")
        output.addRow(trans.t("output_template_label"), template_row)

        chips_host = QWidget()
        chips_grid = QGridLayout(chips_host)
        chips_grid.setContentsMargins(0, 0, 0, 0)
        chips_grid.setHorizontalSpacing(4)
        chips_grid.setVerticalSpacing(4)
        self.template_token_buttons: dict[str, QPushButton] = {}
        cols = 4
        for idx, token in enumerate(TEMPLATE_TOKENS):
            chip = QPushButton(token)
            chip.setObjectName("macroChipButton")
            chip.setProperty("controlId", f"token_chip_{token.strip('[]').lower()}")
            chip.setFocusPolicy(Qt.FocusPolicy.TabFocus)
            chip.setToolTip(token)
            chip.clicked.connect(lambda _checked=False, tok=token: self._insert_template_token(tok))
            chips_grid.addWidget(chip, idx // cols, idx % cols)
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

        self.chk_render_complete_sound = QCheckBox(trans.t("render_complete_sound_label"))
        self.chk_render_complete_sound.setProperty("controlId", "chk_render_complete_sound")
        self.chk_render_complete_sound.setChecked(bool(getattr(w, "render_complete_sound", True)))
        self.chk_render_complete_sound.setToolTip(trans.t("render_complete_sound_hint"))
        register_help_target(self.chk_render_complete_sound, "adv_naming")
        output.addRow(self.chk_render_complete_sound)

        export_color = _section(page_lay, trans.t("advanced_export_color_section"))
        self.chk_strip_exif_on_export = QCheckBox(trans.t("export_strip_exif"))
        self.chk_strip_exif_on_export.setProperty("controlId", "chk_strip_exif_on_export")
        self.chk_strip_exif_on_export.setChecked(bool(getattr(w, "strip_exif_on_export", False)))
        self.chk_strip_exif_on_export.setToolTip(trans.t("export_strip_exif_hint"))
        register_help_target(self.chk_strip_exif_on_export, "adv_export_color")
        export_color.addRow(self.chk_strip_exif_on_export)

        self.chk_ui_icc_preview = QCheckBox(trans.t("ui_icc_preview_setting"))
        self.chk_ui_icc_preview.setProperty("controlId", "chk_ui_icc_preview")
        self.chk_ui_icc_preview.setChecked(bool(getattr(w, "enable_ui_icc_preview", True)))
        self.chk_ui_icc_preview.setToolTip(trans.t("ui_icc_preview_setting_hint"))
        register_help_target(self.chk_ui_icc_preview, "adv_export_color")
        export_color.addRow(self.chk_ui_icc_preview)
        self.combo_export_copy_path = QComboBox()
        self.combo_export_copy_path.setProperty('controlId', 'combo_export_copy_path')
        for mode in ('default', 'always', 'never'):
            self.combo_export_copy_path.addItem(trans.t(f'export_copy_path_{mode}'), mode)
        mode = getattr(w, 'export_copy_path', 'default')
        self.combo_export_copy_path.setCurrentIndex(max(0, self.combo_export_copy_path.findData(mode)))
        self.combo_export_copy_path.setToolTip(trans.t('export_copy_path_hint'))
        register_help_target(self.combo_export_copy_path, 'adv_export_color')
        export_color.addRow(trans.t('export_copy_path_preference'), self.combo_export_copy_path)

        from core.raw_develop import load_raw_develop_settings
        raw_cfg = load_raw_develop_settings()
        raw_section = _section(page_lay, trans.t("raw_develop_section"))
        dng_row = QWidget()
        dng_lay = QHBoxLayout(dng_row)
        dng_lay.setContentsMargins(0, 0, 0, 0)
        dng_hint = trans.t("raw_develop_dng_hint")
        self.raw_dng_converter_path = QLineEdit(raw_cfg.external_dng_converter_path)
        self.raw_dng_converter_path.setProperty("controlId", "edit_advanced_dng_path")
        self.raw_dng_converter_path.setPlaceholderText(trans.t("raw_develop_dng_placeholder"))
        self.raw_dng_converter_path.setToolTip(dng_hint)
        dng_lay.addWidget(self.raw_dng_converter_path, 1)
        btn_dng_browse = QPushButton(trans.t("raw_develop_dng_browse"))
        btn_dng_browse.setProperty("controlId", "btn_advanced_dng_browse")
        btn_dng_browse.setToolTip(dng_hint)
        btn_dng_browse.clicked.connect(self._browse_dng_converter)
        dng_lay.addWidget(btn_dng_browse)
        btn_dng_detect = QPushButton(trans.t("raw_develop_dng_detect"))
        btn_dng_detect.setProperty("controlId", "btn_advanced_dng_detect")
        btn_dng_detect.setToolTip(dng_hint)
        btn_dng_detect.clicked.connect(self._detect_dng_converter)
        dng_lay.addWidget(btn_dng_detect)
        register_help_target(dng_row, "adv_raw_decode")
        raw_section.addRow(trans.t("raw_develop_dng_path"), dng_row)

        self.btn_open_raw_develop = QPushButton(trans.t("raw_develop_open_button"))
        self.btn_open_raw_develop.setProperty("controlId", "btn_advanced_open_raw_develop")
        self.btn_open_raw_develop.setToolTip(dng_hint)
        self.btn_open_raw_develop.clicked.connect(self._open_raw_develop_dialog)
        register_help_target(self.btn_open_raw_develop, "adv_raw_decode")
        raw_section.addRow("", self.btn_open_raw_develop)

    def _build_fusion(self, page_lay):
        w = self.window_main
        perf = _section(page_lay)
        self.combo_resources = QComboBox()
        for mode in ("balanced", "responsive", "maximum"):
            self.combo_resources.addItem(
                trans.t(f"advanced_resource_{mode}"), mode)
        current = getattr(w, "resource_preference", "balanced")
        index = self.combo_resources.findData(current)
        self.combo_resources.setCurrentIndex(max(0, index))
        self.combo_resources.setToolTip(
            trans.t("advanced_resource_hint"))
        register_help_target(self.combo_resources, "adv_resources")
        perf.addRow(trans.t("advanced_resource_mode"), self.combo_resources)
        self.tile_status = _note(page_lay, '')
        self.tile_status.setProperty('controlId', 'effective_tiling_status')
        register_help_target(self.tile_status, "tiles")
        self.manual_tile_panel = QWidget()
        register_help_target(self.manual_tile_panel, "tiles")
        tile_layout = QVBoxLayout(self.manual_tile_panel)
        tile_layout.setContentsMargins(0, 0, 0, 0)
        self.manual_tile_disclosure = _disclosure(
            page_lay, trans.t('advanced_tile_manual'), 'manual_tile_disclosure', self.manual_tile_panel)
        register_help_target(self.manual_tile_disclosure, "tiles")
        self.manual_tile_scope_note = _note(tile_layout, trans.t('advanced_tile_experimental_only_note'))
        tiles = _section(tile_layout)
        self.chk_tile = QCheckBox(trans.t('advanced_tile_enabled'))
        self.chk_tile.setChecked(bool(getattr(w, 'tile_enabled', True)))
        register_help_target(self.chk_tile, "tiles")
        tiles.addRow(self.chk_tile)
        self.spin_block = StepperSpinBox(
            minimum=TILE_BLOCK_MIN, maximum=TILE_BLOCK_MAX, step=128,
            decimals=0, value=int(getattr(w, 'tile_block_size', TILE_BLOCK_SIZE)))
        self.spin_block.setMaximumWidth(160)
        register_help_target(self.spin_block, "tiles")
        tiles.addRow(trans.t('advanced_tile_block'), self.spin_block)
        self.spin_overlap = StepperSpinBox(
            minimum=0, maximum=TILE_OVERLAP_MAX, step=32, decimals=0,
            value=int(getattr(w, 'tile_overlap', TILE_OVERLAP)))
        self.spin_overlap.setMaximumWidth(160)
        add_help_row(tiles, trans.t('advanced_tile_overlap'), self.spin_overlap,
                     'tiles', 'parameter_help_tiles')
        self.spin_block.valueChanged.connect(self._sync_overlap_limit)
        self._sync_overlap_limit(self.spin_block.value())
        self.spin_threshold = StepperSpinBox(
            minimum=TILE_THRESHOLD_MIN, maximum=TILE_THRESHOLD_MAX, step=256,
            decimals=0, value=int(getattr(w, 'tile_threshold', _DEFAULT_TILE_THRESHOLD)))
        self.spin_threshold.setMaximumWidth(160)
        register_help_target(self.spin_threshold, "tiles")
        tiles.addRow(trans.t('advanced_tile_threshold'), self.spin_threshold)
        # Display effective bounds, but never write a clamped legacy value back
        # when the user only visits this dialog or changes another preference.
        self._tile_fields = {
            'tile_block_size': (self.spin_block, self.spin_block.value()),
            'tile_overlap': (self.spin_overlap, self.spin_overlap.value()),
            'tile_threshold': (self.spin_threshold, self.spin_threshold.value()),
        }
        method = getattr(w, 'current_fusion_method', lambda: FUSION_DEFAULT)()
        spec = None if method == 'none' else get_fusion(method)
        supported = (spec is not None and spec.external_tiling_supported and
                     spec.manual_tiling_supported)

        self.manual_tile_scope_note.setVisible(not supported)

        def update_tile_controls(*_args):
            enabled = self.chk_tile.isChecked()
            threshold = int(self.spin_threshold.value())
            spatial = (enabled and supported and
                       (spec.external_tiling_default or threshold != _DEFAULT_TILE_THRESHOLD))
            threshold_editable = spec is None or spec.tile_threshold_configurable
            self.spin_threshold.setEnabled(enabled and threshold_editable)
            self.spin_block.setEnabled(enabled)
            self.spin_overlap.setEnabled(enabled)
            if spec is None:
                key = 'advanced_tile_alignment_only'
            elif enabled and supported and not spec.tile_threshold_configurable:
                key = 'advanced_tile_memory_status'
            elif spatial and spec.neural:
                key = 'advanced_tile_neural_status'
            elif spatial:
                key = 'advanced_tile_threshold_status'
            else:
                key = 'advanced_tile_full_frame_status'
            self.tile_status.setText(trans.t(key).format(
                method=spec.display_name if spec else '', threshold=threshold,
                block=int(self.spin_block.value())))

        self.chk_tile.toggled.connect(update_tile_controls)
        self.spin_block.valueChanged.connect(update_tile_controls)
        self.spin_threshold.valueChanged.connect(update_tile_controls)
        update_tile_controls()

        from ui.sensor_cleanup import SensorCleanupControls
        self.sensor_cleanup = SensorCleanupControls(
            getattr(w, 'defect_mask_path', ''), getattr(w, 'sensor_denoise', False))
        self.sensor_cleanup_disclosure = _disclosure(
            page_lay, trans.t('sensor_section'), 'sensor_cleanup_disclosure', self.sensor_cleanup)
        register_help_target(self.sensor_cleanup_disclosure, "sensor_cleanup")
        self.finished.connect(lambda _result: self.sensor_cleanup.stop_inspection())

    def _build_registration(self, page_lay):
        w = self.window_main
        reg = _section(page_lay)
        self.spin_reg_width = StepperSpinBox(
            minimum=REG_WIDTH_MIN, maximum=REG_WIDTH_MAX, step=64, decimals=0,
            value=int(getattr(w, "reg_downscale_width", 1024)))
        self.spin_reg_width.setMinimumWidth(max(126, self.spin_reg_width.minimumSizeHint().width()))
        self.spin_reg_width.setMaximumWidth(160)
        self.spin_reg_width.setToolTip(trans.t("parameter_help_registration_width"))
        add_help_row(reg, trans.t("advanced_reg_width"), self.spin_reg_width,
                     "registration_width", "parameter_help_registration_width")
        getter = getattr(w, 'registration_parameters_for', None)
        memory = getattr(w, '_registration_parameters_by_method', {})
        current_method = getattr(w, 'current_alignment_method', None)
        self._ecc_registration_method = (
            'both' if callable(current_method) and current_method() == 'both' else 'ecc')
        method = self._ecc_registration_method
        values = getter(method) if callable(getter) else desktop_registration_parameters(method, memory.get(method))
        specs = tuple(spec for spec in registration_parameter_specs(method)
                      if spec.key in ('iterations', 'epsilon'))
        self.ecc_registration_panel = AlgorithmParameterPanel()
        self.ecc_registration_panel.setProperty('controlId', 'ecc_registration_panel')
        self.ecc_registration_panel.set_parameters(specs, {spec.key: values[spec.key] for spec in specs})
        self._initial_ecc_fields = self.ecc_registration_panel.values()
        self.ecc_registration_disclosure = _disclosure(
            page_lay, trans.t(get_registration(method).label_key),
            'ecc_registration_disclosure', self.ecc_registration_panel)
        register_help_target(self.ecc_registration_disclosure, 'registration')
        register_help_target(self.ecc_registration_panel, 'registration')
        self._initial_openfocus = (getter('openfocus') if callable(getter)
                                   else desktop_registration_parameters('openfocus', memory.get('openfocus')))
        self.openfocus_registration_panel = AlgorithmParameterPanel()
        self.openfocus_registration_panel.setProperty("controlId", "openfocus_registration_panel")
        self.openfocus_registration_panel.set_parameters(
            registration_parameter_specs('openfocus'), self._initial_openfocus)
        reg_title = trans.t(get_registration('openfocus').label_key)
        if alignment_is_experimental('openfocus'):
            reg_title = f"{reg_title} ({trans.t('experimental_label')})"
        self.registration_options_disclosure = _disclosure(
            page_lay, reg_title,
            'registration_options_disclosure', self.openfocus_registration_panel)
        register_help_target(self.registration_options_disclosure, "registration")
        register_help_target(self.openfocus_registration_panel, "registration")
        self._initial_registration_fields = self.openfocus_registration_panel.values()
        self._sync_experimental_controls()
        self.chk_experimental_features.toggled.connect(self._sync_experimental_controls)

    def _sync_experimental_controls(self, *_args):
        enabled = self.chk_experimental_features.isChecked()
        self.registration_options_disclosure.setEnabled(enabled)
        self.openfocus_registration_panel.setEnabled(enabled)
        hint = '' if enabled else trans.t('experimental_locked_hint')
        self.registration_options_disclosure.setToolTip(hint)
        if not enabled and self.registration_options_disclosure.isChecked():
            self.registration_options_disclosure.setChecked(False)

    def _build_startup(self, page_lay):
        w = self.window_main
        other = _section(page_lay)
        self.chk_restore = QCheckBox(trans.t('action_restore_last_stack'))
        self.chk_restore.setChecked(bool(getattr(w, "restore_last_stack", False)))
        register_help_target(self.chk_restore, "adv_startup")
        other.addRow(self.chk_restore)
        self.chk_ask_scale = QCheckBox(trans.t('action_ask_load_scale'))
        self.chk_ask_scale.setChecked(bool(getattr(w, "ask_load_scale", True)))
        self.chk_ask_scale.setToolTip(trans.t("action_ask_load_scale_hint"))
        register_help_target(self.chk_ask_scale, "adv_startup")
        other.addRow(self.chk_ask_scale)
        self.lbl_load_scale = QLabel(
            f"{float(getattr(w, 'load_scale_default', 1.0)) * 100:g}%")
        register_help_target(self.lbl_load_scale, "adv_startup")
        other.addRow(trans.t("ds_title"), self.lbl_load_scale)
        self.lbl_load_scale._settings_filter_available = lambda: not self.chk_ask_scale.isChecked()
        self.chk_ask_scale.toggled.connect(
            lambda checked: other.setRowVisible(self.lbl_load_scale, not checked))
        other.setRowVisible(self.lbl_load_scale, not self.chk_ask_scale.isChecked())
        manager = getattr(w, 'update_manager', None)
        self.chk_auto_update = QCheckBox(trans.t('action_auto_download'))
        self.chk_auto_update.setChecked(bool(getattr(manager, 'auto_download', True)))
        register_help_target(self.chk_auto_update, "adv_startup")
        other.addRow(self.chk_auto_update)
        self.chk_auto_update.setToolTip(trans.t("action_auto_download_hint"))
        self.chk_include_beta = QCheckBox(trans.t('action_include_beta_with_hint'))
        self.chk_include_beta.setProperty("controlId", "chk_include_beta")
        self.chk_include_beta.setChecked(bool(getattr(manager, 'include_beta', False)))
        register_help_target(self.chk_include_beta, "adv_startup")
        other.addRow(self.chk_include_beta)

        undo = _section(page_lay, trans.t("retouch_title"))
        self.spin_retouch_undo_strokes = StepperSpinBox(
            minimum=1, maximum=RETOUCH_UNDO_MAX_STROKES,
            value=getattr(w, "retouch_undo_strokes", RETOUCH_UNDO_DEFAULT_STROKES))
        self.spin_retouch_undo_mib = StepperSpinBox(
            minimum=1, maximum=RETOUCH_UNDO_MAX_MIB,
            value=getattr(w, "retouch_undo_mib", RETOUCH_UNDO_DEFAULT_MIB))
        for key, spin in (("retouch_undo_strokes", self.spin_retouch_undo_strokes),
                          ("retouch_undo_mib", self.spin_retouch_undo_mib)):
            spin.setMaximumWidth(160)
            spin.setProperty("controlId", key)
            spin.setToolTip(trans.t("retouch_undo_settings_hint"))
            register_help_target(spin, "retouch_toolbar")
            undo.addRow(trans.t(key), spin)

    def _build_gallery(self, page_lay):
        from controllers.gallery_controller import load_danmaku_settings, read_cache_max_mb
        from core.gallery_cache import (
            GALLERY_CACHE_DIR_KEY,
            GALLERY_DOWNLOAD_DIR_KEY,
            default_gallery_cache_dir,
            default_gallery_download_dir,
        )
        from utils.settings_store import get_settings

        w = self.window_main
        gallery = getattr(w, "gallery_controller", None)
        store = get_settings()
        danmaku_cfg = (
            gallery.danmaku_settings()
            if gallery is not None
            else load_danmaku_settings(store)
        )

        # --- Danmaku Settings ---
        danmaku = _section(page_lay, trans.t("gallery_danmaku_settings"))
        self.chk_danmaku_enabled = QCheckBox(trans.t("gallery_danmaku_enable"))
        self.chk_danmaku_enabled.setProperty("controlId", "chk_danmaku_enabled")
        self.chk_danmaku_enabled.setChecked(bool(danmaku_cfg.enabled))
        danmaku.addRow(self.chk_danmaku_enabled)

        self.combo_danmaku_position = QComboBox()
        self.combo_danmaku_position.setProperty("controlId", "combo_danmaku_position")
        for pos_key in ("top", "middle", "bottom", "full"):
            self.combo_danmaku_position.addItem(trans.t(f"gallery_danmaku_pos_{pos_key}"), pos_key)
        pos_idx = self.combo_danmaku_position.findData(danmaku_cfg.position)
        self.combo_danmaku_position.setCurrentIndex(max(0, pos_idx))
        danmaku.addRow(trans.t("gallery_danmaku_position"), self.combo_danmaku_position)

        self.spin_danmaku_font_size = StepperSpinBox(
            minimum=12, maximum=32, step=1, decimals=0, value=int(danmaku_cfg.font_size)
        )
        self.spin_danmaku_font_size.setMaximumWidth(160)
        self.spin_danmaku_font_size.setProperty("controlId", "spin_danmaku_font_size")
        danmaku.addRow(trans.t("gallery_danmaku_font_size"), self.spin_danmaku_font_size)

        self.spin_danmaku_opacity = StepperSpinBox(
            minimum=10, maximum=100, step=5, decimals=0,
            value=int(round(float(danmaku_cfg.opacity) * 100)),
        )
        self.spin_danmaku_opacity.setMaximumWidth(160)
        self.spin_danmaku_opacity.setProperty("controlId", "spin_danmaku_opacity")
        danmaku.addRow(trans.t("gallery_danmaku_opacity"), self.spin_danmaku_opacity)

        self.combo_danmaku_density = QComboBox()
        self.combo_danmaku_density.setProperty("controlId", "combo_danmaku_density")
        for dens_key in ("low", "medium", "high"):
            self.combo_danmaku_density.addItem(trans.t(f"gallery_danmaku_density_{dens_key}"), dens_key)
        dens_idx = self.combo_danmaku_density.findData(danmaku_cfg.density)
        self.combo_danmaku_density.setCurrentIndex(max(0, dens_idx))
        danmaku.addRow(trans.t("gallery_danmaku_density"), self.combo_danmaku_density)

        self.combo_danmaku_translation = QComboBox()
        self.combo_danmaku_translation.setProperty("controlId", "combo_danmaku_translation")
        for mode_key, i18n_key in (
            ("auto", "gallery_danmaku_translate_auto"),
            ("original", "gallery_danmaku_translate_original"),
            ("same_language", "gallery_danmaku_translate_same_lang"),
        ):
            self.combo_danmaku_translation.addItem(trans.t(i18n_key), mode_key)
        trans_idx = self.combo_danmaku_translation.findData(
            getattr(danmaku_cfg, "translation_mode", "auto")
        )
        self.combo_danmaku_translation.setCurrentIndex(max(0, trans_idx))
        danmaku.addRow(trans.t("gallery_danmaku_translation"), self.combo_danmaku_translation)

        # --- Gallery Storage & Cache ---
        storage = _section(page_lay, trans.t("gallery_settings_storage_section"))

        dl_override = str(store.value(GALLERY_DOWNLOAD_DIR_KEY, "") or "").strip()
        dl_row = QWidget()
        dl_lay = QHBoxLayout(dl_row)
        dl_lay.setContentsMargins(0, 0, 0, 0)
        self.gallery_download_dir = QLineEdit(dl_override)
        self.gallery_download_dir.setProperty("controlId", "edit_gallery_download_dir")
        self.gallery_download_dir.setPlaceholderText(str(default_gallery_download_dir()))
        dl_lay.addWidget(self.gallery_download_dir, 1)
        self.btn_browse_gallery_download_dir = QPushButton(trans.t("advanced_storage_browse"))
        self.btn_browse_gallery_download_dir.setProperty("controlId", "btn_browse_gallery_download_dir")
        self.btn_browse_gallery_download_dir.clicked.connect(self._browse_gallery_download_dir)
        dl_lay.addWidget(self.btn_browse_gallery_download_dir)
        storage.addRow(trans.t("gallery_settings_download_dir"), dl_row)

        cache_override = str(store.value(GALLERY_CACHE_DIR_KEY, "") or "").strip()
        cache_row = QWidget()
        cache_lay = QHBoxLayout(cache_row)
        cache_lay.setContentsMargins(0, 0, 0, 0)
        self.gallery_cache_dir = QLineEdit(cache_override)
        self.gallery_cache_dir.setProperty("controlId", "edit_gallery_cache_dir")
        self.gallery_cache_dir.setPlaceholderText(str(default_gallery_cache_dir()))
        cache_lay.addWidget(self.gallery_cache_dir, 1)
        self.btn_browse_gallery_cache_dir = QPushButton(trans.t("advanced_storage_browse"))
        self.btn_browse_gallery_cache_dir.setProperty("controlId", "btn_browse_gallery_cache_dir")
        self.btn_browse_gallery_cache_dir.clicked.connect(self._browse_gallery_cache_dir)
        cache_lay.addWidget(self.btn_browse_gallery_cache_dir)
        storage.addRow(trans.t("gallery_settings_cache_dir"), cache_row)

        initial_limit_mb = (
            gallery.cache_max_mb()
            if gallery is not None
            else read_cache_max_mb(store)
        )
        self.spin_gallery_cache_limit = StepperSpinBox(
            minimum=10, maximum=2048, step=10, decimals=0, value=int(initial_limit_mb)
        )
        self.spin_gallery_cache_limit.setMaximumWidth(160)
        self.spin_gallery_cache_limit.setProperty("controlId", "spin_gallery_cache_limit")
        self.spin_gallery_cache_limit.valueChanged.connect(self._update_gallery_cache_usage_label)
        storage.addRow(trans.t("gallery_settings_cache_limit"), self.spin_gallery_cache_limit)

        usage_row = QWidget()
        usage_lay = QHBoxLayout(usage_row)
        usage_lay.setContentsMargins(0, 0, 0, 0)
        self.lbl_gallery_cache_usage = QLabel()
        self.lbl_gallery_cache_usage.setProperty("controlId", "lbl_gallery_cache_usage")
        self.lbl_gallery_cache_usage.setObjectName("mutedLabel")
        usage_lay.addWidget(self.lbl_gallery_cache_usage, 1)
        self.btn_clear_gallery_cache = QPushButton(trans.t("gallery_settings_clear_cache"))
        self.btn_clear_gallery_cache.setProperty("controlId", "btn_clear_gallery_cache")
        self.btn_clear_gallery_cache.clicked.connect(self._clear_gallery_cache)
        usage_lay.addWidget(self.btn_clear_gallery_cache)
        storage.addRow("", usage_row)
        self._update_gallery_cache_usage_label()

    def _build_developer_options(self, page_lay):
        self.dev_status_card = QFrame()
        self.dev_status_card.setToolTip(trans.t("dev_options_intro"))
        self.dev_status_card.setObjectName("devStatusCard")
        self.dev_status_card.setProperty("controlId", "dev_status_card")
        card_lay = QVBoxLayout(self.dev_status_card)
        card_lay.setContentsMargins(12, 10, 12, 10)
        card_lay.setSpacing(6)

        badge_row = QHBoxLayout()
        badge_row.setContentsMargins(0, 0, 0, 0)
        badge_row.setSpacing(8)
        self.lbl_dev_status_badge = QLabel()
        self.lbl_dev_status_badge.setObjectName("devStatusBadge")
        self.lbl_dev_status_badge.setProperty("controlId", "lbl_developer_status_badge")
        badge_row.addWidget(self.lbl_dev_status_badge, 0, Qt.AlignmentFlag.AlignLeft)
        badge_row.addStretch(1)
        card_lay.addLayout(badge_row)

        self.lbl_dev_status_detail = QLabel()
        self.lbl_dev_status_detail.setObjectName("devStatusDetail")
        self.lbl_dev_status_detail.setProperty("controlId", "lbl_developer_status_detail")
        self.lbl_dev_status_detail.setWordWrap(True)
        card_lay.addWidget(self.lbl_dev_status_detail)
        page_lay.addWidget(self.dev_status_card)

        key_form = _section(page_lay, trans.t("dev_key_section"))
        key_row = QWidget()
        key_lay = QHBoxLayout(key_row)
        key_lay.setContentsMargins(0, 0, 0, 0)
        key_lay.setSpacing(6)
        self.edit_dev_key = QLineEdit()
        self.edit_dev_key.setObjectName("edit_developer_key")
        self.edit_dev_key.setProperty("controlId", "edit_developer_key")
        self.edit_dev_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.edit_dev_key.setPlaceholderText(trans.t("dev_key_placeholder"))
        self.edit_dev_key.returnPressed.connect(self._start_dev_key_verify)
        key_lay.addWidget(self.edit_dev_key, 1)

        self.btn_dev_key_toggle = QPushButton(trans.t("dev_key_show"))
        self.btn_dev_key_toggle.setObjectName("btn_developer_key_toggle")
        self.btn_dev_key_toggle.setProperty("controlId", "btn_developer_key_toggle")
        self.btn_dev_key_toggle.setCheckable(True)
        self.btn_dev_key_toggle.toggled.connect(self._toggle_dev_key_visibility)
        key_lay.addWidget(self.btn_dev_key_toggle)
        key_form.addRow(trans.t("dev_key_label"), key_row)

        actions = QWidget()
        actions_lay = QHBoxLayout(actions)
        actions_lay.setContentsMargins(0, 0, 0, 0)
        actions_lay.setSpacing(8)
        self.btn_dev_verify = QPushButton(trans.t("dev_key_verify_btn"))
        self.btn_dev_verify.setObjectName("primaryButton")
        self.btn_dev_verify.setProperty("controlId", "btn_developer_verify")
        self.btn_dev_verify.clicked.connect(self._start_dev_key_verify)
        actions_lay.addWidget(self.btn_dev_verify)

        self.btn_dev_lock = QPushButton(trans.t("dev_key_lock_btn"))
        self.btn_dev_lock.setObjectName("btn_developer_lock")
        self.btn_dev_lock.setProperty("controlId", "btn_developer_lock")
        self.btn_dev_lock.clicked.connect(self._lock_and_clear_dev_key)
        actions_lay.addWidget(self.btn_dev_lock)
        actions_lay.addStretch(1)
        key_form.addRow('', actions)

        self.lbl_dev_feedback = QLabel()
        self.lbl_dev_feedback.setObjectName("lbl_developer_feedback")
        self.lbl_dev_feedback.setProperty("controlId", "lbl_developer_feedback")
        self.lbl_dev_feedback.setWordWrap(True)
        self.lbl_dev_feedback.setTextFormat(Qt.TextFormat.PlainText)
        self.lbl_dev_feedback.setProperty('settingsFilterLiveStatus', True)
        self.lbl_dev_feedback.hide()
        page_lay.addWidget(self.lbl_dev_feedback)

        features = _section(page_lay, trans.t("dev_features_section"))
        self.chk_dev_community = QCheckBox(trans.t("dev_feature_community"))
        self.chk_dev_community.setObjectName("chk_developer_community")
        self.chk_dev_community.setProperty("controlId", "chk_developer_community")
        self.chk_dev_community.setToolTip(trans.t("dev_feature_community_hint"))
        self.chk_dev_community.toggled.connect(self._on_dev_community_toggled)
        features.addRow(self.chk_dev_community)

        self._refresh_developer_ui(sync_checkbox=True)

    def _current_theme_palette(self) -> dict[str, str]:
        from ui import styles
        from utils.design_tokens import palette
        theme = getattr(self.window_main, "ui_theme", None) or styles.CURRENT_THEME or "light"
        return palette(str(theme))

    def _toggle_dev_key_visibility(self, visible: bool) -> None:
        self.edit_dev_key.setEchoMode(
            QLineEdit.EchoMode.Normal if visible else QLineEdit.EchoMode.Password
        )
        self.btn_dev_key_toggle.setText(trans.t("dev_key_hide") if visible else trans.t("dev_key_show"))

    def _set_dev_feedback(self, text: str, *, tone: str = "muted") -> None:
        if not text:
            self.lbl_dev_feedback.clear()
            self.lbl_dev_feedback.hide()
            return
        p = self._current_theme_palette()
        color_map = {
            "success": p["success"],
            "danger": p["danger"],
            "muted": p["textMuted"],
        }
        color = color_map.get(tone, p["textMuted"])
        self.lbl_dev_feedback.setStyleSheet(f"color: {color};")
        self.lbl_dev_feedback.setText(text)
        self.lbl_dev_feedback.show()

    def _is_gallery_tab_visible(self) -> bool:
        return (
            self._gallery_scroll_page is not None
            and self.tabs.indexOf(self._gallery_scroll_page) >= 0
        )

    def _sync_gallery_tab_visibility(self, visible: bool) -> None:
        if self._gallery_scroll_page is None:
            return
        current_widget = self.tabs.currentWidget()
        existing_idx = self.tabs.indexOf(self._gallery_scroll_page)
        if visible:
            if existing_idx < 0:
                dev_idx = (
                    self.tabs.indexOf(self._developer_scroll_page)
                    if self._developer_scroll_page is not None
                    else self.tabs.count()
                )
                insert_idx = dev_idx if dev_idx >= 0 else self.tabs.count()
                self._gallery_tab_index = self.tabs.insertTab(
                    insert_idx, self._gallery_scroll_page, trans.t("gallery_settings_tab")
                )
                if current_widget is not None and self.tabs.indexOf(current_widget) >= 0:
                    self.tabs.setCurrentWidget(current_widget)
            else:
                self._gallery_tab_index = existing_idx
        else:
            if existing_idx >= 0:
                self.tabs.removeTab(existing_idx)
                self._gallery_scroll_page.setParent(self)
                self._gallery_scroll_page.hide()
                if current_widget is not None and self.tabs.indexOf(current_widget) >= 0:
                    self.tabs.setCurrentWidget(current_widget)
            self._gallery_tab_index = None
        self._refresh_active_filter()

    def _refresh_developer_ui(self, *, sync_checkbox: bool = False) -> None:
        from core.developer_options import (
            FEATURE_COMMUNITY,
            is_community_enabled,
            load_developer_grant,
        )

        grant = load_developer_grant()
        unlocked = grant is not None and grant.is_active()
        has_community = grant is not None and grant.has_feature(FEATURE_COMMUNITY)
        p = self._current_theme_palette()

        self.dev_status_card.setStyleSheet(
            f"QFrame#devStatusCard {{ background-color: {p['surfaceSunken']}; "
            f"border: 1px solid {p['border']}; border-radius: 8px; }}"
        )
        if unlocked:
            self.lbl_dev_status_badge.setText(trans.t("dev_status_unlocked"))
            self.lbl_dev_status_badge.setStyleSheet(
                f"QLabel#devStatusBadge {{ background-color: {p['successSoft']}; "
                f"color: {p['success']}; border: 1px solid {p['success']}; "
                f"border-radius: 6px; padding: 2px 10px; font-weight: 600; }}"
            )
            prefix = grant.key_prefix or "—"
            label = grant.label or "Developer"
            features_str = ", ".join(grant.features)
            if grant.expires_at:
                detail = trans.t("dev_status_unlocked_expires").format(
                    prefix=prefix,
                    label=label,
                    features=features_str,
                    expires=grant.expires_at,
                )
            else:
                detail = trans.t("dev_status_unlocked_detail").format(
                    prefix=prefix,
                    label=label,
                    features=features_str,
                )
            self.lbl_dev_status_detail.setText(detail)
            self.lbl_dev_status_detail.setStyleSheet(f"color: {p['text']};")
        else:
            self.lbl_dev_status_badge.setText(trans.t("dev_status_locked"))
            self.lbl_dev_status_badge.setStyleSheet(
                f"QLabel#devStatusBadge {{ background-color: {p['surfaceHover']}; "
                f"color: {p['textMuted']}; border: 1px solid {p['borderStrong']}; "
                f"border-radius: 6px; padding: 2px 10px; font-weight: 600; }}"
            )
            self.lbl_dev_status_detail.setText(trans.t("dev_status_locked_detail"))
            self.lbl_dev_status_detail.setStyleSheet(f"color: {p['textMuted']};")

        self.btn_dev_verify.setEnabled(not self._dev_verifying)
        self.edit_dev_key.setEnabled(not self._dev_verifying)
        self.btn_dev_key_toggle.setEnabled(not self._dev_verifying)
        self.btn_dev_lock.setEnabled(unlocked and not self._dev_verifying)
        self.chk_dev_community.setEnabled(has_community and not self._dev_verifying)
        self.chk_dev_community.setToolTip(
            "" if has_community else trans.t("dev_feature_requires_unlock")
        )
        if sync_checkbox:
            self.chk_dev_community.blockSignals(True)
            self.chk_dev_community.setChecked(bool(has_community and is_community_enabled()))
            self.chk_dev_community.blockSignals(False)
        elif not has_community and self.chk_dev_community.isChecked():
            self.chk_dev_community.blockSignals(True)
            self.chk_dev_community.setChecked(False)
            self.chk_dev_community.blockSignals(False)

        self._sync_gallery_tab_visibility(has_community and self.chk_dev_community.isChecked())

    def _on_dev_community_toggled(self, checked: bool) -> None:
        from core.developer_options import FEATURE_COMMUNITY, has_developer_grant

        allowed = bool(checked) and has_developer_grant(FEATURE_COMMUNITY)
        self._sync_gallery_tab_visibility(allowed)
        self._fit_page()

    def _start_dev_key_verify(self) -> None:
        if self._dev_verifying:
            return
        raw_key = self.edit_dev_key.text().strip()
        if not raw_key:
            self._set_dev_feedback(trans.t("dev_key_err_empty"), tone="danger")
            self.edit_dev_key.setFocus()
            self._fit_page()
            return

        self._dev_verify_seq += 1
        seq = self._dev_verify_seq
        self._dev_verifying = True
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
                result = _dev_opts.DeveloperKeyVerificationResult(
                    ok=False,
                    valid=False,
                    status="unreachable",
                    error_code="network_error",
                    network_error=True,
                )
            try:
                self._dev_key_verify_finished.emit(seq, (raw_key, result))
            except RuntimeError:
                pass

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
            if status_name == "expired" or "expired" in err_code:
                msg = trans.t("dev_key_err_expired")
            elif status_name == "rate_limited" or err_code == "rate_limited":
                msg = trans.t("dev_key_err_rate_limited")
            elif status_name == "unreachable" or getattr(result, "network_error", False):
                msg = trans.t("dev_key_err_network")
            else:
                msg = trans.t("dev_key_err_invalid")
            self._set_dev_feedback(msg, tone="danger")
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
        if hasattr(self, "_initial_fields") and isinstance(self._initial_fields, dict):
            self._initial_fields["dev_community_enabled"] = False
        apply_community = getattr(self.window_main, "apply_community_feature_state", None)
        if callable(apply_community):
            apply_community(start_remote=False)
        self._fit_page()

    def _browse_gallery_download_dir(self):
        start_dir = self.gallery_download_dir.text().strip() or self.gallery_download_dir.placeholderText()
        path = FileDialog.getExistingDirectory(self, trans.t("gallery_settings_download_dir"), start_dir)
        if path:
            self.gallery_download_dir.setText(path)

    def _browse_gallery_cache_dir(self):
        start_dir = self.gallery_cache_dir.text().strip() or self.gallery_cache_dir.placeholderText()
        path = FileDialog.getExistingDirectory(self, trans.t("gallery_settings_cache_dir"), start_dir)
        if path:
            self.gallery_cache_dir.setText(path)

    def _update_gallery_cache_usage_label(self, *_args):
        used_mb = (
            f"{self._gallery_cache_usage_bytes / (1024 * 1024):.1f}"
            if self._gallery_cache_usage_bytes is not None
            else "..."
        )
        limit_mb = int(self.spin_gallery_cache_limit.value())
        self.lbl_gallery_cache_usage.setText(
            trans.t("gallery_settings_cache_usage").format(used_mb=used_mb, limit_mb=limit_mb)
        )

    def _refresh_gallery_cache_usage(self, *_args):
        self._gallery_cache_scan_seq += 1
        seq = self._gallery_cache_scan_seq
        gallery = getattr(self.window_main, "gallery_controller", None)

        def _scan():
            used_bytes = 0
            if gallery is not None:
                try:
                    used_bytes = int(gallery.cache_usage_bytes() or 0)
                except Exception:
                    used_bytes = 0
            else:
                from core.gallery_cache import GalleryDiskCache
                from utils.settings_store import get_settings
                try:
                    used_bytes = int(GalleryDiskCache(settings=get_settings()).usage_bytes() or 0)
                except Exception:
                    used_bytes = 0
            try:
                self._gallery_cache_usage_ready.emit(seq, used_bytes)
            except RuntimeError:
                pass

        threading.Thread(target=_scan, daemon=True).start()

    def _on_gallery_cache_usage_ready(self, seq: int, used_bytes: int) -> None:
        if seq != self._gallery_cache_scan_seq:
            return
        self._gallery_cache_usage_bytes = max(0, int(used_bytes))
        self._gallery_cache_scanned = True
        self._update_gallery_cache_usage_label()

    def _clear_gallery_cache(self):
        self.btn_clear_gallery_cache.setEnabled(False)
        self._gallery_cache_scan_seq += 1
        seq = self._gallery_cache_scan_seq
        gallery = getattr(self.window_main, "gallery_controller", None)

        def _clear():
            removed_files, freed_bytes = 0, 0
            try:
                if gallery is not None:
                    removed_files, freed_bytes = gallery.clear_disk_cache()
                else:
                    from core.gallery_cache import GalleryDiskCache
                    from utils.settings_store import get_settings
                    removed_files, freed_bytes = GalleryDiskCache(settings=get_settings()).clear()
            except Exception:
                removed_files, freed_bytes = 0, 0
            try:
                self._gallery_cache_cleared.emit(seq, int(removed_files), int(freed_bytes))
            except RuntimeError:
                pass

        threading.Thread(target=_clear, daemon=True).start()

    def _on_gallery_cache_cleared(self, seq: int, removed_files: int, freed_bytes: int) -> None:
        self.btn_clear_gallery_cache.setEnabled(True)
        if seq != self._gallery_cache_scan_seq:
            return
        self._gallery_cache_usage_bytes = 0
        self._gallery_cache_scanned = True
        self._update_gallery_cache_usage_label()
        self.status.setText(
            trans.t("gallery_settings_cache_cleared").format(
                files=removed_files,
                size_mb=freed_bytes / (1024 * 1024),
            )
        )
        self.status.show()

    def _browse_storage_directory(self):
        path = FileDialog.getExistingDirectory(
            self, trans.t("advanced_storage_browse"), self.storage_directory.text())
        if path:
            self.storage_directory.setText(path)

    def _browse_dng_converter(self):
        import os
        current = self.raw_dng_converter_path.text().strip()
        start_dir = os.path.dirname(current) if current else ""
        flt = "Executable (*.exe);;All Files (*)" if os.name == "nt" else "All Files (*)"
        chosen, _ = FileDialog.getOpenFileName(
            self, trans.t("raw_develop_dng_browse_title"), start_dir, flt)
        if chosen:
            self.raw_dng_converter_path.setText(chosen)

    def _detect_dng_converter(self):
        from core.raw_develop import detect_external_dng_converter
        detected = detect_external_dng_converter()
        if detected:
            self.raw_dng_converter_path.setText(detected)
            self.status.setText(trans.t("raw_develop_dng_detected").format(path=detected))
            self.status.show()
        else:
            self.status.setText(trans.t("raw_develop_dng_not_found"))
            self.status.show()

    def _open_raw_develop_dialog(self):
        from core.raw_develop import load_raw_develop_settings
        from dialogs.raw_develop import RawDevelopDialog
        current = load_raw_develop_settings()
        current.external_dng_converter_path = self.raw_dng_converter_path.text().strip()
        theme = getattr(self.window_main, "ui_theme", None)
        dialog = RawDevelopDialog(
            self.window_main,
            initial_settings=current,
            theme=theme,
        )
        if dialog.exec() == QDialog.DialogCode.Accepted and dialog.applied_settings is not None:
            self.raw_dng_converter_path.setText(dialog.applied_settings.external_dng_converter_path)
            self._initial_fields['raw_dng_converter_path'] = dialog.applied_settings.external_dng_converter_path

    def _sync_overlap_limit(self, block: float) -> None:
        """Keep the dialog's overlap cap in step with the chosen tile size.

        The cap is what the fusion tiler itself applies (`block // 2`), but
        never above the registry-wide maximum, so a stored overlap is only
        reduced when the tiler would reduce it too.
        """
        self.spin_overlap.setMaximum(
            min(TILE_OVERLAP_MAX, max(0, int(block)) // 2))

    def _insert_template_token(self, token: str) -> None:
        """Insert a template token at the cursor position with a clean separator."""
        current = self.output_template.text()
        pos = self.output_template.cursorPosition()
        before = current[:pos]
        after = current[pos:]
        insert_text = token
        if before and not before.endswith(("_", "-", " ", "/")):
            insert_text = "_" + insert_text
        if after and not after.startswith(("_", "-", " ", "/")):
            insert_text = insert_text + "_"
        updated = before + insert_text + after
        self.output_template.setText(updated)
        self.output_template.setCursorPosition(len(before + insert_text))
        self.output_template.setFocus()

    def _update_output_prefix_preview(self):
        prefix = self.output_prefix.text()
        if not valid_output_prefix(prefix):
            self.output_prefix_preview.setText(trans.t("output_prefix_hint"))
            return
        template = self.output_template.text().strip() if hasattr(self, "output_template") else ""
        if template:
            from core.filename_template import example_template_context, format_output_filename
            rendered = format_output_filename(template, example_template_context())
            self.output_prefix_preview.setText(prefix_output_name(prefix, f"{rendered}.png"))
        else:
            self.output_prefix_preview.setText(prefix_output_name(
                prefix, "OpenFocus_20261015_120000_Method_Align.png"))

    def _show_error(self, message, field):
        self.settings_search.clear()
        for panel, disclosure in ((self.manual_tile_panel, self.manual_tile_disclosure),
                                  (self.sensor_cleanup, self.sensor_cleanup_disclosure),
                                  (self.ecc_registration_panel, self.ecc_registration_disclosure),
                                  (self.openfocus_registration_panel, self.registration_options_disclosure)):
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
        return {
            'experimental_features': self.chk_experimental_features.isChecked(),
            'legacy_features': self.chk_legacy_features.isChecked(),
            'auto_error_reports': self.chk_auto_error_reports.isChecked(),
            'tile_enabled': self.chk_tile.isChecked(),
            'resource_preference': self.combo_resources.currentData(),
            'reg_downscale_width': int(self.spin_reg_width.value()),
            'output_name_prefix': self.output_prefix.text(),
            'strip_exif_on_export': self.chk_strip_exif_on_export.isChecked(),
            'export_copy_path': self.combo_export_copy_path.currentData(),
            'enable_ui_icc_preview': self.chk_ui_icc_preview.isChecked(),
            'output_filename_template': self.output_template.text().strip(),
            'render_complete_sound': self.chk_render_complete_sound.isChecked(),
            'restore_last_stack': self.chk_restore.isChecked(),
            'ask_load_scale': self.chk_ask_scale.isChecked(),
            'retouch_undo_strokes': int(self.spin_retouch_undo_strokes.value()),
            'retouch_undo_mib': int(self.spin_retouch_undo_mib.value()),
            'defect_mask_path': self.sensor_cleanup.path.text().strip(),
            'sensor_denoise': self.sensor_cleanup.denoise.isChecked(),
            'storage_directory': self.storage_directory.text().strip(),
            'auto_download': self.chk_auto_update.isChecked(),
            'include_beta': self.chk_include_beta.isChecked(),
            'share_usage': self.chk_usage.isChecked(),
            'danmaku_enabled': self.chk_danmaku_enabled.isChecked(),
            'danmaku_position': self.combo_danmaku_position.currentData(),
            'danmaku_font_size': int(self.spin_danmaku_font_size.value()),
            'danmaku_opacity_pct': int(self.spin_danmaku_opacity.value()),
            'danmaku_density': self.combo_danmaku_density.currentData(),
            'danmaku_translation_mode': self.combo_danmaku_translation.currentData(),
            'gallery_download_dir': self.gallery_download_dir.text().strip(),
            'gallery_cache_dir': self.gallery_cache_dir.text().strip(),
            'gallery_cache_max_mb': int(self.spin_gallery_cache_limit.value()),
            'dev_community_enabled': self.chk_dev_community.isChecked(),
            'raw_dng_converter_path': self.raw_dng_converter_path.text().strip(),
        }

    def _apply(self):
        if self._profile_request is not None:
            return
        w = self.window_main
        spins = [editor for key, (editor, _) in self._tile_fields.items()
                 if editor.isEnabled() or key in self._profile_tile_fields]
        spins.extend([self.spin_reg_width, self.spin_retouch_undo_strokes, self.spin_retouch_undo_mib])
        spins.extend(self.ecc_registration_panel.editors.values())
        if self._is_gallery_tab_visible():
            spins.extend([
                self.spin_danmaku_font_size,
                self.spin_danmaku_opacity,
                self.spin_gallery_cache_limit,
            ])
        if self.chk_experimental_features.isChecked():
            spins.extend(editor for editor in self.openfocus_registration_panel.editors.values()
                         if isinstance(editor, StepperSpinBox))
        for spin in spins:
            if not spin.lineEdit().hasAcceptableInput():
                self._show_error(trans.t('msg_error'), spin.lineEdit())
                spin.lineEdit().selectAll()
                return
            spin.interpretText()
        if not valid_output_prefix(self.output_prefix.text()):
            self._show_error(trans.t('output_prefix_hint'), self.output_prefix)
            return
        sensor_error = self.sensor_cleanup.validate(w)
        if sensor_error:
            self._show_error(sensor_error, self.sensor_cleanup.path)
            return
        raw_dng_text = self.raw_dng_converter_path.text().strip()
        if raw_dng_text:
            from core.raw_develop import validate_dng_converter_path
            dng_ok, _dng_info = validate_dng_converter_path(raw_dng_text)
            if not dng_ok:
                self._show_error(trans.t("raw_develop_dng_invalid"), self.raw_dng_converter_path)
                return
        draft = {key: value for key, value in self._field_values().items()
                 if value != self._initial_fields[key]}
        for key, (editor, initial) in self._tile_fields.items():
            if (editor.isEnabled() or key in self._profile_tile_fields) and editor.value() != initial:
                draft[key] = int(editor.value())
        if self.chk_experimental_features.isChecked():
            try:
                openfocus_values = self.openfocus_registration_panel.values()
            except (TypeError, ValueError) as exc:
                self._show_error(str(exc), self.openfocus_registration_panel)
                return
            reg_edits = {key: value for key, value in openfocus_values.items()
                         if value != self._initial_registration_fields[key]}
            if reg_edits:
                draft['_registration_parameters_by_method'] = {
                    **getattr(w, '_registration_parameters_by_method', {}),
                    'openfocus': {**self._initial_openfocus, **reg_edits}}
        try:
            ecc_values = self.ecc_registration_panel.values()
        except (TypeError, ValueError) as exc:
            self._show_error(str(exc), self.ecc_registration_panel)
            return
        ecc_edits = {key: value for key, value in ecc_values.items()
                     if value != self._initial_ecc_fields[key]}
        if ecc_edits:
            memory = draft.setdefault('_registration_parameters_by_method',
                                      dict(getattr(w, '_registration_parameters_by_method', {})))
            for target_method in ('ecc', 'both'):
                memory[target_method] = desktop_registration_parameters(
                    target_method, {**memory.get(target_method, {}), **ecc_edits})
        if not draft and not self._reports_choice_touched:
            self.accept()
            return
        auto_download = draft.pop('auto_download', None)
        include_beta = draft.pop('include_beta', None)
        share_usage = draft.pop('share_usage', None)
        dev_community_enabled = draft.pop('dev_community_enabled', None)
        danmaku_keys = (
            'danmaku_enabled', 'danmaku_position', 'danmaku_font_size',
            'danmaku_opacity_pct', 'danmaku_density', 'danmaku_translation_mode',
        )
        danmaku_changed = any(k in draft for k in danmaku_keys)
        for k in danmaku_keys:
            draft.pop(k, None)
        gallery_download_dir = draft.pop('gallery_download_dir', None)
        gallery_cache_dir = draft.pop('gallery_cache_dir', None)
        gallery_cache_max_mb = draft.pop('gallery_cache_max_mb', None)
        raw_dng_converter_path = draft.pop('raw_dng_converter_path', None)
        gallery_storage_changed = (
            gallery_download_dir is not None
            or gallery_cache_dir is not None
            or gallery_cache_max_mb is not None
        )
        missing = object()
        previous = {key: getattr(w, key, missing) for key in draft}
        manager = getattr(w, "update_manager", None)
        previous_auto = manager.auto_download if manager is not None else None
        previous_beta = getattr(manager, "include_beta", False)
        previous_storage = getattr(w, "storage_directory", "") or ""
        if 'storage_directory' in draft:
            try:
                configure_storage_directory(draft["storage_directory"])
            except OSError as exc:
                self._show_error(trans.t('advanced_storage_invalid').format(error=str(exc)),
                                 self.storage_directory)
                return
        from utils.settings_store import get_settings, REPORTS_CHOICE_KEY
        settings = get_settings() if self._reports_choice_touched else None
        previous_choice = (settings.value(REPORTS_CHOICE_KEY)
                           if settings is not None and settings.contains(REPORTS_CHOICE_KEY)
                           else None)
        enabling_reports = False
        if settings is not None and self.chk_auto_error_reports.isChecked():
            from utils.settings_store import automatic_reports_allowed
            enabling_reports = (not self._initial_fields['auto_error_reports'] or
                                not automatic_reports_allowed(settings))
        if enabling_reports:
            try:
                from utils.app_paths import user_data_dir
                from utils.report_client import ReportClient
                ReportClient(user_data_dir() / 'reports').enable_automatic()
            except Exception:
                if 'storage_directory' in draft:
                    restore_storage_directory(previous_storage)
                self._show_error(trans.t('report_cleanup_failed'), self.chk_auto_error_reports)
                return
        try:
            if manager is not None and auto_download is not None:
                manager.set_auto_download(auto_download)
                if manager.auto_download != auto_download:
                    raise RuntimeError(trans.t('action_auto_download'))
            if manager is not None and include_beta is not None:
                manager.set_include_beta(include_beta)
                if manager.include_beta != include_beta:
                    raise RuntimeError(trans.t('action_include_beta'))
            if settings is not None:
                settings.setValue(REPORTS_CHOICE_KEY, 'chosen')
            for key, value in draft.items():
                setattr(w, key, value)
            if "enable_ui_icc_preview" in draft:
                setter = getattr(w, "set_ui_icc_preview", None)
                if callable(setter):
                    setter(draft["enable_ui_icc_preview"])
            if "_registration_parameters_by_method" in draft:
                refresh = getattr(w, "refresh_registration_parameters", None)
                if callable(refresh):
                    refresh()
            if hasattr(w, "persist_settings"):
                w.persist_settings()
            if settings is not None:
                settings.sync()
                from PyQt6.QtCore import QSettings
                if settings.status() != QSettings.Status.NoError:
                    raise OSError('Could not write OpenFocus settings')
        except Exception as exc:
            if enabling_reports:
                from utils.report_client import revoke_automatic
                revoke_automatic(user_data_dir() / 'reports')
            if settings is not None:
                if previous_choice is None:
                    settings.remove(REPORTS_CHOICE_KEY)
                else:
                    settings.setValue(REPORTS_CHOICE_KEY, previous_choice)
            if 'storage_directory' in draft:
                restore_storage_directory(previous_storage)
            for key, value in previous.items():
                if value is missing:
                    if hasattr(w, key):
                        delattr(w, key)
                else:
                    setattr(w, key, value)
            if "_registration_parameters_by_method" in draft:
                refresh = getattr(w, "refresh_registration_parameters", None)
                if callable(refresh):
                    refresh()
            try:
                if manager is not None and manager.auto_download != previous_auto:
                    manager.set_auto_download(previous_auto)
                if manager is not None and getattr(manager, "include_beta", False) != previous_beta:
                    manager.set_include_beta(previous_beta)
                if hasattr(w, "persist_settings"):
                    w.persist_settings()
            except Exception:
                pass
            self.status.setText(str(exc))
            self.status.show()
            self._fit_page()
            return
        apply_experimental = getattr(w, "apply_experimental_features", None)
        if 'experimental_features' in draft and callable(apply_experimental):
            turned_off = self._initial_fields['experimental_features'] and not draft['experimental_features']
            apply_experimental(fallback_to_stable=turned_off)
        apply_legacy = getattr(w, "apply_legacy_features", None)
        if 'legacy_features' in draft and callable(apply_legacy):
            legacy_turned_off = self._initial_fields['legacy_features'] and not draft['legacy_features']
            apply_legacy(fallback_to_modern=legacy_turned_off)
        if draft.get('auto_error_reports') is False:
            from ui.report_retry import discard_automatic_reports
            discard_automatic_reports()
        analytics = getattr(w, "usage_analytics", None)
        if analytics is not None and share_usage is not None:
            analytics.set_enabled(share_usage)
        if dev_community_enabled is not None:
            from core.developer_options import FEATURE_COMMUNITY, set_developer_feature_enabled
            set_developer_feature_enabled(FEATURE_COMMUNITY, bool(dev_community_enabled))
            apply_community = getattr(w, "apply_community_feature_state", None)
            if callable(apply_community):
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
            if gallery is not None:
                gallery.apply_danmaku_settings(new_danmaku, persist=True)
            else:
                persist_danmaku_settings(new_danmaku)
        if raw_dng_converter_path is not None:
            from core.raw_develop import load_raw_develop_settings, save_raw_develop_settings
            updated_raw = load_raw_develop_settings()
            updated_raw.external_dng_converter_path = raw_dng_converter_path
            saved_raw = save_raw_develop_settings(updated_raw)
            w.raw_develop_settings = saved_raw
        if gallery_storage_changed:
            if gallery is not None:
                gallery.apply_storage_settings(
                    download_dir=gallery_download_dir,
                    cache_dir=gallery_cache_dir,
                    cache_max_mb=gallery_cache_max_mb,
                )
            else:
                from controllers.gallery_controller import persist_gallery_storage_settings
                persist_gallery_storage_settings(
                    download_dir=gallery_download_dir,
                    cache_dir=gallery_cache_dir,
                    cache_max_mb=gallery_cache_max_mb,
                )
        from utils.logging_setup import log_action
        log_action("settings.applied", changed=sorted(
            key for key in draft if previous[key] != draft[key]),
            usage_enabled=self.chk_usage.isChecked())
        processing = set(draft) - {'experimental_features', 'legacy_features', 'auto_error_reports', 'restore_last_stack',
                                   'ask_load_scale', 'output_name_prefix', 'output_filename_template',
                                   'render_complete_sound', 'storage_directory', 'export_copy_path',
                                   'retouch_undo_strokes', 'retouch_undo_mib'}
        if any(previous[key] != draft[key] for key in processing):
            mark_dirty = getattr(w, "_mark_project_dirty", None)
            if mark_dirty is not None:
                mark_dirty()
        self.accept()
