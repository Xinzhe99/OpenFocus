"""Edit render settings in a draft owned by the dialog."""
from PyQt6.QtCore import QEvent, QSignalBlocker, QTimer, Qt
from PyQt6.QtWidgets import QCheckBox, QDialog, QFrame, QLabel, QScrollArea, QSizePolicy, QSlider, QSpinBox, QWidget

from locales import trans
from ui._qt_builders import button_bar, make_button, make_group, make_hbox, make_vbox
from ui.context_help import register_help_target
from ui.sensor_cleanup import SensorCleanupControls
from utils import resource_path
from utils.design_tokens import SPACE, palette
from utils.output_sharpen import DEFAULT_SHARPEN_STRENGTH, MAX_SHARPEN_STRENGTH
from utils.ui_utils import size_dialog_to_content


class _OptionLabel(QLabel):
    def __init__(self, option):
        super().__init__()
        self._option = option
        self.setWordWrap(True)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.setBuddy(option)
        self.setEnabled(option.isEnabled())
        option.installEventFilter(self)
        self.setToolTip(option.toolTip())

    def eventFilter(self, watched, event):  # noqa: N802 (Qt casing)
        if watched is self._option:
            if event.type() == QEvent.Type.EnabledChange:
                self.setEnabled(watched.isEnabled())
            elif event.type() == QEvent.Type.ToolTipChange:
                self.setToolTip(watched.toolTip())
        return super().eventFilter(watched, event)

    def mouseReleaseEvent(self, event):  # noqa: N802 (Qt casing)
        if event.button() == Qt.MouseButton.LeftButton and self._option.isEnabled():
            self._option.click()
        super().mouseReleaseEvent(event)


class RenderSettingsDialog(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.setProperty("controlId", "render_settings_dialog")
        self._window = window
        sections = (
            ("render_section_workflow", "reverse_order", "auto_defect_repair"),
            ("render_section_brightness", "exposure_match", "exposure_match_rgb", "base_correct"),
            ("render_section_output", "sharpen_output"),
            ("sensor_section",),
        )
        self._sections = []
        self._options = {name: QCheckBox() for _, *names in sections for name in names}
        self._labels = {}
        self._workspace_options = {getattr(window, f"chk_{name}"): opt for name, opt in self._options.items()}
        components = getattr(window, "right_panel_components", None)
        self._settings_button = getattr(window, "btn_render_settings", None) or getattr(components, "btn_render_settings", None)
        self._sharpen = self._options["sharpen_output"]
        self._exposure_match = self._options["exposure_match"]
        self._exposure_rgb = self._options["exposure_match_rgb"]

        root = make_vbox(self)
        scroll = QScrollArea(widgetResizable=True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        page = QWidget()
        options_layout = make_vbox(page, margins=(0, 0, SPACE['sm'], 0), spacing=SPACE['md'])
        options_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        for title_key, *names in sections:
            group, group_layout = make_group("", spacing=SPACE['sm'])
            self._sections.append((group, title_key))
            options_layout.addWidget(group)
            for name in names:
                option = self._options[name]
                option.setProperty("controlId", f"render_settings_{name}")
                row = make_hbox(spacing=SPACE['sm'])
                label = _OptionLabel(option)
                self._labels[name] = label
                for target in (option, label):
                    register_help_target(target, f"opt_{name}")
                row.addWidget(option, 0, Qt.AlignmentFlag.AlignTop)
                row.addWidget(label, 1)
                if option is self._exposure_rgb:
                    self._exposure_rgb_row = QWidget()
                    row.setContentsMargins(0, 0, 0, 0)
                    row.insertSpacing(0, SPACE['lg'])
                    self._exposure_rgb_row.setLayout(row)
                    group_layout.addWidget(self._exposure_rgb_row)
                else:
                    group_layout.addLayout(row)
            if names and names[0] == "sharpen_output":
                sharpen_box = self._make_sharpen_controls()
                register_help_target(sharpen_box, "opt_sharpen_output")
                group_layout.addWidget(sharpen_box)
            elif title_key == "sensor_section":
                self.sensor_cleanup = SensorCleanupControls(
                    getattr(window, "defect_mask_path", ""), getattr(window, "sensor_denoise", False))
                group_layout.addWidget(self.sensor_cleanup)
        scroll.setWidget(page)
        self._scroll = scroll
        root.addWidget(scroll, 1)

        self._footer, (self._cancel_button, self.btn_apply) = button_bar((
            ("", self.reject, {"object_name": "secondaryButton", "control_id": "render_settings_cancel", "auto_default": False}),
            ("", self.accept, {"object_name": "primaryButton", "control_id": "render_settings_apply"}),
        ))
        self.btn_apply.setDefault(True)
        root.addLayout(self._footer)

        for source in self._workspace_options:
            source.installEventFilter(self)
        if self._settings_button is not None:
            self._settings_button.installEventFilter(self)
            self.btn_apply.setEnabled(self._settings_button.isEnabled())
            self.sensor_cleanup.setEnabled(self._settings_button.isEnabled())
        self._exposure_match.toggled.connect(self.sync_exposure_options)
        self._load_draft()
        self.retranslate()
        self._fit()

    def _make_sharpen_controls(self):
        self._sharpen_controls = QWidget()
        layout = make_vbox(self._sharpen_controls, margins=(SPACE['xl'], 0, 0, 0), spacing=SPACE['xs'])
        self._strength_label = QLabel(wordWrap=True)
        layout.addWidget(self._strength_label)
        row = make_hbox()
        layout.addLayout(row)
        self._strength_slider = QSlider(Qt.Orientation.Horizontal)
        self._strength_slider.setProperty("controlId", "render_settings_strength_slider")
        self._strength_slider.setRange(0, MAX_SHARPEN_STRENGTH)
        self._strength_slider.setSingleStep(1)
        self._strength_slider.setPageStep(10)
        self._strength_slider.setTracking(False)
        row.addWidget(self._strength_slider, 1)

        self._strength_spin = QSpinBox()
        self._strength_spin.setProperty("controlId", "render_settings_strength_spin")
        self._strength_spin.setRange(0, MAX_SHARPEN_STRENGTH)
        self._strength_spin.setSuffix("%")
        self._strength_spin.setKeyboardTracking(False)
        self._strength_label.setBuddy(self._strength_spin)
        row.addWidget(self._strength_spin)

        self._strength_reset = make_button(
            "", lambda: self._strength_slider.setValue(DEFAULT_SHARPEN_STRENGTH),
            object_name="secondaryButton", control_id="render_settings_strength_reset", auto_default=False,
        )
        row.addWidget(self._strength_reset)
        self._sharpen_risk = QLabel(wordWrap=True)
        self._sharpen_risk.setObjectName('mutedLabel')
        layout.addWidget(self._sharpen_risk)

        self._strength_slider.sliderMoved.connect(self._display_strength)
        self._strength_slider.valueChanged.connect(self._display_strength)
        self._strength_spin.valueChanged.connect(self._strength_slider.setValue)
        self._sharpen.toggled.connect(self._show_sharpen_controls)
        self._sharpen_controls.setEnabled(self._sharpen.isEnabled())
        self._sharpen_controls.hide()
        return self._sharpen_controls

    def _load_draft(self):
        self._initial_checks = {}
        for source, option in self._workspace_options.items():
            checked = source.isChecked()
            self._initial_checks[option] = checked
            option.setEnabled(source.isEnabled())
            option.setChecked(checked)
        self._initial_strength = self._window.sharpen_strength
        self._strength_slider.setValue(self._initial_strength)
        self._display_strength(self._initial_strength)
        self._initial_sensor = (getattr(self._window, "defect_mask_path", "") or '',
                                bool(getattr(self._window, "sensor_denoise", False)))
        self.sensor_cleanup.set_values(*self._initial_sensor)
        self.sync_exposure_options()

    def accept(self):
        if not self.btn_apply.isEnabled():
            return
        if error := self.sensor_cleanup.validate(self._window):
            self.sensor_cleanup.extent.setText(error)
            self.sensor_cleanup.path.setFocus()
            return
        sensor_path, sensor_denoise = self.sensor_cleanup.path.text().strip(), self.sensor_cleanup.denoise.isChecked()
        if (sensor_path, sensor_denoise) != self._initial_sensor:
            self._window.defect_mask_path = sensor_path
            self._window.sensor_denoise = sensor_denoise
        self._strength_spin.interpretText()
        for source, option in self._workspace_options.items():
            if option.isChecked() != self._initial_checks[option]:
                source.setChecked(option.isChecked())
        strength = self._strength_spin.value()
        if strength != self._initial_strength and strength != self._window.sharpen_strength:
            self._window.set_sharpen_strength(strength)
        super().accept()

    def _display_strength(self, strength):
        with QSignalBlocker(self._strength_spin):
            self._strength_spin.setValue(strength)

    def sync_exposure_options(self) -> None:
        """Refresh the RGB row after changes to exposure or the fusion method."""
        current_method = getattr(self._window, "current_fusion_method", None)
        self._exposure_rgb_row.setVisible(self._exposure_match.isChecked())
        self._exposure_rgb_row.setEnabled(
            self._exposure_match.isEnabled()
            and self._exposure_match.isChecked()
            and (not callable(current_method) or current_method() != "none")
        )
        theme = getattr(self._window, "ui_theme", "light")
        colors = palette(theme)
        mark = "check_gray.svg" if theme == "light" else "check_white.svg"
        checkmark = resource_path("assets", mark).replace("\\", "/")
        style = (
            f"QCheckBox::indicator:disabled {{ background-color: {colors['controlDisabled']}; "
            f"border-color: {colors['borderStrong']}; }}"
            f"QCheckBox::indicator:checked:disabled {{ image: url(\"{checkmark}\"); }}"
        )
        if self._exposure_rgb.styleSheet() != style:
            self._exposure_rgb.setStyleSheet(style)

    def showEvent(self, event):  # noqa: N802 (Qt casing)
        self._load_draft()
        super().showEvent(event)

    def _fit(self):
        root, scroll = self.layout(), self._scroll
        size_dialog_to_content(self, scroll, preferred_width=560)
        m = root.contentsMargins()
        content_w = max(1, self.width() - m.left() - m.right() - 2 * scroll.frameWidth())
        content_h = scroll.widget().layout().totalHeightForWidth(content_w)
        fixed_h = m.top() + m.bottom() + root.spacing() + self._footer.sizeHint().height()
        self.resize(self.width(), min(self.height(), content_h + fixed_h))

    def eventFilter(self, watched, event):  # noqa: N802 (Qt casing)
        if watched is self._settings_button and event.type() == QEvent.Type.EnabledChange:
            self.btn_apply.setEnabled(watched.isEnabled())
            self.sensor_cleanup.setEnabled(watched.isEnabled())
        if (option := self._workspace_options.get(watched)) is not None:
            if event.type() == QEvent.Type.ToolTipChange:
                option.setToolTip(watched.toolTip())
            elif event.type() == QEvent.Type.EnabledChange:
                option.setEnabled(watched.isEnabled())
                if option is self._exposure_match:
                    self.sync_exposure_options()
                if option is self._sharpen:
                    self._sharpen_controls.setEnabled(option.isEnabled())
        return super().eventFilter(watched, event)

    def _show_sharpen_controls(self, enabled):
        self._sharpen_controls.setVisible(enabled)
        if enabled and self.isVisible():
            QTimer.singleShot(0, self._reveal_sharpen_controls)

    def _reveal_sharpen_controls(self):
        if self._sharpen_controls.isVisible():
            self._scroll.ensureWidgetVisible(self._sharpen_controls)

    def retranslate(self):
        for group, title_key in self._sections:
            group.setTitle(trans.t(title_key))
        for name, option in self._options.items():
            label = trans.t(f"chk_{name}")
            option.setAccessibleName(label)
            self._labels[name].setText(label)
        for source, option in self._workspace_options.items():
            option.setToolTip(source.toolTip())
        self.sensor_cleanup.retranslate()
        strength, hint = trans.t('render_sharpen_strength'), trans.t('render_sharpen_strength_hint')
        self._strength_label.setText(strength)
        self._strength_label.setToolTip(hint)
        self._strength_reset.setText(trans.t('btn_reset'))
        for control in (self._strength_slider, self._strength_spin):
            control.setAccessibleName(strength)
            control.setAccessibleDescription(hint)
            control.setToolTip(hint)
        self._sharpen_risk.setText(trans.t('render_sharpen_risk'))
        self.setWindowTitle(trans.t("render_settings_title"))
        self.btn_apply.setText(trans.t("mosaic_apply"))
        self._cancel_button.setText(trans.t("btn_cancel"))
