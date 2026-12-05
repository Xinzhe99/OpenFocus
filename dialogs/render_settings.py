"""Edit render settings in a draft owned by the dialog."""
from PyQt6.QtCore import QEvent, QSignalBlocker, QTimer, Qt
from PyQt6.QtWidgets import (
    QCheckBox, QDialog, QFrame, QGroupBox, QHBoxLayout, QLabel, QPushButton,
    QScrollArea, QSizePolicy, QSlider, QSpinBox, QVBoxLayout, QWidget,
)

from locales import trans
from ui.context_help import register_help_target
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
        )
        self._sections = []
        self._options = {name: QCheckBox() for _, *names in sections for name in names}
        self._labels = {}
        self._workspace_options = {
            getattr(window, f"chk_{name}"): option for name, option in self._options.items()
        }
        components = getattr(window, "right_panel_components", None)
        self._settings_button = getattr(window, "btn_render_settings", None)
        if self._settings_button is None:
            self._settings_button = getattr(components, "btn_render_settings", None)
        self._sharpen = self._options["sharpen_output"]
        self._exposure_match = self._options["exposure_match"]
        self._exposure_rgb = self._options["exposure_match_rgb"]
        root = QVBoxLayout(self)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        page = QWidget()
        options_layout = QVBoxLayout(page)
        options_layout.setContentsMargins(0, 0, SPACE['sm'], 0)
        options_layout.setSpacing(SPACE['md'])
        options_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        for title_key, *names in sections:
            group = QGroupBox()
            self._sections.append((group, title_key))
            group_layout = QVBoxLayout(group)
            group_layout.setSpacing(SPACE['sm'])
            options_layout.addWidget(group)
            for name in names:
                option = self._options[name]
                option.setProperty("controlId", f"render_settings_{name}")
                row = QHBoxLayout()
                row.setSpacing(SPACE['sm'])
                label = _OptionLabel(option)
                self._labels[name] = label
                topic = f"opt_{name}"
                register_help_target(option, topic)
                register_help_target(label, topic)
                row.addWidget(option, 0, Qt.AlignmentFlag.AlignTop)
                row.addWidget(label, 1)
                if option is self._exposure_rgb:
                    # Keep this dependency separate from the checkbox's render lock.
                    self._exposure_rgb_row = QWidget()
                    row.setContentsMargins(0, 0, 0, 0)
                    row.insertSpacing(0, SPACE['lg'])
                    self._exposure_rgb_row.setLayout(row)
                    group_layout.addWidget(self._exposure_rgb_row)
                else:
                    group_layout.addLayout(row)
            if names[0] == "sharpen_output":
                sharpen_box = self._make_sharpen_controls()
                register_help_target(sharpen_box, "opt_sharpen_output")
                group_layout.addWidget(sharpen_box)
        scroll.setWidget(page)
        self._scroll = scroll
        root.addWidget(scroll, 1)
        self._footer = QHBoxLayout()
        self._footer.addStretch()
        self._cancel_button = QPushButton()
        self._cancel_button.setProperty("controlId", "render_settings_cancel")
        self._cancel_button.setObjectName("secondaryButton")
        self._cancel_button.setAutoDefault(False)
        self._cancel_button.clicked.connect(self.reject)
        self._footer.addWidget(self._cancel_button)
        self.btn_apply = QPushButton()
        self.btn_apply.setProperty("controlId", "render_settings_apply")
        self.btn_apply.setObjectName("primaryButton")
        self.btn_apply.setDefault(True)
        self.btn_apply.clicked.connect(self.accept)
        self._footer.addWidget(self.btn_apply)
        root.addLayout(self._footer)
        for source in self._workspace_options:
            source.installEventFilter(self)
        if self._settings_button is not None:
            self._settings_button.installEventFilter(self)
            self.btn_apply.setEnabled(self._settings_button.isEnabled())
        self._exposure_match.toggled.connect(self.sync_exposure_options)
        self._load_draft()
        self.retranslate()
        self._fit()

    def _make_sharpen_controls(self):
        self._sharpen_controls = QWidget()
        layout = QVBoxLayout(self._sharpen_controls)
        layout.setContentsMargins(SPACE['xl'], 0, 0, 0)
        layout.setSpacing(SPACE['xs'])
        self._strength_label = QLabel()
        self._strength_label.setWordWrap(True)
        layout.addWidget(self._strength_label)
        row = QHBoxLayout()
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
        self._strength_reset = QPushButton()
        self._strength_reset.setProperty("controlId", "render_settings_strength_reset")
        self._strength_reset.setObjectName("secondaryButton")
        self._strength_reset.setAutoDefault(False)
        self._strength_reset.clicked.connect(
            lambda: self._strength_slider.setValue(DEFAULT_SHARPEN_STRENGTH))
        layout.addWidget(self._strength_reset, 0, Qt.AlignmentFlag.AlignLeft)
        self._sharpen_risk = QLabel()
        self._sharpen_risk.setObjectName('mutedLabel')
        self._sharpen_risk.setWordWrap(True)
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
        self.sync_exposure_options()

    def accept(self):
        if not self.btn_apply.isEnabled():
            return
        self._strength_spin.interpretText()
        for source, option in self._workspace_options.items():
            checked = option.isChecked()
            if checked != self._initial_checks[option]:
                # The workspace checkbox is wired to the normal setter.
                source.setChecked(checked)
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
        self._exposure_rgb_row.setEnabled(
            self._exposure_match.isEnabled()
            and self._exposure_match.isChecked()
            and (not callable(current_method) or current_method() != "none")
        )
        # The shared indicator rule keeps its accent fill even when disabled.
        theme = getattr(self._window, "ui_theme", "light")
        colors = palette(theme)
        mark = "check_gray.svg" if theme == "light" else "check_white.svg"
        checkmark = resource_path("assets", mark).replace("\\", "/")
        style = f"""
            QCheckBox::indicator:disabled {{
                background-color: {colors['controlDisabled']};
                border-color: {colors['borderStrong']};
            }}
            QCheckBox::indicator:checked:disabled {{ image: url("{checkmark}"); }}
        """
        if self._exposure_rgb.styleSheet() != style:
            self._exposure_rgb.setStyleSheet(style)

    def showEvent(self, event):  # noqa: N802 (Qt casing)
        self._load_draft()
        super().showEvent(event)

    def _fit(self):
        root = self.layout()
        scroll = self._scroll
        options_layout = scroll.widget().layout()
        size_dialog_to_content(self, scroll, preferred_width=560)
        # Wrapped labels have an inflated unconstrained sizeHint; use their
        # height at the chosen viewport width instead of a nearly full screen.
        margins = root.contentsMargins()
        content_width = max(1, self.width() - margins.left() - margins.right()
                            - 2 * scroll.frameWidth())
        content_height = options_layout.totalHeightForWidth(content_width)
        fixed_height = (margins.top() + margins.bottom() + root.spacing()
                        + self._footer.sizeHint().height())
        self.resize(self.width(), min(self.height(), content_height + fixed_height))


    def eventFilter(self, watched, event):  # noqa: N802 (Qt casing)
        if watched is self._settings_button and event.type() == QEvent.Type.EnabledChange:
            self.btn_apply.setEnabled(watched.isEnabled())
        option = self._workspace_options.get(watched)
        if option is not None:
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
        strength = trans.t('render_sharpen_strength')
        hint = trans.t('render_sharpen_strength_hint')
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
