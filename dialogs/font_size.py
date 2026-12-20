"""Compare a proposed interface text size with the standard size."""
from PyQt6.QtWidgets import QDialog, QDialogButtonBox, QFormLayout, QLabel

from locales import trans
from ui._qt_builders import make_group, make_hbox, make_vbox, set_confirmation_button_order
from ui.context_help import register_help_target
from ui.styles import font_preview_qss
from utils.design_tokens import FONT, SPACE, UI_FONT_RANGE
from widgets.stepper import StepperSpinBox


class FontSizeDialog(QDialog):
    def __init__(self, points, parent=None):
        super().__init__(parent)
        self.setWindowTitle(trans.t('menu_ui_font'))
        root = make_vbox(self, margins=(SPACE['lg'], SPACE['lg'], SPACE['lg'], SPACE['md']), spacing=SPACE['md'])

        form = QFormLayout()
        self.size_spin = StepperSpinBox(
            minimum=UI_FONT_RANGE[0], maximum=UI_FONT_RANGE[1], decimals=0, step=1, value=points,
        )
        self.size_spin.setSuffix(' pt')
        self.size_spin.setKeyboardTracking(True)
        label = QLabel(trans.t('menu_ui_font'))
        label.setBuddy(self.size_spin)
        form.addRow(label, self.size_spin)
        root.addLayout(form)

        previews = make_hbox()
        root.addLayout(previews)
        self._reference, reference = self._preview('ui_font_medium')
        self._candidate, candidate = self._preview('label_preview')
        previews.addWidget(reference, 1)
        previews.addWidget(candidate, 1)
        self._update_samples(self._reference, FONT['body'])
        self._update_samples(self._candidate, points)
        self.size_spin.valueChanged.connect(lambda value: self._update_samples(self._candidate, int(value)))

        buttons = QDialogButtonBox()
        apply = buttons.addButton(trans.t('btn_ok'), QDialogButtonBox.ButtonRole.AcceptRole)
        apply.setObjectName('primaryButton')
        cancel = buttons.addButton(trans.t('btn_cancel'), QDialogButtonBox.ButtonRole.RejectRole)
        cancel.setObjectName('secondaryButton')
        set_confirmation_button_order(buttons)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)
        apply.setDefault(True)
        register_help_target(self, "font_size")
        self.size_spin.setFocus()
        screen = self.screen().availableGeometry()
        self.resize(min(580, screen.width() - 32), self.sizeHint().height())

    @staticmethod
    def _preview(title):
        group, layout = make_group(trans.t(title), spacing=SPACE['sm'])
        heading, body = QLabel(trans.t('group_fusion')), QLabel(trans.t('depth_source_current'))
        caption, size = QLabel(trans.t('depth_tab_map')), QLabel()
        heading.setProperty('fontPreview', 'title')
        body.setProperty('fontPreview', 'body')
        caption.setProperty('fontPreview', 'caption')
        caption.setObjectName('mutedLabel')
        size.setObjectName('mutedLabel')
        for label in (size, heading, body, caption):
            label.setWordWrap(True)
            layout.addWidget(label)
        layout.addStretch()
        return (heading, body, caption, size), group

    @staticmethod
    def _update_samples(samples, points):
        heading, body, caption, size = samples
        for label, role in ((heading, 'title'), (body, 'body'), (caption, 'caption')):
            label.setStyleSheet(font_preview_qss(role, points))
        size.setText(f'{points} pt')
