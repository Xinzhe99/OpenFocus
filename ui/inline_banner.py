"""Lightweight dismissible inline banner widget for non-blocking workspace notices."""
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QLabel, QSizePolicy, QWidget

from ui._qt_builders import make_button, make_hbox


def _plain_label(parent=None, *, object_name=None, selectable=False):
    label = QLabel(parent)
    label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
    label.setWordWrap(True)
    label.setTextFormat(Qt.TextFormat.PlainText)
    if object_name:
        label.setObjectName(object_name)
    if selectable:
        label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return label


class InlineBanner(QWidget):
    def __init__(self, parent):
        super().__init__(parent)
        row = make_hbox(self, margins=(8, 2, 8, 2))
        self.label = _plain_label(self)
        self.action_button = make_button('', parent=self, object_name='secondaryButton')
        self.dismiss_button = make_button('', parent=self, object_name='secondaryButton')
        row.addWidget(self.label, 1)
        row.addWidget(self.action_button)
        row.addWidget(self.dismiss_button)
        self.hide()

    def set_message(self, text, *, action='', dismiss=''):
        self.label.setText(text)
        self.action_button.setText(action)
        self.action_button.setVisible(bool(action))
        self.dismiss_button.setText(dismiss)
        self.dismiss_button.setVisible(bool(dismiss))
        self.setVisible(bool(text))
