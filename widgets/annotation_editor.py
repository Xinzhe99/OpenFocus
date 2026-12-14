"""Editing pages and confirmation controls for image annotations."""
from PyQt6.QtCore import QEvent, QObject, Qt
from PyQt6.QtWidgets import QDialogButtonBox, QFormLayout, QGroupBox, QScrollArea, QWidget

from locales import trans
from ui._qt_builders import make_vbox, set_confirmation_button_order
from utils.design_tokens import SPACE
class _DefaultKeeper(QObject):
    """Keep Apply primary while Qt reassigns the dialog default as buttons appear."""

    def __init__(self, button, box):
        super().__init__(box)
        self._button = button

    def eventFilter(self, _watched, event):  # noqa: N802
        if event.type() in (QEvent.Type.Show, QEvent.Type.FocusIn) and not self._button.isDefault():
            self._button.setDefault(True)
        return False


def editor_page(tabs, title_key):
    scroll = QScrollArea(widgetResizable=True)
    scroll.setFrameShape(QScrollArea.Shape.NoFrame)
    scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    host = QWidget()
    layout = make_vbox(host, margins=SPACE["sm"], spacing=SPACE["sm"])
    layout.setAlignment(Qt.AlignmentFlag.AlignTop)
    scroll.setWidget(host)
    tabs.addTab(scroll, trans.t(title_key))
    return layout


def editor_form(column, title_key):
    box = QGroupBox(trans.t(title_key))
    form = QFormLayout(box)
    form.setHorizontalSpacing(SPACE["md"])
    form.setVerticalSpacing(SPACE["sm"])
    form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
    form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
    column.addWidget(box)
    return form


def apply_buttons(layout, accept, reject):
    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
    set_confirmation_button_order(buttons)
    buttons.setObjectName("dialogButtonBar")
    buttons.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
    buttons.setContentsMargins(SPACE["sm"], SPACE["xs"], SPACE["sm"], SPACE["xs"])
    apply = buttons.button(QDialogButtonBox.StandardButton.Ok)
    apply.setText(trans.t("label_apply_close"))
    apply.setObjectName("primaryButton")
    cancel = buttons.button(QDialogButtonBox.StandardButton.Cancel)
    cancel.setText(trans.t("btn_cancel"))
    cancel.setObjectName("secondaryButton")
    buttons.accepted.connect(accept)
    keeper = _DefaultKeeper(apply, buttons)
    buttons.installEventFilter(keeper)
    apply.installEventFilter(keeper)
    buttons.rejected.connect(reject)
    layout.addWidget(buttons)
    return apply
