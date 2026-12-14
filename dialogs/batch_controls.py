"""Small translated form controls shared by batch processing and folder import."""
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QLabel, QSlider, QSpinBox

from locales import trans


def label(text: str = "", *, obj: str | None = "mutedLabel", wrap: bool = False,
          visible: bool = True, tip_key: str | None = None) -> QLabel:
    widget = QLabel(text, wordWrap=wrap)
    if obj:
        widget.setObjectName(obj)
    if tip_key:
        widget.setToolTip(trans.t(tip_key))
    if not visible:
        widget.hide()
    return widget


def make_checkable(cls, text_key: str, slot=None, *, checked: bool = False, tooltip_key: str | None = None):
    widget = cls(trans.t(text_key))
    widget.setChecked(checked)
    if tooltip_key:
        widget.setToolTip(trans.t(tooltip_key))
    if slot is not None:
        widget.toggled.connect(slot)
    return widget


def make_spin(lo: int, hi: int, val: int, *, suffix: str = "", slot=None, tooltip_key: str | None = None) -> QSpinBox:
    spin = QSpinBox()
    spin.setRange(lo, hi)
    spin.setKeyboardTracking(False)
    spin.setValue(val)
    if suffix:
        spin.setSuffix(suffix)
    if tooltip_key:
        spin.setToolTip(trans.t(tooltip_key))
    if slot is not None:
        spin.valueChanged.connect(slot)
    return spin


def percent_slider(lo: int, hi: int, val: int, *, step: int = 1, page: int = 10,
                   width: int | None = None, tip_key: str | None = None) -> tuple[QSlider, QLabel]:
    slider = QSlider(Qt.Orientation.Horizontal)
    slider.setRange(lo, hi)
    slider.setSingleStep(step)
    slider.setPageStep(page)
    slider.setValue(val)
    if width is not None:
        slider.setFixedWidth(width)
    if tip_key:
        slider.setToolTip(trans.t(tip_key))
    value = QLabel(f"{val}%")
    slider.valueChanged.connect(lambda v: value.setText(f"{v}%"))
    return slider, value
