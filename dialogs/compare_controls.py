"""Wrapping controls for the method comparison workspace."""
from PyQt6.QtCore import QSize, Qt
from PyQt6.QtWidgets import QComboBox, QLabel, QSizePolicy, QSlider, QToolTip, QWidget

from locales import trans
from ui._qt_builders import labeled_row, make_hbox
from widgets.flow_layout import FlowPanel
from widgets.stepper import StepperSpinBox


class FittingRow(QWidget):
    """One-line toolbar that clips before its width forces the preview pane wider."""

    def __init__(self):
        super().__init__()
        row = make_hbox(self, margins=0)
        self.flow = FlowPanel(h_spacing=8, v_spacing=4)
        row.addWidget(self.flow)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.flow.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)

    def heightForWidth(self, width):  # noqa: N802
        return self.flow.heightForWidth(width)

    def hasHeightForWidth(self):  # noqa: N802
        return True

    def minimumSizeHint(self):  # noqa: N802
        return QSize(0, super().minimumSizeHint().height())

    def sizeHint(self):  # noqa: N802
        return QSize(0, super().sizeHint().height())

    def add(self, widget):
        return self.flow.add(widget)


class ActionFlowPanel(FlowPanel):
    """Prefer one row while retaining the flow layout's wrapping minimum."""

    def sizeHint(self):  # noqa: N802
        items = (self._flow.itemAt(i) for i in range(self._flow.count()))
        widths = [item.sizeHint().width() for item in items if not item.isEmpty()]
        width = sum(widths) + 8 * max(0, len(widths) - 1)
        return QSize(width, self.heightForWidth(width))


class MethodFlowPanel(FlowPanel):
    def mousePressEvent(self, event):  # noqa: N802
        child = self.childAt(event.position().toPoint())
        reason = child.property("unavailableReason") if child is not None else None
        if reason:
            QToolTip.showText(event.globalPosition().toPoint(), reason, self)
            return
        super().mousePressEvent(event)


def add_combo_setting(bar, label_key, items, *, tooltip_key=None):
    group = QWidget()
    combo = QComboBox()
    for text, data in items:
        combo.addItem(text, data)
    if tooltip_key:
        combo.setToolTip(trans.t(tooltip_key))
    row, label = labeled_row(trans.t(label_key), combo, stretch=0)
    group.setLayout(row)
    label.setBuddy(combo)
    bar.add(group)
    return combo


def make_preview_size_controls(detail_size, on_changed):
    """Build the detail preview size slider and stepper pair."""
    size_label = QLabel(trans.t("compare_size"))
    slider = QSlider(Qt.Orientation.Horizontal)
    slider.setRange(160, 960)
    slider.setSingleStep(20)
    slider.setPageStep(80)
    slider.setValue(detail_size)
    slider.setAccessibleName(size_label.text())
    spin = StepperSpinBox(minimum=160, maximum=960, step=20, value=detail_size)
    spin.setMinimumWidth(90)
    spin.setAccessibleName(size_label.text())
    spin.lineEdit().setAccessibleName(size_label.text())
    size_label.setBuddy(spin.lineEdit())
    host = QWidget()
    row = make_hbox(host, margins=0)
    slider.setFixedWidth(96)
    row.addWidget(size_label)
    row.addWidget(slider)
    row.addWidget(spin)
    slider.valueChanged.connect(on_changed)
    spin.valueChanged.connect(on_changed)
    return host, slider, spin
