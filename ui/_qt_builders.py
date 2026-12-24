"""Declarative PyQt6 layout, control, and action builders shared across desktop views."""
from __future__ import annotations

from typing import Any, Callable, Iterable, Sequence

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import (
    QDialogButtonBox,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)


def configure_layout(
    layout: Any,
    *,
    margins: int | tuple[int, int, int, int] | None = None,
    spacing: int | None = None,
) -> Any:
    """Apply optional margins and spacing to a Qt layout and return it."""
    if margins is not None:
        if isinstance(margins, int):
            layout.setContentsMargins(margins, margins, margins, margins)
        else:
            layout.setContentsMargins(*margins)
    if spacing is not None:
        layout.setSpacing(spacing)
    return layout


def make_vbox(
    parent: QWidget | None = None,
    *,
    margins: int | tuple[int, int, int, int] | None = None,
    spacing: int | None = None,
) -> QVBoxLayout:
    """Create a configured ``QVBoxLayout``."""
    return configure_layout(QVBoxLayout(parent) if parent is not None else QVBoxLayout(), margins=margins, spacing=spacing)


def make_hbox(
    parent: QWidget | None = None,
    *,
    margins: int | tuple[int, int, int, int] | None = None,
    spacing: int | None = None,
) -> QHBoxLayout:
    """Create a configured ``QHBoxLayout``."""
    return configure_layout(QHBoxLayout(parent) if parent is not None else QHBoxLayout(), margins=margins, spacing=spacing)


def make_button(
    text: str,
    on_click: Callable[..., Any] | None = None,
    *,
    role: str | None = None,
    tooltip: str | None = None,
    checkable: bool = False,
    checked: bool = False,
    min_width: int | None = None,
    enabled: bool = True,
    auto_default: bool | None = None,
    control_id: str | None = None,
    object_name: str | None = None,
    parent: QWidget | None = None,
) -> QPushButton:
    """Create a ``QPushButton`` with common properties and signal binding."""
    btn = QPushButton(text, parent) if parent is not None else QPushButton(text)
    if role:
        btn.setProperty("role", role)
    if control_id:
        btn.setProperty("controlId", control_id)
    if object_name:
        btn.setObjectName(object_name)
    if tooltip:
        btn.setToolTip(tooltip)
    if checkable:
        btn.setCheckable(True)
        btn.setChecked(checked)
    if min_width is not None:
        btn.setMinimumWidth(min_width)
    if auto_default is not None:
        btn.setAutoDefault(auto_default)
    btn.setEnabled(enabled)
    if on_click is not None:
        btn.clicked.connect(on_click)
    return btn


def button_bar(
    specs: Iterable[tuple[Any, ...]],
    *,
    stretch_before: bool = True,
    stretch_after: bool = False,
    spacing: int = 8,
    margins: int | tuple[int, int, int, int] | None = 0,
) -> tuple[QHBoxLayout, list[QPushButton]]:
    """Build a horizontal button row from ``(text, slot[, kwargs])`` tuples."""
    row = make_hbox(margins=margins, spacing=spacing)
    if stretch_before:
        row.addStretch()
    buttons: list[QPushButton] = []
    for spec in specs:
        text, slot = spec[0], spec[1]
        kwargs = dict(spec[2]) if len(spec) > 2 and spec[2] else {}
        btn = make_button(text, slot, **kwargs)
        row.addWidget(btn)
        buttons.append(btn)
    if stretch_after:
        row.addStretch()
    return row, buttons


def set_confirmation_button_order(
    box: QDialogButtonBox, layout: QDialogButtonBox.ButtonLayout = QDialogButtonBox.ButtonLayout.GnomeLayout,
) -> None:
    """Place the affirmative action after Cancel in an OpenFocus confirmation footer."""
    from ui.styles import confirmation_button_layout_qss

    box.setStyleSheet("\n".join((box.styleSheet(), confirmation_button_layout_qss(layout.value))))


def make_group(
    title: str,
    layout_cls: type = QVBoxLayout,
    *,
    margins: int | tuple[int, int, int, int] | None = None,
    spacing: int | None = None,
    parent: QWidget | None = None,
) -> tuple[QGroupBox, Any]:
    """Create a ``QGroupBox`` paired with an initialized child layout."""
    box = QGroupBox(title, parent) if parent is not None else QGroupBox(title)
    layout = configure_layout(layout_cls(box), margins=margins, spacing=spacing)
    return box, layout


def make_card(
    object_name: str = "panelCard",
    layout_cls: type = QVBoxLayout,
    *,
    margins: int | tuple[int, int, int, int] | None = 12,
    spacing: int | None = 8,
) -> tuple[QFrame, Any]:
    """Create a ``QFrame`` container paired with a configured layout."""
    frame = QFrame()
    if object_name:
        frame.setObjectName(object_name)
    layout = configure_layout(layout_cls(frame), margins=margins, spacing=spacing)
    return frame, layout


def labeled_row(
    label_text: str,
    widget: QWidget,
    *,
    label_width: int | None = None,
    stretch: int = 1,
    spacing: int = 8,
) -> tuple[QHBoxLayout, QLabel]:
    """Create an aligned label + control row."""
    row = make_hbox(margins=0, spacing=spacing)
    lbl = QLabel(label_text)
    if label_width is not None:
        lbl.setMinimumWidth(label_width)
    row.addWidget(lbl)
    row.addWidget(widget, stretch)
    return row, lbl


def make_slider_row(
    minimum: int,
    maximum: int,
    value: int,
    *,
    step: int = 1,
    on_change: Callable[[int], Any] | None = None,
    format_value: Callable[[int], str] | None = None,
    label_width: int = 44,
    orientation: Qt.Orientation = Qt.Orientation.Horizontal,
) -> tuple[QHBoxLayout, QSlider, QLabel]:
    """Build a slider paired with a live value label."""
    slider = QSlider(orientation)
    slider.setRange(minimum, maximum)
    slider.setSingleStep(step)
    slider.setValue(value)
    fmt = format_value or str
    val_lbl = QLabel(fmt(value))
    val_lbl.setMinimumWidth(label_width)
    val_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    slider.valueChanged.connect(lambda v: val_lbl.setText(fmt(v)))
    if on_change is not None:
        slider.valueChanged.connect(on_change)
    row = make_hbox(margins=0, spacing=8)
    row.addWidget(slider, 1)
    row.addWidget(val_lbl)
    return row, slider, val_lbl


def add_actions(
    container: Any,
    parent: QWidget,
    specs: Sequence[tuple[Any, ...]],
) -> list[QAction]:
    """Populate a menu or widget with ``QAction`` entries; ``None`` adds a separator."""
    actions: list[QAction] = []
    for spec in specs:
        if spec is None:
            if hasattr(container, "addSeparator"):
                container.addSeparator()
            continue
        text, slot = spec[0], spec[1]
        opts = dict(spec[2]) if len(spec) > 2 and spec[2] else {}
        act = QAction(text, parent)
        if opts.get("shortcut"):
            act.setShortcut(opts["shortcut"])
        if opts.get("tooltip"):
            act.setToolTip(opts["tooltip"])
        if opts.get("checkable"):
            act.setCheckable(True)
            act.setChecked(bool(opts.get("checked", False)))
        if opts.get("enabled") is not None:
            act.setEnabled(bool(opts["enabled"]))
        if slot is not None:
            if opts.get("checkable"):
                sig = act.toggled if opts.get("use_toggled") else act.triggered
                sig.connect(slot)
            else:
                act.triggered.connect(lambda _checked=False, _slot=slot: _slot())
        container.addAction(act)
        actions.append(act)
    return actions


def pin_button_min_width(btn: QPushButton, *labels: str, floor: int = 68, padding: int = 28) -> int:
    """Keep a button wide enough for all dynamic labels so surrounding controls do not jitter."""
    btn.ensurePolished()
    metrics = btn.fontMetrics()
    width = max(floor, *(metrics.horizontalAdvance(label) + padding for label in labels if label))
    btn.setMinimumWidth(width)
    return width


def repolish(widget: QWidget) -> None:
    """Re-evaluate QSS rules after toggling a widget's dynamic property or theme."""
    if (st := widget.style()) is not None:
        st.unpolish(widget)
        st.polish(widget)
