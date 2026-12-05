from dataclasses import dataclass
import math
from typing import Optional

from PyQt6 import sip
from PyQt6.QtCore import QEvent, QPoint, QPointF, QRectF, QSize, QTimer, Qt, pyqtSignal, pyqtSlot
from PyQt6.QtGui import QColor, QFont, QKeySequence, QPainter, QPainterPath, QPalette, QPen, QPolygonF, QShortcut
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFrame,
    QScrollArea,
    QGroupBox,
    QHBoxLayout,
    QGridLayout,
    QLabel,
    QListWidget,
    QMenu,
    QPushButton,
    QRadioButton,
    QSizePolicy,
    QSlider,
    QSplitter,
    QStyle,
    QStyleOptionButton,
    QStylePainter,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ui.styles import (
    help_button_style,
    HOVER_HIGHLIGHT_BUTTON_STYLE,
    OUTPUT_LIST_STYLE,
    SOURCE_LIST_STYLE,
)
from locales import trans
from core.algorithms import (CROP_ONLY_ALIGNMENT, FUSION_DEFAULT, fusion_algorithms,
                             registration_algorithms, get_fusion)
from ui.algorithm_parameters import AlgorithmParameterPanel
from ui.context_help import ContextHelpBeacon, register_help_target
from utils.design_tokens import palette

# Widest text column that fits a 375 px panel. This is an upper bound: the
# real width is read from the panel and its option labels are re-elided when
# the splitter widens or narrows it. PANEL_MIN_WIDTH is the fallback used
# while a widget is constructed, before it is parented.
PANEL_TEXT_WIDTH = 300
PANEL_MIN_WIDTH = 280
_PANEL_H_MARGIN = 20          # config_layout's 10 px left + 10 px right
_LABEL_CHROME = 28            # 18 px indicator + 8 px spacing + 2 px border


def _right_panel_for(widget):
    """The enclosing right-panel frame, or None before the widget is parented."""
    parent = widget.parentWidget()
    while parent is not None:
        if parent.objectName() == "rightPanel":
            return parent
        parent = parent.parentWidget()
    return None


def _panel_label_width(panel=None) -> int:
    """Usable text width for an option label inside the right panel.

    At construction time the panel has no final geometry (and its default
    640 px would be a lie), so the minimum supported width is used; the
    panel's resize event re-elides with the width the splitter really gave
    it. Capping at PANEL_TEXT_WIDTH keeps a 4K-wide panel from stretching
    one checkbox across the whole column.
    """
    width = (panel.width() if panel is not None else 0) or PANEL_MIN_WIDTH
    available = width - _PANEL_H_MARGIN
    return max(60, min(PANEL_TEXT_WIDTH, available - _LABEL_CHROME))


class ElidingCheckBox(QCheckBox):
    """Checkbox with a full translated label and hint for the settings dialog."""

    def __init__(self, text: str = "", tooltip: str = "", parent=None):
        super().__init__(parent)
        self._full_text = ""
        self._hint = ""
        self._include_label = True
        # FlowLayout uses QWidgetItem.sizeHint(); Ignored makes Qt report a
        # zero width there, leaving the checkboxes present but invisible.
        self.setSizePolicy(QSizePolicy.Policy.Preferred,
                           QSizePolicy.Policy.Preferred)
        self.setMinimumWidth(0)
        self.set_panel_text(text, tooltip)

    def set_panel_text(self, text: str, tooltip: str = "") -> None:
        self._full_text = text or ""
        self._hint = tooltip or ""
        self._include_label = True
        self.refit()

    def set_panel_hint(self, tooltip: str, include_label: bool = True) -> None:
        """Replace the explanatory half of the tooltip, keeping the label."""
        self._hint = tooltip or ""
        self._include_label = bool(include_label)
        self.refit()

    def setText(self, text: str) -> None:  # noqa: N802 (Qt casing)
        self._full_text = text or ""
        self.refit()

    def full_text(self) -> str:
        return self._full_text

    def text(self) -> str:
        if getattr(self, "_dialog_label", None) is not None:
            return self._full_text
        return super().text()


    def refit(self, width: int = None) -> None:
        if width is None:
            width = _panel_label_width(_right_panel_for(self))
        label = getattr(self, "_dialog_label", None)
        self.setAccessibleName(self._full_text)
        if label is None:
            displayed = self.fontMetrics().elidedText(
                self._full_text, Qt.TextElideMode.ElideRight, max(1, width))
            super().setText(displayed)
        else:
            displayed = self._full_text
            super().setText("")
            label.setText(self._full_text)
        tip = self._full_text if self._include_label and displayed != self._full_text else ""
        hint = self._hint if self._hint != self._full_text else ""
        if hint:
            tip = f"{tip}\n{hint}" if tip else hint
        super().setToolTip(tip)
        if label is not None:
            label.setToolTip(tip)


class ElidingButton(QPushButton):
    """A QPushButton that paints an ellipsis instead of clipping its label.

    When the caption is elided, its full text remains available on hover.
    Explicit hints remain visible when they add information.
    """

    def __init__(self, text: str = "", parent=None):
        super().__init__("", parent)
        self._full_text = ""
        self._elided_text = ""
        # An explicitly assigned tooltip survives caption and size changes.
        self._explicit_tip = ""
        self.setSizePolicy(QSizePolicy.Policy.Preferred,
                           QSizePolicy.Policy.Fixed)
        # Qt clips a label at the padded contents edge, and the theme's 12 px
        # side padding took a fifth of a ~130 px panel button: "Render All
        # Methods…" lost its last letters with room to spare.  Narrower side
        # padding on these shared-width buttons gives the words that room.
        self.setStyleSheet("padding-left: 5px; padding-right: 5px;")
        # Only painting uses the elided caption; layout keeps the full width.
        self.setText(text)

    def setText(self, text: str) -> None:  # noqa: N802 (Qt casing)
        text = text or ""
        if text == self._full_text:
            return
        self._full_text = text
        self.setAccessibleName(self._full_text)
        self._refresh_display()
        self.updateGeometry()
        self.update()

    def text(self) -> str:
        return self._elided_text

    def setToolTip(self, text: str) -> None:  # noqa: N802 (Qt casing)
        self._explicit_tip = text or ""
        self._update_tooltip()

    def _update_tooltip(self) -> None:
        tip = self._explicit_tip if self._explicit_tip != self._full_text else ""
        target = tip or (self._full_text if self._elided_text != self._full_text else "")
        if self.toolTip() != target:
            super().setToolTip(target)

    def _refresh_display(self) -> None:
        displayed = _elide_to_width(self, self._full_text) if self.isVisible() else self._full_text
        if displayed != self._elided_text:
            self._elided_text = displayed
            self.update()
        self._update_tooltip()

    def full_text(self) -> str:
        return self._full_text

    def sizeHint(self):  # noqa: N802 (Qt casing)
        option = QStyleOptionButton()
        self.initStyleOption(option)
        option.text = self._full_text
        contents = self.fontMetrics().size(
            Qt.TextFlag.TextShowMnemonic, self._full_text)
        return self.style().sizeFromContents(
            QStyle.ContentsType.CT_PushButton, option, contents, self)

    def minimumSizeHint(self):  # noqa: N802 (Qt casing)
        hint = self.sizeHint()
        hint.setWidth(0)
        return hint

    def paintEvent(self, _event):  # noqa: N802 (Qt casing)
        painter = QStylePainter(self)
        option = QStyleOptionButton()
        self.initStyleOption(option)
        option.text = self._elided_text
        painter.drawControl(QStyle.ControlElement.CE_PushButton, option)

    def resizeEvent(self, event):  # noqa: N802 (Qt casing)
        super().resizeEvent(event)
        self._refresh_display()

    def showEvent(self, event):  # noqa: N802 (Qt casing)
        # Qt assigns the real geometry on first show, after the constructor's
        # setText ran against a 100 px default width. Re-elide once laid out.
        super().showEvent(event)
        self._refresh_display()

    def changeEvent(self, event):  # noqa: N802 (Qt casing)
        super().changeEvent(event)
        if event.type() in (QEvent.Type.FontChange, QEvent.Type.StyleChange):
            self._refresh_display()


def _elide_to_width(widget, text: str) -> str:
    """Shorten `text` so it fits `widget`'s painted contents, with an ellipsis.

    Use Qt's styled contents rectangle so stylesheet borders and padding do
    not hide the first or last glyph when space is tight.
    """
    option = QStyleOptionButton()
    widget.initStyleOption(option)
    contents = widget.style().subElementRect(
        QStyle.SubElement.SE_PushButtonContents, option, widget)
    fm = widget.fontMetrics()
    available = contents.width()
    if available <= 0:
        available = widget.width() - 2
    if available <= 0:
        return text
    return fm.elidedText(text, Qt.TextElideMode.ElideRight, available)


def set_panel_label(button, text: str, tooltip: str = None) -> None:
    """Set a check/radio label that must fit the fixed-width panel.

    QCheckBox and QRadioButton cannot word-wrap. Setting the full translated
    string (German and Polish labels need 500-800 px against ~335 px of usable
    width) made the widget grow wider than the panel and pushed the rest of
    the column off-screen. The painted text is elided to the panel's actual
    width and the full string — plus the explanatory hint — goes into the
    tooltip.
    """
    if button is None or sip.isdeleted(button):
        return
    full = text or ""
    panel = _right_panel_for(button)
    if isinstance(button, ElidingCheckBox):
        button.set_panel_text(full, tooltip or "")
    else:
        button.setSizePolicy(QSizePolicy.Policy.Ignored,
                             QSizePolicy.Policy.Preferred)
        button.setMinimumWidth(0)
        width = _panel_label_width(panel)
        button.setText(button.fontMetrics().elidedText(
            full, Qt.TextElideMode.ElideRight, width))
        tip = full
        if tooltip:
            tip = f"{full}\n{tooltip}"
        button.setToolTip(tip)


from widgets.output_list import OutputListWidget
from widgets.source_list import SourceListWidget

def fusion_items():
    return (("none", "radio_no_fusion", "radio_no_fusion_hint"),) + tuple(
        (spec.id, spec.label_key, spec.hint_key) for spec in fusion_algorithms())


ALIGN_DEFAULT = "ecc"


def alignment_items():
    methods = tuple((spec.id, spec.label_key, spec.hint_key)
                    for spec in registration_algorithms())
    return methods + ((CROP_ONLY_ALIGNMENT, "action_center_crop_stack", "action_center_crop_stack_hint"),)


def refresh_experimental_selectors(window):
    """Refresh labels and availability without changing selected methods."""
    from ui.algorithm_combo import apply_method_availability

    apply_method_availability(window.combo_fusion, fusion_algorithms(), window,
                              ai_available=getattr(window, '_stackmff_available', None),
                              recommended=FUSION_DEFAULT)
    apply_method_availability(window.combo_align, registration_algorithms(), window,
                              alignment=True, recommended=ALIGN_DEFAULT)

def label_recommended(combo: QComboBox, method: str) -> None:
    """Decorate a selector entry without changing its stable identifier."""
    index = combo.findData(method)
    if index >= 0:
        combo.setItemText(index, f"{combo.itemText(index)} ({trans.t('recommended')})")


# Backward-compatible alias for code referencing the previous private subclass.
_SourceListWidget = SourceListWidget


class ElidingLabel(QLabel):
    def __init__(self, text, *, elide_mode=Qt.TextElideMode.ElideRight, auto_tooltip=True):
        super().__init__()
        self._elide_mode = elide_mode
        self._auto_tooltip = auto_tooltip
        self._full_text = ""
        self._elided_text = ""
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        self.setMinimumWidth(0)
        self.setText(text)

    def minimumSizeHint(self):
        hint = super().minimumSizeHint()
        return QSize(0, max(hint.height(), self.fontMetrics().height() + 2 * self.margin()))

    def sizeHint(self):
        hint = super().sizeHint()
        text_w = self.fontMetrics().horizontalAdvance(self._full_text) + 2 * self.margin() + 2
        return QSize(text_w, max(hint.height(), self.fontMetrics().height() + 2 * self.margin()))

    def text(self):
        return self._elided_text

    def full_text(self):
        return self._full_text

    def setText(self, text):
        text = text or ""
        if text == self._full_text:
            return
        self._full_text = text
        self.setAccessibleName(self._full_text)
        self._refit()
        self.updateGeometry()
        self.update()

    def paintEvent(self, _event):
        painter = QPainter(self)
        self.drawFrame(painter)
        rect = self.contentsRect()
        margin = self.margin()
        if margin:
            rect = rect.adjusted(margin, margin, -margin, -margin)
        self.style().drawItemText(
            painter, rect, int(self.alignment()), self.palette(),
            self.isEnabled(), self._elided_text, self.foregroundRole(),
        )

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._refit()

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() in (QEvent.Type.FontChange, QEvent.Type.StyleChange):
            self._refit()

    def _refit(self):
        available = self.contentsRect().width() - 2 * self.margin()
        if available <= 0:
            elided = self._full_text
            tip = ""
        else:
            elided = self.fontMetrics().elidedText(self._full_text, self._elide_mode, available)
            tip = self._full_text if elided != self._full_text else ""
        if elided != self._elided_text:
            self._elided_text = elided
            self.update()
        if self._auto_tooltip and self.toolTip() != tip:
            self.setToolTip(tip)


class _DeviceStatusLabel(ElidingLabel):
    def __init__(self, text):
        # Keep the distinguishing model suffix visible at narrow widths.
        super().__init__(text, elide_mode=Qt.TextElideMode.ElideLeft, auto_tooltip=False)


class _ConfigurationContents(QWidget):
    layoutChanged = pyqtSignal()

    def event(self, event):
        handled = super().event(event)
        if event.type() == QEvent.Type.LayoutRequest:
            self.layoutChanged.emit()
        return handled


class IconActionButton(ElidingButton):
    """Fixed square 34x34 action button that paints crisp vector glyphs and preserves full_text()."""

    def __init__(self, icon_kind: str, text: str = "", parent=None):
        super().__init__(text, parent)
        self._icon_kind = icon_kind
        self._badge_count = 0
        self._active_indicator = False
        self.setObjectName("iconActionButton")
        self.setStyleSheet("")
        self.setFixedSize(34, 34)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

    def set_badge_count(self, count: int) -> None:
        count = max(0, int(count))
        if count != self._badge_count:
            self._badge_count = count
            self.update()

    def set_active_indicator(self, active: bool) -> None:
        flag = bool(active)
        if flag != self._active_indicator:
            self._active_indicator = flag
            self.setProperty("activeIndicator", "true" if flag else "false")
            self.style().unpolish(self)
            self.style().polish(self)
            self.update()

    def sizeHint(self):  # noqa: N802
        return QSize(34, 34)

    def minimumSizeHint(self):  # noqa: N802
        return QSize(34, 34)

    def _update_tooltip(self) -> None:
        # IconActionButton hides its caption visually, so even a tooltip that
        # equals the hidden button label must stay intact on hover.
        target = self._explicit_tip or self._full_text
        if self.toolTip() != target:
            super(ElidingButton, self).setToolTip(target)

    def _refresh_display(self) -> None:
        self._elided_text = self._full_text
        self._update_tooltip()

    def paintEvent(self, _event):  # noqa: N802
        painter = QStylePainter(self)
        try:
            option = QStyleOptionButton()
            self.initStyleOption(option)
            option.text = ""
            painter.drawControl(QStyle.ControlElement.CE_PushButton, option)

            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            fg = option.palette.color(
                QPalette.ColorGroup.Normal if self.isEnabled() else QPalette.ColorGroup.Disabled,
                QPalette.ColorRole.ButtonText,
            )
            cx, cy = self.width() * 0.5, self.height() * 0.5
            pen = QPen(fg, 1.65, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)

            if self._icon_kind == "live_preview":
                # Overlapping dual play triangles representing real-time stack preview.
                back = QPolygonF([
                    QPointF(cx - 2.0, cy - 6.5),
                    QPointF(cx + 6.5, cy - 1.5),
                    QPointF(cx - 2.0, cy + 3.5),
                ])
                front = QPolygonF([
                    QPointF(cx - 5.5, cy - 3.5),
                    QPointF(cx + 3.0, cy + 1.5),
                    QPointF(cx - 5.5, cy + 6.5),
                ])
                painter.drawPolygon(back)
                bg = option.palette.color(QPalette.ColorRole.Button)
                painter.setBrush(bg)
                painter.drawPolygon(front)
            elif self._icon_kind == "render_settings":
                # Compact diagonal wrench / tool pliers glyph.
                painter.translate(cx, cy)
                painter.rotate(-42.0)
                painter.drawLine(QPointF(-7.0, 0.0), QPointF(2.5, 0.0))
                head = QPainterPath()
                head.moveTo(2.0, -3.5)
                head.lineTo(7.2, -3.5)
                head.lineTo(5.0, -1.3)
                head.lineTo(5.0, 1.3)
                head.lineTo(7.2, 3.5)
                head.lineTo(2.0, 3.5)
                painter.drawPath(head)
                painter.drawEllipse(QPointF(-7.2, 0.0), 1.6, 1.6)
                painter.resetTransform()
            elif self._icon_kind == "reset":
                # Circular counter-clockwise reset arrow.
                arc_rect = QRectF(cx - 6.8, cy - 6.8, 13.6, 13.6)
                painter.drawArc(arc_rect, 115 * 16, -290 * 16)
                tip = QPointF(cx - 3.2, cy - 5.8)
                arrow = QPolygonF([
                    tip,
                    QPointF(tip.x() - 3.5, tip.y() - 0.5),
                    QPointF(tip.x() + 0.3, tip.y() - 3.7),
                ])
                painter.setBrush(fg)
                painter.drawPolygon(arrow)
            else:
                # Stacked queue lines + subtle dropdown chevron.
                for dy in (-4.8, -0.5, 3.8):
                    painter.drawLine(QPointF(cx - 6.5, cy + dy), QPointF(cx + 3.0, cy + dy))
                chev = QPainterPath()
                chev.moveTo(cx + 4.0, cy + 1.5)
                chev.lineTo(cx + 6.4, cy + 4.3)
                chev.lineTo(cx + 8.8, cy + 1.5)
                painter.drawPath(chev)

            if self._badge_count > 0 or self._active_indicator:
                win = self.window()
                t = palette(getattr(win, "ui_theme", "light") if win is not None else "light")
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(t["accent"]))
                if self._badge_count > 0:
                    badge_rect = QRectF(self.width() - 15.0, 2.0, 13.0, 13.0)
                    painter.drawRoundedRect(badge_rect, 6.5, 6.5)
                    f = painter.font()
                    f.setPointSize(7)
                    f.setBold(True)
                    painter.setFont(f)
                    painter.setPen(QColor(t["textOnAccent"]))
                    txt = "9+" if self._badge_count > 9 else str(self._badge_count)
                    painter.drawText(badge_rect, Qt.AlignmentFlag.AlignCenter, txt)
                else:
                    painter.drawEllipse(QPointF(self.width() - 6.5, 6.5), 3.2, 3.2)
        finally:
            painter.end()


class _MethodHelpButton(QPushButton):
    def __init__(self, parent, title_key):
        super().__init__('?', parent)
        self._title_key = title_key
        self.setObjectName('helpButton')
        self.setFixedSize(26, 26)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setStyleSheet(help_button_style())
        trans.languageChanged.connect(self._retranslate)
        self._retranslate()

    @pyqtSlot()
    def _retranslate(self):
        title = trans.t(self._title_key)
        self.setToolTip(title)
        self.setAccessibleName(title)


class _WorkspaceParameterPanel(AlgorithmParameterPanel):
    def __init__(self, group_layout, header_row_layout, control_id):
        super().__init__(group_layout.parentWidget())
        self._extra_widgets = []
        self.disclosure = QToolButton(self.parentWidget())
        self.disclosure.setObjectName('paramDisclosureButton')
        self.disclosure.setProperty('controlId', control_id)
        self.disclosure.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.disclosure.setCheckable(True)
        self.disclosure.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.disclosure.hide()
        self.hide()
        header_row_layout.addWidget(self.disclosure)
        group_layout.addWidget(self)
        self.disclosure.toggled.connect(self._show_parameters)

    def add_collapsible_widget(self, widget, layout):
        widget.hide()
        self._extra_widgets.append(widget)
        layout.addWidget(widget)

    def set_parameters(self, specs, values=None, *, inline=True):
        # OpenFocus's remaining controls live in Advanced Settings.
        super().set_parameters(specs, values,
                               visible_parameters=None if inline else ('failure_policy',))
        title = trans.t('batch_section_params')
        self.disclosure.setText(title)
        group = self.parentWidget()
        self.disclosure.setAccessibleName(f'{group.title()} · {title}')
        available = bool(self.editors)
        self.disclosure.setVisible(available)
        if not available and self.disclosure.isChecked():
            self.disclosure.setChecked(False)
        else:
            self._show_parameters(self.disclosure.isChecked())

    def _show_parameters(self, expanded):
        self.disclosure.setArrowType(
            Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow)
        visible = expanded and not self.disclosure.isHidden()
        self.setVisible(visible)
        for widget in self._extra_widgets:
            widget.setVisible(visible)


@dataclass
class RightPanelComponents:
    widget: QFrame
    splitter: QSplitter
    config_scroll: QScrollArea
    btn_reset: QPushButton
    btn_render: QPushButton
    btn_live_preview: QPushButton
    btn_enqueue: QPushButton
    btn_render_queue: QPushButton
    btn_compare: QPushButton
    btn_render_settings: QPushButton
    combo_fusion: QComboBox
    combo_align: QComboBox
    chk_base_correct: QCheckBox
    chk_exposure_match: QCheckBox
    chk_exposure_match_rgb: QCheckBox
    chk_auto_defect_repair: QCheckBox
    chk_sharpen_output: QCheckBox
    chk_reverse_order: QCheckBox
    fusion_parameter_panel: _WorkspaceParameterPanel
    registration_parameter_panel: _WorkspaceParameterPanel

    # Groups
    method_group: QGroupBox
    registration_group: QGroupBox

    source_images_label: QLabel
    file_list: QListWidget
    output_label: QLabel
    output_list: QListWidget

    # Status Panel Labels
    lbl_status_loaded: QLabel
    lbl_status_resolution: QLabel
    lbl_status_gpu: QLabel
    lbl_status_memory: QLabel
    btn_method_help: QPushButton
    btn_reg_help: QPushButton
    btn_context_help: Optional[ContextHelpBeacon] = None
    context_help_host: Optional[QWidget] = None
    btn_render_more: Optional[IconActionButton] = None
    lbl_reg_align_area: QLabel = None
    btn_reg_align_area: QPushButton = None
    btn_reg_clear_align_area: QPushButton = None

    def schedule_fit_configuration(self) -> None:
        if sip.isdeleted(self.widget):
            return
        timer = getattr(self, "_fit_config_timer", None)
        if timer is None:
            timer = QTimer(self.widget)
            timer.setSingleShot(True)
            timer.timeout.connect(self.fit_configuration)
            self._fit_config_timer = timer
        if not timer.isActive():
            timer.start(0)

    def fit_configuration(self, *, restored: bool | None = None) -> None:
        if not self.widget.isVisible():
            return
        config = self.config_scroll.widget()
        config.layout().activate()
        preferred = config.sizeHint().height()
        if restored is None and preferred == self.config_scroll.maximumHeight():
            return

        sizes = self.splitter.sizes()
        self.config_scroll.setMaximumHeight(preferred)
        if restored and sizes[0] <= preferred:
            return

        source_min = self.splitter.widget(1).minimumSizeHint().height()
        output_min = self.splitter.widget(2).minimumSizeHint().height()
        available = max(0, sum(sizes) - source_min - output_min)
        config_height = min(preferred, available)
        extra = available - config_height
        # Reclaim unused config space without resetting the user's list split.
        source_extra = max(0, sizes[1] - source_min)
        output_extra = max(0, sizes[2] - output_min)
        if restored is False or not (source_extra or output_extra):
            source_share = 3 * extra // 5
        else:
            source_share = extra * source_extra // (source_extra + output_extra)
        self.splitter.setSizes([config_height, source_min + source_share,
                                output_min + extra - source_share])



def _fill_combo(combo: QComboBox, items) -> None:
    for code, key, hint_key in items:
        combo.addItem(trans.t(key), code)
        if hint_key:
            combo.setItemData(combo.count() - 1, trans.t(hint_key),
                              Qt.ItemDataRole.ToolTipRole)


def create_right_panel(*, window=None) -> RightPanelComponents:
    right_panel = QFrame()
    right_panel.setObjectName("rightPanel")
    right_panel.setMinimumWidth(280)
    right_layout = QVBoxLayout(right_panel)
    right_layout.setContentsMargins(0, 0, 0, 0)
    right_layout.setSpacing(0)

    right_splitter = QSplitter(Qt.Orientation.Vertical)
    right_layout.addWidget(right_splitter)

    # Configuration group ----------------------------------
    config_widget = _ConfigurationContents()
    config_layout = QVBoxLayout(config_widget)
    config_layout.setContentsMargins(10, 6, 10, 8)
    config_layout.setSpacing(6)

    # Top-right interactive help beacon: click to pick, drag '?' onto any target, or hold H.
    # Placed in a hideable wrapper row so the main window can dock the beacon in the menu bar
    # corner while retaining a clean fallback when a native OS menu bar is active.
    context_help_host = QWidget(config_widget)
    beacon_row = QHBoxLayout(context_help_host)
    beacon_row.setContentsMargins(0, 0, 0, 0)
    beacon_row.addStretch(1)
    btn_context_help = ContextHelpBeacon(context_help_host)
    beacon_row.addWidget(btn_context_help)
    config_layout.addWidget(context_help_host)

    method_group = QGroupBox(trans.t('group_fusion'))
    method_layout = QVBoxLayout(method_group)
    method_layout.setContentsMargins(8, 8, 8, 8)
    method_layout.setSpacing(6)
    # 融合算法：下拉单选 + 同行参数展开开关
    from ui.algorithm_combo import fill_fusion_combo
    combo_fusion = QComboBox()
    fill_fusion_combo(combo_fusion, none_label="radio_no_fusion",
                      none_hint="radio_no_fusion_hint", window=window)
    label_recommended(combo_fusion, FUSION_DEFAULT)
    idx = combo_fusion.findData(FUSION_DEFAULT)
    combo_fusion.setCurrentIndex(max(0, idx))
    method_row_layout = QHBoxLayout()
    method_row_layout.setSpacing(6)
    method_row_layout.addWidget(combo_fusion, 1)
    method_layout.addLayout(method_row_layout)

    fusion_parameter_panel = _WorkspaceParameterPanel(
        method_layout, method_row_layout, 'fusion_parameters_toggle'
    )
    btn_method_help = _MethodHelpButton(method_group, 'help_render_title')
    method_row_layout.addWidget(btn_method_help)

    registration_group = QGroupBox(trans.t('group_registration'))
    registration_layout = QVBoxLayout(registration_group)
    registration_layout.setContentsMargins(8, 8, 8, 8)
    registration_layout.setSpacing(6)
    # 对齐算法：下拉单选 + 同行参数展开开关
    combo_align = QComboBox()
    _fill_combo(combo_align, alignment_items())
    label_recommended(combo_align, ALIGN_DEFAULT)
    idx = combo_align.findData(ALIGN_DEFAULT)
    combo_align.setCurrentIndex(max(0, idx))
    reg_row_layout = QHBoxLayout()
    reg_row_layout.setSpacing(6)
    reg_row_layout.addWidget(combo_align, 1)
    registration_layout.addLayout(reg_row_layout)
    registration_parameter_panel = _WorkspaceParameterPanel(
        registration_layout, reg_row_layout, 'registration_parameters_toggle',
    )
    btn_reg_help = _MethodHelpButton(registration_group, 'help_registration_title')
    reg_row_layout.addWidget(btn_reg_help)

    align_area_row = QWidget(registration_group)
    align_area_layout = QHBoxLayout(align_area_row)
    align_area_layout.setContentsMargins(0, 2, 0, 0)
    align_area_layout.setSpacing(6)
    lbl_reg_align_area = QLabel(trans.t('label_align_area'), align_area_row)
    lbl_reg_align_area.setToolTip(trans.t('btn_align_area_hint'))
    btn_reg_align_area = ElidingButton(trans.t('btn_align_area'), align_area_row)
    btn_reg_align_area.setObjectName("secondaryButton")
    btn_reg_align_area.setCheckable(True)
    btn_reg_align_area.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
    btn_reg_align_area.setToolTip(trans.t('btn_align_area_hint'))
    btn_reg_align_area.setProperty("controlId", "btn_reg_align_area")
    btn_reg_clear_align_area = ElidingButton(trans.t('btn_clear_align_area'), align_area_row)
    btn_reg_clear_align_area.setObjectName("secondaryButton")
    btn_reg_clear_align_area.setEnabled(False)
    btn_reg_clear_align_area.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
    btn_reg_clear_align_area.setToolTip(trans.t('btn_clear_align_area_hint'))
    btn_reg_clear_align_area.setProperty("controlId", "btn_reg_clear_align_area")
    align_area_layout.addWidget(lbl_reg_align_area)
    align_area_layout.addWidget(btn_reg_align_area, 1)
    align_area_layout.addWidget(btn_reg_clear_align_area)
    registration_parameter_panel.add_collapsible_widget(align_area_row, registration_layout)

    for _combo in (combo_fusion, combo_align):
        _combo.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        _combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        _combo.setMinimumContentsLength(10)

    config_layout.addWidget(registration_group)
    config_layout.addWidget(method_group)

    # Single-row action bar: primary Render + crisp icon controls + Queue/Compare overflow menu.
    btn_render = ElidingButton(trans.t('btn_render'), config_widget)
    btn_render.setObjectName("primaryButton")
    btn_render.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
    btn_render.setFixedHeight(34)

    btn_live_preview = IconActionButton("live_preview", trans.t('btn_live_preview'), config_widget)
    btn_live_preview.setToolTip(
        f"{trans.t('btn_live_preview')}\n{trans.t('btn_live_preview_hint')}")
    btn_live_preview.setEnabled(False)

    btn_render_settings = IconActionButton("render_settings", trans.t('render_settings_title'), config_widget)
    btn_render_settings.setToolTip(
        f"{trans.t('render_settings_title')}\n{trans.t('ctx_help_btn_render_settings_hint')}")

    btn_reset = IconActionButton("reset", trans.t('btn_reset'), config_widget)
    btn_reset.setToolTip(
        f"{trans.t('btn_reset')}\n{trans.t('ctx_help_btn_reset_hint')}")

    btn_render_more = IconActionButton("render_more", trans.t('ctx_help_btn_menu_more'), config_widget)
    btn_render_more.setToolTip(
        f"{trans.t('ctx_help_btn_menu_more')}\n{trans.t('ctx_help_btn_menu_more_hint')}")

    # Hidden backing buttons keep existing test, queue, and control-channel hooks intact.
    btn_enqueue = ElidingButton(trans.t('btn_enqueue'), config_widget)
    btn_enqueue.setObjectName("secondaryButton")
    btn_enqueue.setToolTip(
        f"{trans.t('btn_enqueue')}\n{trans.t('btn_enqueue_hint')}")
    btn_enqueue.hide()

    btn_render_queue = ElidingButton(trans.t('btn_render_queue'), config_widget)
    btn_render_queue.setObjectName("secondaryButton")
    btn_render_queue.setToolTip(
        f"{trans.t('btn_render_queue')}\n{trans.t('btn_render_queue_hint')}")
    btn_render_queue.hide()

    btn_compare = ElidingButton(trans.t('btn_compare_all'), config_widget)
    btn_compare.setObjectName("secondaryButton")
    btn_compare.setToolTip(
        f"{trans.t('btn_compare_all')}\n{trans.t('btn_compare_all_hint')}")
    btn_compare.hide()

    more_menu = QMenu(btn_render_more)

    def _populate_more_menu():
        more_menu.clear()
        for src_btn in (btn_enqueue, btn_render_queue):
            act = more_menu.addAction(src_btn.full_text())
            act.setEnabled(src_btn.isEnabled())
            if src_btn.toolTip():
                act.setToolTip(src_btn.toolTip())
            act.triggered.connect(src_btn.click)
        more_menu.addSeparator()
        act_cmp = more_menu.addAction(btn_compare.full_text())
        act_cmp.setEnabled(btn_compare.isEnabled())
        if btn_compare.toolTip():
            act_cmp.setToolTip(btn_compare.toolTip())
        act_cmp.triggered.connect(btn_compare.click)

    more_menu.aboutToShow.connect(_populate_more_menu)
    btn_render_more._popup_menu = more_menu
    btn_render_more.clicked.connect(
        lambda: more_menu.exec(btn_render_more.mapToGlobal(QPoint(0, btn_render_more.height() + 2)))
    )

    action_bar = QHBoxLayout()
    action_bar.setContentsMargins(0, 2, 0, 0)
    action_bar.setSpacing(6)
    action_bar.addWidget(btn_render, 1)
    action_bar.addWidget(btn_live_preview)
    action_bar.addWidget(btn_render_settings)
    action_bar.addWidget(btn_reset)
    action_bar.addWidget(btn_render_more)
    config_layout.addLayout(action_bar)

    # Render Settings edits a draft and applies it through these workspace
    # checkboxes so their signals and per-method state stay in sync.
    def _option(key, checked):
        box = ElidingCheckBox(trans.t(key), trans.t(key + '_hint'), right_panel)
        box.setChecked(checked)
        box.hide()
        return box

    chk_reverse_order = _option('chk_reverse_order', False)
    chk_exposure_match = _option('chk_exposure_match', True)
    chk_exposure_match_rgb = _option('chk_exposure_match_rgb', False)
    chk_auto_defect_repair = _option('chk_auto_defect_repair', False)
    chk_base_correct = _option('chk_base_correct', False)
    chk_sharpen_output = _option('chk_sharpen_output', False)

    # Any leftover height goes to the bottom of the column instead of being
    # shared between the parameter rows.
    config_layout.addStretch()
    # Let the splitter compress the block below its natural size: without a
    # scroll area the config column's minimum height was the sum of every
    # control, so the divider could not be dragged up.
    config_scroll = QScrollArea()
    config_scroll.setWidgetResizable(True)
    config_scroll.setFrameShape(QFrame.Shape.NoFrame)
    config_scroll.setHorizontalScrollBarPolicy(
        Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    config_scroll.setWidget(config_widget)
    right_splitter.addWidget(config_scroll)

    # Source list -----------------------------------------
    source_list_widget = QWidget()
    source_list_layout = QVBoxLayout(source_list_widget)
    source_list_layout.setContentsMargins(10, 10, 10, 10)
    source_images_label = QLabel(trans.t('label_source_images').format(0))
    source_images_label.setToolTip(trans.t('source_list_interaction_hint'))
    source_list_layout.addWidget(source_images_label)

    file_list = SourceListWidget()
    file_list.setIconSize(QSize(40, 40))
    file_list.setUniformItemSizes(True)
    file_list.setMinimumHeight(file_list.iconSize().height() + 8)
    file_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
    file_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
    file_list.setObjectName("sourceList")
    file_list.setFrameShape(QFrame.Shape.NoFrame)
    file_list.setToolTip(trans.t('source_list_interaction_hint'))
    # A QListWidget paints its own border under the viewport, so the visible
    # frame has to come from a wrapping card.
    file_card = QFrame()
    file_card.setObjectName("listCard")
    file_card_layout = QVBoxLayout(file_card)
    file_card_layout.setContentsMargins(1, 1, 1, 1)
    file_card_layout.addWidget(file_list)
    source_list_layout.addWidget(file_card)

    right_splitter.addWidget(source_list_widget)

    # Output list -----------------------------------------
    output_list_widget = QWidget()
    output_list_layout = QVBoxLayout(output_list_widget)
    output_list_layout.setContentsMargins(10, 10, 10, 10)
    output_label = QLabel(trans.t('label_output').format(0))
    output_header = QHBoxLayout()
    output_header.addWidget(output_label, 1)
    output_list_layout.addLayout(output_header)
    output_list = OutputListWidget()
    output_list.setIconSize(QSize(40, 40))
    output_list.setMinimumHeight(output_list.iconSize().height() + 8)
    output_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
    output_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
    output_list.setDragEnabled(True)
    output_list.setDragDropMode(QAbstractItemView.DragDropMode.DragOnly)
    output_list.setObjectName("outputList")
    output_list.setFrameShape(QFrame.Shape.NoFrame)
    output_card = QFrame()
    output_card.setObjectName("listCard")
    output_card_layout = QVBoxLayout(output_card)
    output_card_layout.setContentsMargins(1, 1, 1, 1)
    output_card_layout.addWidget(output_list)
    output_list_layout.addWidget(output_card)

    right_splitter.addWidget(output_list_widget)

    right_splitter.setStretchFactor(0, 0)
    right_splitter.setStretchFactor(1, 3)
    right_splitter.setStretchFactor(2, 3)

    # Status Panel -----------------------------------------
    status_widget = QFrame()
    status_widget.setObjectName("statusPanel")
    status_layout = QGridLayout(status_widget)
    status_layout.setContentsMargins(14, 10, 14, 10)
    status_layout.setHorizontalSpacing(18)
    status_layout.setVerticalSpacing(6)

    lbl_status_loaded = ElidingLabel(trans.t('status_loaded').format(0))
    lbl_status_gpu = _DeviceStatusLabel(trans.t('status_gpu').format('-'))
    lbl_status_resolution = ElidingLabel(trans.t('status_res').format('-'))
    lbl_status_memory = ElidingLabel(trans.t('status_ram').format('-'))

    # Keep two rows to leave room for the lists. Give the device label the
    # wider column and keep the full report in its tooltip.
    status_layout.addWidget(lbl_status_loaded, 0, 0)
    status_layout.addWidget(lbl_status_gpu, 0, 1)
    status_layout.addWidget(lbl_status_resolution, 1, 0)
    status_layout.addWidget(lbl_status_memory, 1, 1)
    status_layout.setColumnStretch(0, 4)
    status_layout.setColumnStretch(1, 5)

    right_layout.addWidget(status_widget)

    # Stable identifiers for agents, independent of QSS object names.
    for _control in ("combo_fusion", "combo_align", "fusion_parameter_panel",
                     "registration_parameter_panel", "btn_reset", "btn_render",
                     "btn_method_help", "btn_reg_help",
                     "btn_live_preview", "btn_render_more", "btn_enqueue", "btn_render_queue",
                     "btn_render_settings", "btn_compare", "chk_reverse_order",
                     "chk_exposure_match", "chk_exposure_match_rgb", "chk_base_correct",
                     "chk_auto_defect_repair", "chk_sharpen_output", "file_list", "output_list"):
        _widget = locals().get(_control)
        if _widget is not None:
            _widget.setProperty("controlId", _control)

    for _help_w, _help_topic in (
        (registration_group, "registration"),
        (method_group, "fusion"),
        (btn_reg_help, "registration"),
        (btn_method_help, "fusion"),
        (align_area_row, "align_area"),
        (btn_render, "render_action"),
        (btn_live_preview, "live_preview"),
        (btn_render_settings, "render_settings"),
        (btn_reset, "reset_defaults"),
        (btn_render_more, "render_queue"),
        (source_list_widget, "source_list"),
        (output_list_widget, "output_list"),
        (status_widget, "status_panel"),
    ):
        register_help_target(_help_w, _help_topic)

    components = RightPanelComponents(
        widget=right_panel,
        splitter=right_splitter,
        config_scroll=config_scroll,
        btn_reset=btn_reset,
        btn_render=btn_render,
        btn_live_preview=btn_live_preview,
        btn_enqueue=btn_enqueue,
        btn_render_queue=btn_render_queue,
        btn_compare=btn_compare,
        btn_render_settings=btn_render_settings,
        combo_fusion=combo_fusion,
        combo_align=combo_align,
        chk_base_correct=chk_base_correct,
        chk_exposure_match=chk_exposure_match,
        chk_exposure_match_rgb=chk_exposure_match_rgb,
        chk_auto_defect_repair=chk_auto_defect_repair,
        chk_sharpen_output=chk_sharpen_output,
        chk_reverse_order=chk_reverse_order,
        fusion_parameter_panel=fusion_parameter_panel,
        registration_parameter_panel=registration_parameter_panel,

        method_group=method_group,
        registration_group=registration_group,

        source_images_label=source_images_label,
        file_list=file_list,
        output_label=output_label,
        output_list=output_list,
        lbl_status_loaded=lbl_status_loaded,
        lbl_status_resolution=lbl_status_resolution,
        lbl_status_gpu=lbl_status_gpu,
        lbl_status_memory=lbl_status_memory,
        btn_method_help=btn_method_help,
        btn_reg_help=btn_reg_help,
        btn_context_help=btn_context_help,
        context_help_host=context_help_host,
        btn_render_more=btn_render_more,
        lbl_reg_align_area=lbl_reg_align_area,
        btn_reg_align_area=btn_reg_align_area,
        btn_reg_clear_align_area=btn_reg_clear_align_area,
    )
    config_widget.layoutChanged.connect(components.schedule_fit_configuration)
    return components


def bind_right_panel(window, components: RightPanelComponents) -> None:
    """Connect signals for the right-panel controls using the provided window."""

    if hasattr(components.output_list, "set_window"):
        components.output_list.set_window(window)

    components.combo_fusion.currentIndexChanged.connect(
        window.refresh_algorithm_parameters)
    components.combo_align.currentIndexChanged.connect(
        window.refresh_registration_parameters)
    def remember_selection(combo, attribute):
        setattr(window, attribute, combo.currentData())
        window.persist_settings()

    components.combo_fusion.activated.connect(
        lambda _index: remember_selection(components.combo_fusion, "_preferred_fusion_method"))
    components.combo_align.activated.connect(
        lambda _index: remember_selection(components.combo_align, "_preferred_alignment_method"))
    components.fusion_parameter_panel.valuesChanged.connect(
        lambda values: window.set_fusion_parameters(window.current_fusion_method(), values))
    components.registration_parameter_panel.valuesChanged.connect(
        lambda values: window.set_registration_parameters(window.current_alignment_method(), values))
    if components.btn_reg_align_area is not None and hasattr(window, "toggle_alignment_area_mode"):
        components.btn_reg_align_area.toggled.connect(window.toggle_alignment_area_mode)
    if components.btn_reg_clear_align_area is not None and hasattr(window, "clear_alignment_roi"):
        components.btn_reg_clear_align_area.clicked.connect(window.clear_alignment_roi)
    components.combo_fusion.currentIndexChanged.connect(window._update_dynamic_status)

    # 基底校正开关（消除亮度漂移）：立即持久化，渲染时读取
    components.chk_base_correct.toggled.connect(window.set_base_correct)
    # Exposure matching is remembered per method and applied before fusion.
    components.chk_exposure_match.toggled.connect(window.set_exposure_match)
    components.chk_exposure_match_rgb.toggled.connect(window.set_exposure_match_rgb)
    components.chk_auto_defect_repair.toggled.connect(window.set_auto_defect_repair)
    components.chk_sharpen_output.toggled.connect(window.set_sharpen_output)
    # 反转帧序（倒序栈）：仅影响 openfocus 族的帧序方向语义
    components.chk_reverse_order.toggled.connect(window.set_reverse_order)

    # 帮助对话框在点击时才导入：模块级导入 dialogs 会与 ui 包形成循环
    # (dialogs.about -> ui.styles -> ui/__init__ -> right_panel -> dialogs)
    def _show_method_help():
        from dialogs.help import RenderMethodHelpDialog
        dialog = RenderMethodHelpDialog(window)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.exec()

    def _show_reg_help():
        from dialogs.help import RegistrationHelpDialog
        dialog = RegistrationHelpDialog(window)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.exec()

    components.btn_method_help.clicked.connect(_show_method_help)
    components.btn_reg_help.clicked.connect(_show_reg_help)

    # clicked(bool) would deliver checked=False into start_render's
    # force_algorithm parameter, forcing need_fusion=True; drop the bool.
    components.btn_render.clicked.connect(
        lambda: window.render_manager.start_render())
    components.btn_live_preview.clicked.connect(
        lambda: getattr(window, 'open_live_preview', lambda: None)())
    components.btn_enqueue.clicked.connect(
        lambda: getattr(window, 'enqueue_render_job', lambda: None)())
    components.btn_render_queue.clicked.connect(
        lambda: getattr(window, 'show_render_queue_dialog', lambda: None)())
    components.btn_reset.clicked.connect(window.reset_to_default)
    def _show_render_settings():
        from dialogs.render_settings import RenderSettingsDialog
        if not hasattr(window, '_render_settings_dialog'):
            window._render_settings_dialog = RenderSettingsDialog(window)
        window._render_settings_dialog.exec()

    components.btn_render_settings.clicked.connect(_show_render_settings)


    window.source_manager.bind_source_actions(components.file_list)
    components.file_list.customContextMenuRequested.connect(window.source_manager.show_source_context_menu)
    components.file_list.currentRowChanged.connect(window.source_manager.sync_slider_from_list)
    components.file_list.itemChanged.connect(window.source_manager.on_item_changed)
    if hasattr(components.file_list, "batchCheckRequested"):
        batch_handler = getattr(window.source_manager, "on_batch_check_requested", None)
        if callable(batch_handler):
            components.file_list.batchCheckRequested.connect(batch_handler)
    # Plain left-drag swipe-selects contiguous rows; Ctrl+Drag temporarily enables
    # InternalMove and emits order_changed so the manager remaps the data arrays.
    order_handler = getattr(window.source_manager, "apply_list_order", None)
    if callable(order_handler):
        components.file_list.order_changed.connect(order_handler)
    components.output_list.customContextMenuRequested.connect(window.output_manager.show_output_context_menu)
    components.output_list.currentRowChanged.connect(window.output_manager.sync_output_slider_from_list)
    # Selection changes cover mouse, keyboard and programmatic navigation;
    # clicking the current row does not reload it.
    components.output_list.currentRowChanged.connect(
        window.output_manager.display_current_output_row)

    delete_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Delete), components.file_list)
    delete_shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
    delete_shortcut.activated.connect(window.source_manager.delete_selected_source_images)
    components.file_list._delete_shortcut = delete_shortcut  # keep reference alive

    delete_output_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Delete), components.output_list)
    delete_output_shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
    delete_output_shortcut.activated.connect(window.output_manager.delete_selected_output_images)
    components.output_list._delete_output_shortcut = delete_output_shortcut

    window.refresh_algorithm_parameters()
    window.refresh_registration_parameters()
