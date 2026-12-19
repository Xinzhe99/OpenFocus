from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

from PyQt6 import sip
from PyQt6.QtCore import QEvent, QPoint, QPointF, QRectF, QSize, QTimer, Qt, pyqtSignal, pyqtSlot
from PyQt6.QtGui import QColor, QKeySequence, QPainter, QPainterPath, QPalette, QPen, QPolygonF, QShortcut
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QLabel,
    QListWidget,
    QMenu,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QStyle,
    QStyleOptionButton,
    QStylePainter,
    QToolButton,
    QWidget,
)

from constants import ALIGN_DEFAULT
from core.algorithms import FUSION_DEFAULT, fusion_algorithms
from locales import trans
from ui._qt_builders import make_card, make_group, make_hbox, make_vbox
from ui.styles import HOVER_HIGHLIGHT_BUTTON_STYLE, OUTPUT_LIST_STYLE, SOURCE_LIST_STYLE  # noqa: F401
from utils.design_tokens import palette
from widgets.output_list import OutputListWidget
from widgets.source_list import SourceListWidget

if TYPE_CHECKING:
    from ui.context_help import ContextHelpBeacon

PANEL_TEXT_WIDTH = 340
PANEL_MIN_WIDTH = 316
_PANEL_H_MARGIN = 20
_LABEL_CHROME = 28
_SourceListWidget = SourceListWidget


def _right_panel_for(widget):
    parent = widget.parentWidget()
    while parent is not None:
        if parent.objectName() == "rightPanel":
            return parent
        parent = parent.parentWidget()
    return None


def _panel_label_width(panel=None) -> int:
    width = (panel.width() if panel is not None else 0) or PANEL_MIN_WIDTH
    return max(60, min(PANEL_TEXT_WIDTH, width - _PANEL_H_MARGIN - _LABEL_CHROME))


class _ElidingTextMixin:
    """Shared elided/full text accessors and resize/font event hooks."""

    def text(self) -> str:
        return self._elided_text

    def full_text(self) -> str:
        return self._full_text

    def resizeEvent(self, event):  # noqa: N802
        super().resizeEvent(event)
        self._sync_elided()

    def changeEvent(self, event):  # noqa: N802
        super().changeEvent(event)
        if event.type() in (QEvent.Type.FontChange, QEvent.Type.StyleChange, QEvent.Type.PaletteChange):
            self._cached_size_hint = None
            self._sync_elided()


class ElidingCheckBox(QCheckBox):
    """Checkbox with a full translated label and hint for the settings dialog."""

    def __init__(self, text: str = "", tooltip: str = "", parent=None):
        super().__init__(parent)
        self._full_text, self._hint, self._include_label = "", "", True
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        self.setMinimumWidth(0)
        self.set_panel_text(text, tooltip)

    def set_panel_text(self, text: str, tooltip: str = "") -> None:
        self._full_text, self._hint, self._include_label = text or "", tooltip or "", True
        self.refit()

    def set_panel_hint(self, tooltip: str, include_label: bool = True) -> None:
        self._hint, self._include_label = tooltip or "", bool(include_label)
        self.refit()

    def setText(self, text: str) -> None:  # noqa: N802
        self._full_text = text or ""
        self.refit()

    def full_text(self) -> str:
        return self._full_text

    def text(self) -> str:
        return self._full_text if getattr(self, "_dialog_label", None) is not None else super().text()

    def refit(self, width: int = None) -> None:
        if width is None:
            width = _panel_label_width(_right_panel_for(self))
        label = getattr(self, "_dialog_label", None)
        self.setAccessibleName(self._full_text)
        if label is None:
            displayed = self.fontMetrics().elidedText(self._full_text, Qt.TextElideMode.ElideRight, max(1, width))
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


class ElidingButton(_ElidingTextMixin, QPushButton):
    """A QPushButton that paints an ellipsis instead of clipping its label."""

    def __init__(self, text: str = "", parent=None):
        super().__init__("", parent)
        self._full_text, self._elided_text, self._explicit_tip = "", "", ""
        self._cached_size_hint = None
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.setStyleSheet("padding-left: 5px; padding-right: 5px;")
        self.setText(text)

    def setText(self, text: str) -> None:  # noqa: N802
        text = text or ""
        if text == self._full_text:
            return
        self._full_text = text
        self.setAccessibleName(text)
        self._cached_size_hint = None
        self._sync_elided()
        self.updateGeometry()
        self.update()

    def setToolTip(self, text: str) -> None:  # noqa: N802
        # An explicit tip stays visible even when the caption fits: callers use it to
        # disclose a path the elided caption cannot show.
        self._explicit_tip = text or ""
        if tip := text or "":
            super().setToolTip(tip)
        else:
            self._update_tooltip()

    def _update_tooltip(self) -> None:
        tip = self._explicit_tip if self._explicit_tip != self._full_text else ""
        target = tip or (self._full_text if self._elided_text != self._full_text else "")
        if self.toolTip() != target:
            super().setToolTip(target)

    def _sync_elided(self) -> None:
        displayed = _elide_to_width(self, self._full_text) if self.isVisible() else self._full_text
        if displayed != self._elided_text:
            self._elided_text = displayed
            self.update()
        self._update_tooltip()

    def setIcon(self, icon) -> None:  # noqa: N802
        self._cached_size_hint = None
        super().setIcon(icon)

    def sizeHint(self):  # noqa: N802
        # Cached: layout queries this repeatedly; invalidation hooks in changeEvent/setText/setIcon.
        if self._cached_size_hint is None:
            option = QStyleOptionButton()
            self.initStyleOption(option)
            option.text = self._full_text
            contents = self.fontMetrics().size(Qt.TextFlag.TextShowMnemonic, self._full_text)
            self._cached_size_hint = self.style().sizeFromContents(QStyle.ContentsType.CT_PushButton, option, contents, self)
        return QSize(self._cached_size_hint)

    def minimumSizeHint(self):  # noqa: N802
        hint = self.sizeHint()
        hint.setWidth(0)
        return hint

    def paintEvent(self, _event):  # noqa: N802
        painter = QStylePainter(self)
        option = QStyleOptionButton()
        self.initStyleOption(option)
        option.text = self._elided_text
        painter.drawControl(QStyle.ControlElement.CE_PushButton, option)

    def showEvent(self, event):  # noqa: N802
        super().showEvent(event)
        self._sync_elided()


def _elide_to_width(widget, text: str) -> str:
    option = QStyleOptionButton()
    widget.initStyleOption(option)
    available = widget.style().subElementRect(QStyle.SubElement.SE_PushButtonContents, option, widget).width()
    if available <= 0:
        available = widget.width() - 2
    return text if available <= 0 else widget.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, available)


def set_panel_label(button, text: str, tooltip: str = None) -> None:
    """Set a check/radio label elided to fit the fixed-width right panel."""
    if button is None or sip.isdeleted(button):
        return
    full = text or ""
    if isinstance(button, ElidingCheckBox):
        button.set_panel_text(full, tooltip or "")
        return
    button.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
    button.setMinimumWidth(0)
    button.setText(button.fontMetrics().elidedText(full, Qt.TextElideMode.ElideRight, _panel_label_width(_right_panel_for(button))))
    button.setToolTip(f"{full}\n{tooltip}" if tooltip else full)


def fusion_items():
    return (("none", "radio_no_fusion", "radio_no_fusion_hint"),) + tuple(
        (spec.id, spec.label_key, spec.hint_key) for spec in fusion_algorithms()
    )


def refresh_experimental_selectors(window):
    """Refresh labels and availability without changing selected methods."""
    from ui.algorithm_combo import apply_alignment_availability, apply_method_availability

    apply_method_availability(window.combo_fusion, fusion_algorithms(), window, ai_available=getattr(window, "_stackmff_available", None), recommended=FUSION_DEFAULT)
    apply_alignment_availability(window.combo_align, window, recommended=ALIGN_DEFAULT)


def label_recommended(combo: QComboBox, method: str) -> None:
    if (index := combo.findData(method)) >= 0:
        combo.setItemText(index, f"{combo.itemText(index)} ({trans.t('recommended')})")


class ElidingLabel(_ElidingTextMixin, QLabel):
    def __init__(self, text, *, elide_mode=Qt.TextElideMode.ElideRight, auto_tooltip=True):
        super().__init__()
        self._elide_mode, self._auto_tooltip = elide_mode, auto_tooltip
        self._full_text, self._elided_text = "", ""
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        self.setMinimumWidth(0)
        self.setText(text)

    def minimumSizeHint(self):
        return QSize(0, max(super().minimumSizeHint().height(), self.fontMetrics().height() + 2 * self.margin()))

    def sizeHint(self):
        text_w = self.fontMetrics().horizontalAdvance(self._full_text) + 2 * self.margin() + 2
        return QSize(text_w, max(super().sizeHint().height(), self.fontMetrics().height() + 2 * self.margin()))

    def setText(self, text):
        text = text or ""
        if text == self._full_text:
            return
        self._full_text = text
        self.setAccessibleName(text)
        self._sync_elided()
        self.updateGeometry()
        self.update()

    def paintEvent(self, _event):
        painter = QPainter(self)
        self.drawFrame(painter)
        rect = self.contentsRect()
        if (margin := self.margin()):
            rect = rect.adjusted(margin, margin, -margin, -margin)
        self.style().drawItemText(painter, rect, int(self.alignment()), self.palette(), self.isEnabled(), self._elided_text, self.foregroundRole())

    def _sync_elided(self):
        available = self.contentsRect().width() - 2 * self.margin()
        if available <= 0:
            elided, tip = self._full_text, ""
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
        self._icon_kind, self._badge_count, self._active_indicator = icon_kind, 0, False
        self.setObjectName("iconActionButton")
        self.setStyleSheet("")
        self.setFixedHeight(34)
        self.setMinimumWidth(36)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set_badge_count(self, count: int) -> None:
        if (count := max(0, int(count))) != self._badge_count:
            self._badge_count = count
            self.update()

    def set_active_indicator(self, active: bool) -> None:
        if (flag := bool(active)) != self._active_indicator:
            self._active_indicator = flag
            self.setProperty("activeIndicator", "true" if flag else "false")
            self.style().unpolish(self)
            self.style().polish(self)
            self.update()

    def sizeHint(self):  # noqa: N802
        return QSize(36, 36)

    def minimumSizeHint(self):  # noqa: N802
        return QSize(36, 36)

    def _update_tooltip(self) -> None:
        target = self._explicit_tip or self._full_text
        if self.toolTip() != target:
            super(ElidingButton, self).setToolTip(target)

    def _sync_elided(self) -> None:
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
            fg = option.palette.color(QPalette.ColorGroup.Normal if self.isEnabled() else QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText)
            cx, cy = self.width() * 0.5, self.height() * 0.5
            painter.setPen(QPen(fg, 1.65, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            self._draw_glyph(painter, option, cx, cy, fg)
            if self._badge_count > 0 or self._active_indicator:
                self._draw_badge(painter)
        finally:
            painter.end()

    def _draw_glyph(self, painter: QStylePainter, option: QStyleOptionButton, cx: float, cy: float, fg: QColor) -> None:
        if self._icon_kind == "live_preview":
            painter.drawPolygon(QPolygonF([QPointF(cx - 2.0, cy - 6.5), QPointF(cx + 6.5, cy - 1.5), QPointF(cx - 2.0, cy + 3.5)]))
            painter.setBrush(option.palette.color(QPalette.ColorRole.Button))
            painter.drawPolygon(QPolygonF([QPointF(cx - 5.5, cy - 3.5), QPointF(cx + 3.0, cy + 1.5), QPointF(cx - 5.5, cy + 6.5)]))
        elif self._icon_kind == "render_settings":
            painter.translate(cx, cy)
            painter.rotate(-42.0)
            painter.drawLine(QPointF(-7.0, 0.0), QPointF(2.5, 0.0))
            head = QPainterPath()
            head.moveTo(2.0, -3.5)
            for px, py in ((7.2, -3.5), (5.0, -1.3), (5.0, 1.3), (7.2, 3.5), (2.0, 3.5)):
                head.lineTo(px, py)
            painter.drawPath(head)
            painter.drawEllipse(QPointF(-7.2, 0.0), 1.6, 1.6)
            painter.resetTransform()
        elif self._icon_kind == "reset":
            painter.drawArc(QRectF(cx - 6.8, cy - 6.8, 13.6, 13.6), 115 * 16, -290 * 16)
            tip = QPointF(cx - 3.2, cy - 5.8)
            painter.setBrush(fg)
            painter.drawPolygon(QPolygonF([tip, QPointF(tip.x() - 3.5, tip.y() - 0.5), QPointF(tip.x() + 0.3, tip.y() - 3.7)]))
        else:
            for dy in (-4.8, -0.5, 3.8):
                painter.drawLine(QPointF(cx - 6.5, cy + dy), QPointF(cx + 3.0, cy + dy))
            chev = QPainterPath()
            chev.moveTo(cx + 4.0, cy + 1.5)
            chev.lineTo(cx + 6.4, cy + 4.3)
            chev.lineTo(cx + 8.8, cy + 1.5)
            painter.drawPath(chev)

    def _draw_badge(self, painter: QStylePainter) -> None:
        win = self.window()
        t = palette(getattr(win, "ui_theme", "light") if win is not None else "light")
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(t["accent"]))
        if self._badge_count > 0:
            rect = QRectF(self.width() - 15.0, 2.0, 13.0, 13.0)
            painter.drawRoundedRect(rect, 6.5, 6.5)
            f = painter.font()
            f.setPointSize(7)
            f.setBold(True)
            painter.setFont(f)
            painter.setPen(QColor(t["textOnAccent"]))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, "9+" if self._badge_count > 9 else str(self._badge_count))
        else:
            painter.drawEllipse(QPointF(self.width() - 6.5, 6.5), 3.2, 3.2)


def _make_workspace_parameter_panel(group_layout, header_row_layout, control_id, *, show_sliders: bool = False, hide_in_workspace: bool = False):
    # Imported lazily so importing ui.right_panel does not pull ui.context_help -> dialogs.help during ui.__init__.
    from ui.algorithm_parameters import AlgorithmParameterPanel

    class _WorkspaceParameterPanel(AlgorithmParameterPanel):
        def __init__(self):
            super().__init__(group_layout.parentWidget(), show_sliders=show_sliders)
            self._extra_widgets = []
            self._hide_in_workspace = bool(hide_in_workspace)
            self.disclosure = QToolButton(self.parentWidget())
            self.disclosure.setObjectName("paramDisclosureButton")
            self.disclosure.setProperty("controlId", control_id)
            self.disclosure.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            self.disclosure.setIconSize(QSize(13, 13))
            self.disclosure.setCheckable(True)
            self.disclosure.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            self.disclosure.setCursor(Qt.CursorShape.PointingHandCursor)
            self.disclosure.hide()
            self.hide()
            header_row_layout.addWidget(self.disclosure)
            group_layout.addWidget(self)
            self.disclosure.toggled.connect(self._show_parameters)
            self.sync_disclosure_icon("light")

        def sync_disclosure_icon(self, theme: str) -> None:
            from ui.studio_widgets import make_studio_icon, safe_theme
            t = palette(safe_theme(theme))
            kind = "chevron_down" if self.disclosure.isChecked() else "chevron_right"
            self.disclosure.setIcon(make_studio_icon(kind, t["accentSoftText"] if self.disclosure.isChecked() else t["textMuted"], 13))

        def add_collapsible_widget(self, widget, layout):
            widget.hide()
            self._extra_widgets.append(widget)
            layout.addWidget(widget)

        def set_parameters(self, specs, values=None, *, inline=True):
            super().set_parameters(specs, values, visible_parameters=None if inline else ("failure_policy",))
            title = trans.t("batch_section_params")
            self.disclosure.setText(title)
            self.disclosure.setAccessibleName(f"{self.parentWidget().title()} · {title}")
            available = bool(self.editors) and not self._hide_in_workspace
            self.disclosure.setVisible(available)
            if not available and self.disclosure.isChecked():
                self.disclosure.setChecked(False)
            else:
                self._show_parameters(self.disclosure.isChecked())

        def _show_parameters(self, expanded):
            win = self.window()
            self.sync_disclosure_icon(getattr(win, "ui_theme", "light") if win is not None else "light")
            visible = (not self._hide_in_workspace) and expanded and not self.disclosure.isHidden()
            self.setVisible(visible)
            for widget in self._extra_widgets:
                widget.setVisible(visible)

    return _WorkspaceParameterPanel()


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
    fusion_parameter_panel: object
    registration_parameter_panel: object
    method_group: QGroupBox
    registration_group: QGroupBox
    source_images_label: QLabel
    file_list: QListWidget
    output_label: QLabel
    output_list: QListWidget
    lbl_status_loaded: QLabel
    lbl_status_resolution: QLabel
    lbl_status_gpu: QLabel
    lbl_status_memory: QLabel
    btn_context_help: Optional[ContextHelpBeacon] = None
    context_help_host: Optional[QWidget] = None
    _last_output_count: int = 0
    _fit_output_changed: bool = False
    btn_render_more: Optional[IconActionButton] = None
    lbl_reg_align_area: QLabel = None
    btn_reg_align_area: QPushButton = None
    btn_reg_clear_align_area: QPushButton = None
    inspector_tabs: object = None
    inspector_stack: Optional[QStackedWidget] = None
    option_rows: tuple = ()
    options_group: Optional[QGroupBox] = None
    source_section: object = None
    output_section: object = None

    def update_tab_counts(self, source_count: int, output_count: int) -> None:
        tabs = self.inspector_tabs
        if tabs is not None and not sip.isdeleted(tabs):
            tabs.set_badge(1, source_count if source_count > 0 else None)
            tabs.set_badge(2, output_count if output_count > 0 else None)

    def apply_studio_theme(self, theme: str) -> None:
        if self.inspector_tabs is not None and not sip.isdeleted(self.inspector_tabs):
            self.inspector_tabs.apply_theme(theme)
        for row in self.option_rows:
            if row is not None and not sip.isdeleted(row):
                row.apply_theme(theme)
        for sec in (self.source_section, self.output_section):
            if sec is not None and not sip.isdeleted(sec) and hasattr(sec, "apply_theme"):
                sec.apply_theme(theme)
        for panel in (self.fusion_parameter_panel, self.registration_parameter_panel):
            if panel is not None and not sip.isdeleted(panel) and hasattr(panel, "sync_disclosure_icon"):
                panel.sync_disclosure_icon(theme)

    def retranslate_studio(self) -> None:
        if self.inspector_tabs is not None and not sip.isdeleted(self.inspector_tabs):
            labels = ("合成", "源帧", "输出") if trans.current_lang == "zh" else ("Stack", "Frames", "Outputs")
            self.inspector_tabs.set_labels(labels)
        if self.options_group is not None and not sip.isdeleted(self.options_group):
            self.options_group.setTitle("处理选项" if trans.current_lang == "zh" else "Options")
        for row in self.option_rows:
            if row is not None and not sip.isdeleted(row):
                row.sync_from_checkbox()
        for sec in (self.source_section, self.output_section):
            if sec is not None and not sip.isdeleted(sec) and hasattr(sec, "retranslate"):
                sec.retranslate()

    def schedule_fit_configuration(self, *, output_changed: bool = False) -> None:
        if sip.isdeleted(self.widget):
            return
        self._fit_output_changed = self._fit_output_changed or output_changed
        if (timer := getattr(self, "_fit_config_timer", None)) is None:
            timer = QTimer(self.widget)
            timer.setSingleShot(True)
            timer.timeout.connect(self._run_scheduled_fit)
            self._fit_config_timer = timer
        if not timer.isActive():
            timer.start(0)

    def _run_scheduled_fit(self) -> None:
        output_changed = self._fit_output_changed
        self._fit_output_changed = False
        self.fit_configuration(output_changed=output_changed)

    def _output_target_height(self, count: int, output_min: int, sizes, config_height: int) -> int:
        """Output-section height for *count* outputs, capped level with the source list."""
        if count <= 0:
            return output_min
        row = self.output_list.sizeHintForRow(0)
        if row <= 0:
            row = self.output_list.iconSize().height() + 8
        list_total = sum(sizes) - config_height
        return max(output_min, min(output_min + (count - 1) * row, list_total // 2))

    def fit_configuration(self, *, restored: bool | None = None, output_changed: bool = False) -> None:
        if not self.widget.isVisible():
            return
        count = self.output_list.count()
        self._last_output_count = count
        if self.inspector_stack is not None:
            self.update_tab_counts(self.file_list.count(), count)
            return
        config = self.config_scroll.widget()
        config.layout().activate()
        preferred = config.sizeHint().height()
        if restored is None and not output_changed and preferred == self.config_scroll.maximumHeight():
            return

        sizes = self.splitter.sizes()
        if len(sizes) < 3:
            return
        self.config_scroll.setMaximumHeight(preferred)
        if restored and sizes[0] <= preferred:
            return

        source_min = self.splitter.widget(1).minimumSizeHint().height()
        output_min = self.splitter.widget(2).minimumSizeHint().height()
        available = max(0, sum(sizes) - source_min - output_min)
        config_height = min(preferred, available)
        if output_changed:
            target = self._output_target_height(count, output_min, sizes, config_height)
            if count == 0:
                output_height = output_min
            elif count >= self._last_output_count:
                output_height = max(sizes[2], target)
            else:
                output_height = min(sizes[2], target)
            list_total = sum(sizes) - config_height
            output_height = max(output_min, min(output_height, list_total - source_min))
            self.splitter.setSizes([config_height, list_total - output_height, output_height])
            return

        extra = available - config_height
        source_extra, output_extra = max(0, sizes[1] - source_min), max(0, sizes[2] - output_min)
        source_share = (3 * extra // 5) if (restored is False or not (source_extra or output_extra)) else (
            extra * source_extra // (source_extra + output_extra)
        )
        self.splitter.setSizes([config_height, source_min + source_share, output_min + extra - source_share])


def _create_method_group(title_key: str, populate_fn, default_id: str, param_control_id: str, *, show_sliders: bool = False, hide_in_workspace: bool = False):
    group, layout = make_group(trans.t(title_key), margins=(0, 2, 0, 0), spacing=8)
    combo = QComboBox()
    populate_fn(combo)
    label_recommended(combo, default_id)
    combo.setCurrentIndex(max(0, combo.findData(default_id)))
    combo.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
    combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    combo.setMinimumContentsLength(10)
    row = make_hbox(margins=0, spacing=6)
    row.addWidget(combo, 1)
    layout.addLayout(row)
    param_panel = _make_workspace_parameter_panel(layout, row, param_control_id, show_sliders=show_sliders, hide_in_workspace=hide_in_workspace)
    return group, layout, combo, param_panel


def _wrap_list_section(list_widget: QListWidget, *, object_name: str, tooltip_key: str, header_widget: QWidget):
    section = QWidget()
    layout = make_vbox(section, margins=(12, 8, 12, 8), spacing=6)
    header_widget.setObjectName("sectionHeader")
    if object_name == "outputList":
        header_row = make_hbox(margins=0, spacing=6)
        header_row.addWidget(header_widget, 1)
        layout.addLayout(header_row)
    else:
        header_widget.setToolTip(trans.t(tooltip_key))
        layout.addWidget(header_widget)

    list_widget.setIconSize(QSize(40, 40))
    list_widget.setMinimumHeight(list_widget.iconSize().height() + 8)
    list_widget.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
    list_widget.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
    list_widget.setObjectName(object_name)
    list_widget.setFrameShape(QFrame.Shape.NoFrame)
    list_widget.setToolTip(trans.t(tooltip_key))

    card, card_layout = make_card("listCard", margins=1, spacing=0)
    card_layout.addWidget(list_widget)
    layout.addWidget(card)
    return section


def create_right_panel(*, window=None) -> RightPanelComponents:
    from ui.algorithm_combo import fill_alignment_combo, fill_fusion_combo
    from ui.context_help import ContextHelpBeacon, register_help_target
    from ui.studio_widgets import AnimatedSegmentedControl, ToggleOptionRow

    right_panel = QFrame()
    right_panel.setObjectName("rightPanel")
    right_panel.setMinimumWidth(PANEL_MIN_WIDTH)
    right_layout = make_vbox(right_panel, margins=0, spacing=0)

    tab_bar_wrap = QWidget(right_panel)
    tab_bar_layout = make_hbox(tab_bar_wrap, margins=(14, 12, 14, 8), spacing=0)
    tab_labels = ("合成", "源帧", "输出") if trans.current_lang == "zh" else ("Stack", "Frames", "Outputs")
    inspector_tabs = AnimatedSegmentedControl(tab_labels, compact=True, parent=tab_bar_wrap)
    tab_bar_layout.addWidget(inspector_tabs)
    right_layout.addWidget(tab_bar_wrap)

    right_splitter = QSplitter(Qt.Orientation.Vertical)
    right_layout.addWidget(right_splitter, 1)

    inspector_stack = QStackedWidget(right_splitter)
    right_splitter.addWidget(inspector_stack)

    config_widget = _ConfigurationContents()
    config_layout = make_vbox(config_widget, margins=(14, 4, 14, 14), spacing=12)

    context_help_host = QWidget(config_widget)
    beacon_row = make_hbox(context_help_host, margins=0, spacing=0)
    beacon_row.addStretch(1)
    btn_context_help = ContextHelpBeacon(context_help_host)
    beacon_row.addWidget(btn_context_help)
    config_layout.addWidget(context_help_host)

    method_group, _, combo_fusion, fusion_parameter_panel = _create_method_group(
        "group_fusion",
        lambda c: fill_fusion_combo(c, none_label="radio_no_fusion", none_hint="radio_no_fusion_hint", window=window),
        FUSION_DEFAULT, "fusion_parameters_toggle", show_sliders=True,
    )
    registration_group, registration_layout, combo_align, registration_parameter_panel = _create_method_group(
        "group_registration", lambda c: fill_alignment_combo(
            c, window, include_current=getattr(window, "_preferred_alignment_method", None), crop_only=True),
        ALIGN_DEFAULT, "registration_parameters_toggle", hide_in_workspace=True,
    )

    def _eliding_btn(parent, text_key: str, *, obj_name: str, hint_key: str | None = None,
                     ctrl_id: str | None = None, policy=None, checkable: bool = False,
                     enabled: bool = True, hidden: bool = False) -> ElidingButton:
        btn = ElidingButton(trans.t(text_key), parent)
        btn.setObjectName(obj_name)
        if checkable:
            btn.setCheckable(True)
        btn.setEnabled(enabled)
        if policy is not None:
            btn.setSizePolicy(policy, QSizePolicy.Policy.Fixed)
        if hint_key:
            tip = trans.t(hint_key)
            btn.setToolTip(f"{trans.t(text_key)}\n{tip}" if hidden else tip)
        if ctrl_id:
            btn.setProperty("controlId", ctrl_id)
        if hidden:
            btn.hide()
        return btn

    config_layout.addWidget(registration_group)
    config_layout.addWidget(method_group)

    chks = {}
    for key, checked in (
        ("chk_reverse_order", False), ("chk_exposure_match", True), ("chk_exposure_match_rgb", False),
        ("chk_auto_defect_repair", False), ("chk_base_correct", False), ("chk_sharpen_output", False),
    ):
        box = ElidingCheckBox(trans.t(key), trans.t(key + "_hint"), right_panel)
        box.setChecked(checked)
        box.hide()
        chks[key] = box

    options_group, options_layout = make_group(
        "处理选项" if trans.current_lang == "zh" else "Options", margins=(0, 2, 0, 0), spacing=6
    )
    option_rows = []
    for opt_key in ("chk_exposure_match", "chk_auto_defect_repair", "chk_sharpen_output", "chk_reverse_order"):
        row_widget = ToggleOptionRow(chks[opt_key], options_group)
        options_layout.addWidget(row_widget)
        option_rows.append(row_widget)
    config_layout.addWidget(options_group)
    config_layout.addStretch(1)

    config_scroll = QScrollArea()
    config_scroll.setWidgetResizable(True)
    config_scroll.setFrameShape(QFrame.Shape.NoFrame)
    config_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    config_scroll.setWidget(config_widget)
    inspector_stack.addWidget(config_scroll)

    from ui.studio_panels import OutputGallerySection, SourceFramesSection

    source_images_label = QLabel(trans.t("label_source_images").format(0))
    file_list = SourceListWidget()
    file_list.setUniformItemSizes(True)
    source_list_widget = SourceFramesSection(file_list, source_images_label)
    inspector_stack.addWidget(source_list_widget)

    output_label = QLabel(trans.t("label_output").format(0))
    output_list = OutputListWidget()
    output_list.setDragEnabled(True)
    output_list.setDragDropMode(QAbstractItemView.DragDropMode.DragOnly)
    output_list_widget = OutputGallerySection(output_list, output_label, window=window)
    inspector_stack.addWidget(output_list_widget)

    inspector_tabs.currentIndexChanged.connect(inspector_stack.setCurrentIndex)

    dock = QFrame(right_panel)
    dock.setObjectName("inspectorDock")
    dock_layout = make_vbox(dock, margins=(14, 12, 14, 12), spacing=8)

    btn_render = _eliding_btn(dock, "btn_render", obj_name="primaryButton", policy=QSizePolicy.Policy.Expanding)
    btn_render.setFixedHeight(38)
    dock_layout.addWidget(btn_render)

    def _icon_btn(kind: str, label_key: str, hint_key: str, *, enabled: bool = True) -> IconActionButton:
        btn = IconActionButton(kind, trans.t(label_key), dock)
        btn.setToolTip(f"{trans.t(label_key)}\n{trans.t(hint_key)}")
        btn.setEnabled(enabled)
        return btn

    btn_live_preview = _icon_btn("live_preview", "btn_live_preview", "btn_live_preview_hint", enabled=False)
    btn_render_settings = _icon_btn("render_settings", "render_settings_title", "ctx_help_btn_render_settings_hint")
    btn_reset = _icon_btn("reset", "btn_reset", "ctx_help_btn_reset_hint")
    btn_render_more = _icon_btn("render_more", "ctx_help_btn_menu_more", "ctx_help_btn_menu_more_hint")

    btn_enqueue = _eliding_btn(dock, "btn_enqueue", obj_name="secondaryButton", hint_key="btn_enqueue_hint", hidden=True)
    btn_render_queue = _eliding_btn(dock, "btn_render_queue", obj_name="secondaryButton", hint_key="btn_render_queue_hint", hidden=True)
    btn_compare = _eliding_btn(dock, "btn_compare_all", obj_name="secondaryButton", hint_key="btn_compare_all_hint", hidden=True)

    more_menu = QMenu(btn_render_more)

    def _populate_more_menu():
        more_menu.clear()
        for src_btn in (btn_enqueue, btn_render_queue, None, btn_compare):
            if src_btn is None:
                more_menu.addSeparator()
                continue
            act = more_menu.addAction(src_btn.full_text())
            act.setEnabled(src_btn.isEnabled())
            if src_btn.toolTip():
                act.setToolTip(src_btn.toolTip())
            act.triggered.connect(src_btn.click)

    more_menu.aboutToShow.connect(_populate_more_menu)
    btn_render_more._popup_menu = more_menu
    btn_render_more.clicked.connect(lambda: more_menu.exec(btn_render_more.mapToGlobal(QPoint(0, btn_render_more.height() + 2))))

    action_bar = make_hbox(margins=0, spacing=8)
    for btn in (btn_live_preview, btn_render_settings, btn_reset, btn_render_more):
        action_bar.addWidget(btn, 1)
    dock_layout.addLayout(action_bar)
    right_layout.addWidget(dock)

    status_wrap = QWidget(right_panel)
    status_wrap_layout = make_vbox(status_wrap, margins=(14, 0, 14, 12), spacing=0)
    status_widget = QFrame(status_wrap)
    status_widget.setObjectName("statusPanel")
    status_layout = QGridLayout(status_widget)
    status_layout.setContentsMargins(12, 9, 12, 9)
    status_layout.setHorizontalSpacing(12)
    status_layout.setVerticalSpacing(4)

    lbl_status_loaded = ElidingLabel(trans.t("status_loaded").format(0))
    lbl_status_gpu = _DeviceStatusLabel(trans.t("status_gpu").format("-"))
    lbl_status_resolution = ElidingLabel(trans.t("status_res").format("-"))
    lbl_status_memory = ElidingLabel(trans.t("status_ram").format("-"))
    for row, col, lbl in ((0, 0, lbl_status_loaded), (0, 1, lbl_status_gpu), (1, 0, lbl_status_resolution), (1, 1, lbl_status_memory)):
        status_layout.addWidget(lbl, row, col)
    status_layout.setColumnStretch(0, 4)
    status_layout.setColumnStretch(1, 5)
    status_wrap_layout.addWidget(status_widget)
    right_layout.addWidget(status_wrap)

    control_widgets = {
        "combo_fusion": combo_fusion, "combo_align": combo_align,
        "fusion_parameter_panel": fusion_parameter_panel, "registration_parameter_panel": registration_parameter_panel,
        "btn_reset": btn_reset, "btn_render": btn_render,
        "btn_live_preview": btn_live_preview, "btn_render_more": btn_render_more,
        "btn_enqueue": btn_enqueue, "btn_render_queue": btn_render_queue, "btn_render_settings": btn_render_settings,
        "btn_compare": btn_compare, "file_list": file_list, "output_list": output_list, **chks,
    }
    for control_id, widget in control_widgets.items():
        widget.setProperty("controlId", control_id)

    register_help_target(registration_group, "registration")
    register_help_target(method_group, "fusion")
    register_help_target(btn_render, "render_action")
    register_help_target(btn_live_preview, "live_preview")
    register_help_target(btn_render_settings, "render_settings")
    register_help_target(btn_reset, "reset_defaults")
    register_help_target(btn_render_more, "render_queue")
    register_help_target(source_list_widget, "source_list")
    register_help_target(output_list_widget, "output_list")
    register_help_target(status_widget, "status_panel")

    components = RightPanelComponents(
        widget=right_panel, splitter=right_splitter, config_scroll=config_scroll,
        btn_reset=btn_reset, btn_render=btn_render, btn_live_preview=btn_live_preview,
        btn_enqueue=btn_enqueue, btn_render_queue=btn_render_queue, btn_compare=btn_compare,
        btn_render_settings=btn_render_settings, combo_fusion=combo_fusion, combo_align=combo_align,
        fusion_parameter_panel=fusion_parameter_panel, registration_parameter_panel=registration_parameter_panel,
        method_group=method_group, registration_group=registration_group,
        source_images_label=source_images_label, file_list=file_list,
        output_label=output_label, output_list=output_list,
        lbl_status_loaded=lbl_status_loaded, lbl_status_resolution=lbl_status_resolution,
        lbl_status_gpu=lbl_status_gpu, lbl_status_memory=lbl_status_memory,
        btn_context_help=btn_context_help, context_help_host=context_help_host,
        btn_render_more=btn_render_more,
        inspector_tabs=inspector_tabs, inspector_stack=inspector_stack,
        option_rows=tuple(option_rows), options_group=options_group,
        source_section=source_list_widget, output_section=output_list_widget,
        **chks,
    )
    config_widget.layoutChanged.connect(components.schedule_fit_configuration)
    output_model = output_list.model()
    for signal in (output_model.rowsInserted, output_model.rowsRemoved, output_model.modelReset):
        signal.connect(lambda *_a: components.schedule_fit_configuration(output_changed=True))
    return components


def bind_right_panel(window, components: RightPanelComponents) -> None:
    """Connect signals for the right-panel controls using the provided window."""
    if hasattr(components.output_list, "set_window"):
        components.output_list.set_window(window)

    def remember_selection(combo, attribute):
        setattr(window, attribute, combo.currentData())
        window.persist_settings()

    def _show_render_settings():
        from dialogs.render_settings import RenderSettingsDialog
        if not hasattr(window, "_render_settings_dialog"):
            window._render_settings_dialog = RenderSettingsDialog(window)
        window._render_settings_dialog.exec()

    connections = [
        (components.combo_fusion.currentIndexChanged, window.refresh_algorithm_parameters),
        (components.combo_align.currentIndexChanged, window.refresh_registration_parameters),
        (components.combo_fusion.activated, lambda _i: remember_selection(components.combo_fusion, "_preferred_fusion_method")),
        (components.combo_align.activated, lambda _i: remember_selection(components.combo_align, "_preferred_alignment_method")),
        (components.fusion_parameter_panel.valuesChanged, lambda v: window.set_fusion_parameters(window.current_fusion_method(), v)),
        (components.registration_parameter_panel.valuesChanged, lambda v: window.set_registration_parameters(window.current_alignment_method(), v)),
        (components.combo_fusion.currentIndexChanged, window._update_dynamic_status),
        (components.chk_base_correct.toggled, window.set_base_correct),
        (components.chk_exposure_match.toggled, window.set_exposure_match),
        (components.chk_exposure_match_rgb.toggled, window.set_exposure_match_rgb),
        (components.chk_auto_defect_repair.toggled, window.set_auto_defect_repair),
        (components.chk_sharpen_output.toggled, window.set_sharpen_output),
        (components.chk_reverse_order.toggled, window.set_reverse_order),
        (components.btn_render.clicked, lambda: window.render_manager.start_render()),
        (components.btn_live_preview.clicked, lambda: getattr(window, "open_live_preview", lambda: None)()),
        (components.btn_enqueue.clicked, lambda: getattr(window, "enqueue_render_job", lambda: None)()),
        (components.btn_render_queue.clicked, lambda: getattr(window, "show_render_queue_dialog", lambda: None)()),
        (components.btn_reset.clicked, window.reset_to_default),
        (components.btn_render_settings.clicked, _show_render_settings),
        (components.file_list.customContextMenuRequested, window.source_manager.show_source_context_menu),
        (components.file_list.currentRowChanged, window.source_manager.sync_slider_from_list),
        (components.file_list.itemChanged, window.source_manager.on_item_changed),
        (components.output_list.customContextMenuRequested, window.output_manager.show_output_context_menu),
        (components.output_list.currentRowChanged, window.output_manager.sync_output_slider_from_list),
        (components.output_list.currentRowChanged, window.output_manager.display_current_output_row),
    ]
    if components.btn_reg_align_area is not None and hasattr(window, "toggle_alignment_area_mode"):
        connections.append((components.btn_reg_align_area.toggled, window.toggle_alignment_area_mode))
    if components.btn_reg_clear_align_area is not None and hasattr(window, "clear_alignment_roi"):
        connections.append((components.btn_reg_clear_align_area.clicked, window.clear_alignment_roi))
    if hasattr(components.file_list, "batchCheckRequested") and callable(batch_handler := getattr(window.source_manager, "on_batch_check_requested", None)):
        connections.append((components.file_list.batchCheckRequested, batch_handler))
    if callable(order_handler := getattr(window.source_manager, "apply_list_order", None)):
        connections.append((components.file_list.order_changed, order_handler))

    for sig, slot in connections:
        sig.connect(slot)

    window.source_manager.bind_source_actions(components.file_list)
    delete_output_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Delete), components.output_list)
    delete_output_shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
    delete_output_shortcut.activated.connect(window.output_manager.delete_selected_output_images)
    components.output_list._delete_output_shortcut = delete_output_shortcut

    window.refresh_algorithm_parameters()
    window.refresh_registration_parameters()
