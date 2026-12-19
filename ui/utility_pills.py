"""Compact top-bar icon+label pill buttons (Command Finder & Help Beacon)."""
from __future__ import annotations

import sys
from typing import Optional

from PyQt6.QtCore import QPointF, QRectF, QSize, Qt
from PyQt6.QtGui import QColor, QPainter, QPainterPath, QPalette, QPen
from PyQt6.QtWidgets import QPushButton, QSizePolicy, QStyle, QStyleOptionButton, QStylePainter, QWidget

from locales import trans
from utils.design_tokens import PALETTES, palette


def _pill_palette(widget: QWidget, base_fg: QColor) -> dict[str, str]:
    win = widget.window()
    theme = getattr(win, "ui_theme", None)
    if isinstance(theme, str) and theme in PALETTES:
        return palette(theme)
    name = base_fg.name().lower()
    for table in PALETTES.values():
        if table["textMuted"].lower() == name:
            return table
    return palette("light" if base_fg.lightness() < 128 else "dark")


def _draw_search_glyph(painter: QPainter, cx: float, cy: float, fg: QColor) -> None:
    pen = QPen(fg, 1.55, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    r = 3.8
    ox, oy = cx - 1.15, cy - 1.15
    painter.drawEllipse(QPointF(ox, oy), r, r)
    painter.drawLine(QPointF(ox + r * 0.72, oy + r * 0.72), QPointF(cx + 4.7, cy + 4.7))


def _draw_help_circle_glyph(painter: QPainter, cx: float, cy: float, fg: QColor) -> None:
    painter.setPen(QPen(fg, 1.3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawEllipse(QPointF(cx, cy), 5.6, 5.6)

    q_path = QPainterPath()
    q_path.moveTo(cx - 1.65, cy - 1.45)
    q_path.cubicTo(cx - 1.65, cy - 3.35, cx + 1.85, cy - 3.35, cx + 1.85, cy - 1.35)
    q_path.cubicTo(cx + 1.85, cy - 0.15, cx, cy - 0.05, cx, cy + 1.05)
    painter.setPen(QPen(fg, 1.35, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
    painter.drawPath(q_path)

    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(fg)
    painter.drawEllipse(QPointF(cx, cy + 2.95), 0.85, 0.85)


class IconPillButton(QPushButton):
    """Compact rounded pill button painting a crisp vector glyph left of its label."""

    _GLYPH_BOX = 13
    _GAP = 5
    _PAD_X = 9
    _HEIGHT = 24

    def __init__(self, glyph_kind: str, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._glyph_kind = glyph_kind
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

    def sizeHint(self) -> QSize:  # noqa: N802
        fm = self.fontMetrics()
        text_w = fm.horizontalAdvance(self.text()) if self.text() else 0
        gap = self._GAP if text_w else 0
        width = self._PAD_X * 2 + self._GLYPH_BOX + gap + text_w
        height = max(self._HEIGHT, fm.height() + 6)
        return QSize(max(height, width), height)

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return self.sizeHint()

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QStylePainter(self)
        try:
            option = QStyleOptionButton()
            self.initStyleOption(option)
            option.text = ""
            painter.drawControl(QStyle.ControlElement.CE_PushButton, option)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            group = QPalette.ColorGroup.Normal if self.isEnabled() else QPalette.ColorGroup.Disabled
            base_fg = option.palette.color(group, QPalette.ColorRole.ButtonText)
            tokens = _pill_palette(self, base_fg)
            if not self.isEnabled():
                fg = QColor(tokens["textFaint"])
            elif self.isChecked():
                fg = QColor(tokens["textOnAccent"])
            elif option.state & QStyle.StateFlag.State_Sunken:
                fg = QColor(tokens["text"])
            elif option.state & QStyle.StateFlag.State_MouseOver:
                fg = QColor(tokens["accentSoftText"])
            else:
                fg = base_fg
            text = self.text()
            fm = self.fontMetrics()
            text_w = fm.horizontalAdvance(text) if text else 0
            total_w = self._GLYPH_BOX + (self._GAP + text_w if text else 0)
            start_x = (self.width() - total_w) * 0.5
            cy = self.height() * 0.5
            glyph_cx = start_x + self._GLYPH_BOX * 0.5
            if self._glyph_kind == "search":
                _draw_search_glyph(painter, glyph_cx, cy, fg)
            elif self._glyph_kind == "help_circle":
                _draw_help_circle_glyph(painter, glyph_cx, cy, fg)
            if text:
                painter.setPen(fg)
                painter.setFont(self.font())
                text_x = start_x + self._GLYPH_BOX + self._GAP
                text_rect = QRectF(text_x, 0.0, text_w + 2.0, float(self.height()))
                painter.drawText(text_rect, int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter), text)
        finally:
            painter.end()


def command_finder_shortcut_label() -> str:
    """Return the native compact shortcut badge for Command Finder."""
    return "⌘K" if sys.platform == "darwin" else "Ctrl+K"


class CommandFinderButton(IconPillButton):
    """Compact magnifying-glass + shortcut pill launching Command Finder (Ctrl+K / ⌘K)."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(glyph_kind="search", parent=parent)
        self.setObjectName("commandFinderPill")
        self.setProperty("controlId", "btn_find_command")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.retranslate()

    def retranslate(self) -> None:
        shortcut = command_finder_shortcut_label()
        title = trans.t("action_find_command").rstrip("…").rstrip(".").strip()
        hint = trans.t("find_command_hint")
        self.setText(shortcut)
        self.setAccessibleName(title)
        self.setToolTip(f"{title} ({shortcut})\n{hint}" if hint and hint != title else f"{title} ({shortcut})")
        self.updateGeometry()
