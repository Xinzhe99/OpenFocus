"""Modern studio UI primitives: animated segmented control, toggle switch, glass HUD and vector icons."""
from __future__ import annotations

import ctypes
import math
import sys

from PyQt6.QtCore import QEasingCurve, QPointF, QRectF, QSize, Qt, QVariantAnimation, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QIcon, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap
from PyQt6.QtWidgets import QFrame, QGraphicsDropShadowEffect, QHBoxLayout, QLabel, QSizePolicy, QWidget

from utils.design_tokens import WEIGHT, palette

_THEMES = ("light", "dark", "gray")


def safe_theme(theme: str | None) -> str:
    return theme if theme in _THEMES else "light"


def resolve_widget_theme(widget: QWidget | None, fallback: str | None = None) -> str:
    if widget is not None:
        win = widget.window()
        if win is not None and (wt := getattr(win, "ui_theme", None)) in _THEMES:
            return wt
    if fallback in _THEMES:
        return fallback
    import ui.styles as styles
    return safe_theme(getattr(styles, "CURRENT_THEME", "light"))


def draw_studio_icon(painter: QPainter, kind: str, cx: float, cy: float, color: QColor, stroke: float = 1.6) -> None:
    """Paint one crisp monochrome linear glyph from the unified studio icon set."""
    pen = QPen(color, stroke, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    if kind == "folder":
        path = QPainterPath()
        path.moveTo(cx - 7.0, cy - 4.2)
        path.lineTo(cx - 2.2, cy - 4.2)
        path.lineTo(cx - 0.5, cy - 2.2)
        path.lineTo(cx + 7.0, cy - 2.2)
        path.lineTo(cx + 7.0, cy + 5.2)
        path.lineTo(cx - 7.0, cy + 5.2)
        path.closeSubpath()
        painter.drawPath(path)
    elif kind == "batch":
        for dx, dy in ((-5.6, -5.6), (1.2, -5.6), (-5.6, 1.2), (1.2, 1.2)):
            painter.drawRoundedRect(QRectF(cx + dx, cy + dy, 4.4, 4.4), 1.2, 1.2)
    elif kind == "search":
        painter.drawEllipse(QPointF(cx - 1.2, cy - 1.2), 4.6, 4.6)
        painter.drawLine(QPointF(cx + 2.2, cy + 2.2), QPointF(cx + 5.8, cy + 5.8))
    elif kind == "sun":
        painter.drawEllipse(QPointF(cx, cy), 3.2, 3.2)
        for i in range(8):
            angle = i * math.pi / 4.0
            painter.drawLine(
                QPointF(cx + 5.5 * math.cos(angle), cy + 5.5 * math.sin(angle)),
                QPointF(cx + 7.2 * math.cos(angle), cy + 7.2 * math.sin(angle)),
            )
    elif kind == "moon":
        path = QPainterPath()
        path.moveTo(cx + 1.2, cy - 6.2)
        path.arcTo(QRectF(cx - 6.2, cy - 6.2, 12.4, 12.4), 75, 220)
        path.arcTo(QRectF(cx - 2.5, cy - 6.8, 10.5, 10.5), 255, -155)
        path.closeSubpath()
        painter.drawPath(path)
    elif kind == "contrast":
        painter.drawEllipse(QPointF(cx, cy), 6.2, 6.2)
        painter.setBrush(color)
        path = QPainterPath()
        path.moveTo(cx, cy - 6.2)
        path.arcTo(QRectF(cx - 6.2, cy - 6.2, 12.4, 12.4), 90, -180)
        path.closeSubpath()
        painter.drawPath(path)
    elif kind == "settings":
        painter.drawEllipse(QPointF(cx, cy), 2.7, 2.7)
        painter.drawEllipse(QPointF(cx, cy), 6.0, 6.0)
        for i in range(4):
            angle = i * math.pi / 2.0
            painter.drawLine(
                QPointF(cx + 6.0 * math.cos(angle), cy + 6.0 * math.sin(angle)),
                QPointF(cx + 7.6 * math.cos(angle), cy + 7.6 * math.sin(angle)),
            )
    elif kind == "brush":
        painter.drawLine(QPointF(cx + 5.4, cy - 5.8), QPointF(cx - 1.2, cy + 0.8))
        painter.drawEllipse(QPointF(cx - 4.0, cy + 3.6), 2.5, 2.5)
    elif kind == "depth":
        top, left, right, mid = QPointF(cx, cy - 6.4), QPointF(cx - 6.4, cy - 2.8), QPointF(cx + 6.4, cy - 2.8), QPointF(cx, cy + 0.8)
        painter.drawPolygon([top, right, mid, left])
        painter.drawLine(left + QPointF(0, 3.6), mid + QPointF(0, 3.6))
        painter.drawLine(right + QPointF(0, 3.6), mid + QPointF(0, 3.6))
    elif kind == "compass":
        painter.drawEllipse(QPointF(cx, cy), 6.5, 6.5)
        needle = QPainterPath()
        needle.moveTo(cx + 2.8, cy - 2.8)
        needle.lineTo(cx + 0.8, cy + 0.8)
        needle.lineTo(cx - 2.8, cy + 2.8)
        needle.lineTo(cx - 0.8, cy - 0.8)
        needle.closeSubpath()
        painter.drawPath(needle)
    elif kind == "sidebar":
        painter.drawRoundedRect(QRectF(cx - 7.0, cy - 5.5, 14.0, 11.0), 2.0, 2.0)
        painter.drawLine(QPointF(cx + 2.2, cy - 5.5), QPointF(cx + 2.2, cy + 5.5))
    elif kind == "play":
        path = QPainterPath()
        path.moveTo(cx - 3.6, cy - 5.2)
        path.lineTo(cx + 5.4, cy)
        path.lineTo(cx - 3.6, cy + 5.2)
        path.closeSubpath()
        painter.setBrush(color)
        painter.drawPath(path)
    elif kind == "sparkles":
        for ox, oy, r in ((-1.8, 0.8, 5.2), (4.6, -4.4, 2.4)):
            p = QPainterPath()
            p.moveTo(cx + ox, cy + oy - r)
            p.quadTo(cx + ox, cy + oy, cx + ox + r, cy + oy)
            p.quadTo(cx + ox, cy + oy, cx + ox, cy + oy + r)
            p.quadTo(cx + ox, cy + oy, cx + ox - r, cy + oy)
            p.quadTo(cx + ox, cy + oy, cx + ox, cy + oy - r)
            painter.drawPath(p)
    elif kind == "export":
        painter.drawLine(QPointF(cx, cy + 2.5), QPointF(cx, cy - 6.0))
        painter.drawLine(QPointF(cx - 3.5, cy - 2.5), QPointF(cx, cy - 6.0))
        painter.drawLine(QPointF(cx + 3.5, cy - 2.5), QPointF(cx, cy - 6.0))
        path = QPainterPath()
        path.moveTo(cx - 6.2, cy + 1.5)
        path.lineTo(cx - 6.2, cy + 5.8)
        path.lineTo(cx + 6.2, cy + 5.8)
        path.lineTo(cx + 6.2, cy + 1.5)
        painter.drawPath(path)
    elif kind == "sliders":
        for dy, kx in ((-4.2, -2.0), (0.0, 2.8), (4.2, -1.0)):
            painter.drawLine(QPointF(cx - 6.5, cy + dy), QPointF(cx + 6.5, cy + dy))
            painter.setBrush(color)
            painter.drawEllipse(QPointF(cx + kx, cy + dy), 1.8, 1.8)
            painter.setBrush(Qt.BrushStyle.NoBrush)
    elif kind == "target":
        painter.drawEllipse(QPointF(cx, cy), 6.2, 6.2)
        painter.drawEllipse(QPointF(cx, cy), 2.4, 2.4)
    elif kind == "rocket":
        painter.drawEllipse(QPointF(cx, cy), 5.8, 5.8)
        painter.drawLine(QPointF(cx, cy + 3.0), QPointF(cx, cy - 3.0))
        painter.drawLine(QPointF(cx - 2.6, cy - 0.5), QPointF(cx, cy - 3.2))
        painter.drawLine(QPointF(cx + 2.6, cy - 0.5), QPointF(cx, cy - 3.2))
    elif kind == "code":
        painter.drawLine(QPointF(cx - 2.8, cy - 4.0), QPointF(cx - 6.6, cy))
        painter.drawLine(QPointF(cx - 6.6, cy), QPointF(cx - 2.8, cy + 4.0))
        painter.drawLine(QPointF(cx + 2.8, cy - 4.0), QPointF(cx + 6.6, cy))
        painter.drawLine(QPointF(cx + 6.6, cy), QPointF(cx + 2.8, cy + 4.0))
    elif kind == "image":
        painter.drawRoundedRect(QRectF(cx - 6.8, cy - 5.2, 13.6, 10.4), 1.8, 1.8)
        painter.drawEllipse(QPointF(cx - 2.6, cy - 1.8), 1.2, 1.2)
        painter.drawLine(QPointF(cx - 5.2, cy + 4.2), QPointF(cx - 0.5, cy + 0.2))
        painter.drawLine(QPointF(cx - 0.5, cy + 0.2), QPointF(cx + 5.2, cy + 4.2))
    elif kind == "chevron_left":
        painter.drawLine(QPointF(cx + 2.0, cy - 4.2), QPointF(cx - 2.4, cy))
        painter.drawLine(QPointF(cx - 2.4, cy), QPointF(cx + 2.0, cy + 4.2))
    elif kind == "chevron_right":
        painter.drawLine(QPointF(cx - 2.0, cy - 4.2), QPointF(cx + 2.4, cy))
        painter.drawLine(QPointF(cx + 2.4, cy), QPointF(cx - 2.0, cy + 4.2))
    elif kind == "chevron_down":
        painter.drawLine(QPointF(cx - 4.2, cy - 2.0), QPointF(cx, cy + 2.4))
        painter.drawLine(QPointF(cx, cy + 2.4), QPointF(cx + 4.2, cy - 2.0))
    elif kind == "compare":
        painter.drawRoundedRect(QRectF(cx - 6.8, cy - 5.0, 5.2, 10.0), 1.3, 1.3)
        painter.drawRoundedRect(QRectF(cx + 1.6, cy - 5.0, 5.2, 10.0), 1.3, 1.3)
        painter.drawLine(QPointF(cx, cy - 6.8), QPointF(cx, cy + 6.8))
    elif kind == "stack":
        painter.drawRoundedRect(QRectF(cx - 9.0, cy - 6.5, 14.0, 10.5), 2.4, 2.4)
        painter.drawRoundedRect(QRectF(cx - 5.0, cy - 2.5, 14.0, 10.5), 2.4, 2.4)
        painter.drawLine(QPointF(cx - 2.0, cy + 3.0), QPointF(cx + 5.0, cy + 3.0))
    elif kind == "layers":
        top = QPointF(cx, cy - 6.4)
        right = QPointF(cx + 6.6, cy - 2.8)
        mid = QPointF(cx, cy + 0.8)
        left = QPointF(cx - 6.6, cy - 2.8)
        painter.drawPolygon([top, right, mid, left])
        for dy in (3.0, 5.8):
            p = QPainterPath()
            p.moveTo(cx - 6.6, cy - 2.8 + dy)
            p.lineTo(cx, cy + 0.8 + dy)
            p.lineTo(cx + 6.6, cy - 2.8 + dy)
            painter.drawPath(p)
    else:
        painter.drawEllipse(QPointF(cx, cy), 5.5, 5.5)


def make_studio_icon(kind: str, color: str, size: int = 18, *, disabled_color: str | None = None) -> QIcon:
    icon = QIcon()
    dpr = 2.0
    px = int(size * dpr)
    modes = [(QIcon.Mode.Normal, color), (QIcon.Mode.Active, color), (QIcon.Mode.Selected, color)]
    if disabled_color:
        modes.append((QIcon.Mode.Disabled, disabled_color))
    for mode, col in modes:
        pix = QPixmap(px, px)
        pix.setDevicePixelRatio(dpr)
        pix.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pix)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            draw_studio_icon(painter, kind, size / 2.0, size / 2.0, QColor(col))
        finally:
            painter.end()
        icon.addPixmap(pix, mode)
    return icon


class AnimatedSegmentedControl(QWidget):
    """Apple / Linear style segmented pill with animated sliding active indicator."""

    currentIndexChanged = pyqtSignal(int)

    def __init__(self, labels: list[str] | tuple[str, ...], *, compact: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._labels = list(labels)
        self._badges: list[int | None] = [None] * len(self._labels)
        self._enabled: list[bool] = [True] * len(self._labels)
        self._index = 0
        self._hover_index = -1
        self._pill_pos = 0.0
        self._compact = compact
        self._theme: str | None = None
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        h = 32
        self.setFixedHeight(h)
        self.setSizePolicy(QSizePolicy.Policy.Expanding if compact else QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)

        self._anim = QVariantAnimation(self)
        self._anim.setDuration(180)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.valueChanged.connect(self._on_anim_step)

    def hideEvent(self, event) -> None:  # noqa: N802
        self._anim.stop()
        super().hideEvent(event)

    def _on_anim_step(self, value) -> None:
        self._pill_pos = float(value)
        self.update()

    def current_index(self) -> int:
        return self._index

    def set_labels(self, labels: list[str] | tuple[str, ...]) -> None:
        self._labels = list(labels)
        if len(self._badges) != len(self._labels):
            self._badges = [None] * len(self._labels)
        if len(self._enabled) != len(self._labels):
            self._enabled = [True] * len(self._labels)
        self.updateGeometry()
        self.update()

    def set_badge(self, index: int, count: int | None) -> None:
        if 0 <= index < len(self._badges) and self._badges[index] != count:
            self._badges[index] = count
            self.updateGeometry()
            self.update()

    def set_item_enabled(self, index: int, enabled: bool) -> None:
        if 0 <= index < len(self._enabled):
            self._enabled[index] = bool(enabled)
            self.update()

    def set_current_index(self, index: int, *, animate: bool = True, emit: bool = False) -> None:
        if not (0 <= index < len(self._labels)) or index == self._index:
            return
        self._index = index
        if animate and self.isVisible():
            self._anim.stop()
            self._anim.setStartValue(self._pill_pos)
            self._anim.setEndValue(float(index))
            self._anim.start()
        else:
            self._anim.stop()
            self._pill_pos = float(index)
            self.update()
        if emit:
            self.currentIndexChanged.emit(index)

    def apply_theme(self, theme: str) -> None:
        self._theme = safe_theme(theme)
        self.update()

    def _display_text(self, idx: int) -> str:
        badge = self._badges[idx]
        if badge is not None and badge > 0:
            return f"{self._labels[idx]} {badge}"
        return self._labels[idx]

    def sizeHint(self) -> QSize:  # noqa: N802
        fm = self.fontMetrics()
        max_w = max((fm.horizontalAdvance(self._display_text(i)) for i in range(len(self._labels))), default=48)
        seg_w = max(56 if self._compact else 64, max_w + (18 if self._compact else 24))
        return QSize(seg_w * max(1, len(self._labels)) + 6, self.height())

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(max(140, len(self._labels) * 44), self.height())

    def _segment_index_at(self, x: float) -> int:
        n = len(self._labels)
        if n <= 0:
            return -1
        inner_w = max(1.0, self.width() - 6.0)
        idx = int((x - 3.0) / (inner_w / n))
        return max(0, min(n - 1, idx))

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        idx = self._segment_index_at(event.position().x())
        if idx != self._hover_index:
            self._hover_index = idx
            self.update()

    def leaveEvent(self, _event) -> None:  # noqa: N802
        if self._hover_index != -1:
            self._hover_index = -1
            self.update()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            idx = self._segment_index_at(event.position().x())
            if 0 <= idx < len(self._labels) and self._enabled[idx]:
                self.set_current_index(idx, animate=True, emit=True)
                event.accept()
                return
        super().mousePressEvent(event)

    def paintEvent(self, _event) -> None:  # noqa: N802
        n = len(self._labels)
        if n <= 0:
            return
        theme = resolve_widget_theme(self, self._theme)
        t = palette(theme)
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            outer = QRectF(0.0, 0.0, float(self.width()), float(self.height()))
            radius = 9.0
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(t["surfaceSunken"]))
            painter.drawRoundedRect(outer, radius, radius)

            pad = 3.0
            seg_w = (self.width() - 2.0 * pad) / n
            seg_h = self.height() - 2.0 * pad

            if 0 <= self._hover_index < n and self._hover_index != self._index and self._enabled[self._hover_index]:
                hover_rect = QRectF(pad + self._hover_index * seg_w, pad, seg_w, seg_h)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(t["surfaceHover"]))
                painter.drawRoundedRect(hover_rect, radius - 2.0, radius - 2.0)

            pill_rect = QRectF(pad + self._pill_pos * seg_w, pad, seg_w, seg_h)
            shadow_col = QColor(15, 23, 42, 18 if theme == "light" else 65)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(shadow_col)
            painter.drawRoundedRect(pill_rect.translated(0.0, 1.0), radius - 2.0, radius - 2.0)

            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(t["surfaceActive"] if theme != "light" else t["surface"]))
            painter.drawRoundedRect(pill_rect, radius - 2.0, radius - 2.0)

            base_font = QFont(self.font())
            base_font.setPointSize(max(9, base_font.pointSize() - (1 if self._compact else 0)))
            for i in range(n):
                rect = QRectF(pad + i * seg_w, pad, seg_w, seg_h)
                f = QFont(base_font)
                f.setWeight(QFont.Weight.DemiBold if i == self._index else QFont.Weight.Medium)
                painter.setFont(f)
                if not self._enabled[i]:
                    fg = QColor(t["textFaint"])
                elif i == self._index:
                    fg = QColor(t["text"])
                else:
                    fg = QColor(t["textMuted"])
                painter.setPen(fg)
                painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, self._display_text(i))
        finally:
            painter.end()


class AnimatedToggleSwitch(QWidget):
    """Minimal 34x20 animated pill switch for modern studio inspector options."""

    toggled = pyqtSignal(bool)

    def __init__(self, checked: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._checked = bool(checked)
        self._pos = 1.0 if self._checked else 0.0
        self._theme: str | None = None
        self.setFixedSize(34, 20)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._anim = QVariantAnimation(self)
        self._anim.setDuration(150)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.valueChanged.connect(self._on_step)

    def hideEvent(self, event) -> None:  # noqa: N802
        self._anim.stop()
        super().hideEvent(event)

    def _on_step(self, value) -> None:
        self._pos = float(value)
        self.update()

    def isChecked(self) -> bool:  # noqa: N802
        return self._checked

    def setChecked(self, checked: bool, *, animate: bool = True, emit: bool = False) -> None:  # noqa: N802
        flag = bool(checked)
        if flag == self._checked:
            return
        self._checked = flag
        if animate and self.isVisible():
            self._anim.stop()
            self._anim.setStartValue(self._pos)
            self._anim.setEndValue(1.0 if flag else 0.0)
            self._anim.start()
        else:
            self._anim.stop()
            self._pos = 1.0 if flag else 0.0
            self.update()
        if emit:
            self.toggled.emit(flag)

    def apply_theme(self, theme: str) -> None:
        self._theme = safe_theme(theme)
        self.update()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self.isEnabled():
            self.setChecked(not self._checked, animate=True, emit=True)
            event.accept()
            return
        super().mousePressEvent(event)

    def paintEvent(self, _event) -> None:  # noqa: N802
        theme = resolve_widget_theme(self, self._theme)
        t = palette(theme)
        off_c = QColor(t["borderStrong"] if self.isEnabled() else t["controlDisabled"])
        on_c = QColor(t["accent"] if self.isEnabled() else t["border"])
        r = round(off_c.red() + (on_c.red() - off_c.red()) * self._pos)
        g = round(off_c.green() + (on_c.green() - off_c.green()) * self._pos)
        b = round(off_c.blue() + (on_c.blue() - off_c.blue()) * self._pos)
        track = QColor(r, g, b)

        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(track)
            painter.drawRoundedRect(QRectF(0.0, 0.0, self.width(), self.height()), 10.0, 10.0)

            knob_d = 16.0
            x = 2.0 + (self.width() - knob_d - 4.0) * self._pos
            painter.setBrush(QColor(0, 0, 0, 28))
            painter.drawEllipse(QRectF(x, 2.8, knob_d, knob_d))
            painter.setBrush(QColor(t["textOnAccent"] if theme != "gray" else t["text"]))
            painter.drawEllipse(QRectF(x, 2.0, knob_d, knob_d))
        finally:
            painter.end()


class ToggleOptionRow(QWidget):
    """One crisp inspector row pairing a label with an AnimatedToggleSwitch synced to a QCheckBox."""

    def __init__(self, checkbox, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._checkbox = checkbox
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(2, 3, 2, 3)
        layout.setSpacing(8)
        self.label = QLabel(checkbox.full_text() if hasattr(checkbox, "full_text") else checkbox.text(), self)
        self.label.setObjectName("inspectorOptionLabel")
        self.label.setWordWrap(False)
        self.switch = AnimatedToggleSwitch(checkbox.isChecked(), self)
        layout.addWidget(self.label, 1)
        layout.addWidget(self.switch, 0, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        self.setToolTip(checkbox.toolTip())
        self.switch.toggled.connect(self._on_switch_toggled)
        checkbox.toggled.connect(self._on_checkbox_toggled)

    def _on_switch_toggled(self, checked: bool) -> None:
        if self._checkbox.isChecked() != checked:
            self._checkbox.setChecked(checked)

    def _on_checkbox_toggled(self, checked: bool) -> None:
        self.switch.setChecked(checked, animate=True, emit=False)

    def sync_from_checkbox(self) -> None:
        text = self._checkbox.full_text() if hasattr(self._checkbox, "full_text") else self._checkbox.text()
        self.label.setText(text)
        self.setToolTip(self._checkbox.toolTip())
        self.switch.setEnabled(self._checkbox.isEnabled())
        self.switch.setChecked(self._checkbox.isChecked(), animate=False, emit=False)

    def apply_theme(self, theme: str) -> None:
        self.switch.apply_theme(theme)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self._checkbox.isEnabled():
            self.switch.setChecked(not self.switch.isChecked(), animate=True, emit=True)
            event.accept()
            return
        super().mousePressEvent(event)


class GlassPillFrame(QFrame):
    """Frosted translucent floating HUD capsule with soft ambient elevation."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._theme = "light"
        self.setObjectName("glassHudPill")
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        shadow = QGraphicsDropShadowEffect(self)
        shadow.setBlurRadius(22)
        shadow.setOffset(0, 6)
        shadow.setColor(QColor(15, 23, 42, 34))
        self._shadow = shadow
        self.setGraphicsEffect(shadow)

    def apply_theme(self, theme: str) -> None:
        self._theme = safe_theme(theme)
        self._shadow.setColor(QColor(15, 23, 42, 34) if self._theme == "light" else QColor(0, 0, 0, 125))
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        theme = resolve_widget_theme(self, self._theme)
        t = palette(theme)
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            rect = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
            radius = min(14.0, self.height() / 2.0)

            bg = QColor(t["surface"])
            bg.setAlpha(224 if theme == "light" else 212)
            grad = QLinearGradient(0, 0, 0, self.height())
            top_c = QColor(bg)
            top_c.setAlpha(min(242, bg.alpha() + 14))
            grad.setColorAt(0.0, top_c)
            grad.setColorAt(1.0, bg)

            border_c = QColor(t["borderStrong"])
            border_c.setAlpha(155 if theme == "light" else 130)
            painter.setPen(QPen(border_c, 1.0))
            painter.setBrush(grad)
            painter.drawRoundedRect(rect, radius, radius)

            highlight = QColor(255, 255, 255, 115 if theme == "light" else 22)
            painter.setPen(QPen(highlight, 1.0))
            painter.drawLine(QPointF(radius, 1.5), QPointF(self.width() - radius, 1.5))
        finally:
            painter.end()


def apply_card_shadow(widget: QWidget, theme: str = "light", *, blur: int = 26, y_offset: int = 8) -> QGraphicsDropShadowEffect:
    effect = QGraphicsDropShadowEffect(widget)
    effect.setBlurRadius(blur)
    effect.setOffset(0, y_offset)
    effect.setColor(QColor(15, 23, 42, 26) if safe_theme(theme) == "light" else QColor(0, 0, 0, 110))
    widget.setGraphicsEffect(effect)
    return effect


def apply_native_titlebar_theme(widget: QWidget | None, dark: bool) -> None:
    """Sync native OS window title-bar appearance (macOS Cocoa NSWindow & Windows DWM) with app theme."""
    if widget is None:
        return
    try:
        if sys.platform == "darwin":
            from PyQt6.QtGui import QGuiApplication
            if QGuiApplication.platformName() != "cocoa":
                return
            objc = ctypes.cdll.LoadLibrary("/usr/lib/libobjc.A.dylib")
            objc.objc_getClass.restype = ctypes.c_void_p
            objc.objc_getClass.argtypes = [ctypes.c_char_p]
            objc.sel_registerName.restype = ctypes.c_void_p
            objc.sel_registerName.argtypes = [ctypes.c_char_p]

            msg0 = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(
                ctypes.cast(objc.objc_msgSend, ctypes.c_void_p).value
            )
            msg1 = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(
                ctypes.cast(objc.objc_msgSend, ctypes.c_void_p).value
            )
            msg_str = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p)(
                ctypes.cast(objc.objc_msgSend, ctypes.c_void_p).value
            )

            name = b"NSAppearanceNameDarkAqua" if dark else b"NSAppearanceNameAqua"
            ns_name = msg_str(objc.objc_getClass(b"NSString"), objc.sel_registerName(b"stringWithUTF8String:"), name)
            appearance = msg1(objc.objc_getClass(b"NSAppearance"), objc.sel_registerName(b"appearanceNamed:"), ns_name)
            if not appearance:
                return
            ns_app = msg0(objc.objc_getClass(b"NSApplication"), objc.sel_registerName(b"sharedApplication"))
            if ns_app:
                msg1(ns_app, objc.sel_registerName(b"setAppearance:"), appearance)
            win_id = int(widget.winId())
            if win_id:
                ns_window = msg0(ctypes.c_void_p(win_id), objc.sel_registerName(b"window"))
                if ns_window:
                    msg1(ns_window, objc.sel_registerName(b"setAppearance:"), appearance)
        elif sys.platform == "win32" and widget.windowHandle() is not None:
            hwnd, value = int(widget.windowHandle().winId()), ctypes.c_int(1 if dark else 0)
            for attribute in (20, 19):
                if ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, attribute, ctypes.byref(value), 4) == 0:
                    break
    except (OSError, AttributeError, ValueError, RuntimeError, TypeError):
        return


def make_brand_badge_pixmap(theme: str = "light", size: int = 44) -> QPixmap:
    """Render a crisp high-DPI OpenFocus aperture gradient badge."""
    t = palette(safe_theme(theme))
    dpr = 2.0
    px = int(size * dpr)
    pix = QPixmap(px, px)
    pix.setDevicePixelRatio(dpr)
    pix.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pix)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        grad = QLinearGradient(0, 0, size, size)
        grad.setColorAt(0.0, QColor(t["accentHover"]))
        grad.setColorAt(1.0, QColor(t["accentPressed"]))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(grad)
        painter.drawRoundedRect(QRectF(0, 0, size, size), size * 0.27, size * 0.27)
        cx, cy = size / 2.0, size / 2.0
        r = size * 0.23
        fg = QColor(t["textOnAccent"])
        painter.setPen(QPen(fg, max(1.6, size * 0.055), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(QPointF(cx, cy), r, r)
        for deg in (25, 145, 265):
            rad = math.radians(deg)
            painter.drawLine(
                QPointF(cx + math.cos(rad) * r, cy + math.sin(rad) * r),
                QPointF(cx + math.cos(rad + 0.55) * (r * 1.45), cy + math.sin(rad + 0.55) * (r * 1.45)),
            )
    finally:
        painter.end()
    return pix


__all__ = [
    "AnimatedSegmentedControl",
    "AnimatedToggleSwitch",
    "GlassPillFrame",
    "ToggleOptionRow",
    "WEIGHT",
    "apply_card_shadow",
    "apply_native_titlebar_theme",
    "draw_studio_icon",
    "make_brand_badge_pixmap",
    "make_studio_icon",
    "safe_theme",
]
