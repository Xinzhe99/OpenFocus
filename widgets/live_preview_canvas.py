"""High-DPI interactive canvas for the standalone Live Color Preview dialog."""
from __future__ import annotations

from typing import Optional

from PyQt6.QtCore import QEvent, QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import (
    QColor, QCursor, QFont, QMouseEvent, QPainter, QPainterPath, QPen, QPixmap, QWheelEvent,
)
from PyQt6.QtWidgets import QSizePolicy, QWidget

from utils.design_tokens import FONT, palette


def _qcolor_with_alpha(hex_or_css: str, alpha: int) -> QColor:
    c = QColor(hex_or_css)
    c.setAlpha(max(0, min(255, int(alpha))))
    return c


class LivePreviewCanvas(QWidget):
    """High-DPI interactive image canvas with cursor-anchored zoom, pan, split-curtain compare, and zero flicker."""

    zoomChanged = pyqtSignal(float, bool)
    splitPositionChanged = pyqtSignal(float)
    _SPLIT_HIT_PX = 12.0

    def __init__(self, parent: Optional[QWidget] = None, *, theme: str = "light"):
        super().__init__(parent)
        self._theme, self._pixmap, self._source_pixmap = theme, None, None
        self._image_size, self._zoom, self._is_fit, self._pan = (0, 0), 1.0, True, QPointF(0.0, 0.0)
        self._drag_origin, self._drag_start_pan = None, QPointF(0.0, 0.0)
        self._split_compare, self._split_pos, self._dragging_split = False, 0.5, False
        self._peek = ""
        self._split_left_label = self._split_right_label = self._overlay_badge = self._placeholder_text = ""
        self.setMinimumSize(360, 260)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)
        self.setCursor(Qt.CursorShape.OpenHandCursor)

    def set_theme(self, theme: str) -> None:
        self._theme = theme
        self.update()

    def set_placeholder(self, text: str) -> None:
        self._placeholder_text = text or ""
        if self._pixmap is None:
            self.update()

    def set_overlay_badge(self, text: str) -> None:
        if (text := text or "") != self._overlay_badge:
            self._overlay_badge = text
            self.update()

    def set_split_compare(self, enabled: bool) -> None:
        if (flag := bool(enabled)) != self._split_compare:
            self._split_compare, self._dragging_split = flag, False
            self.setCursor(Qt.CursorShape.OpenHandCursor)
            self.update()
        self._peek = ""

    def is_split_compare(self) -> bool:
        return self._split_compare

    def _can_peek(self) -> bool:
        return (self._split_compare and self.has_image() and self._pixmap is not None
                and self._source_pixmap is not None and not self._source_pixmap.isNull())

    def peek_side(self) -> str:
        return self._peek

    def begin_peek(self, pos: Optional[QPointF] = None) -> bool:
        """Show the side the pointer is not over across the full canvas; view transform is kept."""
        if self._peek:
            return True
        if not self._can_peek():
            return False
        if pos is None:
            pos = QPointF(self.mapFromGlobal(QCursor.pos()))
        self._peek = "right" if pos.x() < self._split_line_x(self._image_rect()) else "left"
        if self._dragging_split:
            self._dragging_split = False
        self._refresh_cursor(pos)
        self.update()
        return True

    def peek_from_pointer(self) -> bool:
        return self.isVisible() and self.underMouse() and self.begin_peek()

    def end_peek(self) -> bool:
        if not self._peek:
            return False
        self._peek = ""
        self._refresh_cursor()
        self.update()
        return True

    def split_position(self) -> float:
        return self._split_pos

    def set_split_position(self, pos: float) -> None:
        clamped = max(0.02, min(0.98, float(pos)))
        if abs(clamped - self._split_pos) > 1e-6:
            self._split_pos = clamped
            self.splitPositionChanged.emit(self._split_pos)
            self.update()

    def set_source_pixmap(self, pixmap: Optional[QPixmap], *, left_label: str = "", right_label: str = "") -> None:
        self._source_pixmap = pixmap
        self._split_left_label, self._split_right_label = left_label or "", right_label or ""
        if not self._can_peek():
            self._peek = ""
        if self._split_compare:
            self.update()

    def set_pixmap(self, pixmap: Optional[QPixmap], *, reset_view: bool = False, logical_size: Optional[tuple[int, int]] = None) -> None:
        prev_size, self._pixmap = self._image_size, pixmap
        if pixmap is not None and not pixmap.isNull():
            self._image_size = (
                (int(logical_size[0]), int(logical_size[1]))
                if logical_size is not None and logical_size[0] > 0 and logical_size[1] > 0
                else (pixmap.width(), pixmap.height())
            )
            if reset_view or prev_size == (0, 0):
                self._is_fit, self._pan = True, QPointF(0.0, 0.0)
                self._recompute_fit_zoom()
            elif prev_size != self._image_size:
                if self._is_fit:
                    self._recompute_fit_zoom()
                else:
                    self._zoom = max(0.1, min(12.0, self._zoom * (prev_size[0] / max(1, self._image_size[0]))))
        else:
            self._image_size = (0, 0)
        if not self._can_peek():
            self._peek = ""
        self.update()

    def has_image(self) -> bool:
        return self._pixmap is not None and not self._pixmap.isNull() and min(self._image_size) > 0

    def zoom_factor(self) -> float:
        return self._zoom

    def is_fit_mode(self) -> bool:
        return self._is_fit

    def _fit_zoom(self) -> float:
        if not self.has_image():
            return 1.0
        w, h = self._image_size
        return min(max(1, self.width() - 24) / max(1, w), max(1, self.height() - 24) / max(1, h))

    def _recompute_fit_zoom(self) -> None:
        if self.has_image():
            self._zoom = self._fit_zoom()
            self.zoomChanged.emit(self._zoom, self._is_fit)

    def _apply_view_reset(self, fit: bool) -> None:
        if not self.has_image():
            return
        self._is_fit, self._pan = fit, QPointF(0.0, 0.0)
        self._zoom = self._fit_zoom() if fit else 1.0
        self.zoomChanged.emit(self._zoom, fit)
        self.update()

    def fit_to_window(self) -> None:
        self._apply_view_reset(True)

    def set_actual_size(self) -> None:
        self._apply_view_reset(False)

    def _image_rect(self) -> QRectF:
        w, h = self._image_size
        dw, dh = w * self._zoom, h * self._zoom
        return QRectF(self.width() * 0.5 + self._pan.x() - dw * 0.5, self.height() * 0.5 + self._pan.y() - dh * 0.5, dw, dh)

    def image_point_at(self, widget_pos: QPointF) -> QPointF:
        rect = self._image_rect()
        return QPointF(0.0, 0.0) if (rect.width() <= 0 or rect.height() <= 0) else QPointF((widget_pos.x() - rect.left()) / self._zoom, (widget_pos.y() - rect.top()) / self._zoom)

    def _split_line_x(self, target: QRectF) -> float:
        return target.left() + self._split_pos * target.width()

    def _refresh_cursor(self, pos: Optional[QPointF] = None) -> None:
        if not self.has_image():
            return
        if self._dragging_split:
            self.setCursor(Qt.CursorShape.SplitHCursor)
        elif self._drag_origin is not None:
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        else:
            if pos is None:
                pos = QPointF(self.mapFromGlobal(QCursor.pos()))
            self.setCursor(Qt.CursorShape.SplitHCursor if self._hits_split_divider(pos) else Qt.CursorShape.OpenHandCursor)

    def _hits_split_divider(self, pos: QPointF) -> bool:
        if not (self._split_compare and not self._peek and self.has_image() and self._source_pixmap is not None):
            return False
        target = self._image_rect()
        return target.width() > 0 and target.height() > 0 and abs(pos.x() - self._split_line_x(target)) <= self._SPLIT_HIT_PX and (target.top() - 8.0) <= pos.y() <= (target.bottom() + 8.0)

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
        if not self.has_image():
            event.ignore()
            return
        delta = event.angleDelta().y()
        steps = delta / 120.0 if delta != 0 else (event.pixelDelta().y() / 48.0 if event.pixelDelta().y() != 0 else 0.0)
        if steps == 0.0:
            event.ignore()
            return
        old_zoom, new_zoom = self._zoom, max(0.1, min(12.0, self._zoom * (1.15 ** steps)))
        if abs(new_zoom - old_zoom) >= 1e-6:
            cursor, center = event.position(), QPointF(self.width() * 0.5, self.height() * 0.5)
            self._pan = cursor - center - (cursor - center - self._pan) * (new_zoom / old_zoom)
            self._zoom, self._is_fit = new_zoom, False
            self.zoomChanged.emit(self._zoom, False)
            self.update()
        event.accept()

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self.has_image():
            if self._hits_split_divider(event.position()):
                self._dragging_split = True
                self.setCursor(Qt.CursorShape.SplitHCursor)
            else:
                self._drag_origin, self._drag_start_pan = event.position(), QPointF(self._pan)
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._dragging_split and self.has_image():
            if (target := self._image_rect()).width() > 1.0:
                self.set_split_position((event.position().x() - target.left()) / target.width())
            event.accept()
            return
        if self._drag_origin is not None:
            self._pan = self._drag_start_pan + (event.position() - self._drag_origin)
            self._is_fit = False
            self.zoomChanged.emit(self._zoom, False)
            self.update()
            event.accept()
            return
        if self._hits_split_divider(event.position()):
            self.setCursor(Qt.CursorShape.SplitHCursor)
        elif self.has_image():
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and (self._dragging_split or self._drag_origin is not None):
            was_split = self._dragging_split
            self._dragging_split, self._drag_origin = False, None
            self.setCursor(Qt.CursorShape.SplitHCursor if (was_split and self._hits_split_divider(event.position())) else Qt.CursorShape.OpenHandCursor)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self.has_image():
            self.set_split_position(0.5) if self._hits_split_divider(event.position()) else self.fit_to_window()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def event(self, event) -> bool:
        if event.type() == QEvent.Type.WindowDeactivate:
            self.end_peek()
        return super().event(event)

    def hideEvent(self, event) -> None:  # noqa: N802
        self._peek = ""
        super().hideEvent(event)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if self._is_fit and self.has_image():
            self._recompute_fit_zoom()

    def _draw_pill_label(self, painter: QPainter, text: str, x_or_margin: float, y: float, bg: QColor, fg: QColor, *, right_align: bool = False, extra_pad: int = 18) -> None:
        if not text:
            return
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        font = painter.font()
        font.setPointSize(FONT["caption"] + 1)
        font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(font)
        fm = painter.fontMetrics()
        pill_w, pill_h = fm.horizontalAdvance(text) + extra_pad, max(22, fm.height() + 6)
        pill = QRectF(max(12.0, self.width() - pill_w - x_or_margin) if right_align else x_or_margin, y, pill_w, pill_h)
        path = QPainterPath()
        path.addRoundedRect(pill, pill_h * 0.5, pill_h * 0.5)
        painter.fillPath(path, bg)
        painter.setPen(fg)
        painter.drawText(pill, Qt.AlignmentFlag.AlignCenter, text)
        painter.restore()

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter, t = QPainter(self), palette(self._theme)
        painter.fillRect(self.rect(), QColor(t["canvas"]))
        split_active = self._split_compare and self.has_image() and self._pixmap is not None and self._source_pixmap is not None and not self._source_pixmap.isNull()
        if self.has_image() and self._pixmap is not None:
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, self._zoom < 3.0)
            target = self._image_rect()
            if split_active and self._source_pixmap is not None and self._peek:
                pix = self._pixmap if self._peek == "left" else self._source_pixmap
                painter.drawPixmap(target, pix, QRectF(pix.rect()))
                if self._peek == "left":
                    self._draw_pill_label(painter, self._split_left_label, 12.0, 12.0, _qcolor_with_alpha(t["accent"], 225), QColor(t["textOnAccent"]))
                else:
                    self._draw_pill_label(painter, self._split_right_label, 12.0, 12.0, _qcolor_with_alpha(t["surface"], 225), QColor(t["text"]), right_align=True)
            elif split_active and self._source_pixmap is not None:
                split_x = self._split_line_x(target)
                for pix, clip_rect in (
                    (self._pixmap, QRectF(target.left(), target.top(), max(0.0, split_x - target.left()), target.height())),
                    (self._source_pixmap, QRectF(split_x, target.top(), max(0.0, target.right() - split_x), target.height())),
                ):
                    painter.save()
                    painter.setClipRect(clip_rect)
                    painter.drawPixmap(target, pix, QRectF(pix.rect()))
                    painter.restore()
                painter.save()
                painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                top_y, bot_y = max(0.0, target.top()), min(float(self.height()), target.bottom())
                for color, width in ((QColor(0, 0, 0, 120), 3.2), (QColor(255, 255, 255, 240), 1.6)):
                    painter.setPen(QPen(color, width))
                    painter.drawLine(QPointF(split_x, top_y), QPointF(split_x, bot_y))
                cy = (top_y + bot_y) * 0.5
                painter.setPen(QPen(QColor(t["accent"]), 1.8))
                painter.setBrush(_qcolor_with_alpha(t["surface"], 238))
                painter.drawEllipse(QPointF(split_x, cy), 13.0, 13.0)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(t["text"]))
                for sign in (-1.0, 1.0):
                    tri = QPainterPath()
                    tri.moveTo(split_x + sign * 7.5, cy)
                    tri.lineTo(split_x + sign * 3.0, cy - 3.8)
                    tri.lineTo(split_x + sign * 3.0, cy + 3.8)
                    tri.closeSubpath()
                    painter.drawPath(tri)
                painter.restore()
                self._draw_pill_label(painter, self._split_left_label, 12.0, 12.0, _qcolor_with_alpha(t["accent"], 225), QColor(t["textOnAccent"]))
                self._draw_pill_label(painter, self._split_right_label, 12.0, 12.0, _qcolor_with_alpha(t["surface"], 225), QColor(t["text"]), right_align=True)
            else:
                painter.drawPixmap(target, self._pixmap, QRectF(self._pixmap.rect()))
            painter.setPen(QPen(_qcolor_with_alpha(t["borderStrong"], 110), 1.0))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(target.adjusted(-0.5, -0.5, 0.5, 0.5))
        elif self._placeholder_text:
            painter.setPen(QColor(t["canvasText"]))
            painter.drawText(self.rect().adjusted(24, 24, -24, -24), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self._placeholder_text)
        if self._overlay_badge and not split_active:
            self._draw_pill_label(painter, self._overlay_badge, 12.0, 12.0, _qcolor_with_alpha(t["accent"], 230), QColor(t["textOnAccent"]), right_align=True, extra_pad=20)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        painter.setPen(QColor(t["border"]))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(self.rect().adjusted(0, 0, -1, -1))
