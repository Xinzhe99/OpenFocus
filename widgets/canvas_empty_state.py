"""Empty-canvas card painted over an image label with no pixmap."""
from __future__ import annotations

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPen


def _draw_result_glyph(painter: QPainter, tile: QRectF, accent: QColor) -> None:
    painter.setPen(QPen(accent, 1.8, Qt.PenStyle.SolidLine,
                        Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    cx, cy = tile.center().x(), tile.center().y()
    painter.drawRoundedRect(QRectF(cx - 10, cy - 8, 16, 13), 2.5, 2.5)
    painter.drawRoundedRect(QRectF(cx - 6, cy - 4, 16, 13), 2.5, 2.5)
    painter.drawLine(QPointF(cx - 1, cy + 2), QPointF(cx + 5, cy + 2))


def paint_empty_state(widget) -> bool:
    """Paint the adaptive empty-state card; return False when the label has no hint text."""
    text = widget.text().strip()
    if not text or widget.width() < 120 or widget.height() < 110:
        return False
    from utils.design_tokens import palette

    theme = getattr(widget.window(), "ui_theme", "light")
    t = palette(theme if theme in ("light", "dark", "gray") else "light")
    painter = QPainter(widget)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        title, hint = lines[0], " ".join(lines[1:])
        avail_w = widget.width() - 32
        vertical = avail_w < 320
        card_w = min(400, max(136, avail_w)) if not vertical else min(240, max(136, avail_w))

        title_font = QFont(widget.font())
        title_font.setPointSize(max(10, widget.font().pointSize() + (1 if not vertical else 0)))
        title_font.setWeight(QFont.Weight.DemiBold)
        hint_font = QFont(widget.font())
        hint_font.setPointSize(max(9, widget.font().pointSize() - 1))

        if vertical:
            painter.setFont(title_font)
            text_w = max(80, int(card_w - 28))
            title_rect = painter.fontMetrics().boundingRect(
                0, 0, text_w, 80, Qt.AlignmentFlag.AlignHCenter | Qt.TextFlag.TextWordWrap, title
            )
            card_h = min(widget.height() - 28, max(138, 22 + 44 + 14 + title_rect.height() + 20))
            card = QRectF((widget.width() - card_w) / 2.0, (widget.height() - card_h) / 2.0, card_w, card_h)
            painter.setPen(QPen(QColor(t["border"]), 1.0))
            painter.setBrush(QColor(t["surface"]))
            painter.drawRoundedRect(card, 16, 16)

            tile = QRectF(card.center().x() - 22.0, card.y() + 20.0, 44.0, 44.0)
            grad = QLinearGradient(tile.topLeft(), tile.bottomRight())
            grad.setColorAt(0.0, QColor(t["accentSoft"]))
            grad.setColorAt(1.0, QColor(t["surfaceSunken"]))
            painter.setPen(QPen(QColor(t["border"]), 1.0))
            painter.setBrush(grad)
            painter.drawRoundedRect(tile, 12, 12)
            _draw_result_glyph(painter, tile, QColor(t["accent"]))

            painter.setPen(QColor(t["textMuted"]))
            painter.setFont(title_font)
            painter.drawText(
                QRectF(card.x() + 14, tile.bottom() + 12, card_w - 28, card.bottom() - tile.bottom() - 20),
                Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap,
                title,
            )
        else:
            card_h = 128 if hint else 104
            card = QRectF((widget.width() - card_w) / 2.0, (widget.height() - card_h) / 2.0, card_w, card_h)
            painter.setPen(QPen(QColor(t["border"]), 1.0))
            painter.setBrush(QColor(t["surface"]))
            painter.drawRoundedRect(card, 16, 16)

            tile = QRectF(card.x() + 22, card.y() + (card_h - 48) / 2.0, 48, 48)
            grad = QLinearGradient(tile.topLeft(), tile.bottomRight())
            grad.setColorAt(0.0, QColor(t["accentSoft"]))
            grad.setColorAt(1.0, QColor(t["surfaceSunken"]))
            painter.setPen(QPen(QColor(t["border"]), 1.0))
            painter.setBrush(grad)
            painter.drawRoundedRect(tile, 13, 13)
            _draw_result_glyph(painter, tile, QColor(t["accent"]))

            text_x = tile.right() + 16
            text_max = max(60.0, card.right() - text_x - 18)
            painter.setPen(QColor(t["text"]))
            painter.setFont(title_font)
            if hint:
                painter.drawText(
                    QRectF(text_x, card.y() + 26, text_max, 36),
                    Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter | Qt.TextFlag.TextWordWrap,
                    title,
                )
                painter.setPen(QColor(t["textMuted"]))
                painter.setFont(hint_font)
                painter.drawText(
                    QRectF(text_x, card.y() + 64, text_max, 46),
                    Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap,
                    hint,
                )
            else:
                painter.drawText(
                    QRectF(text_x, card.y() + 14, text_max, card_h - 28),
                    Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter | Qt.TextFlag.TextWordWrap,
                    title,
                )
    finally:
        painter.end()
    return True
