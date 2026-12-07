"""Minimalist monochrome vector line icons for OpenFocus Community UI."""
from __future__ import annotations

from functools import lru_cache

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap

from utils.design_tokens import palette

_ROLE_MAP = {
    "primary": "text", "muted": "textMuted", "faint": "textFaint",
    "accent": "accent", "danger": "danger", "on_accent": "textOnAccent",
}
_LINE_ICONS = {
    "comment": ((5.2, 6.2, 10.8, 6.2), (5.2, 8.6, 8.6, 8.6)),
    "download": ((8.0, 2.5, 8.0, 10.2),),
    "flag": ((3.6, 2.4, 3.6, 14.0),),
    "win_min": ((3.2, 8.2, 12.8, 8.2),),
    "win_close": ((4.0, 4.0, 12.0, 12.0), (12.0, 4.0, 4.0, 12.0)),
    "close": ((4.0, 4.0, 12.0, 12.0), (12.0, 4.0, 4.0, 12.0)),
}
_POLY_ICONS = {
    "download": ((False, ((5.2, 7.6), (8.0, 10.5), (10.8, 7.6))),),
    "fullscreen": (
        (False, ((2.4, 5.4), (2.4, 2.4), (5.4, 2.4))),
        (False, ((10.6, 2.4), (13.6, 2.4), (13.6, 5.4))),
        (False, ((2.4, 10.6), (2.4, 13.6), (5.4, 13.6))),
        (False, ((10.6, 13.6), (13.6, 13.6), (13.6, 10.6))),
    ),
    "flag": ((True, ((3.6, 2.9), (12.8, 5.6), (3.6, 8.7))),),
    "arrow_up": ((True, ((8.0, 4.0), (12.4, 10.8), (3.6, 10.8))),),
    "arrow_down": ((True, ((3.6, 5.2), (12.4, 5.2), (8.0, 12.0))),),
    "chevron_left": ((False, ((10.0, 3.4), (5.4, 8.0), (10.0, 12.6))),),
    "chevron_right": ((False, ((6.0, 3.4), (10.6, 8.0), (6.0, 12.6))),),
    "check": ((False, ((3.2, 8.3), (6.6, 11.7), (12.8, 4.5))),),
}
_RRECT_ICONS = {
    "win_max": ((3.2, 3.2, 9.6, 9.6, 1.4),),
    "win_restore": ((5.0, 2.8, 8.0, 8.0, 1.2), (2.8, 5.0, 8.0, 8.0, 1.2)),
}


def community_icon_color(theme: str | None = "dark", role: str = "primary") -> QColor:
    """Return a semantic QColor for Community line icons from design tokens."""
    p = palette(str(theme) if theme in ("light", "dark", "gray") else "dark")
    return QColor(p[_ROLE_MAP.get(role, "text")])


def _as_qcolor(value: QColor | str) -> QColor:
    return value if isinstance(value, QColor) else QColor(str(value))


def draw_community_icon(
    painter: QPainter, name: str, rect: QRectF, color: QColor | str,
    *, fill_color: QColor | str | None = None, stroke_width: float = 1.5,
) -> None:
    """Paint a minimalist stroked vector icon centered inside ``rect``."""
    side = min(float(rect.width()), float(rect.height()))
    if side <= 0.0:
        return
    scale = side / 16.0
    ox = float(rect.center().x()) - 8.0 * scale
    oy = float(rect.center().y()) - 8.0 * scale

    def pt(x: float, y: float) -> QPointF:
        return QPointF(ox + x * scale, oy + y * scale)

    pen = QPen(_as_qcolor(color), max(1.0, stroke_width * scale))
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setPen(pen)
    painter.setBrush(_as_qcolor(fill_color) if fill_color is not None else Qt.BrushStyle.NoBrush)

    if name == "heart":
        path = QPainterPath()
        path.moveTo(pt(8.0, 13.6))
        for p1, p2, p3 in (
            ((3.2, 10.4), (1.8, 7.8), (1.8, 5.5)), ((1.8, 3.6), (3.3, 2.3), (5.0, 2.3)),
            ((6.3, 2.3), (7.4, 3.0), (8.0, 4.1)), ((8.6, 3.0), (9.7, 2.3), (11.0, 2.3)),
            ((12.7, 2.3), (14.2, 3.6), (14.2, 5.5)), ((14.2, 7.8), (12.8, 10.4), (8.0, 13.6)),
        ):
            path.cubicTo(pt(*p1), pt(*p2), pt(*p3))
        path.closeSubpath()
        painter.drawPath(path)
    elif name == "comment":
        path = QPainterPath()
        path.moveTo(pt(4.2, 2.6))
        path.lineTo(pt(11.8, 2.6))
        path.quadTo(pt(13.8, 2.6), pt(13.8, 4.6))
        path.lineTo(pt(13.8, 9.6))
        path.quadTo(pt(13.8, 11.6), pt(11.8, 11.6))
        path.lineTo(pt(6.4, 11.6))
        path.lineTo(pt(3.6, 13.9))
        path.lineTo(pt(3.6, 11.6))
        path.quadTo(pt(2.2, 11.4), pt(2.2, 9.6))
        path.lineTo(pt(2.2, 4.6))
        path.quadTo(pt(2.2, 2.6), pt(4.2, 2.6))
        path.closeSubpath()
        painter.drawPath(path)
    for x0, y0, x1, y1 in _LINE_ICONS.get(name, ()):
        painter.drawLine(pt(x0, y0), pt(x1, y1))
    for closed, pts in _POLY_ICONS.get(name, ()):
        path = QPainterPath()
        path.moveTo(pt(*pts[0]))
        for x, y in pts[1:]:
            path.lineTo(pt(x, y))
        if closed:
            path.closeSubpath()
        painter.drawPath(path)
    if name == "download":
        tray = QPainterPath()
        tray.moveTo(pt(2.6, 10.8))
        tray.lineTo(pt(2.6, 12.8))
        tray.quadTo(pt(2.6, 13.5), pt(3.3, 13.5))
        tray.lineTo(pt(12.7, 13.5))
        tray.quadTo(pt(13.4, 13.5), pt(13.4, 12.8))
        tray.lineTo(pt(13.4, 10.8))
        painter.drawPath(tray)
    for x, y, w, h, r in _RRECT_ICONS.get(name, ()):
        painter.drawRoundedRect(QRectF(ox + x * scale, oy + y * scale, w * scale, h * scale),
                                r * scale, r * scale)
    painter.restore()


@lru_cache(maxsize=256)
def _cached_icon_pixmap(
    name: str, color_rgba: int, fill_rgba: int, size: int, dpr_x10: int, stroke_x10: int,
) -> QPixmap:
    dpr = max(1.0, dpr_x10 / 10.0)
    px_size = max(8, int(round(size * dpr)))
    pm = QPixmap(px_size, px_size)
    pm.fill(Qt.GlobalColor.transparent)
    pm.setDevicePixelRatio(dpr)
    painter = QPainter(pm)
    draw_community_icon(
        painter, name, QRectF(1.0, 1.0, float(size - 2), float(size - 2)),
        QColor.fromRgba(color_rgba),
        fill_color=QColor.fromRgba(fill_rgba) if fill_rgba != 0 else None,
        stroke_width=stroke_x10 / 10.0,
    )
    painter.end()
    return pm


def community_icon(
    name: str, color: QColor | str, *, size: int = 16,
    fill_color: QColor | str | None = None, stroke_width: float = 1.5,
) -> QIcon:
    """Build a crisp 1x/2x HiDPI monochrome stroked ``QIcon``."""
    c_rgba = _as_qcolor(color).rgba()
    f_rgba = _as_qcolor(fill_color).rgba() if fill_color is not None else 0
    s_x10 = max(8, int(round(stroke_width * 10)))
    icon = QIcon()
    icon.addPixmap(_cached_icon_pixmap(name, c_rgba, f_rgba, size, 10, s_x10))
    icon.addPixmap(_cached_icon_pixmap(name, c_rgba, f_rgba, size, 20, s_x10))
    return icon
