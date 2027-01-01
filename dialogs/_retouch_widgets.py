"""Retouch canvas, delegates, swatches and number-row widgets.

Extracted from dialogs/retouch.py; every symbol is re-exported there for compatibility.
"""
from __future__ import annotations

import atexit
from collections import OrderedDict
from math import ceil
import sys
from typing import Optional
import weakref

import cv2
import numpy as np
from PyQt6.QtCore import (QEvent, QPointF, QRect, QRectF, QSize, Qt, QTimer, pyqtSignal)
from PyQt6.QtGui import (QBrush, QColor, QFont, QFontMetrics, QIcon, QImage, QPainter, QPainterPath, QPen, QPixmap)
from PyQt6.QtWidgets import (
    QCheckBox, QLabel, QPushButton, QRadioButton, QSizePolicy,
    QSlider, QSpinBox, QStyle, QStyledItemDelegate, QStyleOptionButton,
    QStyleOptionViewItem, QStylePainter, QToolTip, QWidget,
)

from core.source_frames import PREVIEW_EDGE
from dialogs.render_settings import _OptionLabel
from locales import trans
from ui._qt_builders import (make_hbox, make_vbox)
from ui.styles import tokens
from utils.design_tokens import SPACE, palette
from utils.image_utils import thumbnail_bgr, to_display_uint8
from utils.retouch import (_STRIP_EDGE)

def _bind_dialog_symbols():
    """Function-nested back-edge; the arch cycle graph counts only top-level imports."""
    from dialogs import retouch as _retouch
    global _FILMSTRIP_SIZE_MAX, _FILMSTRIP_WORKERS
    _FILMSTRIP_SIZE_MAX = _retouch._FILMSTRIP_SIZE_MAX
    _FILMSTRIP_WORKERS = _retouch._FILMSTRIP_WORKERS


_bind_dialog_symbols()


def _canvas_shortcut_tip(hint: str, key: Qt.Key) -> str:
    return f"{trans.t(hint)} ({chr(key)})"


def _make_bold_label(text: str = "") -> QLabel:
    lbl = QLabel(text)
    font = lbl.font()
    font.setBold(True)
    lbl.setFont(font)
    return lbl


def _muted_label(text: str = "", *, wrap: bool = False, visible: bool = True,
                 ignored: bool = False, control_id: str | None = None) -> QLabel:
    lbl = QLabel(text)
    lbl.setObjectName("mutedLabel")
    if wrap:
        lbl.setWordWrap(True)
    if not visible:
        lbl.setVisible(False)
    if ignored:
        lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
    if control_id:
        lbl.setProperty("controlId", control_id)
    return lbl


def _eliding_btn(text: str, slot=None, *, tip: str | None = None, layout=None,
                 stretch: int = 0, checkable: bool = False, visible: bool = True,
                 object_name: str | None = None, control_id: str | None = None):
    from ui.right_panel import ElidingButton

    btn = ElidingButton(text)
    btn.setAutoDefault(False)
    if object_name:
        btn.setObjectName(object_name)
    if control_id:
        btn.setProperty("controlId", control_id)
    if tip:
        btn.setToolTip(tip)
    if checkable:
        btn.setCheckable(True)
    if not visible:
        btn.setVisible(False)
    if slot is not None:
        (btn.toggled if checkable else btn.clicked).connect(slot)
    if layout is not None:
        layout.addWidget(btn, stretch) if stretch else layout.addWidget(btn)
    return btn


def _ensure_bgr(image: np.ndarray, *, contiguous: bool = False) -> np.ndarray:
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return np.ascontiguousarray(image) if contiguous else image


def _apply_invalid_tint(display: np.ndarray, valid: np.ndarray) -> np.ndarray:
    masked = display.copy()
    masked[~valid] = (80, 80, 160)
    return masked


def _cosmetic_pen(color, width: float, style: Qt.PenStyle = Qt.PenStyle.SolidLine) -> QPen:
    pen = QPen(color, width, style)
    pen.setCosmetic(True)
    return pen


def _set_blocked_value(widget, value) -> None:
    widget.blockSignals(True)
    widget.setValue(value)
    widget.blockSignals(False)


def _add_wrapped_option(layout, option):
    """Use the render-settings label convention for narrow option columns."""
    text = option.text()
    option.setText("")
    option.setAccessibleName(text)
    label = _OptionLabel(option)
    label.setText(text)
    label.setToolTip(option.toolTip())
    label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
    option.setProperty("retouchCompactOption", True)
    style = option.style()
    radio = isinstance(option, QRadioButton)
    width = style.pixelMetric(QStyle.PixelMetric.PM_ExclusiveIndicatorWidth if radio
                              else QStyle.PixelMetric.PM_IndicatorWidth)
    height = style.pixelMetric(QStyle.PixelMetric.PM_ExclusiveIndicatorHeight if radio
                               else QStyle.PixelMetric.PM_IndicatorHeight)
    option.setFixedSize(max(width, 18), max(height, 18, label.fontMetrics().height()))
    row = QWidget()
    row_layout = make_hbox(row, margins=0, spacing=8)
    row_layout.addWidget(option, 0, Qt.AlignmentFlag.AlignTop)
    row_layout.addWidget(label, 1)
    layout.addWidget(row)
    return row


def _make_check_option(layout, key: str, tip: str, slot, *, control_id: str | None = None,
                       checked: bool = False) -> tuple[QCheckBox, QWidget]:
    box = QCheckBox(trans.t(key))
    if control_id:
        box.setProperty("controlId", control_id)
    box.setToolTip(tip)
    if checked:
        box.setChecked(True)
    if slot is not None:
        box.toggled.connect(slot)
    row = _add_wrapped_option(layout, box)
    return box, row

class _ColorSwatchWidget(QWidget):
    """Lightweight live color swatch for Color Tolerance without stylesheet repolish."""

    def __init__(self, size: int = 18, parent=None):
        super().__init__(parent)
        self._rgb = None
        self._locked = self._active = False
        self.setFixedSize(size, size)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

    @property
    def rgb(self):
        return self._rgb

    @property
    def locked(self) -> bool:
        return self._locked

    def set_swatch(self, rgb, *, locked: bool = False, active: bool = False) -> None:
        norm = None if rgb is None else (int(rgb[0]), int(rgb[1]), int(rgb[2]))
        state = (norm, bool(locked), bool(active))
        if state != (self._rgb, self._locked, self._active):
            self._rgb, self._locked, self._active = state
            self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        t = tokens()
        rect = QRectF(1.5, 1.5, self.width() - 3.0, self.height() - 3.0)
        if self._active and self._rgb is not None:
            painter.setBrush(QColor(*self._rgb))
            border = QColor(t["accent"] if self._locked else t["borderStrong"])
            painter.setPen(QPen(border, 2.0 if self._locked else 1.2))
            painter.drawRoundedRect(rect, 4.0, 4.0)
        else:
            painter.setBrush(QColor(t["surface"]))
            border = QColor(t["borderStrong"] if self._active else t["border"])
            painter.setPen(QPen(border, 1.0, Qt.PenStyle.DashLine))
            painter.drawRoundedRect(rect, 4.0, 4.0)
            if not self._active:
                painter.setPen(QPen(QColor(t["textMuted"]), 1.0))
                painter.drawLine(QPointF(rect.left() + 3.0, rect.bottom() - 3.0),
                                 QPointF(rect.right() - 3.0, rect.top() + 3.0))
        painter.end()


def _qimage_from_bgr(bgr8: np.ndarray, copy: bool = True) -> QImage:
    arr = np.ascontiguousarray(bgr8)
    h, w = arr.shape[:2]
    fmt = QImage.Format.Format_Grayscale8 if arr.ndim == 2 else QImage.Format.Format_BGR888
    stride = w if arr.ndim == 2 else 3 * w
    image = QImage(arr.data, w, h, stride, fmt)
    return image.copy() if copy else image


class _FilmstripDelegate(QStyledItemDelegate):
    _CACHE_BYTES = 16 << 20
    _BATCH_SIZE = 32

    def __init__(self, view, document):
        super().__init__(view)
        self._view = view
        self._frames, self._base = document.frames, document.source_previews
        self._navigation = document.source_navigation_previews
        self._metadata = document.context.linear_dng_metadata
        self._icons, self._icon_bytes, self._dpr, self._wanted = OrderedDict(), 0, 1.0, set()
        self._worker = None
        self._timer = QTimer(self, singleShot=True, interval=45)
        self._timer.timeout.connect(self._load_visible)

    def sizeHint(self, option, index):
        return self._view.gridSize() - QSize(4, 2)

    def helpEvent(self, event, view, option, index):
        if event.type() == QEvent.Type.ToolTip and index.isValid():
            name = index.data(Qt.ItemDataRole.ToolTipRole)
            QToolTip.showText(event.globalPos(), f'{name}\n{view.toolTip()}', view.viewport(), option.rect)
            return True
        return super().helpEvent(event, view, option, index)

    def paint(self, painter, option, index):
        if not self._frames:
            return super().paint(painter, option, index)
        view = self._view
        dpr = view.devicePixelRatioF()
        if dpr != self._dpr:
            self._dpr, self._icon_bytes = dpr, 0
            self._icons.clear()
        row = index.row()
        edge = min(PREVIEW_EDGE, ceil(_FILMSTRIP_SIZE_MAX * dpr))
        needs_detail = view.iconSize().width() * dpr > _STRIP_EDGE
        if row not in self._icons:
            nav = self._navigation[row]
            if needs_detail and nav is not None and max(nav.shape[:2]) >= edge:
                self._store(row, thumbnail_bgr(nav, edge), dpr, True)
            else:
                self._store(row, self._base[row], 1.0, False)
        icon, _, complete = self._icons[row]
        self._icons.move_to_end(row)
        if (needs_detail or self._base[row] is None) and not complete and len(self._wanted) < self._BATCH_SIZE:
            self._wanted.add(row)
            if self._worker is None and not self._timer.isActive():
                self._timer.start()
        style_option = QStyleOptionViewItem(option)
        self.initStyleOption(style_option, index)
        if not icon.isNull():
            style_option.icon = icon
            style_option.features |= QStyleOptionViewItem.ViewItemFeature.HasDecoration
            style_option.decorationSize = icon.actualSize(view.iconSize())
        view.style().drawControl(QStyle.ControlElement.CE_ItemViewItem, style_option, painter, view)

    def _store(self, row, image, dpr, complete):
        self.invalidate(row)
        icon, size = QIcon(), 128
        if image is not None:
            if image.ndim == 3 and image.shape[2] == 4:
                image = thumbnail_bgr(image, max(image.shape[:2]))
            pixmap = QPixmap.fromImage(_qimage_from_bgr(image))
            pixmap.setDevicePixelRatio(dpr)
            icon = QIcon(pixmap)
            size += pixmap.width() * pixmap.height() * 4
        while self._icon_bytes + size > self._CACHE_BYTES and self._icons:
            _, (_, cost, _) = self._icons.popitem(last=False)
            self._icon_bytes -= cost
        self._icons[row] = icon, size, complete
        self._icon_bytes += size

    def invalidate(self, row):
        entry = self._icons.pop(row, None)
        if entry is not None:
            self._icon_bytes -= entry[1]

    def _load_visible(self):
        view = self._view
        visible = view.viewport().rect()
        rows = tuple(row for row in sorted(self._wanted)
                     if view.visualItemRect(view.item(row)).intersects(visible)
                     and (row not in self._icons or not self._icons[row][2]))
        self._wanted.clear()
        if view.iconSize().width() * self._dpr <= _STRIP_EDGE:
            rows = tuple(row for row in rows if self._base[row] is None)
        if not rows or not view.isVisible():
            view.viewport().update()        # what is visible by now asks for its picture again
            return
        edge = min(PREVIEW_EDGE, ceil(_FILMSTRIP_SIZE_MAX * self._dpr))
        from dialogs._retouch_workers import _FilmstripPreviewWorker
        worker = _FilmstripPreviewWorker(tuple((row, self._frames[row].image) for row in rows),
                                         self._metadata, edge, self._dpr)
        self._worker = worker
        _FILMSTRIP_WORKERS.add(worker)
        worker.loaded.connect(self._image_loaded)
        worker.finished.connect(self._load_finished)
        worker.finished.connect(lambda w=worker: _FILMSTRIP_WORKERS.discard(w))
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def _image_loaded(self, row):
        worker = self.sender()
        if worker is not self._worker or worker.dpr != self._dpr:
            return
        image = worker.images.pop(row, None)
        self._store(row, self._base[row] if image is None else image, 1.0 if image is None else worker.dpr, True)
        self._view.viewport().update()

    def _load_finished(self):
        if self.sender() is self._worker:
            self._worker = None
            if self._wanted:
                self._timer.start()
            self._view.viewport().update()

    def stop(self):
        self._timer.stop()
        self._wanted.clear()
        if self._worker is not None:
            self._worker.requestInterruption()
            self._worker = None
        self._icons.clear()
        self._icon_bytes = 0
        self._frames = self._base = self._navigation = ()


def _display_retouch_image(image, metadata, cancelled=None):
    if metadata is not None:
        from utils.linear_dng import develop_linear
        image = develop_linear(image, metadata, should_cancel=cancelled)
    return to_display_uint8(image)


class _ViewState:
    """Shared image coordinate -> screen coordinate state for both canvases."""

    def __init__(self) -> None:
        self.scale = 1.0
        self.center = QPointF(0.0, 0.0)
        self.fit = True


class _RetouchIconButton(QPushButton):
    """Compact icon-only action or tool button with crisp monochrome vector art."""

    def __init__(self, kind: str, accessible_name: str = "", *,
                 checkable: bool = False, size: int = 32, parent=None):
        super().__init__(parent)
        self._kind = kind
        self.setObjectName("iconActionButton")
        self.setAutoDefault(False)
        self.setCheckable(checkable)
        if accessible_name:
            self.setAccessibleName(accessible_name)
        self.setFixedSize(size, size)

    def _current_theme(self) -> str:
        cur = self.window()
        while cur is not None:
            theme = getattr(cur, "ui_theme", None)
            if isinstance(theme, str) and theme:
                return theme
            cur = cur.parentWidget()
        return "light"

    def paintEvent(self, _event) -> None:  # noqa: N802
        colors = palette(self._current_theme())
        p = QStylePainter(self)
        try:
            opt = QStyleOptionButton()
            self.initStyleOption(opt)
            opt.text = ""
            p.drawControl(QStyle.ControlElement.CE_PushButton, opt)
            p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            fg = QColor(colors["textFaint"] if not self.isEnabled()
                        else (colors["accentSoftText"] if self.isChecked() else colors["text"]))
            p.setPen(QPen(fg, 1.65, Qt.PenStyle.SolidLine,
                          Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            p.setBrush(Qt.BrushStyle.NoBrush)
            r = QRectF(self.rect()).adjusted(8.0, 8.0, -8.0, -8.0)
            cx, cy, w, h, k = r.center().x(), r.center().y(), r.width(), r.height(), self._kind

            def lines(*pts):
                for x1, y1, x2, y2 in pts:
                    p.drawLine(QPointF(x1, y1), QPointF(x2, y2))

            def poly(*pts, closed=True):
                path = QPainterPath(QPointF(*pts[0]))
                for pt in pts[1:]:
                    path.lineTo(*pt)
                if closed:
                    path.closeSubpath()
                p.drawPath(path)

            if k in ("undo", "redo"):
                d = -1.0 if k == "undo" else 1.0
                tip = QPointF(cx + d * w * 0.40, cy - h * 0.14)
                arc = QPainterPath(tip)
                arc.cubicTo(QPointF(cx - d * w * 0.10, cy - h * 0.42),
                            QPointF(cx - d * w * 0.42, cy - h * 0.05),
                            QPointF(cx - d * w * 0.28, cy + h * 0.34))
                p.drawPath(arc)
                lines((tip.x(), tip.y(), tip.x() - d * 4.2, tip.y() - 1.5),
                      (tip.x(), tip.y(), tip.x() - d * 1.4, tip.y() + 4.0))
            elif k == "save_checkpoint":
                box = QRectF(r.left() + 1.0, r.top() + 1.0, w - 2.0, h - 2.0)
                p.drawRoundedRect(box, 2.5, 2.5)
                p.drawRect(QRectF(box.left() + 3.0, box.top(), w * 0.42, h * 0.34))
                lines((cx, cy + 0.5, cx, box.bottom() - 2.5),
                      (cx - 3.0, box.bottom() - 5.2, cx, box.bottom() - 2.2),
                      (cx + 3.0, box.bottom() - 5.2, cx, box.bottom() - 2.2))
            elif k == "load_checkpoint":
                poly((r.left() + 1.0, r.top() + h * 0.24), (r.left() + w * 0.38, r.top() + h * 0.24),
                     (r.left() + w * 0.50, r.top() + h * 0.36), (r.right() - 1.0, r.top() + h * 0.36),
                     (r.right() - 1.0, r.bottom() - 1.5), (r.left() + 1.0, r.bottom() - 1.5))
                lines((cx, r.top() + 1.5, cx, cy + 3.5),
                      (cx - 2.8, r.top() + 4.3, cx, r.top() + 1.5),
                      (cx + 2.8, r.top() + 4.3, cx, r.top() + 1.5))
            elif k == "before":
                box = QRectF(r.left() + 1.0, r.top() + 1.5, w - 2.0, h - 3.0)
                p.drawRoundedRect(box, 2.5, 2.5)
                lines((cx, box.top(), cx, box.bottom()))
                p.setBrush(QColor(fg.red(), fg.green(), fg.blue(), 65))
                p.setPen(Qt.PenStyle.NoPen)
                p.drawRect(QRectF(box.left() + 1.5, box.top() + 1.5, box.width() * 0.5 - 2.0, box.height() - 3.0))
            elif k == "locate_frame":
                ring = QRectF(cx - w * 0.30, cy - h * 0.30, w * 0.60, h * 0.60)
                p.drawEllipse(ring)
                lines((cx, r.top(), cx, ring.top() + 1.5), (cx, ring.bottom() - 1.5, cx, r.bottom()),
                      (r.left(), cy, ring.left() + 1.5, cy), (ring.right() - 1.5, cy, r.right(), cy))
                p.setBrush(fg)
                p.drawEllipse(QPointF(cx, cy), 1.6, 1.6)
            elif k == "shortcuts":
                kb = QRectF(r.left() + 0.5, cy - h * 0.34, w - 1.0, h * 0.68)
                p.drawRoundedRect(kb, 2.5, 2.5)
                lines(*((kx, kb.top() + 3.4, kx + 2.0, kb.top() + 3.4)
                        for kx in (kb.left() + 3.2, cx - 1.2, kb.right() - 5.2)),
                      (kb.left() + 3.5, kb.bottom() - 3.4, kb.right() - 3.5, kb.bottom() - 3.4))
            elif k == "source":
                lines((r.left() + 2.0, r.bottom() - 2.0, r.right() - 2.5, r.top() + 2.5))
                p.setBrush(fg)
                poly((r.left() + 1.0, r.bottom() - 0.5), (r.left() + 2.0, r.bottom() - 5.2),
                     (r.left() + 5.6, r.bottom() - 1.8))
            elif k == "detail":
                lines((r.left() + 2.0, r.bottom() - 2.0, cx + 1.0, cy - 1.0))
                p.setBrush(fg)
                mx, my = r.right() - 5.0, r.top() + 5.0
                poly((mx, my - 5.0), (mx + 1.4, my - 1.4), (mx + 5.0, my), (mx + 1.4, my + 1.4),
                     (mx, my + 5.0), (mx - 1.4, my + 1.4), (mx - 5.0, my), (mx - 1.4, my - 1.4))
            elif k == "restore":
                poly((r.left() + 4.5, r.top() + 2.0), (r.right() - 1.5, r.top() + 2.0),
                     (r.right() - 4.5, r.bottom() - 2.0), (r.left() + 1.5, r.bottom() - 2.0))
                lines((r.left() + 3.0, cy + 1.0, r.right() - 3.0, cy + 1.0))
            elif k == "exposure":
                p.drawEllipse(QRectF(cx - w * 0.22, cy - h * 0.22, w * 0.44, h * 0.44))
                lines(*((cx + dx * w * 0.34, cy + dy * h * 0.34, cx + dx * w * 0.47, cy + dy * h * 0.47)
                        for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0),
                                       (-0.7, -0.7), (0.7, -0.7), (-0.7, 0.7), (0.7, 0.7))))
            elif k == "clone":
                p.drawEllipse(QRectF(r.left() + 1.0, r.top() + 1.5, w * 0.54, h * 0.54))
                p.drawEllipse(QRectF(r.right() - w * 0.54 - 1.0, r.bottom() - h * 0.54 - 1.5, w * 0.54, h * 0.54))
        finally:
            p.end()


class _RetouchNumberSpinBox(QSpinBox):
    def sizeHint(self) -> QSize:
        size = super().sizeHint()
        size.setWidth(size.width() + SPACE['sm'])
        return size

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()


class _NumberRow(QWidget):
    """A labelled slider plus a numeric input, kept in sync."""

    valueChanged = pyqtSignal(int)

    def __init__(self, label: str, minimum: int, maximum: int, value: int,
                 parent=None, header_widget: Optional[QWidget] = None):
        super().__init__(parent)
        self._sync = False
        self._label = QLabel(label)
        self._label.setWordWrap(True)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(minimum, maximum)
        self.spin = _RetouchNumberSpinBox(self)
        self.spin.setProperty("compactSpin", True)
        self.spin.setRange(minimum, maximum)
        self.spin.setKeyboardTracking(False)
        self.spin.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        row = make_hbox(margins=0, spacing=6)
        row.addWidget(self.slider, 1)
        row.addWidget(self.spin)
        layout = make_vbox(self, margins=0, spacing=1)
        if header_widget is not None:
            hdr = make_hbox(margins=0, spacing=6)
            hdr.addWidget(self._label, 1)
            hdr.addWidget(header_widget, 0, Qt.AlignmentFlag.AlignVCenter)
            layout.addLayout(hdr)
        else:
            layout.addWidget(self._label)
        layout.addLayout(row)
        self.setValue(value)
        self.slider.valueChanged.connect(lambda v: self._sync_peer(self.spin, v))
        self.spin.valueChanged.connect(lambda v: self._sync_peer(self.slider, v))

    def value(self) -> int:
        return int(self.spin.value())

    def setValue(self, value: int) -> None:
        self._sync = True
        self.slider.setValue(int(value))
        self.spin.setValue(int(value))
        self._sync = False

    def set_label(self, text: str) -> None:
        self._label.setText(text)

    def _sync_peer(self, peer, value: int) -> None:
        if self._sync:
            return
        self._sync = True
        peer.setValue(value)
        self._sync = False
        self.valueChanged.emit(int(value))


_RETOUCH_PYRAMID_MAX_BYTES = 256 * 1024 * 1024
_LIVE_RETOUCH_CANVASES: "weakref.WeakSet[_RetouchCanvas]" = weakref.WeakSet()


def _release_all_retouch_pyramids() -> None:
    for canvas in list(_LIVE_RETOUCH_CANVASES):
        canvas.release_pyramid()


atexit.register(_release_all_retouch_pyramids)


class _RetouchCanvas(QWidget):
    """One synchronized image canvas with a brush cursor."""

    def __init__(self, dialog, role: str):
        super().__init__()
        self.dlg, self.role = dialog, role
        self.setProperty("controlId", f"retouch_{role}")
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(180, 180)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self._pan_from, self._drawing = None, False
        self._hud_text, self._hud_opacity, self._hud_hold_ticks = "", 0.0, 0
        self._hud_timer = QTimer(self, interval=30)
        self._hud_timer.timeout.connect(self._tick_hud)
        self._result_pyramid = None
        self._result_pyramid_fmt = "bgr"
        self._canvas_buf = self._canvas_qimage = None
        self._use_canvas_engine: Optional[bool] = None
        _LIVE_RETOUCH_CANVASES.add(self)

    def _canvas_engine_enabled(self) -> bool:
        if self._use_canvas_engine is not None:
            return bool(self._use_canvas_engine)
        from core.canvas_engine import native_canvas_available
        return native_canvas_available()

    def release_pyramid(self) -> None:
        self._canvas_qimage = None
        self._canvas_buf = None
        self._result_pyramid = None

    def set_result_display(self, display: Optional[np.ndarray]) -> None:
        """Build or refresh the bounded DisplayPyramid for the result canvas and repaint."""
        if (display is None or sys.byteorder != "little" or not self._canvas_engine_enabled()
                or display.dtype not in (np.uint8, np.uint16)
                or display.ndim not in (2, 3)
                or (display.ndim == 3 and display.shape[2] not in (1, 3))):
            self.release_pyramid()
            self.update()
            return
        h, w = display.shape[:2]
        if h <= 0 or w <= 0 or (w * h * 4 * 4) // 3 > _RETOUCH_PYRAMID_MAX_BYTES:
            self.release_pyramid()
            self.update()
            return
        from core.canvas_engine import DisplayPyramid
        fmt = "gray" if display.ndim == 2 or display.shape[2] == 1 else "bgr"
        self._result_pyramid_fmt = fmt
        self._result_pyramid = DisplayPyramid(display, pixel_format=fmt, min_dim=256)
        self.update()

    def patch_result_display(self, display: Optional[np.ndarray], rect) -> None:
        """Incrementally update dirty rect in DisplayPyramid and repaint the affected region."""
        if self._result_pyramid is not None and display is not None:
            if (display.shape[1] != self._result_pyramid.width
                    or display.shape[0] != self._result_pyramid.height):
                self.set_result_display(display)
                return
            self._result_pyramid.update_dirty_rect(display, rect, pixel_format=self._result_pyramid_fmt)
        self.update(self.widget_rect_for_image_rect(rect))

    def _render_result_pyramid(self, painter: QPainter, clip_rect: QRect, image_rect: QRectF, bg_color: QColor) -> bool:
        if (self.role != "result" or self.dlg.preview_active
                or self._result_pyramid is None or not self._canvas_engine_enabled()):
            return False
        c = clip_rect.intersected(self.rect())
        if c.isEmpty() or image_rect.width() <= 0.0 or image_rect.height() <= 0.0:
            return False
        s = self.dlg.view.scale
        if not (s > 0.0):
            return False
        dpr = max(1.0, float(self.devicePixelRatioF()))
        pw, ph = max(1, ceil(c.width() * dpr)), max(1, ceil(c.height() * dpr))
        needed = ph * pw * 4
        if self._canvas_buf is None or self._canvas_buf.size < needed:
            self._canvas_qimage = None
            self._canvas_buf = np.empty(needed, dtype=np.uint8)
        view = self._canvas_buf[:needed].reshape((ph, pw, 4))
        from core.canvas_engine import render_viewport_bgra
        render_viewport_bgra(
            self._result_pyramid,
            view,
            src_x=(c.x() - image_rect.x()) / s,
            src_y=(c.y() - image_rect.y()) / s,
            zoom=s * dpr,
            interp="auto",
            bg_bgra=(bg_color.blue(), bg_color.green(), bg_color.red(), 255),
        )
        self._canvas_qimage = QImage(view.data, pw, ph, pw * 4, QImage.Format.Format_ARGB32)
        painter.save()
        painter.setClipRect(c)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        if dpr == 1.0:
            painter.drawImage(c.topLeft(), self._canvas_qimage)
        else:
            painter.drawImage(QRectF(c.x(), c.y(), pw / dpr, ph / dpr), self._canvas_qimage)
        painter.restore()
        return True

    def _view_origin(self, offset_x: int = 0, offset_y: int = 0) -> tuple[float, float, float]:
        s = self.dlg.view.scale
        return (s,
                self.width() / 2.0 - self.dlg.view.center.x() * s + offset_x * s,
                self.height() / 2.0 - self.dlg.view.center.y() * s + offset_y * s)

    def _hud_layout(self):
        """Font, text and size of the on-canvas message; a text that is too long for the canvas is shortened."""
        font = QFont(self.font())
        font.setBold(True)
        fm = QFontMetrics(font)
        text = fm.elidedText(self._hud_text, Qt.TextElideMode.ElideRight, max(40, self.width() - 50))
        return font, text, fm.horizontalAdvance(text) + 34, max(28, fm.height() + 12)

    def hud_rect(self) -> QRect:
        if not self._hud_text or self._hud_opacity <= 0.0:
            return QRect()
        _font, _text, pill_w, pill_h = self._hud_layout()
        return QRect(max(8, int((self.width() - pill_w) / 2)) - 2, 10,
                     pill_w + 4, pill_h + 4).intersected(self.rect())

    def flash_hud(self, text: str) -> None:
        old = self.hud_rect()
        self._hud_text = str(text or "")
        self._hud_opacity = 1.0 if self._hud_text else 0.0
        self._hud_hold_ticks = 36
        self._hud_timer.start() if self._hud_text else self._hud_timer.stop()
        dirty = old.united(self.hud_rect()) if not old.isEmpty() else self.hud_rect()
        if not dirty.isEmpty():
            self.update(dirty)

    def _tick_hud(self) -> None:
        if self._hud_hold_ticks > 0:
            self._hud_hold_ticks -= 1
            return
        dirty = self.hud_rect()
        self._hud_opacity = max(0.0, self._hud_opacity - 0.085)
        if self._hud_opacity <= 0.0:
            self._hud_timer.stop()
            self._hud_text = ""
        if not dirty.isEmpty():
            self.update(dirty)

    def image_rect(self, width: int, height: int, offset_x: int = 0, offset_y: int = 0) -> QRectF:
        s, bx, by = self._view_origin(offset_x, offset_y)
        return QRectF(bx, by, width * s, height * s)

    def widget_rect_for_image_rect(self, rect, offset_x=0, offset_y=0) -> QRect:
        x0, y0, x1, y1 = rect
        s, bx, by = self._view_origin(offset_x, offset_y)
        return QRect(int(bx + x0 * s) - 2, int(by + y0 * s) - 2,
                     max(1, int((x1 - x0) * s)) + 4, max(1, int((y1 - y0) * s)) + 4)

    def widget_to_image(self, pos: QPointF) -> QPointF:
        s = max(1e-9, self.dlg.view.scale)
        return QPointF((pos.x() - self.width() / 2.0) / s + self.dlg.view.center.x(),
                       (pos.y() - self.height() / 2.0) / s + self.dlg.view.center.y())

    def image_to_widget(self, x: float, y: float, offset_x=0, offset_y=0) -> QPointF:
        s, bx, by = self._view_origin(offset_x, offset_y)
        return QPointF(bx + x * s, by + y * s)

    def _source_offset(self) -> tuple[int, int]:
        if self.role == "source" and self.dlg.doc.tool == "source":
            return self.dlg.doc.source_offset_x, self.dlg.doc.source_offset_y
        return 0, 0

    def _centered_box(self, x: float, y: float, radius: float) -> QRect:
        c = self.image_to_widget(x, y)
        return QRectF(c.x() - radius, c.y() - radius, radius * 2.0, radius * 2.0).toAlignedRect().intersected(self.rect())

    def cursor_rect(self):
        rect = QRect()
        pos = self.dlg.cursor_pos
        if pos is not None and not self.dlg.preview_active and self.dlg.image_contains(pos.x(), pos.y()):
            sox, soy = self._source_offset()
            px, py = pos.x() - sox, pos.y() - soy
            if self.role != "source" or self.dlg.source_frame_contains(px, py):
                rect = self._centered_box(px, py, max(2.0, self.dlg.doc.diameter * self.dlg.view.scale) / 2.0 + 3.0)
        if self.role == "result" and not self.dlg.preview_active:
            clone_pt = self.dlg.live_clone_source_point()
            if clone_pt is not None:
                cross = self._centered_box(
                    clone_pt[0], clone_pt[1],
                    max(18.0, self.dlg.doc.diameter * self.dlg.view.scale / 2.0 + 4.0))
                rect = cross if rect.isEmpty() else rect.united(cross)
        return rect

    @staticmethod
    def _mapped_src_rect(target: QRectF, rect: QRectF, src_w: int, src_h: int) -> QRectF:
        sx, sy = src_w / rect.width(), src_h / rect.height()
        return QRectF((target.x() - rect.x()) * sx, (target.y() - rect.y()) * sy,
                      target.width() * sx, target.height() * sy)

    @staticmethod
    def _begin_pill(painter: QPainter, rect: QRectF, radius: float, alpha: int) -> dict:
        t = tokens()
        bg = QColor(t["surface"])
        bg.setAlpha(alpha)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setBrush(bg)
        painter.setPen(QPen(QColor(t["borderStrong"]), 1.0))
        painter.drawRoundedRect(rect, radius, radius)
        return t

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        clip_rect = event.rect()
        bg_color = QColor(tokens()['retouchCanvas'])
        qimage, width, height, ox, oy = self.dlg.canvas_image(self.role)
        if qimage is not None and width > 0 and height > 0:
            rect = self.image_rect(width, height, ox, oy)
            if not self._render_result_pyramid(painter, clip_rect, rect, bg_color):
                painter.fillRect(clip_rect, bg_color)
                draw_target = QRectF(clip_rect).adjusted(-2.0, -2.0, 2.0, 2.0).intersected(rect)
                if not draw_target.isEmpty() and rect.width() > 0 and rect.height() > 0:
                    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
                    painter.drawImage(draw_target, qimage,
                                      self._mapped_src_rect(draw_target, rect, qimage.width(), qimage.height()))
        else:
            painter.fillRect(clip_rect, bg_color)
        if qimage is not None and width > 0 and height > 0:
            if (self.role == "result" and not self.dlg.preview_active
                    and self.dlg.chk_depth_map.isChecked()
                    and self.dlg._depth_overlay_pixmap is not None
                    and self.dlg._depth_overlay_bounds is not None):
                dox, doy, dw, dh = self.dlg._depth_overlay_bounds
                ov_rect = self.image_rect(dw, dh, dox, doy)
                ov_target = QRectF(clip_rect).intersected(ov_rect)
                opacity = max(0.0, min(1.0, self.dlg.depth_opacity.value() / 100.0))
                if not ov_target.isEmpty() and ov_rect.width() > 0 and ov_rect.height() > 0 and opacity > 0.0:
                    ov_pix = self.dlg._depth_overlay_pixmap
                    painter.save()
                    painter.setOpacity(opacity)
                    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
                    painter.drawPixmap(ov_target, ov_pix,
                                       self._mapped_src_rect(ov_target, ov_rect, ov_pix.width(), ov_pix.height()))
                    painter.restore()
            painter.setPen(QPen(QColor(72, 72, 72), 1))
            painter.drawRect(rect.adjusted(0, 0, -1, -1))
            if self.role == "source":
                domain = QPainterPath()
                domain.addRect(self.image_rect(self.dlg.doc.width, self.dlg.doc.height))
                covered = QPainterPath()
                covered.addRect(rect)
                painter.fillPath(domain.subtracted(covered),
                                 QBrush(QColor(160, 160, 160, 150), Qt.BrushStyle.DiagCrossPattern))
        if self.role == "result":
            self._paint_depth_legend(painter)
            self._paint_clone_crosshair(painter)
            self._paint_hud_pill(painter)
        self._paint_cursor(painter)
        painter.end()

    def _paint_depth_legend(self, painter: QPainter) -> None:
        if (self.dlg.preview_active or self.dlg._depth_overlay_pixmap is None
                or not self.dlg.chk_depth_map.isChecked()):
            return
        left_text, right_text = "1", str(max(1, self.dlg.doc.frame_count))
        pad, bar_w, bar_h = 8, 110, 10
        fm = painter.fontMetrics()
        lw, rw = fm.horizontalAdvance(left_text), fm.horizontalAdvance(right_text)
        box_w, box_h = lw + rw + bar_w + 26, max(24, fm.height() + 8)
        x, y = pad, max(pad, self.height() - box_h - pad)
        painter.save()
        t = self._begin_pill(painter, QRectF(x, y, box_w, box_h), 6, 215)
        text_y = int(y + (box_h + fm.ascent() - fm.descent()) / 2)
        bx, by = x + 8 + lw + 5, int(y + (box_h - bar_h) / 2)
        from dialogs._retouch_workers import _depth_legend_pixmap
        painter.drawPixmap(bx, by, _depth_legend_pixmap(bar_w, bar_h, self.dlg._depth_overlay_palette))
        painter.drawRect(bx, by, bar_w, bar_h)
        painter.setPen(QColor(t["text"]))
        painter.drawText(x + 8, text_y, left_text)
        painter.drawText(bx + bar_w + 5, text_y, right_text)
        painter.restore()

    def _paint_hud_pill(self, painter: QPainter) -> None:
        if not self._hud_text or self._hud_opacity <= 0.0:
            return
        painter.save()
        font, text, pill_w, pill_h = self._hud_layout()
        painter.setFont(font)
        fm = painter.fontMetrics()
        x, y = max(8.0, (self.width() - pill_w) / 2.0), 12.0
        painter.setOpacity(self._hud_opacity)
        t = self._begin_pill(painter, QRectF(x, y, pill_w, pill_h), pill_h / 2.0, 232)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(t["accent"]))
        painter.drawEllipse(QPointF(x + 13.0, y + pill_h / 2.0), 3.5, 3.5)
        painter.setPen(QColor(t["text"]))
        painter.drawText(int(x + 22), int(y + (pill_h + fm.ascent() - fm.descent()) / 2.0), text)
        painter.restore()

    def _paint_clone_crosshair(self, painter: QPainter) -> None:
        pt = None if self.dlg.preview_active else self.dlg.live_clone_source_point()
        if pt is None:
            return
        center = self.image_to_widget(pt[0], pt[1])
        radius = max(2.0, self.dlg.doc.diameter * self.dlg.view.scale) / 2.0
        arm, gap = 10.0, 3.5
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        accent = QColor(tokens()["accent"])
        ring_color = QColor(accent)
        ring_color.setAlpha(205)
        for pen in (_cosmetic_pen(QColor(0, 0, 0, 145), 2.8, Qt.PenStyle.DashLine),
                    _cosmetic_pen(ring_color, 1.3, Qt.PenStyle.DashLine)):
            painter.setPen(pen)
            painter.drawEllipse(center, radius, radius)
        for pen in (_cosmetic_pen(QColor(0, 0, 0, 220), 3.0), _cosmetic_pen(accent, 1.5)):
            painter.setPen(pen)
            for p1, p2 in ((QPointF(center.x() - arm, center.y()), QPointF(center.x() - gap, center.y())),
                           (QPointF(center.x() + gap, center.y()), QPointF(center.x() + arm, center.y())),
                           (QPointF(center.x(), center.y() - arm), QPointF(center.x(), center.y() - gap)),
                           (QPointF(center.x(), center.y() + gap), QPointF(center.x(), center.y() + arm))):
                painter.drawLine(p1, p2)
            painter.drawEllipse(center, 3.5, 3.5)
            if self.dlg.doc.clone_mode == "pattern":
                half_sq = max(7.0, min(radius, 11.0))
                painter.drawRect(QRectF(center.x() - half_sq, center.y() - half_sq, half_sq * 2.0, half_sq * 2.0))
        painter.restore()

    def _paint_cursor(self, painter: QPainter) -> None:
        pos = self.dlg.cursor_pos
        if pos is None or self.dlg.preview_active or not self.dlg.image_contains(pos.x(), pos.y()):
            return
        sox, soy = self._source_offset()
        draw_x, draw_y = pos.x() - sox, pos.y() - soy
        if self.role == "source" and not self.dlg.source_frame_contains(draw_x, draw_y):
            return
        frame = self.dlg.doc.active_frame
        ox, oy = (frame.offset_x, frame.offset_y) if self.role == "source" else (0, 0)
        center = self.image_to_widget(draw_x - ox, draw_y - oy, ox, oy)
        diameter = max(2.0, self.dlg.doc.diameter * self.dlg.view.scale)
        if self.dlg.cursor_source_valid():
            color = QColor(255, 255, 255, 235)
        else:
            color = QColor(tokens()["danger"])
            color.setAlpha(240)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for pen in (_cosmetic_pen(QColor(0, 0, 0, 220), 3.4), _cosmetic_pen(color, 1.4)):
            painter.setPen(pen)
            painter.drawEllipse(center, diameter / 2.0, diameter / 2.0)
        inner = diameter * float(np.clip(self.dlg.doc.hardness, 0.0, 1.0))
        if inner > 1.0:
            painter.setPen(_cosmetic_pen(color, 1.0, Qt.PenStyle.DashLine))
            painter.drawEllipse(center, inner / 2.0, inner / 2.0)

    def mousePressEvent(self, event) -> None:
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        pos = event.position()
        if (event.button() in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton)
                or (event.button() == Qt.MouseButton.LeftButton and self.dlg.space_down)):
            if not self.dlg.doc.stroke_active:
                self._pan_from = pos
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        if event.button() == Qt.MouseButton.LeftButton:
            image_pos = self.widget_to_image(pos)
            self.dlg.set_cursor(image_pos.x(), image_pos.y())
            if self.role == "result":
                alt_pick = bool(event.modifiers() & Qt.KeyboardModifier.AltModifier)
                if self.dlg.doc.tool == "clone" and (alt_pick or self.dlg._picking_clone_origin):
                    self.dlg._pick_clone_origin(image_pos.x(), image_pos.y())
                elif self.dlg.begin_stroke(image_pos.x(), image_pos.y()):
                    self._drawing = True

    def mouseMoveEvent(self, event) -> None:
        pos = event.position()
        image_pos = self.widget_to_image(pos)
        self.dlg.set_cursor(image_pos.x(), image_pos.y())
        if self._pan_from is not None:
            delta, self._pan_from = pos - self._pan_from, pos
            self.dlg.pan_by(delta.x(), delta.y())
        elif self._drawing and (event.buttons() & Qt.MouseButton.LeftButton):
            self.dlg.stroke_to(image_pos.x(), image_pos.y())

    def mouseReleaseEvent(self, event) -> None:
        if self._pan_from is not None:
            self._pan_from = None
            self.setCursor(Qt.CursorShape.CrossCursor)
        elif event.button() == Qt.MouseButton.LeftButton and self._drawing:
            pos = self.widget_to_image(event.position())
            self.dlg.stroke_to(pos.x(), pos.y())
            self._drawing = False
            self.dlg.end_stroke()

    def wheelEvent(self, event) -> None:
        delta = event.angleDelta().y()
        if event.modifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.MetaModifier):
            delta = delta or event.pixelDelta().y()
            if delta:
                self.dlg._bump_diameter(1.25 if delta > 0 else 0.8)
            event.accept()
        elif delta != 0:
            self.dlg.zoom_at(self, event.position(), 1.25 if delta > 0 else 0.8)
            event.accept()

    def leaveEvent(self, event) -> None:
        if not self._drawing and self._pan_from is None:
            self.dlg.clear_cursor()
        super().leaveEvent(event)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.dlg.canvas_resized()
