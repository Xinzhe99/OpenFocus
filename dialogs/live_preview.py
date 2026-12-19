"""Standalone Interactive Live Color Preview window for OpenFocus A/B/C.

Provides real-time parameter tuning (Radius, Smoothing, Feather), instant
aligned/unaligned source stack scrubbing, live Depth Map Histogram with
dual-handle Substack Selection, and non-blocking latest-wins background updates.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from functools import partial
import logging
import threading
import time
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np
from PyQt6 import sip
from PyQt6.QtCore import QEvent, QPointF, QRectF, QSignalBlocker, Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QMouseEvent, QPainter, QPainterPath, QPen, QPixmap, QWheelEvent
from PyQt6.QtWidgets import (
    QAbstractSpinBox, QApplication, QButtonGroup, QCheckBox, QComboBox, QDialog, QFrame, QLabel,
    QLineEdit, QProgressBar, QRadioButton, QScrollArea, QSizePolicy, QSlider, QVBoxLayout, QWidget,
)

from core.algorithms import FUSION_DEFAULT, get_fusion, live_preview_fusion_ids, resolve_fusion_parameters
from core.live_preview import session_get_source_frame, session_proxy_size, session_render, unpack_render_result
from locales import trans
from ui import styles
from ui._qt_builders import make_button, make_card, make_hbox, make_vbox, pin_button_min_width
from constants import ALIGN_DEFAULT
from ui.algorithm_parameters import AlgorithmParameterPanel
from ui.context_help import register_help_target
from utils.design_tokens import FONT, RADIUS, SPACE, WEIGHT, palette, ui_font_sizes
from utils.image_utils import cv2_to_pixmap
from utils.logging_setup import get_logger
from utils.platform_utils import configure_native_worker_stack
from widgets.flow_layout import FlowPanel
from widgets.stepper import StepperSpinBox

_logger = get_logger(__name__)
LIVE_PREVIEW_METHODS: tuple[tuple[str, str, str], ...] = (
    ("openfocus_a", "live_preview_method_a", "OpenFocus - A"),
    ("openfocus_b", "live_preview_method_b", "OpenFocus - B"),
    ("openfocus_c", "live_preview_method_c", "OpenFocus - C"),
)
PREVIEW_SIZE_PRESETS: tuple[tuple[str, str], ...] = (
    ("small", "live_preview_size_small"), ("medium", "live_preview_size_medium"), ("large", "live_preview_size_large"),
)
_METHOD_SHORT_NAMES: dict[str, str] = {mid: short for mid, _lk, short in LIVE_PREVIEW_METHODS}
_BUILTIN_METHOD_META: dict[str, tuple[str, str]] = {mid: (lk, s) for mid, lk, s in LIVE_PREVIEW_METHODS}
_ORPHAN_PREVIEW_WORKERS: set[QThread] = set()
_RETRANSLATE_TEXTS: tuple[tuple[str, str], ...] = (
    ("lbl_size", "live_preview_size_label"), ("btn_zoom_fit", "live_preview_zoom_fit"),
    ("btn_zoom_100", "live_preview_zoom_100"), ("btn_split_compare", "live_preview_split_compare"),
    ("lbl_method_title", "live_preview_section_method"), ("lbl_params_title", "live_preview_section_params"),
    ("lbl_stack_title", "live_preview_section_stack"), ("btn_view_fused", "live_preview_view_fused"),
    ("chk_show_aligned", "live_preview_show_aligned"), ("lbl_peek_hint", "live_preview_shortcuts_hint"),
    ("lbl_hist_title", "live_preview_section_histogram"), ("lbl_substack_caption", "live_preview_substack_label"),
    ("btn_reset_substack", "live_preview_substack_reset"), ("btn_apply", "live_preview_btn_apply"),
    ("btn_enqueue", "live_preview_btn_enqueue"), ("btn_close", "btn_close"),
)
_RETRANSLATE_TIPS: tuple[tuple[str, str], ...] = (
    ("btn_zoom_fit", "live_preview_fit_hint"), ("canvas", "live_preview_fit_hint"),
    ("btn_split_compare", "live_preview_split_compare_hint"), ("chk_show_aligned", "live_preview_show_aligned_hint"),
)


def _registered_live_preview_entries() -> list[tuple[str, Optional[str], str]]:
    return [
        (mid, meta[0], meta[1]) if (meta := _BUILTIN_METHOD_META.get(mid)) is not None
        else (mid, None, get_fusion(mid).display_name)
        for mid in live_preview_fusion_ids()
    ]


def _uses_fast_sliders(method: str, spec) -> bool:
    from core.live_preview import _resolve_fast_live_preview_engine
    return _resolve_fast_live_preview_engine(method) is not None and all(
        p.key in ("radius", "smoothing", "feather") and not p.choices and p.minimum is not None
        and p.maximum is not None and not isinstance(p.default, bool) and isinstance(p.default, (int, float))
        for p in spec.parameters
    )


def _release_orphan_preview_worker(worker: QThread) -> None:
    if worker in _ORPHAN_PREVIEW_WORKERS:
        _ORPHAN_PREVIEW_WORKERS.remove(worker)
        worker.deleteLater()


def _qcolor_with_alpha(hex_or_css: str, alpha: int) -> QColor:
    c = QColor(hex_or_css)
    c.setAlpha(max(0, min(255, int(alpha))))
    return c


def _close_quietly(obj: Any) -> None:
    if callable(close_fn := getattr(obj, "close", None)):
        try:
            close_fn()
        except Exception as exc:
            _logger.debug("close() failed on %r: %s", obj, exc)


def _call_with_fallback(fn, args: tuple, kwargs_candidates: Sequence[dict[str, Any]]):
    for idx, kw in enumerate(kwargs_candidates):
        try:
            return fn(*args, **kw)
        except TypeError:
            if idx == len(kwargs_candidates) - 1:
                raise
    return None


def _lbl(parent: Optional[QWidget], text: str = "", *, object_name: Optional[str] = None,
         control_id: Optional[str] = None, wrap: bool = False,
         align: Optional[Qt.AlignmentFlag] = None, min_width: Optional[int] = None) -> QLabel:
    w = QLabel(text, parent)
    if object_name:
        w.setObjectName(object_name)
    if control_id:
        w.setProperty("controlId", control_id)
    if wrap:
        w.setWordWrap(True)
    if align is not None:
        w.setAlignment(align)
    if min_width is not None:
        w.setMinimumWidth(min_width)
    return w


def _add_all(layout, *widgets) -> None:
    for w in widgets:
        layout.addWidget(w)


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

    def is_split_compare(self) -> bool:
        return self._split_compare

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

    def _hits_split_divider(self, pos: QPointF) -> bool:
        if not (self._split_compare and self.has_image() and self._source_pixmap is not None):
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
            if split_active and self._source_pixmap is not None:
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


class DepthHistogramWidget(QWidget):
    """Custom QPainter depth-contribution histogram with substack range shading."""

    sliceClicked = pyqtSignal(int)
    _PAD_X, _PAD_TOP, _PAD_BOTTOM = 10, 8, 16

    def __init__(self, parent: Optional[QWidget] = None, *, theme: str = "light"):
        super().__init__(parent)
        self._theme, self._values = theme, np.zeros(0, dtype=np.float32)
        self._start_idx, self._end_idx, self._current_slice = 0, 0, -1
        self._empty_text: str = trans.t("live_preview_no_histogram")
        self.setMinimumHeight(74)
        self.setMaximumHeight(82)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def set_theme(self, theme: str) -> None:
        self._theme = theme
        self.update()

    def set_empty_text(self, text: str) -> None:
        self._empty_text = text
        self.update()

    def set_histogram(self, values: Optional[Sequence[float]]) -> None:
        if values is None or len(values) == 0:
            self._values = np.zeros(0, dtype=np.float32)
        else:
            arr = np.asarray(values, dtype=np.float32).ravel()
            self._values = np.where(np.isfinite(arr), np.maximum(arr, 0.0), 0.0)
        self.update()

    def set_substack_range(self, start_idx: int, end_idx: int) -> None:
        self._start_idx, self._end_idx = int(start_idx), int(end_idx)
        self.update()

    def set_current_slice(self, index: int) -> None:
        if index != self._current_slice:
            self._current_slice = int(index)
            self.update()

    def _plot_rect(self) -> QRectF:
        return QRectF(self._PAD_X, self._PAD_TOP, max(1.0, self.width() - 2 * self._PAD_X), max(1.0, self.height() - self._PAD_TOP - self._PAD_BOTTOM))

    def _index_for_x(self, x: float) -> int:
        if (n := len(self._values)) <= 1:
            return 0
        plot = self._plot_rect()
        return max(0, min(n - 1, int(round(((x - plot.left()) / max(1.0, plot.width())) * (n - 1)))))

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if len(self._values) > 0:
            idx, total = self._index_for_x(event.position().x()), float(self._values.sum())
            self.setToolTip(trans.t("live_preview_histogram_tip").format(i=idx + 1, pct=(float(self._values[idx]) / total * 100.0) if total > 1e-12 else 0.0))
        super().mouseMoveEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and len(self._values) > 0:
            self.sliceClicked.emit(self._index_for_x(event.position().x()))
            event.accept()
            return
        super().mousePressEvent(event)

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter, t = QPainter(self), palette(self._theme)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        bg_path = QPainterPath()
        bg_path.addRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), RADIUS["sm"], RADIUS["sm"])
        painter.fillPath(bg_path, QColor(t["surfaceSunken"]))
        painter.setPen(QPen(QColor(t["border"]), 1.0))
        painter.drawPath(bg_path)
        plot, n = self._plot_rect(), len(self._values)
        if n == 0:
            painter.setPen(QColor(t["textMuted"]))
            font = painter.font()
            font.setPointSize(FONT["caption"])
            painter.setFont(font)
            painter.drawText(plot, Qt.AlignmentFlag.AlignCenter, self._empty_text)
            return
        for pen, y in ((QPen(_qcolor_with_alpha(t["border"], 140), 1.0, Qt.PenStyle.DotLine), plot.top() + plot.height() * 0.5), (QPen(QColor(t["borderStrong"]), 1.0), plot.bottom())):
            painter.setPen(pen)
            painter.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
        vmax, start = float(self._values.max()), max(0, min(n - 1, self._start_idx))
        end = max(start, max(0, min(n - 1, self._end_idx)))
        x_start, x_end = ((plot.left() + (start / (n - 1)) * plot.width(), plot.left() + (end / (n - 1)) * plot.width()) if n > 1 else (plot.left(), plot.right()))
        scrim = _qcolor_with_alpha(t["text"], 22 if self._theme == "light" else 56)
        if start > 0 and x_start > plot.left():
            painter.fillRect(QRectF(plot.left(), plot.top(), x_start - plot.left(), plot.height()), scrim)
        if end < n - 1 and x_end < plot.right():
            painter.fillRect(QRectF(x_end, plot.top(), plot.right() - x_end, plot.height()), scrim)
        bar_step = plot.width() / max(1, n)
        bar_w = max(1.5, bar_step - (1.0 if bar_step >= 4.0 else 0.3))
        active_fill, peak_accent, inactive_fill = QColor(t["accent"]), QColor(t["accentHover"]), _qcolor_with_alpha(t["textMuted"], 85)
        if vmax > 1e-12:
            for i in range(n):
                if (val := float(self._values[i])) <= 0.0:
                    continue
                norm = val / vmax
                bh = max(2.0, norm * (plot.height() - 3.0))
                bx = (max(plot.left(), min(plot.right() - bar_w, plot.left() + (i / (n - 1)) * plot.width() - bar_w * 0.5)) if n > 1 else plot.left() + (plot.width() - bar_w) * 0.5)
                painter.fillRect(QRectF(bx, plot.bottom() - bh, bar_w, bh), (peak_accent if norm > 0.85 else active_fill) if start <= i <= end else inactive_fill)
        if start > 0 or end < n - 1:
            painter.setPen(QPen(QColor(t["accent"]), 1.5))
            for cond, vx in ((start > 0, x_start), (end < n - 1, x_end)):
                if cond:
                    painter.drawLine(QPointF(vx, plot.top()), QPointF(vx, plot.bottom()))
        if 0 <= self._current_slice < n:
            sx = plot.left() + (self._current_slice / max(1, n - 1)) * plot.width()
            painter.setPen(QPen(QColor(t["text"]), 1.5))
            painter.drawLine(QPointF(sx, plot.top()), QPointF(sx, plot.bottom()))
        font = painter.font()
        font.setPointSize(max(7, FONT["caption"] - 1))
        painter.setFont(font)
        painter.setPen(QColor(t["textFaint"]))
        ly, fm = self.height() - 3, painter.fontMetrics()
        painter.drawText(int(plot.left()), ly, "1")
        painter.drawText(int(plot.right() - fm.horizontalAdvance(str(n))), ly, str(n))
        if n >= 3:
            mid = str((n + 1) // 2)
            painter.drawText(int(plot.center().x() - fm.horizontalAdvance(mid) * 0.5), ly, mid)


class SubstackRangeSlider(QWidget):
    """Crisp dual-handle range slider aligned with DepthHistogramWidget."""

    rangeChanged = pyqtSignal(int, int)
    dragStarted = pyqtSignal()
    dragFinished = pyqtSignal()
    _PAD_X, _HANDLE_R = 10, 7

    def __init__(self, parent: Optional[QWidget] = None, *, theme: str = "light"):
        super().__init__(parent)
        self._theme, self._active_handle, self._hover_handle = theme, None, None
        self._minimum, self._maximum, self._start, self._end, self._min_span = 0, 1, 0, 1, 1
        self.setFixedHeight(26)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def set_theme(self, theme: str) -> None:
        self._theme = theme
        self.update()

    def set_bounds(self, minimum: int, maximum: int, *, min_span: int = 1) -> None:
        self._minimum, self._maximum = int(minimum), max(int(minimum), int(maximum))
        self._min_span = min(max(0, int(min_span)), self._maximum - self._minimum)
        self._start = max(self._minimum, min(self._start, self._maximum - self._min_span))
        self._end = max(self._start + self._min_span, min(self._end, self._maximum))
        self.update()

    def set_range(self, start: int, end: int, *, emit: bool = False) -> None:
        s = max(self._minimum, min(int(start), self._maximum - self._min_span))
        e = max(s + self._min_span, min(int(end), self._maximum))
        if s == self._start and e == self._end:
            return
        self._start, self._end = s, e
        self.update()
        if emit:
            self.rangeChanged.emit(self._start, self._end)

    def start_value(self) -> int:
        return self._start

    def end_value(self) -> int:
        return self._end

    def range_values(self) -> tuple[int, int]:
        return (self._start, self._end)

    def _track_left(self) -> float:
        return float(self._PAD_X)

    def _track_width(self) -> float:
        return max(1.0, float(self.width() - 2 * self._PAD_X))

    def _x_for_val(self, val: int) -> float:
        return self._track_left() + ((val - self._minimum) / max(1, self._maximum - self._minimum)) * self._track_width()

    def _val_for_x(self, x: float) -> int:
        if (span := self._maximum - self._minimum) <= 0:
            return self._minimum
        return max(self._minimum, min(self._maximum, int(round(self._minimum + ((x - self._track_left()) / self._track_width()) * span))))

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self.isEnabled():
            x = event.position().x()
            self._active_handle = "start" if abs(x - self._x_for_val(self._start)) <= abs(x - self._x_for_val(self._end)) else "end"
            self.dragStarted.emit()
            self._drag_to(x)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        x = event.position().x()
        if self._active_handle is not None:
            self._drag_to(x)
            event.accept()
            return
        hover = "start" if abs(x - self._x_for_val(self._start)) <= self._HANDLE_R + 4 else ("end" if abs(x - self._x_for_val(self._end)) <= self._HANDLE_R + 4 else None)
        if hover != self._hover_handle:
            self._hover_handle = hover
            self.setCursor(Qt.CursorShape.SizeHorCursor if hover else Qt.CursorShape.PointingHandCursor)
            self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self._active_handle is not None:
            self._active_handle = None
            self.update()
            self.dragFinished.emit()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def _drag_to(self, x: float) -> None:
        val = self._val_for_x(x)
        if self._active_handle == "start":
            if (new_val := max(self._minimum, min(val, self._end - self._min_span))) == self._start:
                return
            self._start = new_val
        elif self._active_handle == "end":
            if (new_val := min(self._maximum, max(val, self._start + self._min_span))) == self._end:
                return
            self._end = new_val
        else:
            return
        self.update()
        self.rangeChanged.emit(self._start, self._end)

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter, t, cy = QPainter(self), palette(self._theme), self.height() * 0.5
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        left, right, xs, xe = self._track_left(), self._track_left() + self._track_width(), self._x_for_val(self._start), self._x_for_val(self._end)
        painter.setPen(Qt.PenStyle.NoPen)
        for col, rx, rw in ((t["surfaceActive"], left, right - left), (t["accent"] if self.isEnabled() else t["borderStrong"], xs, max(2.0, xe - xs))):
            painter.setBrush(QColor(col))
            painter.drawRoundedRect(QRectF(rx, cy - 2.0, rw, 4.0), 2.0, 2.0)
        for name, hx in (("start", xs), ("end", xe)):
            is_act, is_hov = self._active_handle == name, self._hover_handle == name
            r = self._HANDLE_R + (1.0 if is_act else 0.0)
            painter.setBrush(QColor(t["accentSoft"] if is_act else t["surface"]))
            painter.setPen(QPen(QColor(t["accent"] if (is_act or is_hov) else t["borderStrong"]), 1.8 if (is_act or is_hov) else 1.2))
            painter.drawEllipse(QPointF(hx, cy), r, r)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(t["accent"] if self.isEnabled() else t["textFaint"]))
            painter.drawEllipse(QPointF(hx, cy), 2.2, 2.2)


class _ParamSliderRow(QWidget):
    """Minimalist label + slider + StepperSpinBox parameter row."""

    valueChanged = pyqtSignal(int)

    def __init__(self, label_text: str, *, minimum: int, maximum: int, value: int, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._minimum, self._maximum = int(minimum), int(maximum)
        root, header = make_vbox(self, margins=0, spacing=2), make_hbox(margins=0, spacing=6)
        self.label = QLabel(self)
        self.spin = StepperSpinBox(self, minimum=minimum, maximum=maximum, step=1, decimals=0, value=value)
        self.spin.setFixedWidth(74)
        header.addWidget(self.label, 1)
        header.addWidget(self.spin)
        root.addLayout(header)
        self.slider = QSlider(Qt.Orientation.Horizontal, self)
        self.slider.setRange(minimum, maximum)
        self.slider.setSingleStep(1)
        self.slider.setPageStep(max(1, (maximum - minimum) // 10))
        self.slider.setValue(value)
        root.addWidget(self.slider)
        self.set_label(label_text)
        self.slider.valueChanged.connect(lambda v: self._sync_changed(self.spin, int(v)))
        self.spin.valueChanged.connect(lambda v: self._sync_changed(self.slider, int(round(v))))

    def _set_accessible_names(self, text: str) -> None:
        for w in (self.slider, self.spin, self.spin.lineEdit()):
            w.setAccessibleName(text)

    def set_label(self, text: str) -> None:
        clean = (text or "").rstrip(":： ").strip()
        self.label.setText(clean)
        self._set_accessible_names(clean)

    def set_range(self, minimum: int, maximum: int) -> None:
        self._minimum, self._maximum = int(minimum), int(maximum)
        with QSignalBlocker(self.slider), QSignalBlocker(self.spin):
            self.slider.setRange(self._minimum, self._maximum)
            self.spin.setRange(self._minimum, self._maximum)

    def set_value(self, value: int) -> None:
        clamped = max(self._minimum, min(self._maximum, int(round(value))))
        with QSignalBlocker(self.slider), QSignalBlocker(self.spin):
            self.slider.setValue(clamped)
            self.spin.setValue(clamped)

    def value(self) -> int:
        return int(self.slider.value())

    def _sync_changed(self, peer: QWidget, val: int) -> None:
        with QSignalBlocker(peer):
            peer.setValue(val)
        self.valueChanged.emit(val)


class _LivePreviewWorker(QThread):
    """Single persistent latest-wins worker for proxy preparation and live fusion."""

    prepareProgress = pyqtSignal(int, int, int, str)
    prepareReady = pyqtSignal(int, int, int)
    frameReady = pyqtSignal(int, object, object, float, int, int, str, bool)
    sourceReady = pyqtSignal(int, int, object)
    failed = pyqtSignal(int, str)

    def __init__(self, session_factory: Callable[[str], Any], parent: Optional[QWidget] = None):
        super().__init__(parent)
        configure_native_worker_stack(self)
        self._session_factory = session_factory
        self._cond, self._session_lock = threading.Condition(), threading.Lock()
        self._stop_flag, self._cancel_prepare = False, threading.Event()
        self._active_render_cancel: Optional[threading.Event] = None
        self._pending_prepare = self._pending_source = self._pending_render = self._session = self._session_size_key = None
        self._active_gen = 0

    def _cancel_active_render(self) -> None:
        if self._active_render_cancel is not None:
            self._active_render_cancel.set()

    def request_prepare(self, gen: int, size_key: Optional[str], session_factory=None) -> None:
        with self._cond:
            self._active_gen = gen
            self._pending_prepare = (gen, size_key, session_factory or self._session_factory)
            self._pending_source = self._pending_render = None
            self._cancel_prepare.set()
            self._cancel_active_render()
            self._cond.notify_all()

    def request_render(self, request_id: int, method: str, params: Mapping[str, Any], substack_range: Optional[tuple[int, int]] = None, *, draft: bool = False, sensor_denoise: bool = False,
                       use_gpu: bool = True, base_frame: str = "none", sort_mode: str = "asc", exposure_match: bool = True) -> None:
        with self._cond:
            self._pending_render = (int(request_id), str(method), dict(params), tuple(substack_range) if substack_range is not None else None, bool(draft), bool(sensor_denoise),
                                    bool(use_gpu), str(base_frame), str(sort_mode), bool(exposure_match))
            self._cancel_active_render()
            self._cond.notify_all()

    def request_source(self, generation: int, index: int, frame: Any, edge: int) -> None:
        with self._cond:
            self._pending_source = (generation, index, frame, edge)
            self._cond.notify_all()

    def get_source_frame(self, index: int, *, aligned: bool = True) -> Optional[np.ndarray]:
        with self._session_lock:
            session = self._session
        if session is None:
            return None
        try:
            return session_get_source_frame(session, index, aligned=aligned)
        except Exception as exc:
            _logger.debug("get_source_frame(%s) failed: %s", index, exc)
            return None

    def stop_and_close(self, timeout_ms: int = 3000) -> bool:
        with self._cond:
            self._stop_flag = True
            self._pending_prepare = self._pending_render = self._pending_source = None
            self._cancel_prepare.set()
            self._cancel_active_render()
            self._cond.notify_all()
        finished = self.wait(timeout_ms) if self.isRunning() else True
        if finished:
            self._close_session()
        return finished

    def _close_session(self) -> None:
        with self._session_lock:
            session, self._session, self._session_size_key = self._session, None, None
        if session is not None:
            _close_quietly(session)

    def _emit_non_cancel_error(self, gen: int, exc: Exception) -> None:
        if "cancel" not in (msg := str(exc)).lower():
            self.failed.emit(gen, msg)

    def run(self) -> None:
        try:
            while True:
                with self._cond:
                    while not self._stop_flag and self._pending_prepare is None and self._pending_source is None and self._pending_render is None:
                        self._cond.wait()
                    if self._stop_flag:
                        break
                    prep, source_req, render_cancel = self._pending_prepare, None, None
                    if prep is not None:
                        self._pending_prepare = None
                        self._cancel_prepare.clear()
                    elif self._pending_source is not None:
                        source_req, self._pending_source = self._pending_source, None
                    else:
                        render_req, render_gen = self._pending_render, self._active_gen
                        self._pending_render = None
                        render_cancel = self._active_render_cancel = threading.Event()
                if prep is not None:
                    self._run_prepare(*prep)
                elif source_req is not None:
                    self._run_source(*source_req)
                else:
                    self._run_render(*render_req, generation=render_gen, cancel_event=render_cancel)
        finally:
            self._close_session()

    def _run_prepare(self, gen: int, size_key: Optional[str], session_factory) -> None:
        try:
            self._close_session()
            if size_key is None or self._stop_flag or self._cancel_prepare.is_set():
                return
            cancel_fn = lambda: self._stop_flag or self._cancel_prepare.is_set()

            def _on_progress(*args):
                done, total, stage = 0, 1, "load"
                if len(args) == 2:
                    done, total = int(args[0]), max(1, int(args[1]))
                elif len(args) >= 3:
                    stage, done, total = (args[0], int(args[1]), max(1, int(args[2]))) if isinstance(args[0], str) else (str(args[2]), int(args[0]), max(1, int(args[1])))
                if not cancel_fn():
                    self.prepareProgress.emit(gen, done, total, stage)

            session = _call_with_fallback(session_factory, (size_key,), ({"progress_cb": _on_progress, "cancel_check": cancel_fn}, {}))
            if callable(prepare_fn := getattr(session, "prepare", None)):
                _call_with_fallback(prepare_fn, (), ({"progress_callback": _on_progress, "should_cancel": cancel_fn}, {"progress_callback": _on_progress}))
            if cancel_fn():
                _close_quietly(session)
                return
            with self._session_lock:
                self._session, self._session_size_key = session, size_key
            self.prepareReady.emit(gen, *session_proxy_size(session))
        except Exception as exc:
            if not self._stop_flag and not self._cancel_prepare.is_set():
                self._emit_non_cancel_error(gen, exc)

    def _run_source(self, generation: int, index: int, frame: Any, edge: int) -> None:
        from core.live_preview import _load_single_proxy
        from core.resource_policy import heavy_job
        cancelled = lambda: self._stop_flag or self._active_gen != generation or self._pending_source is not None
        try:
            with heavy_job(cancelled):
                proxy, _ = _load_single_proxy(frame, edge, cancel_check=cancelled)
        except Exception as exc:
            _logger.debug("unaligned source proxy load failed: %s", exc)
            proxy = None
        if not cancelled():
            self.sourceReady.emit(generation, index, proxy)

    def _run_render(self, request_id: int, method: str, params: dict, substack_range: Optional[tuple[int, int]], draft: bool = False, sensor_denoise: bool = False,
                    use_gpu: bool = True, base_frame: str = "none", sort_mode: str = "asc", exposure_match: bool = True, *, generation: int, cancel_event: Optional[threading.Event] = None) -> None:
        with self._session_lock:
            session = self._session
        cancel_fn = lambda: self._stop_flag or self._cancel_prepare.is_set() or (cancel_event is not None and cancel_event.is_set())
        if session is None or cancel_fn():
            return
        try:
            t0 = time.perf_counter()
            result = session_render(session, method=method, params=params, substack_range=substack_range,
                                   draft=draft, sensor_denoise=sensor_denoise, use_gpu=use_gpu,
                                   base_frame=base_frame, sort_mode=sort_mode, exposure_match=exposure_match,
                                   should_cancel=cancel_fn)
            if cancel_fn() or result is None:
                return
            bgr, hist, res_ms, is_draft = unpack_render_result(result, (time.perf_counter() - t0) * 1000.0, fallback_draft=draft)
            if bgr is not None:
                h, w = bgr.shape[:2]
                self.frameReady.emit(request_id, bgr, hist, res_ms, w, h, method, is_draft)
        except Exception as exc:
            if not cancel_fn():
                self._emit_non_cancel_error(generation, exc)


class LivePreviewDialog(QDialog):
    """Standalone interactive Live Color Preview window for OpenFocus A/B/C."""

    parametersApplied = pyqtSignal(str, dict, object)
    enqueue_requested = pyqtSignal(dict)

    def __init__(
        self, window_main: Any = None, *, images: Sequence[Any] = (), filenames: Sequence[str] = (),
        source_indices: Optional[Sequence[int]] = None, initial_method: str = "openfocus_b",
        method_params: Optional[Mapping[str, Mapping[str, Any]]] = None, alignment_method: str = ALIGN_DEFAULT,
        registration_params: Optional[Mapping[str, Any]] = None, cached_transforms: Optional[Sequence[Any]] = None,
        aligned_frames: Optional[Sequence[Any]] = None, initial_substack: Optional[tuple[int, int]] = None,
        source_revision: int = 0, theme: Optional[str] = None, session_factory: Optional[Callable[..., Any]] = None,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent if isinstance(parent, QWidget) else (window_main if isinstance(window_main, QWidget) else None))
        self.window_main = window_main
        self._images, self._filenames, self._frame_count = list(images), list(filenames), len(images)
        self._source_indices = tuple(source_indices if source_indices is not None else range(self._frame_count))
        self._source_content_revision = getattr(window_main, "source_content_revision", 0)
        self._raw_identities = tuple(id(img) for img in getattr(window_main, "raw_images", ()) or ())
        self._source_revision, self._stack_identities = int(source_revision), tuple(id(img) for img in self._images)
        self._sensor_denoise = bool(getattr(window_main, "sensor_denoise", False))
        self._alignment_method, self._registration_params = alignment_method or "none", dict(registration_params or {})
        self._cached_transforms = list(cached_transforms) if cached_transforms is not None else None
        self._aligned_frames = list(aligned_frames) if aligned_frames is not None else None
        self._unaligned_cache: tuple[Optional[tuple[int, int]], Optional[np.ndarray]] = (None, None)
        self._theme = theme or getattr(window_main, "ui_theme", None) or styles.CURRENT_THEME
        self._custom_session_factory = session_factory

        self._method_entries = _registered_live_preview_entries()
        self._method_short_names = {mid: short for mid, _lk, short in self._method_entries}
        default_method = FUSION_DEFAULT if FUSION_DEFAULT in self._method_short_names else self._method_entries[0][0]
        self._method = initial_method if initial_method in self._method_short_names else default_method
        self._method_params = {
            mid: resolve_fusion_parameters(mid, (method_params or {}).get(mid) if method_params else None)
            for mid in self._method_short_names
        }
        max_idx, self._source_range = self._frame_count - 1, None
        if initial_substack is not None and self._frame_count >= 2:
            s0 = max(0, min(int(initial_substack[0]), max_idx - 1))
            e0 = max(s0 + 1, min(int(initial_substack[1]), max_idx))
            self._substack_range, self._source_range = (s0, e0), (self._source_indices[s0], self._source_indices[e0])
        else:
            self._substack_range = (0, max_idx)

        self._preview_size, self._view_mode = "medium", "fused"
        self._peeking_source = self._split_compare = self._last_is_draft = self._is_dragging = self._session_ready = self._closing = False
        self._show_aligned_source, self._browse_index = True, self._substack_range[0]
        self._fused_pixmap = self._last_histogram = None
        self._last_elapsed_ms, self._last_resolution, self._proxy_logical_size = 0.0, (0, 0), (0, 0)
        self._prepare_gen = self._request_seq = 0
        self._refine_timer = self._make_timer(140, lambda: self._on_render_timer(False))
        self._param_debounce_timer = self._make_timer(40, lambda: self._on_render_timer(True))
        self._draft_timer = self._make_timer(30, lambda: self._submit_render(draft=True))

        self.setObjectName("livePreviewDialog")
        self.setWindowTitle(trans.t("live_preview_title"))
        self.setWindowFlags(self.windowFlags() | Qt.WindowType.WindowMaximizeButtonHint | Qt.WindowType.WindowMinimizeButtonHint)
        self._configure_initial_size()
        self._build_ui()
        self.apply_theme(self._theme)
        self._sync_controls_to_state()
        self._update_substack_ui()
        self._update_stack_browser_ui()

        self._worker = _LivePreviewWorker(self._create_session, parent=self)
        self._worker.prepareProgress.connect(self._on_prepare_progress)
        self._worker.finished.connect(lambda w=self._worker: _release_orphan_preview_worker(w))
        self._worker.prepareReady.connect(self._on_prepare_ready)
        self._worker.frameReady.connect(self._on_frame_ready)
        self._worker.sourceReady.connect(self._on_unaligned_source_ready)
        self._worker.failed.connect(self._on_worker_failed)
        self._worker.start()

        self.installEventFilter(self)
        self.canvas_host.installEventFilter(self)
        if (changed := getattr(window_main, "source_revision_changed", None)) is not None:
            changed.connect(self._refresh_source_selection)
        if self._frame_count >= 2:
            self._start_prepare(self._preview_size)

    def _make_timer(self, interval_ms: int, slot: Callable[[], None]) -> QTimer:
        t = QTimer(self)
        t.setSingleShot(True)
        t.setInterval(interval_ms)
        t.timeout.connect(slot)
        return t

    def _stop_timers(self) -> None:
        self._param_debounce_timer.stop()
        self._refine_timer.stop()
        self._draft_timer.stop()

    def _configure_initial_size(self) -> None:
        tw, th = 1220, 760
        if (screen := self.screen() or QApplication.primaryScreen()) is not None:
            avail = screen.availableGeometry()
            tw, th = min(tw, max(760, avail.width() - 80)), min(th, max(540, avail.height() - 100))
        self.resize(tw, th)
        self.setMinimumSize(720, 500)

    def matches_stack(self, raw_images: Sequence[Any], source_revision: int) -> bool:
        return self._source_revision == int(source_revision) and len(raw_images) == self._frame_count and tuple(id(i) for i in raw_images) == self._stack_identities

    def _refresh_source_selection(self) -> None:
        if self._closing:
            return
        window = self.window_main
        if self._source_content_revision != getattr(window, "source_content_revision", 0) or self._raw_identities != tuple(id(i) for i in (window.raw_images or ())):
            self.close()
            return
        images, filenames, indices = window.effective_stack()
        self._source_revision, indices = window.source_revision, tuple(indices)
        if indices == self._source_indices:
            return
        if any(img.ndim == 3 and img.shape[2] == 4 for img in images):
            self.close()
            return
        browsed_source = self._source_indices[self._browse_index] if self._source_indices else 0
        self._images, self._filenames, self._source_indices = list(images), list(filenames), indices
        self._frame_count, self._stack_identities = len(indices), tuple(id(img) for img in images)
        self._cached_transforms = self._aligned_frames = None
        start, end = ((bisect_left(indices, self._source_range[0]), bisect_right(indices, self._source_range[1]) - 1) if self._source_range is not None else (0, self._frame_count - 1))
        self._substack_range, self._browse_index = (start, end), bisect_left(indices, browsed_source)
        self._fused_pixmap = self._last_histogram = None
        self._last_resolution = self._proxy_logical_size = (0, 0)
        self._last_elapsed_ms, self._last_is_draft, self._peeking_source, self._view_mode = 0.0, False, False, "fused"
        self.histogram_widget.set_histogram(None)
        self.canvas.set_pixmap(None)
        self.canvas.set_source_pixmap(None)
        self.canvas.set_overlay_badge("")
        self.canvas.set_split_compare(self._split_compare)
        self._update_perf_badge()
        self._update_substack_ui()
        self._update_stack_browser_ui()
        self._start_prepare(self._preview_size)

    def _selected_source_indices(self) -> tuple[int, ...]:
        s, e = self._substack_range
        return self._source_indices[s:e + 1]

    def _create_session(self, size_key: str, *, images: Sequence[Any], cached_transforms: Optional[Sequence[Any]], aligned_frames: Optional[Sequence[Any]], progress_cb=None, cancel_check=None) -> Any:
        if self._custom_session_factory is not None:
            return self._custom_session_factory(size_key)
        from core.live_preview import LivePreviewSession
        return LivePreviewSession(images, size=size_key, align_method=self._alignment_method, cached_transforms=cached_transforms, aligned_frames=aligned_frames, cancel_check=cancel_check, progress_cb=progress_cb)

    def _add_param_slider(self, parent: QWidget, layout: QVBoxLayout, key: str, label_key: str, minimum: int, maximum: int, default: int, cast) -> _ParamSliderRow:
        row = _ParamSliderRow(trans.t(label_key), minimum=minimum, maximum=maximum, value=default, parent=parent)
        row.setProperty("controlId", f"live_preview_{key}")
        row.valueChanged.connect(lambda v, k=key, c=cast: self._on_param_changed(k, c(v)))
        row.slider.sliderPressed.connect(self._on_slider_drag_started)
        row.slider.sliderReleased.connect(self._on_slider_drag_finished)
        layout.addWidget(row)
        return row

    @staticmethod
    def _btn(text_key: str, slot=None, *, cid: Optional[str] = None, obj: str = "secondaryButton",
             tip_key: Optional[str] = None, checkable: bool = False, checked: bool = False,
             parent: Optional[QWidget] = None, escape_amp: bool = False):
        text = trans.t(text_key).replace("&", "&&") if escape_amp else trans.t(text_key)
        return make_button(text, slot, object_name=obj, control_id=cid, tooltip=trans.t(tip_key) if tip_key else None, checkable=checkable, checked=checked, parent=parent)

    def _build_ui(self) -> None:
        outer = make_vbox(self, margins=0, spacing=0)
        body = make_hbox(margins=(SPACE["md"], SPACE["md"], SPACE["md"], SPACE["sm"]), spacing=SPACE["md"])
        left_col = make_vbox(margins=0, spacing=SPACE["sm"])
        self.canvas_host = QWidget(self)
        canvas_stack = make_vbox(self.canvas_host, margins=0, spacing=0)
        self.canvas = LivePreviewCanvas(self.canvas_host, theme=self._theme)
        self.canvas.setProperty("controlId", "live_preview_canvas")
        self.canvas.setToolTip(trans.t("live_preview_fit_hint"))
        self.canvas.zoomChanged.connect(self._on_zoom_changed)
        canvas_stack.addWidget(self.canvas, 1)

        self.loading_overlay = QFrame(self.canvas_host)
        self.loading_overlay.setObjectName("livePreviewOverlay")
        ov_layout = make_vbox(self.loading_overlay, margins=(20, 14, 20, 14), spacing=8)
        self.lbl_loading = _lbl(self.loading_overlay, trans.t("live_preview_preparing").format(done=0, total=max(1, self._frame_count)), align=Qt.AlignmentFlag.AlignCenter)
        self.progress_bar = QProgressBar(self.loading_overlay)
        self.progress_bar.setRange(0, max(1, self._frame_count))
        self.progress_bar.setFixedWidth(240)
        self.progress_bar.setTextVisible(False)
        ov_layout.addWidget(self.lbl_loading)
        ov_layout.addWidget(self.progress_bar, alignment=Qt.AlignmentFlag.AlignCenter)
        self.loading_overlay.hide()
        left_col.addWidget(self.canvas_host, 1)

        bottom_left = FlowPanel(self, h_spacing=SPACE["sm"], v_spacing=SPACE["xs"])
        bottom_left.setContentsMargins(2, 0, 2, 0)
        size_group = QWidget(bottom_left)
        size_lay = make_hbox(size_group, margins=0, spacing=SPACE["xs"])
        self.lbl_size = _lbl(size_group, trans.t("live_preview_size_label"), object_name="mutedLabel")
        self.combo_size = QComboBox(size_group)
        self.combo_size.setProperty("controlId", "live_preview_size")
        self.combo_size.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        for key, label_key in PREVIEW_SIZE_PRESETS:
            self.combo_size.addItem(trans.t(label_key), key)
        self.combo_size.setCurrentIndex(1)
        self.combo_size.currentIndexChanged.connect(self._on_preview_size_changed)
        for w in (self.lbl_size, self.combo_size):
            size_lay.addWidget(w, 0, Qt.AlignmentFlag.AlignVCenter)
        self.btn_zoom_fit = self._btn("live_preview_zoom_fit", self.canvas.fit_to_window, cid="live_preview_zoom_fit", tip_key="live_preview_fit_hint", parent=bottom_left)
        pin_button_min_width(self.btn_zoom_fit, trans.t("live_preview_zoom_fit"), "1000%")
        self.btn_zoom_100 = self._btn("live_preview_zoom_100", self.canvas.set_actual_size, cid="live_preview_zoom_100", parent=bottom_left)
        self.btn_split_compare = self._btn("live_preview_split_compare", obj="livePreviewModeBtn", cid="live_preview_split_compare", tip_key="live_preview_split_compare_hint", checkable=True, parent=bottom_left)
        self.btn_split_compare.toggled.connect(self._on_split_compare_toggled)
        self.lbl_perf_badge = _lbl(bottom_left, "", object_name="livePreviewBadge", control_id="live_preview_perf_badge")
        self.lbl_perf_badge.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
        self.lbl_perf_badge.hide()
        for w in (size_group, self.btn_zoom_fit, self.btn_zoom_100, self.btn_split_compare, self.lbl_perf_badge):
            bottom_left.add(w)
        left_col.addWidget(bottom_left)
        self._preview_toolbar, self._preview_column = bottom_left, left_col
        body.addLayout(left_col, 1)

        self._sidebar_scroll = QScrollArea(self)
        self._sidebar_scroll.setWidgetResizable(True)
        self._sidebar_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._sidebar_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        sidebar = QWidget()
        sidebar.setMinimumWidth(0)
        side_lay = make_vbox(sidebar, margins=(0, 0, 6, 0), spacing=SPACE["sm"])

        method_card, method_lay, self.lbl_method_title = self._make_card(trans.t("live_preview_section_method"))
        self.method_group, self.method_radios = QButtonGroup(self), {}
        for mid, label_key, short in self._method_entries:
            rb = QRadioButton(trans.t(label_key) if label_key else short, method_card)
            rb.setProperty("controlId", f"live_preview_method_{mid}")
            rb.setProperty("method_id", mid)
            self.method_group.addButton(rb)
            method_lay.addWidget(rb)
            self.method_radios[mid] = rb
        self.method_group.buttonClicked.connect(self._on_method_radio_clicked)

        params_card, params_lay, self.lbl_params_title = self._make_card(trans.t("live_preview_section_params"))
        self.row_radius = self._add_param_slider(params_card, params_lay, "radius", "label_of_radius", 1, 50, 8, int)
        self.row_smoothing = self._add_param_slider(params_card, params_lay, "smoothing", "label_of_smoothing", 1, 34, 4, float)
        self.row_feather = self._add_param_slider(params_card, params_lay, "feather", "label_of_feather", 0, 10, 3, int)
        self.generic_params_panel = AlgorithmParameterPanel(params_card)
        self.generic_params_panel.setVisible(False)
        self.generic_params_panel.valuesChanged.connect(self._on_generic_params_changed)
        params_lay.addWidget(self.generic_params_panel)

        stack_card, stack_lay, self.lbl_stack_title = self._make_card(trans.t("live_preview_section_stack"))
        self.btn_view_fused = self._btn("live_preview_view_fused", self._switch_to_fused_view, obj="livePreviewModeBtn", cid="live_preview_view_fused", checkable=True, checked=True, parent=stack_card)
        nav_row = make_hbox(margins=0, spacing=6)
        self.btn_prev_slice = make_button("◀", lambda: self._step_source_slice(-1), object_name="stepButton", parent=stack_card)
        self.btn_next_slice = make_button("▶", lambda: self._step_source_slice(1), object_name="stepButton", parent=stack_card)
        for b in (self.btn_prev_slice, self.btn_next_slice):
            b.setFixedSize(26, 26)
        self.btn_prev_slice.setToolTip(trans.t("label_preview_prev"))
        self.btn_prev_slice.setAccessibleName(trans.t("label_preview_prev"))
        self.btn_next_slice.setToolTip(trans.t("label_preview_next"))
        self.btn_next_slice.setAccessibleName(trans.t("label_preview_next"))
        self.stack_slider = QSlider(Qt.Orientation.Horizontal, stack_card)
        self.stack_slider.setProperty("controlId", "live_preview_stack_slider")
        self.stack_slider.setAccessibleName(trans.t("label_preview_frame"))
        self.stack_slider.setRange(0, max(0, self._frame_count - 1))
        self.stack_slider.setValue(self._browse_index)
        self.stack_slider.valueChanged.connect(self._on_stack_slider_changed)
        self.lbl_frame_counter = _lbl(stack_card, "", object_name="mutedLabel", align=Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, min_width=44)
        nav_row.addWidget(self.btn_prev_slice)
        nav_row.addWidget(self.stack_slider, 1)
        _add_all(nav_row, self.btn_next_slice, self.lbl_frame_counter)
        opt_row = make_hbox(margins=0, spacing=6)
        self.chk_show_aligned = QCheckBox(trans.t("live_preview_show_aligned"), stack_card)
        self.chk_show_aligned.setChecked(True)
        self.chk_show_aligned.setToolTip(trans.t("live_preview_show_aligned_hint"))
        self.chk_show_aligned.setProperty("controlId", "live_preview_show_aligned")
        self.chk_show_aligned.toggled.connect(self._on_show_aligned_toggled)
        opt_row.addWidget(self.chk_show_aligned)
        opt_row.addStretch(1)
        self.lbl_peek_hint = _lbl(stack_card, trans.t("live_preview_shortcuts_hint"), object_name="mutedLabel", wrap=True)
        stack_lay.addWidget(self.btn_view_fused)
        stack_lay.addLayout(nav_row)
        stack_lay.addLayout(opt_row)
        stack_lay.addWidget(self.lbl_peek_hint)

        hist_card, hist_lay, self.lbl_hist_title = self._make_card(trans.t("live_preview_section_histogram"))
        self.histogram_widget = DepthHistogramWidget(hist_card, theme=self._theme)
        self.histogram_widget.setProperty("controlId", "live_preview_histogram")
        self.histogram_widget.sliceClicked.connect(self._on_histogram_slice_clicked)
        self.substack_slider = SubstackRangeSlider(hist_card, theme=self._theme)
        self.substack_slider.setProperty("controlId", "live_preview_substack_slider")
        self.substack_slider.rangeChanged.connect(self._on_substack_range_changed)
        self.substack_slider.dragStarted.connect(self._on_slider_drag_started)
        self.substack_slider.dragFinished.connect(self._on_slider_drag_finished)
        substack_row = make_hbox(margins=0, spacing=6)
        self.lbl_substack_caption = _lbl(hist_card, trans.t("live_preview_substack_label"), object_name="mutedLabel")
        self.lbl_substack_range = _lbl(hist_card, "", control_id="live_preview_substack_range")
        self.btn_reset_substack = self._btn("live_preview_substack_reset", self._reset_substack_range, cid="live_preview_substack_reset", parent=hist_card)
        substack_row.addWidget(self.lbl_substack_caption)
        substack_row.addWidget(self.lbl_substack_range, 1)
        substack_row.addWidget(self.btn_reset_substack)
        _add_all(hist_lay, self.histogram_widget, self.substack_slider)
        hist_lay.addLayout(substack_row)
        _add_all(side_lay, method_card, params_card, stack_card, hist_card)
        side_lay.addStretch(1)
        self._sidebar_scroll.setWidget(sidebar)
        body.addWidget(self._sidebar_scroll, 0)
        outer.addLayout(body, 1)

        footer = QWidget(self)
        footer.setObjectName("dialogButtonBar")
        footer_lay = make_vbox(footer, margins=(SPACE["md"], SPACE["sm"], SPACE["md"], SPACE["sm"]), spacing=SPACE["sm"])
        self.lbl_status = _lbl(footer, "", object_name="mutedLabel", wrap=True)
        self.lbl_status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.lbl_status.setTextFormat(Qt.TextFormat.PlainText)
        self.lbl_status.hide()
        action_row = make_hbox(margins=0, spacing=SPACE["sm"])
        self.btn_close = self._btn("btn_close", self.close, cid="live_preview_btn_close", parent=footer)
        self.btn_apply = self._btn("live_preview_btn_apply", self._on_apply_parameters, cid="live_preview_btn_apply", parent=footer)
        self.btn_enqueue = self._btn("live_preview_btn_enqueue", self._on_enqueue_render, cid="live_preview_btn_enqueue", parent=footer)
        self.btn_enqueue.setVisible(callable(getattr(self.window_main, "enqueue_render_job", None)))
        self.btn_apply_render = self._btn("live_preview_btn_apply_render", self._on_apply_and_render, obj="primaryButton", cid="live_preview_btn_apply_render", parent=footer, escape_amp=True)
        action_row.addWidget(self.btn_close)
        action_row.addStretch(1)
        _add_all(action_row, self.btn_apply, self.btn_enqueue, self.btn_apply_render)
        footer_lay.addWidget(self.lbl_status)
        footer_lay.addLayout(action_row)
        for widget, topic in (
            (self.lbl_size, "live_preview_size"), (self.combo_size, "live_preview_size"),
            (self.btn_split_compare, "live_preview_split"), (method_card, "fusion"),
            (self.row_radius, "radius"), (self.row_smoothing, "smoothing"), (self.row_feather, "feather"),
            (stack_card, "live_preview_stack"), (hist_card, "live_preview_histogram"),
            (self.btn_enqueue, "render_queue"), (self.btn_apply_render, "render_action"),
        ):
            register_help_target(widget, topic)
        outer.addWidget(footer)

    def _make_card(self, title: str) -> tuple[QFrame, QVBoxLayout, QLabel]:
        card, lay = make_card("card", margins=(SPACE["md"], SPACE["sm"], SPACE["md"], SPACE["sm"]), spacing=6)
        card.setParent(self)
        header = _lbl(card, title, object_name="sectionLabel")
        lay.addWidget(header)
        return card, lay, header

    def apply_theme(self, theme: str) -> None:
        self._theme = theme or "light"
        t, points = palette(self._theme), styles.CURRENT_FONT_SIZE
        f = ui_font_sizes(points)
        extra_qss = f"""
        QFrame#livePreviewOverlay {{ background-color: {t['surface']}; border: 1px solid {t['borderStrong']}; border-radius: {RADIUS['md']}px; }}
        QLabel#livePreviewBadge {{ background-color: {t['surface']}; color: {t['textMuted']}; border: 1px solid {t['border']}; border-radius: {RADIUS['sm']}px; padding: 3px 9px; font-size: {f['caption'] + 1}pt; font-weight: {WEIGHT['medium']}; }}
        QPushButton#livePreviewModeBtn:checked {{ background-color: {t['accentSoft']}; color: {t['accentSoftText']}; border-color: {t['accent']}; font-weight: {WEIGHT['semibold']}; }}
        """
        self.setStyleSheet(styles.build_stylesheet(self._theme, font_size=points) + extra_qss)
        for w in (self.canvas, self.histogram_widget, self.substack_slider):
            w.set_theme(self._theme)
        for spin in self.findChildren(StepperSpinBox):
            spin.reapply_theme()
        reset_h, sidebar_w = 24, 324
        self.combo_size.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.combo_size.setMinimumWidth(max(96, self.combo_size.sizeHint().width() + SPACE['xs']))
        if points > FONT['body']:
            reset_h = max(reset_h, self.btn_reset_substack.sizeHint().height())
            sidebar_w = max(sidebar_w, self._sidebar_scroll.widget().minimumSizeHint().width() + self._sidebar_scroll.verticalScrollBar().sizeHint().width())
        self.btn_reset_substack.setFixedHeight(reset_h)
        self._sidebar_scroll.setFixedWidth(sidebar_w)
        self._preview_toolbar.relayout()

    def retranslate(self) -> None:
        self.setWindowTitle(trans.t("live_preview_title"))
        for idx, (_key, label_key) in enumerate(PREVIEW_SIZE_PRESETS):
            self.combo_size.setItemText(idx, trans.t(label_key))
        for mid, label_key, short in self._method_entries:
            self.method_radios[mid].setText(trans.t(label_key) if label_key else short)
        for attr, key in _RETRANSLATE_TEXTS:
            getattr(self, attr).setText(trans.t(key))
        pin_button_min_width(self.btn_zoom_fit, trans.t("live_preview_zoom_fit"), "1000%")
        self.btn_apply_render.setText(trans.t("live_preview_btn_apply_render").replace("&", "&&"))
        for attr, key in _RETRANSLATE_TIPS:
            getattr(self, attr).setToolTip(trans.t(key))
        for row, key in ((self.row_radius, "label_of_radius"), (self.row_smoothing, "label_of_smoothing"), (self.row_feather, "label_of_feather")):
            row.set_label(trans.t(key))
        if self.generic_params_panel.isVisible():
            self.generic_params_panel.set_parameters(get_fusion(self._method).parameters, self._method_params[self._method])
        self.histogram_widget.set_empty_text(trans.t("live_preview_no_histogram"))
        self._update_substack_ui()
        self._update_stack_browser_ui()
        self._update_perf_badge()

    def current_method(self) -> str:
        return self._method

    def current_parameters(self) -> dict[str, Any]:
        return dict(self._method_params[self._method])

    def current_substack_range(self) -> tuple[int, int]:
        return self._substack_range

    def _sync_controls_to_state(self) -> None:
        if (rb := self.method_radios.get(self._method)) is not None:
            with QSignalBlocker(rb):
                rb.setChecked(True)
        params, spec = self._method_params[self._method], get_fusion(self._method)
        spec_by_key = {p.key: p for p in spec.parameters}
        if not _uses_fast_sliders(self._method, spec):
            for row in (self.row_radius, self.row_smoothing, self.row_feather):
                row.setVisible(False)
            if spec.parameters:
                self.generic_params_panel.set_parameters(spec.parameters, params)
            self.generic_params_panel.setVisible(bool(spec.parameters))
            return
        self.generic_params_panel.setVisible(False)
        for key, row, cast, allowed in (
            ("radius", self.row_radius, int, True),
            ("smoothing", self.row_smoothing, lambda v: int(round(v)), True),
            ("feather", self.row_feather, int, False),
        ):
            visible = allowed and key in spec_by_key
            row.setVisible(visible)
            if visible:
                p = spec_by_key[key]
                row.set_range(int(p.minimum), int(p.maximum))
                row.set_value(cast(params.get(key, p.default)))

    def _show_status(self, text: str) -> None:
        self.lbl_status.setText(text)
        self.lbl_status.setVisible(bool(text))

    def _update_substack_ui(self) -> None:
        s, e = self._substack_range
        n, valid, warning = self._frame_count, (e - s >= 1), trans.t("live_preview_need_two_frames")
        if not valid:
            self._show_status(warning)
        elif self.lbl_status.text() == warning:
            self._show_status("")
        for btn in (self.btn_apply, self.btn_apply_render, self.btn_enqueue):
            btn.setEnabled(valid)
        self.lbl_substack_range.setText(trans.t("live_preview_substack_range").format(start=s + 1, end=e + 1, total=n) if s <= e else "")
        self.btn_reset_substack.setEnabled(n >= 2 and self._source_range is not None)
        self.histogram_widget.set_substack_range(s, e)
        self.substack_slider.setEnabled(n >= 2)
        self.substack_slider.set_bounds(0, max(0, n - 1), min_span=int(valid))
        self.substack_slider.set_range(s, e, emit=False)

    def _update_stack_browser_ui(self) -> None:
        n = max(1, self._frame_count)
        idx = self._browse_index = max(0, min(self._browse_index, n - 1))
        with QSignalBlocker(self.stack_slider):
            self.stack_slider.setMaximum(max(0, self._frame_count - 1))
            self.stack_slider.setValue(idx)
        self.lbl_frame_counter.setText(trans.t("live_preview_frame_counter").format(i=idx + 1, n=n) if self._frame_count else "")
        self.btn_prev_slice.setEnabled(idx > 0)
        self.btn_next_slice.setEnabled(idx < n - 1)
        showing_source = self._view_mode == "source" or self._peeking_source
        with QSignalBlocker(self.btn_view_fused):
            self.btn_view_fused.setChecked(not showing_source)
        self.histogram_widget.set_current_slice(idx if showing_source else -1)

    def _update_perf_badge(self) -> None:
        short = self._method_short_names.get(self._method, self._method)
        w, h = self._proxy_logical_size if self._proxy_logical_size[0] > 0 else self._last_resolution
        text = f"{short} · {self._last_elapsed_ms:.0f} ms · {w}×{h}" + (f" · {trans.t('live_preview_draft_tag')}" if self._last_is_draft else "") if (w > 0 and h > 0) else short
        self.lbl_perf_badge.setText(text)
        self.lbl_perf_badge.setVisible(bool(text and text.strip()))
        self.lbl_perf_badge.adjustSize()
        self.lbl_perf_badge.updateGeometry()
        self._preview_toolbar.relayout()

    def _position_loading_overlay(self) -> None:
        if self.loading_overlay.isVisible():
            self.loading_overlay.adjustSize()
            self.loading_overlay.move(max(8, (self.canvas_host.width() - self.loading_overlay.width()) // 2), max(8, (self.canvas_host.height() - self.loading_overlay.height()) // 2))

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        if self.layout() is not None:
            self.layout().activate()
        self._preview_toolbar.relayout()
        self._position_loading_overlay()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._position_loading_overlay()

    def _logical_size_or_none(self) -> Optional[tuple[int, int]]:
        return self._proxy_logical_size if self._proxy_logical_size[0] > 0 else None

    def _start_prepare(self, size_key: str) -> None:
        self._stop_timers()
        self._preview_size, self._session_ready = size_key, False
        self._prepare_gen += 1
        self._request_seq += 1
        self._unaligned_cache = (None, None)
        if self._frame_count < 2:
            self.loading_overlay.hide()
            self._worker.request_prepare(self._prepare_gen, None)
            return
        self.progress_bar.setRange(0, max(1, self._frame_count))
        self.progress_bar.setValue(0)
        self.lbl_loading.setText(trans.t("live_preview_preparing").format(done=0, total=max(1, self._frame_count)))
        self.loading_overlay.show()
        self.loading_overlay.raise_()
        self._position_loading_overlay()
        self._worker.request_prepare(self._prepare_gen, size_key, partial(self._create_session, images=self._images, cached_transforms=self._cached_transforms, aligned_frames=self._aligned_frames))

    def _submit_render(self, *, draft: bool = False) -> None:
        s, e = self._substack_range
        if self._session_ready and not self._closing and e - s >= 1:
            self._request_seq += 1
            parent = self.window_main if self.window_main is not None else self
            if callable(getter := getattr(parent, "brightness_option_for", None)):
                exposure_match = bool(getter("exposure_match", self._method))
            else:
                exposure_match = bool(getattr(parent, "exposure_match", True))
            self._worker.request_render(self._request_seq, self._method, dict(self._method_params[self._method]), self._substack_range,
                                        draft=bool(draft), sensor_denoise=self._sensor_denoise,
                                        use_gpu=bool(getattr(parent, "use_gpu", True)),
                                        base_frame=str(getattr(parent, "base_frame", "none")),
                                        sort_mode=str(getattr(parent, "sort_mode", "asc")),
                                        exposure_match=exposure_match)

    def _schedule_render_after_edit(self) -> None:
        if self._view_mode != "fused":
            self._view_mode = "fused"
            self._update_stack_browser_ui()
        self._stop_timers()
        if self._is_dragging:
            # Coalesce rapid slider ticks into one draft render every ~30ms.
            self._draft_timer.start()
            self._refine_timer.start()
        else:
            self._param_debounce_timer.start()

    def _on_slider_drag_started(self) -> None:
        self._is_dragging = True
        self._stop_timers()

    def _on_slider_drag_finished(self) -> None:
        was_dragging = self._is_dragging
        self._is_dragging = False
        self._stop_timers()
        if was_dragging and self._session_ready and not self._closing:
            self._submit_render(draft=False)

    def _on_render_timer(self, check_not_dragging: bool) -> None:
        if self._session_ready and not self._closing and (not check_not_dragging or not self._is_dragging):
            self._submit_render(draft=False)

    def _on_prepare_progress(self, gen: int, done: int, total: int, stage: str) -> None:
        if self._closing or gen != self._prepare_gen:
            return
        total = max(1, total)
        self.progress_bar.setRange(0, total)
        self.progress_bar.setValue(min(done, total))
        key = "live_preview_aligning" if "align" in (stage or "").lower() else "live_preview_preparing"
        self.lbl_loading.setText(trans.t(key).format(done=done, total=total))
        self._position_loading_overlay()

    def _on_prepare_ready(self, gen: int, width: int, height: int) -> None:
        if self._closing or gen != self._prepare_gen:
            return
        self._session_ready, self._last_is_draft = True, False
        self._last_resolution = self._proxy_logical_size = (width, height)
        self.loading_overlay.hide()
        self._update_perf_badge()
        if self._split_compare:
            self._refresh_split_source_pixmap()
        self._submit_render(draft=False)

    def _on_frame_ready(self, request_id: int, bgr_image: np.ndarray, histogram: Optional[np.ndarray], elapsed_ms: float, width: int, height: int, method: str, is_draft: bool = False) -> None:
        if self._closing or request_id < self._request_seq:
            return
        self._fused_pixmap = cv2_to_pixmap(bgr_image)
        self._last_elapsed_ms, self._last_resolution, self._last_is_draft = float(elapsed_ms), (int(width), int(height)), bool(is_draft)
        if not is_draft and width > 0 and height > 0:
            self._proxy_logical_size = (int(width), int(height))
        self._last_histogram = np.asarray(histogram, dtype=np.float32) if (histogram is not None and np.asarray(histogram).size > 0) else None
        self.histogram_widget.set_histogram(self._last_histogram)
        self._update_perf_badge()
        if self._view_mode == "fused" and not self._peeking_source:
            self.canvas.set_overlay_badge("")
            self.canvas.set_pixmap(self._fused_pixmap, logical_size=self._logical_size_or_none())

    def _on_worker_failed(self, gen: int, message: str) -> None:
        if not self._closing and gen == self._prepare_gen:
            self.loading_overlay.hide()
            self._show_status(trans.t("live_preview_error").format(error=message))

    def _on_preview_size_changed(self, _index: int) -> None:
        if (size_key := self.combo_size.currentData()) and size_key != self._preview_size:
            self._start_prepare(str(size_key))

    def _on_zoom_changed(self, zoom: float, is_fit: bool) -> None:
        self.btn_zoom_fit.setText(trans.t("live_preview_zoom_fit") if is_fit else f"{int(round(zoom * 100))}%")

    def _select_method(self, method_id: str) -> None:
        if not method_id or method_id == self._method or method_id not in self._method_short_names:
            return
        self._method, self._view_mode = str(method_id), "fused"
        self._sync_controls_to_state()
        self._stop_timers()
        self._update_stack_browser_ui()
        self._update_perf_badge()
        self._submit_render(draft=False)

    def _on_method_radio_clicked(self, button: QRadioButton) -> None:
        if method_id := button.property("method_id"):
            self._select_method(str(method_id))

    def _on_param_changed(self, key: str, value: Any) -> None:
        if self._method_params[self._method].get(key) != value:
            self._method_params[self._method][key] = value
            self._schedule_render_after_edit()

    def _on_generic_params_changed(self, values: dict[str, Any]) -> None:
        if self._method_params.get(self._method) == values:
            return
        self._method_params[self._method] = dict(values)
        if self._view_mode != "fused":
            self._view_mode = "fused"
            self._update_stack_browser_ui()
        self._stop_timers()
        self._param_debounce_timer.start()

    def _unaligned_source_frame(self, index: int) -> Optional[np.ndarray]:
        cache_key = (self._prepare_gen, index)
        if self._unaligned_cache[0] != cache_key:
            self._unaligned_cache = (cache_key, None)
            self._worker.request_source(self._prepare_gen, index, self._images[index], max(self._proxy_logical_size))
        return self._unaligned_cache[1]

    def _on_unaligned_source_ready(self, generation: int, index: int, frame) -> None:
        cache_key = (generation, index)
        if self._closing or not self._session_ready or self._unaligned_cache[0] != cache_key:
            return
        self._unaligned_cache = (cache_key, frame)
        if frame is None or self._show_aligned_source or index != self._browse_index:
            return
        if self._split_compare and not self._peeking_source:
            self._refresh_split_source_pixmap()
        elif self._view_mode == 'source' or self._peeking_source:
            self._show_source_slice(index, temporary_peek=self._peeking_source)

    def _get_source_pixmap(self, index: int) -> Optional[QPixmap]:
        if not self._session_ready or self._frame_count == 0:
            return None
        idx = max(0, min(int(index), self._frame_count - 1))
        frame = self._worker.get_source_frame(idx, aligned=self._show_aligned_source)
        if frame is None and not self._show_aligned_source:
            frame = self._unaligned_source_frame(idx)
        return cv2_to_pixmap(frame) if frame is not None else None

    def _refresh_split_source_pixmap(self) -> None:
        if not self._session_ready or self._frame_count == 0:
            return
        idx = max(0, min(self._browse_index, self._frame_count - 1))
        self.canvas.set_source_pixmap(
            self._get_source_pixmap(idx),
            left_label=trans.t("live_preview_split_fused_label"),
            right_label=trans.t("live_preview_peek_badge").format(i=idx + 1, n=self._frame_count),
        )

    def _restore_fused_canvas(self) -> None:
        self._view_mode, self._peeking_source = "fused", False
        self.canvas.set_overlay_badge("")
        if self._split_compare:
            self.canvas.set_split_compare(True)
            self._refresh_split_source_pixmap()
        if self._fused_pixmap is not None:
            self.canvas.set_pixmap(self._fused_pixmap, logical_size=self._logical_size_or_none())

    def _on_split_compare_toggled(self, checked: bool) -> None:
        self._split_compare = bool(checked)
        if self._split_compare:
            self._restore_fused_canvas()
        self.canvas.set_split_compare(self._split_compare)
        self._update_stack_browser_ui()

    def _show_source_slice(self, index: int, *, temporary_peek: bool = False) -> None:
        if not self._session_ready or self._frame_count == 0:
            return
        idx = self._browse_index = max(0, min(int(index), self._frame_count - 1))
        if self._split_compare and not temporary_peek:
            self._refresh_split_source_pixmap()
            self._update_stack_browser_ui()
            return
        if (pix := self._get_source_pixmap(idx)) is not None:
            if temporary_peek and self._split_compare:
                self.canvas.set_split_compare(False)
            self.canvas.set_pixmap(pix, logical_size=self._logical_size_or_none())
        self.canvas.set_overlay_badge(trans.t("live_preview_peek_badge").format(i=idx + 1, n=self._frame_count))
        if not temporary_peek:
            self._view_mode = "source"
        self._update_stack_browser_ui()

    def _switch_to_fused_view(self) -> None:
        self._restore_fused_canvas()
        self._update_stack_browser_ui()

    def _on_stack_slider_changed(self, value: int) -> None:
        self._browse_index = int(value)
        self._show_source_slice(self._browse_index)

    def _step_source_slice(self, delta: int) -> None:
        target = max(0, min(self._frame_count - 1, self._browse_index + delta))
        self._show_source_slice(target) if (target == self._browse_index and self._session_ready) else self.stack_slider.setValue(target)

    def _on_show_aligned_toggled(self, checked: bool) -> None:
        self._show_aligned_source = bool(checked)
        if self._split_compare and not self._peeking_source:
            self._refresh_split_source_pixmap()
        elif self._view_mode == "source" or self._peeking_source:
            self._show_source_slice(self._browse_index, temporary_peek=self._peeking_source)

    def _on_histogram_slice_clicked(self, index: int) -> None:
        self._browse_index = max(0, min(self._frame_count - 1, int(index)))
        self._show_source_slice(self._browse_index)

    def _on_substack_range_changed(self, start_idx: int, end_idx: int) -> None:
        if (new_range := (int(start_idx), int(end_idx))) == self._substack_range:
            return
        self._substack_range, self._source_range = new_range, (self._source_indices[start_idx], self._source_indices[end_idx])
        self._browse_index = max(start_idx, min(end_idx, self._browse_index))
        self._update_substack_ui()
        self._update_stack_browser_ui()
        if self._split_compare:
            self._refresh_split_source_pixmap()
        self._schedule_render_after_edit()

    def _reset_substack_range(self) -> None:
        self._source_range, self._substack_range = None, (0, self._frame_count - 1)
        self._update_substack_ui()
        self._stop_timers()
        self._submit_render(draft=False)

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        if obj is self.canvas_host and event.type() == QEvent.Type.Resize:
            self._position_loading_overlay()
            return False
        if obj is self and event.type() in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease):
            key = event.key()
            if key == Qt.Key.Key_Escape and event.type() == QEvent.Type.KeyPress:
                self.close()
                return True
            if isinstance(self.focusWidget(), (QLineEdit, QAbstractSpinBox)):
                return super().eventFilter(obj, event)
            if key == Qt.Key.Key_Space and not event.isAutoRepeat():
                if event.type() == QEvent.Type.KeyPress:
                    if not self._peeking_source and self._session_ready:
                        self._peeking_source = True
                        self._show_source_slice(self._browse_index, temporary_peek=True)
                    return True
                if self._peeking_source:
                    self._peeking_source = False
                    if self._view_mode == "fused":
                        self._switch_to_fused_view()
                return True
            if event.type() == QEvent.Type.KeyPress and not (
                event.modifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier | Qt.KeyboardModifier.MetaModifier)
            ):
                actions = {
                    Qt.Key.Key_A: lambda: self._select_method("openfocus_a"),
                    Qt.Key.Key_B: lambda: self._select_method("openfocus_b"),
                    Qt.Key.Key_C: lambda: self._select_method("openfocus_c"),
                    Qt.Key.Key_0: self.canvas.fit_to_window,
                    Qt.Key.Key_1: self.canvas.set_actual_size,
                    Qt.Key.Key_Left: lambda: self._step_source_slice(-1),
                    Qt.Key.Key_Right: lambda: self._step_source_slice(1),
                }
                if (handler := actions.get(key)) is not None:
                    handler()
                    return True
        return super().eventFilter(obj, event)

    def _sync_to_main_window(self) -> None:
        window, method, params = self.window_main, self._method, dict(self._method_params[self._method])
        if window is not None:
            for attr, args in (("set_fusion_method", (method,)), ("set_fusion_parameters", (method, params)), ("_show_status_message", (trans.t("live_preview_applied_status"), 4000))):
                if callable(fn := getattr(window, attr, None)):
                    fn(*args)
            self._apply_substack_to_main_window(window)
        self.parametersApplied.emit(method, params, self._substack_range)

    def _apply_substack_to_main_window(self, window: Any) -> None:
        current_excluded = set(getattr(window, "excluded_frames", ()) or ())
        new_excluded = current_excluded.union(set(range(len(window.raw_images))) - set(self._selected_source_indices()))
        if new_excluded == current_excluded:
            return
        if callable(push_undo := getattr(window, "push_undo", None)):
            push_undo()
        window.excluded_frames = new_excluded
        if (sm := getattr(window, "source_manager", None)) is not None:
            if callable(changed := getattr(sm, "processing_selection_changed", None)):
                changed()
            elif callable(decorate := getattr(sm, "decorate_source_items", None)):
                decorate()

    def _record_applied_telemetry(self) -> None:
        from utils.feature_telemetry import record_feature_event
        record_feature_event(feature="live_preview", outcome="success", source="gui")

    def _on_apply_parameters(self) -> None:
        if self.btn_apply.isEnabled():
            self._sync_to_main_window()
            self._record_applied_telemetry()
            self._show_status(trans.t("live_preview_applied_status"))

    def _on_enqueue_render(self) -> None:
        if not self.btn_enqueue.isEnabled():
            return
        payload = {"method": self._method, "params": dict(self._method_params[self._method]), "substack_range": self._substack_range, "frame_indices": list(self._selected_source_indices())}
        self.enqueue_requested.emit(payload)
        if self.window_main is not None and callable(enq := getattr(self.window_main, "enqueue_render_job", None)):
            if enq(method=payload["method"], align_method=self._alignment_method, method_params=payload["params"], align_params=dict(self._registration_params) if self._registration_params else None, frame_indices=payload["frame_indices"]) is None:
                return
        self._show_status(trans.t("live_preview_enqueued_status"))

    def _on_apply_and_render(self) -> None:
        if not self.btn_apply_render.isEnabled():
            return
        self._sync_to_main_window()
        self._record_applied_telemetry()
        window = self.window_main
        self.accept()
        if window is not None and (rm := getattr(window, "render_manager", None)) is not None and callable(start := getattr(rm, "start_render", None)):
            start()

    def shutdown_running(self) -> bool:
        self._closing = True
        self._stop_timers()
        if (worker := getattr(self, "_worker", None)) is not None and not sip.isdeleted(worker):
            if not worker.stop_and_close(timeout_ms=0) and worker.isRunning():
                if worker not in _ORPHAN_PREVIEW_WORKERS:
                    worker.setParent(None)
                    _ORPHAN_PREVIEW_WORKERS.add(worker)
                    if not worker.isRunning():
                        _release_orphan_preview_worker(worker)
                return True
        self._fused_pixmap, self._images, self._aligned_frames, self._unaligned_cache = None, [], None, (None, None)
        return False

    def closeEvent(self, event) -> None:  # noqa: N802
        self.shutdown_running()
        super().closeEvent(event)

    def reject(self) -> None:
        self.shutdown_running()
        super().reject()

    def accept(self) -> None:
        self.shutdown_running()
        super().accept()
