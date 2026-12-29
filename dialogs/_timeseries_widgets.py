"""Standalone dialog for comparing time-series raw focus layers against batch-fused results."""
from __future__ import annotations

import os
from typing import Optional

import numpy as np
from PyQt6 import sip
from PyQt6.QtCore import (
    QObject, QPoint, QPointF, QRect, QRectF, QRunnable, Qt, QThread, pyqtSignal,
)
from PyQt6.QtGui import QColor, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import (
    QDialog, QFrame, QLabel, QLineEdit, QPlainTextEdit, QScrollArea, QSizePolicy, QToolButton, QWidget,
)

from core import stack_video_export as sve
from core import timeseries_compare as tc
from locales import trans
from ui._qt_builders import make_button, make_hbox, make_vbox, repolish
from utils import scalebar as scalebar_mod
from utils import watermark as watermark_mod
from utils.design_tokens import palette
from utils.logging_setup import get_logger

logger = get_logger(__name__)

_SETTINGS_PREFIX = "timeseries_compare/"
_LAYOUT_KEYS = (
    ("side_by_side", "ts_layout_side_by_side"),
    ("top_bottom", "ts_layout_top_bottom"),
    ("wipe", "ts_layout_wipe"),
    ("raw_only", "ts_layout_raw_only"),
    ("fused_only", "ts_layout_fused_only"),
    ("dual_streams", "ts_layout_dual_streams"),
)
_ALIGN_KEYS = (("center_crop", "ts_align_center_crop"), ("scale_fill", "ts_align_scale_fill"))
_LAYER_MODE_KEYS = (("index", "ts_layer_mode_index"), ("percent", "ts_layer_mode_percent"))
_TS_SOURCE_KEYS = (("auto", "ts_ts_source_auto"), ("fused", "ts_ts_source_fused"), ("raw", "ts_ts_source_raw"))
_WIPE_MOTION_KEYS = (
    ("ping_pong", "ts_wipe_ping_pong"),
    ("left_to_right", "ts_wipe_ltr"),
    ("right_to_left", "ts_wipe_rtl"),
    ("fixed", "ts_wipe_fixed"),
)
_CORNER_KEYS = (
    ("top-left", "scalebar_pos_tl"),
    ("top-right", "scalebar_pos_tr"),
    ("bottom-left", "scalebar_pos_bl"),
    ("bottom-right", "scalebar_pos_br"),
)
_QUALITY_KEYS = (("high", "video_quality_high"), ("balanced", "video_quality_balanced"), ("compact", "video_quality_compact"))
_RES_KEYS = (("original", "video_res_original"), ("4k", "video_res_4k"), ("1080p", "video_res_1080p"), ("720p", "video_res_720p"))


def _theme_of(widget: Optional[QWidget]) -> str:
    cur = widget
    while cur is not None:
        theme = getattr(cur, "ui_theme", None) or getattr(cur, "theme_mode", None)
        if theme in ("light", "dark", "gray"):
            return theme
        cur = cur.parentWidget() if hasattr(cur, "parentWidget") else None
    return "light"


def _dedupe_folders(folders) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for raw in folders or ():
        cleaned = str(raw).strip().strip('"').strip("'")
        if not cleaned:
            continue
        norm = os.path.normpath(cleaned)
        key = os.path.normcase(os.path.abspath(norm))
        if key not in seen:
            seen.add(key)
            result.append(norm)
    return result


def _extract_dropped_folders(mime) -> list[str]:
    if mime is None or not mime.hasUrls():
        return []
    candidates: list[str] = []
    for url in mime.urls():
        if not url.isLocalFile():
            continue
        local = url.toLocalFile()
        if os.path.isdir(local):
            candidates.append(local)
        elif os.path.isfile(local):
            candidates.append(os.path.dirname(local))
    return _dedupe_folders(candidates)


def _parse_folder_text(text: str) -> list[str]:
    return _dedupe_folders((text or "").replace("\r", "\n").replace("\n", ";").split(";"))


def _format_folder_text(folders: list[str] | tuple[str, ...]) -> str:
    if not folders:
        return ""
    return folders[0] if len(folders) == 1 else " ; ".join(folders)


def _short_folder_label(path: str, all_paths: list[str] | tuple[str, ...]) -> str:
    parts = [p for p in os.path.normpath(path).replace("\\", "/").split("/") if p]
    if not parts:
        return path
    base = parts[-1]
    same_base = sum(
        1 for other in all_paths
        if os.path.basename(os.path.normpath(other)).casefold() == base.casefold()
    )
    if same_base <= 1 or len(parts) < 2:
        return base if len(parts) < 2 else f"{parts[-2]}/{base}"
    return "/".join(parts[-min(3, len(parts)):])


class _FolderDropLine(QLineEdit):
    """Line edit that accepts one or more dropped folders and highlights while hovering."""

    foldersDropped = pyqtSignal(list)

    def __init__(self, placeholder: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("tsPathInput")
        self.setPlaceholderText(placeholder)
        self.setClearButtonEnabled(True)
        self.setAcceptDrops(True)

    def _set_drop_active(self, active: bool) -> None:
        if bool(self.property("dropActive")) != active:
            self.setProperty("dropActive", active)
            repolish(self)

    def dragEnterEvent(self, event) -> None:
        if _extract_dropped_folders(event.mimeData()):
            self._set_drop_active(True)
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragLeaveEvent(self, event) -> None:
        self._set_drop_active(False)
        super().dragLeaveEvent(event)

    def dropEvent(self, event) -> None:
        self._set_drop_active(False)
        if folders := _extract_dropped_folders(event.mimeData()):
            self.foldersDropped.emit(folders)
            event.acceptProposedAction()
        else:
            event.ignore()


class _FolderChipsBar(QWidget):
    """Compact removable folder chips shown only when 2+ folders are active."""

    removeRequested = pyqtSignal(str)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._folders: list[str] = []
        outer = make_hbox(self, margins=(0, 0, 0, 0), spacing=6)
        self._badge = QLabel("", self)
        self._badge.setObjectName("mutedLabel")
        self._scroll = QScrollArea(self)
        self._scroll.setObjectName("tsPathChipsScroll")
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setWidgetResizable(True)
        self._scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._scroll.setFixedHeight(28)
        self._container = QWidget(self._scroll)
        self._container.setObjectName("tsPathChipsContainer")
        self._lay = make_hbox(self._container, margins=(0, 0, 0, 0), spacing=6)
        self._lay.addStretch(1)
        self._scroll.setWidget(self._container)
        outer.addWidget(self._badge)
        outer.addWidget(self._scroll, 1)
        self.setVisible(False)

    def set_folders(self, folders: list[str] | tuple[str, ...]) -> None:
        items = list(folders)
        if items == self._folders:
            return
        self._folders = items
        while self._lay.count():
            item = self._lay.takeAt(0)
            if (widget := item.widget()) is not None:
                widget.deleteLater()
        if len(items) < 2:
            self._badge.setText("")
            self._lay.addStretch(1)
            self.setVisible(False)
            return
        self._badge.setText(trans.t("ts_folder_count_badge").format(count=len(items)))
        for path in items:
            chip = QFrame(self._container)
            chip.setObjectName("tsPathChip")
            chip.setToolTip(path)
            chip_lay = make_hbox(chip, margins=(6, 1, 4, 1), spacing=4)
            lbl = QLabel(_short_folder_label(path, items), chip)
            lbl.setObjectName("tsPathChipLabel")
            lbl.setToolTip(path)
            btn = QToolButton(chip)
            btn.setObjectName("tsPathChipClose")
            btn.setText("\u00d7")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setToolTip(trans.t("ts_remove_folder_hint").format(path=path))
            btn.clicked.connect(lambda _c=False, p=path: self.removeRequested.emit(p))
            chip_lay.addWidget(lbl)
            chip_lay.addWidget(btn)
            self._lay.addWidget(chip)
        self._lay.addStretch(1)
        self.setVisible(True)


class _ComparisonCanvas(QWidget):
    """Live preview canvas with folder drop, wheel zoom, drag pan, double-click zoom, and wipe drag."""

    rawFoldersDropped = pyqtSignal(list)
    fusedFoldersDropped = pyqtSignal(list)
    wipeSplitChanged = pyqtSignal(float)
    zoomChanged = pyqtSignal(float, bool)

    _ZOOM_STEP = 1.25
    _MAX_ZOOM = 12.0
    _WIPE_HIT_PX = 14.0

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("tsPreviewCanvas")
        self.setAcceptDrops(True)
        self.setMouseTracking(True)
        self.setMinimumSize(420, 280)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._pixmap: Optional[QPixmap] = None
        self._status_text: str = ""
        self._overlay_notice: str = ""
        self._drop_side: Optional[str] = None
        self._wipe_interactive: bool = False
        self._wipe_split: float = 0.5
        self._dragging_wipe: bool = False
        self._dragging_pan: bool = False
        self._pan_last = QPointF()
        self._fit_mode: bool = True
        self._zoom: float = 1.0
        self._pan = QPointF(0.0, 0.0)
        self._draw_rect = QRect()

    def is_fit(self) -> bool:
        return self._fit_mode

    def zoom_factor(self) -> float:
        return self._effective_scale()

    def _fit_scale(self) -> float:
        if self._pixmap is None or self._pixmap.isNull():
            return 1.0
        avail_w = max(1, self.width() - 16)
        avail_h = max(1, self.height() - 16)
        return min(avail_w / float(self._pixmap.width()), avail_h / float(self._pixmap.height()))

    def _effective_scale(self) -> float:
        return self._fit_scale() if self._fit_mode else self._zoom

    def _clamp_pan(self) -> None:
        if self._pixmap is None or self._pixmap.isNull() or self._fit_mode:
            self._pan = QPointF(0.0, 0.0)
            return
        s = self._zoom
        dw, dh = self._pixmap.width() * s, self._pixmap.height() * s
        max_x = max(0.0, (dw - self.width()) * 0.5)
        max_y = max(0.0, (dh - self.height()) * 0.5)
        self._pan = QPointF(min(max_x, max(-max_x, self._pan.x())), min(max_y, max(-max_y, self._pan.y())))

    def _target_rect_f(self) -> QRectF:
        if self._pixmap is None or self._pixmap.isNull():
            return QRectF()
        s = self._effective_scale()
        dw, dh = self._pixmap.width() * s, self._pixmap.height() * s
        cx = self.width() * 0.5 + self._pan.x()
        cy = self.height() * 0.5 + self._pan.y()
        return QRectF(cx - dw * 0.5, cy - dh * 0.5, dw, dh)

    def _emit_zoom(self) -> None:
        self.zoomChanged.emit(self._effective_scale(), self._fit_mode)

    def _update_cursor(self, pos: Optional[QPointF] = None) -> None:
        if self._pixmap is None or self._pixmap.isNull():
            self.setCursor(Qt.CursorShape.ArrowCursor)
            return
        if self._dragging_wipe:
            self.setCursor(Qt.CursorShape.SplitHCursor)
            return
        if self._dragging_pan:
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        if self._wipe_interactive and (self._fit_mode or self._near_wipe_line(pos)):
            self.setCursor(Qt.CursorShape.SplitHCursor)
            return
        self.setCursor(Qt.CursorShape.OpenHandCursor if not self._fit_mode else Qt.CursorShape.ArrowCursor)

    def _near_wipe_line(self, pos: Optional[QPointF]) -> bool:
        target = self._target_rect_f()
        if pos is None or not self._wipe_interactive or target.width() <= 1.0:
            return False
        split_x = target.left() + self._wipe_split * target.width()
        return abs(pos.x() - split_x) <= self._WIPE_HIT_PX

    def set_pixmap(self, pixmap: Optional[QPixmap], *, status: str = "") -> None:
        prev = self._pixmap
        self._pixmap = pixmap
        self._status_text = status
        if pixmap is None or pixmap.isNull():
            self._fit_mode = True
            self._pan = QPointF(0.0, 0.0)
        elif prev is not None and not prev.isNull() and not self._fit_mode and prev.size() != pixmap.size():
            # Preserve apparent magnification if preview resolution upgraded (e.g. preview -> full-res)
            ratio = prev.width() / float(max(1, pixmap.width()))
            self._zoom = min(self._MAX_ZOOM, max(self._fit_scale(), self._zoom * ratio))
        self._clamp_pan()
        self._update_cursor()
        self._emit_zoom()
        self.update()

    def set_wipe_state(self, interactive: bool, split: float) -> None:
        self._wipe_interactive = bool(interactive)
        self._wipe_split = min(1.0, max(0.0, float(split)))
        self._update_cursor()
        self.update()

    def set_overlay_notice(self, text: str) -> None:
        clean = str(text or "")
        if clean != self._overlay_notice:
            self._overlay_notice = clean
            self.update()

    def set_fit_view(self) -> None:
        self._fit_mode = True
        self._pan = QPointF(0.0, 0.0)
        self._update_cursor()
        self._emit_zoom()
        self.update()

    def set_actual_size(self, actual: bool = True, *, anchor: Optional[QPointF] = None) -> None:
        if not actual:
            self.set_fit_view()
            return
        self.set_zoom(1.0, anchor=anchor)

    def zoom_by(self, factor: float, *, anchor: Optional[QPointF] = None) -> None:
        if self._pixmap is None or self._pixmap.isNull():
            return
        self.set_zoom(self._effective_scale() * float(factor), anchor=anchor)

    def set_zoom(self, scale: float, *, anchor: Optional[QPointF] = None) -> None:
        if self._pixmap is None or self._pixmap.isNull():
            return
        fit_s = self._fit_scale()
        max_s = max(self._MAX_ZOOM, fit_s * self._MAX_ZOOM)
        new_s = min(max_s, max(fit_s, float(scale)))
        if new_s <= fit_s * 1.02 and float(scale) < self._effective_scale():
            self.set_fit_view()
            return
        old_s = self._effective_scale()
        pt = anchor if anchor is not None else QPointF(self.width() * 0.5, self.height() * 0.5)
        cx, cy = self.width() * 0.5, self.height() * 0.5
        if old_s > 0:
            img_x = (pt.x() - cx - self._pan.x()) / old_s
            img_y = (pt.y() - cy - self._pan.y()) / old_s
            self._pan = QPointF(pt.x() - cx - img_x * new_s, pt.y() - cy - img_y * new_s)
        self._fit_mode = False
        self._zoom = new_s
        self._clamp_pan()
        self._update_cursor(pt)
        self._emit_zoom()
        self.update()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._clamp_pan()
        self._emit_zoom()

    def wheelEvent(self, event) -> None:
        if self._pixmap is None or self._pixmap.isNull():
            super().wheelEvent(event)
            return
        dy = event.angleDelta().y()
        if dy == 0:
            super().wheelEvent(event)
            return
        factor = self._ZOOM_STEP if dy > 0 else (1.0 / self._ZOOM_STEP)
        self.zoom_by(factor, anchor=event.position())
        event.accept()

    def mouseDoubleClickEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._pixmap is not None and not self._pixmap.isNull():
            if self._fit_mode:
                self.set_actual_size(True, anchor=event.position())
            else:
                self.set_fit_view()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def _side_for_pos(self, pos: QPoint) -> str:
        return "raw" if pos.x() < self.width() // 2 else "fused"

    def dragEnterEvent(self, event) -> None:
        if _extract_dropped_folders(event.mimeData()):
            self._drop_side = self._side_for_pos(event.position().toPoint())
            self.update()
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event) -> None:
        if _extract_dropped_folders(event.mimeData()):
            side = self._side_for_pos(event.position().toPoint())
            if side != self._drop_side:
                self._drop_side = side
                self.update()
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragLeaveEvent(self, event) -> None:
        if self._drop_side is not None:
            self._drop_side = None
            self.update()
        super().dragLeaveEvent(event)

    def dropEvent(self, event) -> None:
        side = self._side_for_pos(event.position().toPoint())
        self._drop_side = None
        self.update()
        if folders := _extract_dropped_folders(event.mimeData()):
            (self.rawFoldersDropped if side == "raw" else self.fusedFoldersDropped).emit(folders)
            event.acceptProposedAction()
        else:
            event.ignore()

    def mousePressEvent(self, event) -> None:
        pos = event.position()
        if event.button() == Qt.MouseButton.MiddleButton and not self._fit_mode and self._pixmap is not None:
            self._dragging_pan = True
            self._pan_last = pos
            self._update_cursor(pos)
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and self._pixmap is not None and not self._pixmap.isNull():
            if self._wipe_interactive and (self._fit_mode or self._near_wipe_line(pos)):
                self._dragging_wipe = True
                self._emit_split_for_x(pos.x())
                self._update_cursor(pos)
                event.accept()
                return
            if not self._fit_mode:
                self._dragging_pan = True
                self._pan_last = pos
                self._update_cursor(pos)
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        pos = event.position()
        if self._dragging_wipe and self._wipe_interactive:
            self._emit_split_for_x(pos.x())
            event.accept()
            return
        if self._dragging_pan:
            delta = pos - self._pan_last
            self._pan_last = pos
            self._pan = QPointF(self._pan.x() + delta.x(), self._pan.y() + delta.y())
            self._clamp_pan()
            self.update()
            event.accept()
            return
        self._update_cursor(pos)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._dragging_wipe or self._dragging_pan:
            self._dragging_wipe = self._dragging_pan = False
            self._update_cursor(event.position())
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def _emit_split_for_x(self, x: float) -> None:
        target = self._target_rect_f()
        if target.width() <= 1.0:
            return
        ratio = (x - target.left()) / float(target.width())
        self._wipe_split = min(1.0, max(0.0, ratio))
        self.wipeSplitChanged.emit(self._wipe_split)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        s = self._effective_scale()
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, s < 4.0)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        colors = palette(_theme_of(self))
        rect = self.rect()
        p.fillRect(rect, QColor(colors["canvas"]))
        p.setPen(QPen(QColor(colors["border"]), 1))
        p.drawRect(rect.adjusted(0, 0, -1, -1))

        if self._pixmap is not None and not self._pixmap.isNull():
            target = self._target_rect_f()
            self._draw_rect = target.toAlignedRect()
            p.save()
            p.setClipRect(rect.adjusted(1, 1, -1, -1))
            p.drawPixmap(target, self._pixmap, QRectF(self._pixmap.rect()))
            if self._overlay_notice:
                fm = p.fontMetrics()
                pad_x, pad_y = 14, 6
                tw = fm.horizontalAdvance(self._overlay_notice)
                th = fm.height()
                pill_w = min(rect.width() - 24, tw + pad_x * 2)
                pill_h = th + pad_y * 2
                pill = QRect(rect.center().x() - pill_w // 2, rect.top() + 12, pill_w, pill_h)
                p.setPen(QPen(QColor(colors["borderStrong"]), 1))
                p.setBrush(QColor(22, 24, 28, 215))
                p.drawRoundedRect(pill, 6, 6)
                p.setPen(QColor(255, 255, 255))
                p.drawText(pill, Qt.AlignmentFlag.AlignCenter, self._overlay_notice)
            p.restore()
        else:
            self._draw_rect = QRect()
            half = rect.width() // 2
            left_rect = QRect(12, 12, max(10, half - 18), max(10, rect.height() - 24))
            right_rect = QRect(half + 6, 12, max(10, rect.width() - half - 18), max(10, rect.height() - 24))
            for box, label in ((left_rect, trans.t("ts_drop_raw_canvas")), (right_rect, trans.t("ts_drop_fused_canvas"))):
                p.setPen(QPen(QColor(colors["borderStrong"]), 1.5, Qt.PenStyle.DashLine))
                p.setBrush(QColor(colors["surfaceSunken"]))
                p.drawRoundedRect(box, 8, 8)
                p.setPen(QColor(colors["canvasText"]))
                p.drawText(box.adjusted(12, 12, -12, -12), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, label)
            if self._status_text:
                p.setPen(QColor(colors["textMuted"]))
                p.drawText(rect.adjusted(16, 16, -16, -12), Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignHCenter, self._status_text)

        if self._drop_side is not None:
            half = rect.width() // 2
            target = QRect(6, 6, half - 9, rect.height() - 12) if self._drop_side == "raw" else QRect(half + 3, 6, rect.width() - half - 9, rect.height() - 12)
            accent = QColor(colors["accent"])
            fill = QColor(colors["accentSoft"])
            fill.setAlpha(185)
            p.setPen(QPen(accent, 2.5, Qt.PenStyle.DashLine))
            p.setBrush(fill)
            p.drawRoundedRect(target, 8, 8)
            p.setPen(QColor(colors["accentSoftText"]))
            hint = trans.t("ts_drop_raw_canvas") if self._drop_side == "raw" else trans.t("ts_drop_fused_canvas")
            p.drawText(target.adjusted(12, 12, -12, -12), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, hint)
        p.end()


# ---------------------------------------------------------------------------
# Background workers (scan, preview render, streaming video export)
# ---------------------------------------------------------------------------

class _ScanWorker(QThread):
    progress = pyqtSignal(int, int, int)
    completed = pyqtSignal(int, object, str)

    def __init__(self, generation: int, raw_folder, fused_folder, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self.generation, self.raw_folder, self.fused_folder = generation, raw_folder, fused_folder

    def run(self) -> None:
        try:
            report = tc.scan_and_match(
                self.raw_folder, self.fused_folder,
                should_cancel=self.isInterruptionRequested,
                progress_callback=lambda d, t: self.progress.emit(self.generation, d, t),
            )
            if not self.isInterruptionRequested():
                self.completed.emit(self.generation, report, "")
        except tc.TimeseriesCompareCancelled:
            return
        except Exception as exc:
            logger.debug("Time-series scan failed: %s", exc)
            if not self.isInterruptionRequested():
                self.completed.emit(self.generation, None, str(exc))


_PREVIEW_CANCELLED = object()


class _PreviewSignals(QObject):
    finished = pyqtSignal(int, object, str)


class _PreviewTask(QRunnable):
    def __init__(self, generation: int, pair: tc.MatchedPair, settings: tc.RenderSettings, number: int, total: int,
                 panel_size: Optional[tuple[int, int]], split: float, pool: tc.VideoReaderPool,
                 cache: tc.SourceCache, is_stale, max_edge: Optional[int] = tc.PREVIEW_EDGE) -> None:
        super().__init__()
        self.generation, self.pair, self.settings = generation, pair, settings
        self.number, self.total, self.panel_size, self.split = number, total, panel_size, split
        self.pool, self.cache, self.is_stale, self.max_edge = pool, cache, is_stale, max_edge
        self.signals = _PreviewSignals()

    def run(self) -> None:
        emitted = False
        try:
            if self.is_stale():
                return
            s = self.settings
            preview_layout = "side_by_side" if s.layout == "dual_streams" else s.layout
            render_s = tc.RenderSettings(**{**s.__dict__, "layout": preview_layout})
            rendered = tc.render_timepoint(
                self.pair, render_s, number=self.number, total=self.total, panel_size=self.panel_size,
                max_edge=self.max_edge, pool=self.pool, cache=self.cache, should_cancel=self.is_stale,
            )
            if self.is_stale():
                return
            frame = tc.compose(preview_layout, rendered.raw, rendered.fused, split=self.split, swap_sides=s.swap_sides)
            if not sip.isdeleted(self.signals) and not self.is_stale():
                self.signals.finished.emit(self.generation, (frame, rendered.info, rendered.panel_size, self.max_edge is None), "")
                emitted = True
        except tc.TimeseriesCompareCancelled:
            return
        except Exception as exc:
            logger.debug("Time-series preview render failed: %s", exc)
            if not sip.isdeleted(self.signals) and not self.is_stale():
                self.signals.finished.emit(self.generation, None, str(exc))
                emitted = True
        finally:
            if not emitted and not sip.isdeleted(self.signals):
                self.signals.finished.emit(self.generation, _PREVIEW_CANCELLED, "")


class _ExportWorker(QThread):
    progress = pyqtSignal(int, int)
    completed = pyqtSignal(bool, object, str)

    def __init__(self, pairs, output_path: str, settings: tc.RenderSettings, video_opts: sve.VideoExportOptions,
                 hold_frames: int, parent: Optional[QObject] = None, *,
                 save_frames: bool = False, frame_format: str = "png") -> None:
        super().__init__(parent)
        self.pairs, self.output_path, self.settings = pairs, output_path, settings
        self.video_opts, self.hold_frames = video_opts, hold_frames
        self.save_frames, self.frame_format = bool(save_frames), str(frame_format or "png")

    def run(self) -> None:
        try:
            result = tc.export_comparison_video(
                self.pairs, self.output_path, self.settings, self.video_opts, hold_frames=self.hold_frames,
                progress_callback=lambda done, total: self.progress.emit(done, total),
                should_cancel=self.isInterruptionRequested,
                save_frames=self.save_frames,
                frame_format=self.frame_format,
            )
            self.completed.emit(True, result, "")
        except sve.VideoExportCancelled:
            self.completed.emit(False, None, "cancelled")
        except Exception as exc:
            logger.exception("Time-series comparison export failed")
            self.completed.emit(False, None, str(exc))


# ---------------------------------------------------------------------------
# Lightweight proxy hosts so native ScaleBarDialog & WatermarkDialog work standalone
# ---------------------------------------------------------------------------

class _ScaleBarHost(QWidget):
    """Minimal parent proxy for the native ``ScaleBarDialog``."""

    def __init__(self, parent: QWidget, cfg: dict, sample_image: Optional[np.ndarray]) -> None:
        super().__init__(parent)
        self.ui_theme = _theme_of(parent)
        self.theme_mode = self.ui_theme
        main_win = getattr(parent, "_window", None)
        self.source_px_um = getattr(main_win, "source_px_um", None) if main_win is not None else None
        self.current_scale_factor = 1.0
        self.scale_bar_enabled = True
        self.scale_um_per_px_manual = float(cfg.get("px_um") or 0.0)
        self.scale_bar_position = cfg.get("position", "bottom-right")
        self.scale_bar_color = cfg.get("color", "auto")
        self.scale_bar_font_family = cfg.get("font_family") or ""
        self.scale_bar_font_size = float(cfg.get("font_size") or 0.0)
        self.scale_bar_font_bold = bool(cfg.get("font_bold", False))
        self.scale_bar_text_align = cfg.get("text_align", "auto")
        self.scale_bar_target = "all"
        self.scale_bar_custom_x = float(cfg.get("custom_x", 0.95) if cfg.get("custom_x") is not None else 0.95)
        self.scale_bar_custom_y = float(cfg.get("custom_y", 0.95) if cfg.get("custom_y") is not None else 0.95)
        sample = sample_image if sample_image is not None else np.full((480, 640, 3), 64, dtype=np.uint8)
        self.raw_images = [sample]
        self.fusion_results = []
        self.registration_results = []
        self.output_manager = None
        self.output_list = None
        self.enable_ui_icc_preview = False

    def refresh_annotation_views(self) -> None:
        return None

    def to_cfg(self) -> Optional[dict]:
        px = scalebar_mod.effective_px_um(self)
        if not self.scale_bar_enabled or not px:
            return None
        return {
            "px_um": px,
            "position": self.scale_bar_position,
            "color": self.scale_bar_color,
            "font_family": self.scale_bar_font_family or None,
            "font_size": float(self.scale_bar_font_size or 0.0),
            "font_bold": bool(self.scale_bar_font_bold),
            "text_align": self.scale_bar_text_align,
            "custom_x": self.scale_bar_custom_x,
            "custom_y": self.scale_bar_custom_y,
        }


class _WatermarkHost(QWidget):
    """Minimal parent proxy for the native ``WatermarkDialog``."""

    def __init__(self, parent: QWidget, cfg: Optional[dict], sample_image: Optional[np.ndarray]) -> None:
        super().__init__(parent)
        self.ui_theme = _theme_of(parent)
        self.theme_mode = self.ui_theme
        wm = watermark_mod.safe_config(cfg)
        for key, (attr, default) in watermark_mod.ATTRS.items():
            setattr(self, attr, getattr(wm, key) if wm is not None else default)
        for _target, (attr, _default) in watermark_mod.SCOPE_ATTRS.items():
            setattr(self, attr, wm is not None)
        for _target, attr in watermark_mod.TARGET_CONFIG_ATTRS.items():
            setattr(self, attr, wm.to_dict() if wm is not None else None)
        sample = sample_image if sample_image is not None else np.full((480, 640, 3), 64, dtype=np.uint8)
        self.raw_images = [sample]
        self.image_filenames = ["timepoint_001.png"]
        self.image_source_paths = []
        self.image_source_exifs = ()
        self.fusion_results = []
        self.registration_results = []
        self.output_manager = None
        self.output_list = None
        self.enable_ui_icc_preview = False

    def refresh_annotation_views(self) -> None:
        return None

    def to_cfg(self) -> Optional[dict]:
        cfg = watermark_mod.config_from_window(self)
        return cfg.to_dict() if cfg is not None else None


class _MismatchDetailsDialog(QDialog):
    """Inspectable report of unmatched, invalid and duplicate items."""

    def __init__(self, report: tc.MatchReport, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(trans.t("ts_mismatch_details_title"))
        self.setMinimumSize(520, 380)
        layout = make_vbox(self, margins=14, spacing=10)
        lines: list[str] = []
        def _fmt_item(name: str, path: str, suffix: str = "") -> str:
            parent_name = os.path.basename(os.path.dirname(path)) if path else ""
            label = f"{parent_name}/{name}" if parent_name else name
            return f"{label} ({suffix})" if suffix else label

        sections = (
            ("ts_mismatch_size_outliers", [_fmt_item(p.fused.name, p.fused.path, f"{p.fused.width}\u00d7{p.fused.height}") for p in report.size_outliers]),
            ("ts_mismatch_unmatched_raw", [_fmt_item(r.name, r.path) for r in report.unmatched_raw]),
            ("ts_mismatch_invalid_raw", [_fmt_item(r.name, r.path, r.error) for r in report.invalid_raw]),
            ("ts_mismatch_dup_raw", [_fmt_item(r.name, r.path) for r in report.duplicate_raw]),
            ("ts_mismatch_unmatched_fused", [_fmt_item(f.name, f.path) for f in report.unmatched_fused]),
            ("ts_mismatch_dup_fused", [_fmt_item(f.name, f.path) for f in report.duplicate_fused]),
        )
        for key, items in sections:
            if items:
                lines.append(f"=== {trans.t(key)} ({len(items)}) ===")
                lines.extend(f"  - {item}" for item in items)
                lines.append("")
        text = QPlainTextEdit(self)
        text.setReadOnly(True)
        text.setPlainText("\n".join(lines).strip() or trans.t("ts_mismatch_none"))
        layout.addWidget(text, 1)
        row = make_hbox(margins=0)
        row.addStretch(1)
        row.addWidget(make_button(trans.t("btn_close"), self.accept, object_name="primaryButton", parent=self))
        layout.addLayout(row)


class _ManageExcludedDialog(QDialog):
    """Manage excluded timepoints: batch exclude/restore ranges, inspect auto/manual reasons, jump, or clear."""

    def __init__(self, pairs: tuple[tc.MatchedPair, ...], excluded: set[int], *,
                 auto_intra: Optional[set[int]] = None, auto_inter: Optional[set[int]] = None,
                 force_keep: Optional[set[int]] = None,
                 intra_scores: Optional[dict[int, Optional[float]]] = None,
                 inter_scores: Optional[dict[int, Optional[float]]] = None,
                 on_jump=None, on_change=None, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        from PyQt6.QtWidgets import QAbstractItemView, QListWidget, QListWidgetItem
        self._pairs = pairs
        self._excluded = excluded
        self._auto_intra = auto_intra if auto_intra is not None else set()
        self._auto_inter = auto_inter if auto_inter is not None else set()
        self._force_keep = force_keep if force_keep is not None else set()
        self._intra_scores = intra_scores or {}
        self._inter_scores = inter_scores or {}
        self._on_jump = on_jump
        self._on_change = on_change
        self.setWindowTitle(trans.t("ts_manage_excluded_title"))
        self.setMinimumSize(520, 400)
        layout = make_vbox(self, margins=14, spacing=10)

        range_row = make_hbox(margins=0, spacing=6)
        self._range_edit = QLineEdit(self)
        self._range_edit.setPlaceholderText(trans.t("ts_exclude_range_placeholder"))
        self._range_edit.setToolTip(trans.t("ts_exclude_range_hint"))
        self._exclude_btn = make_button(trans.t("ts_exclude_range_btn"), lambda: self._apply_range(True), object_name="secondaryButton", parent=self)
        self._restore_range_btn = make_button(trans.t("ts_restore_range_btn"), lambda: self._apply_range(False), object_name="secondaryButton", parent=self)
        range_row.addWidget(self._range_edit, 1)
        range_row.addWidget(self._exclude_btn)
        range_row.addWidget(self._restore_range_btn)
        layout.addLayout(range_row)

        self._status = QLabel("", self)
        self._status.setObjectName("mutedLabel")
        layout.addWidget(self._status)

        self._list = QListWidget(self)
        self._list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self._list.itemDoubleClicked.connect(self._jump_item)
        self._list_item_cls = QListWidgetItem
        layout.addWidget(self._list, 1)

        btn_row = make_hbox(margins=0, spacing=6)
        self._restore_sel_btn = make_button(trans.t("ts_restore_selected_btn"), self._restore_selected, object_name="secondaryButton", parent=self)
        self._clear_all_btn = make_button(trans.t("ts_clear_excluded_btn"), self._clear_all, object_name="secondaryButton", parent=self)
        btn_row.addWidget(self._restore_sel_btn)
        btn_row.addWidget(self._clear_all_btn)
        btn_row.addStretch(1)
        btn_row.addWidget(make_button(trans.t("btn_close"), self.accept, object_name="primaryButton", parent=self))
        layout.addLayout(btn_row)
        self._refresh()

    def _effective_all(self) -> set[int]:
        return self._excluded | self._auto_intra | self._auto_inter

    def _reason_tag(self, idx: int) -> str:
        tags: list[str] = []
        if idx in self._excluded:
            tags.append(trans.t("ts_qf_legend_manual"))
        if idx in self._auto_intra:
            sc = self._intra_scores.get(idx)
            tags.append(f"{trans.t('ts_qf_legend_intra')} {sc:.1f}" if sc is not None else trans.t("ts_qf_legend_intra"))
        if idx in self._auto_inter:
            sc = self._inter_scores.get(idx)
            tags.append(f"{trans.t('ts_qf_legend_inter')} {sc:.1f}" if sc is not None else trans.t("ts_qf_legend_inter"))
        return " · ".join(tags)

    def _refresh(self) -> None:
        self._list.clear()
        total = len(self._pairs)
        effective = self._effective_all()
        for idx in sorted(i for i in effective if 1 <= i <= total):
            tag = self._reason_tag(idx)
            label = f"#{idx} · {self._pairs[idx - 1].name}" + (f"  [{tag}]" if tag else "")
            item = self._list_item_cls(label)
            item.setData(Qt.ItemDataRole.UserRole, idx)
            self._list.addItem(item)
        count = self._list.count()
        spans = tc.format_frame_ranges(effective)
        self._status.setText(
            trans.t("ts_excluded_summary").format(count=count, spans=spans) if count else trans.t("ts_excluded_none")
        )
        self._restore_sel_btn.setEnabled(count > 0)
        self._clear_all_btn.setEnabled(count > 0)

    def _notify(self) -> None:
        if callable(self._on_change):
            self._on_change()
        self._refresh()

    def _apply_range(self, exclude: bool) -> None:
        try:
            indices = tc.parse_frame_ranges(self._range_edit.text(), len(self._pairs))
        except ValueError as exc:
            self._status.setText(str(exc))
            return
        if not indices:
            return
        if exclude:
            self._excluded.update(indices)
            self._force_keep.difference_update(indices)
        else:
            self._excluded.difference_update(indices)
            auto_hits = indices & (self._auto_intra | self._auto_inter)
            self._force_keep.update(auto_hits)
            self._auto_intra.difference_update(indices)
            self._auto_inter.difference_update(indices)
        self._range_edit.clear()
        self._notify()

    def _restore_selected(self) -> None:
        selected = {int(it.data(Qt.ItemDataRole.UserRole)) for it in self._list.selectedItems()}
        if selected:
            self._excluded.difference_update(selected)
            self._force_keep.update(selected & (self._auto_intra | self._auto_inter))
            self._auto_intra.difference_update(selected)
            self._auto_inter.difference_update(selected)
            self._notify()

    def _clear_all(self) -> None:
        effective = self._effective_all()
        if effective:
            self._excluded.clear()
            self._force_keep.update(self._auto_intra | self._auto_inter)
            self._auto_intra.clear()
            self._auto_inter.clear()
            self._notify()

    def _jump_item(self, item) -> None:
        if callable(self._on_jump):
            self._on_jump(int(item.data(Qt.ItemDataRole.UserRole)))
