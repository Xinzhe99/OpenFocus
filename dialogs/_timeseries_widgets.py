"""Standalone dialog for comparing time-series raw focus layers against batch-fused results."""
from __future__ import annotations

import os
from typing import Optional

import numpy as np
from PyQt6 import sip
from PyQt6.QtCore import (
    QObject, QPoint, QRect, QRunnable, Qt, QThread, pyqtSignal,
)
from PyQt6.QtGui import QColor, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import (
    QDialog, QLineEdit, QPlainTextEdit, QSizePolicy, QWidget,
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


def _extract_dropped_folder(mime) -> Optional[str]:
    if mime is None or not mime.hasUrls():
        return None
    for url in mime.urls():
        if url.isLocalFile():
            local = url.toLocalFile()
            if os.path.isdir(local):
                return os.path.normpath(local)
            if os.path.isfile(local):
                return os.path.normpath(os.path.dirname(local))
    return None


class _FolderDropLine(QLineEdit):
    """Line edit that accepts dropped folders and highlights while hovering."""

    folderDropped = pyqtSignal(str)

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
        if _extract_dropped_folder(event.mimeData()):
            self._set_drop_active(True)
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragLeaveEvent(self, event) -> None:
        self._set_drop_active(False)
        super().dragLeaveEvent(event)

    def dropEvent(self, event) -> None:
        self._set_drop_active(False)
        folder = _extract_dropped_folder(event.mimeData())
        if folder:
            self.setText(folder)
            self.folderDropped.emit(folder)
            event.acceptProposedAction()
        else:
            event.ignore()


class _ComparisonCanvas(QWidget):
    """Live preview canvas supporting left/right folder drop, zoom, and interactive wipe drag."""

    rawFolderDropped = pyqtSignal(str)
    fusedFolderDropped = pyqtSignal(str)
    wipeSplitChanged = pyqtSignal(float)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("tsPreviewCanvas")
        self.setAcceptDrops(True)
        self.setMinimumSize(460, 320)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._pixmap: Optional[QPixmap] = None
        self._status_text: str = ""
        self._drop_side: Optional[str] = None
        self._wipe_interactive: bool = False
        self._wipe_split: float = 0.5
        self._dragging_wipe: bool = False
        self._actual_size: bool = False
        self._draw_rect = QRect()

    def set_pixmap(self, pixmap: Optional[QPixmap], *, status: str = "") -> None:
        self._pixmap = pixmap
        self._status_text = status
        self.update()

    def set_wipe_state(self, interactive: bool, split: float) -> None:
        self._wipe_interactive = bool(interactive)
        self._wipe_split = min(1.0, max(0.0, float(split)))
        self.setCursor(Qt.CursorShape.SplitHCursor if self._wipe_interactive and self._pixmap else Qt.CursorShape.ArrowCursor)
        self.update()

    def set_actual_size(self, actual: bool) -> None:
        self._actual_size = bool(actual)
        self.update()

    def _side_for_pos(self, pos: QPoint) -> str:
        return "raw" if pos.x() < self.width() // 2 else "fused"

    def dragEnterEvent(self, event) -> None:
        if _extract_dropped_folder(event.mimeData()):
            self._drop_side = self._side_for_pos(event.position().toPoint())
            self.update()
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event) -> None:
        if _extract_dropped_folder(event.mimeData()):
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
        folder = _extract_dropped_folder(event.mimeData())
        if folder:
            (self.rawFolderDropped if side == "raw" else self.fusedFolderDropped).emit(folder)
            event.acceptProposedAction()
        else:
            event.ignore()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._wipe_interactive and not self._draw_rect.isEmpty():
            self._dragging_wipe = True
            self._emit_split_for_x(event.position().x())
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._dragging_wipe and self._wipe_interactive:
            self._emit_split_for_x(event.position().x())
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._dragging_wipe:
            self._dragging_wipe = False
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def _emit_split_for_x(self, x: float) -> None:
        if self._draw_rect.width() <= 1:
            return
        ratio = (x - self._draw_rect.left()) / float(self._draw_rect.width())
        self._wipe_split = min(1.0, max(0.0, ratio))
        self.wipeSplitChanged.emit(self._wipe_split)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        colors = palette(_theme_of(self))
        rect = self.rect()
        p.fillRect(rect, QColor(colors["canvas"]))
        p.setPen(QPen(QColor(colors["border"]), 1))
        p.drawRect(rect.adjusted(0, 0, -1, -1))

        if self._pixmap is not None and not self._pixmap.isNull():
            pw, ph = self._pixmap.width(), self._pixmap.height()
            if self._actual_size:
                x = (rect.width() - pw) // 2
                y = (rect.height() - ph) // 2
                self._draw_rect = QRect(x, y, pw, ph)
                p.drawPixmap(x, y, self._pixmap)
            else:
                avail = rect.adjusted(8, 8, -8, -8)
                scaled = self._pixmap.scaled(
                    avail.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation,
                )
                x = avail.left() + (avail.width() - scaled.width()) // 2
                y = avail.top() + (avail.height() - scaled.height()) // 2
                self._draw_rect = QRect(x, y, scaled.width(), scaled.height())
                p.drawPixmap(x, y, scaled)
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
    completed = pyqtSignal(int, object, str)

    def __init__(self, generation: int, raw_folder: str, fused_folder: str, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self.generation, self.raw_folder, self.fused_folder = generation, raw_folder, fused_folder

    def run(self) -> None:
        try:
            report = tc.scan_and_match(self.raw_folder, self.fused_folder, should_cancel=self.isInterruptionRequested)
            if not self.isInterruptionRequested():
                self.completed.emit(self.generation, report, "")
        except tc.TimeseriesCompareCancelled:
            return
        except Exception as exc:
            logger.debug("Time-series scan failed: %s", exc)
            if not self.isInterruptionRequested():
                self.completed.emit(self.generation, None, str(exc))


class _PreviewSignals(QObject):
    finished = pyqtSignal(int, object, str)


class _PreviewTask(QRunnable):
    def __init__(self, generation: int, pair: tc.MatchedPair, settings: tc.RenderSettings, number: int, total: int,
                 panel_size: Optional[tuple[int, int]], split: float, pool: tc.VideoReaderPool,
                 cache: tc.SourceCache, is_stale) -> None:
        super().__init__()
        self.generation, self.pair, self.settings = generation, pair, settings
        self.number, self.total, self.panel_size, self.split = number, total, panel_size, split
        self.pool, self.cache, self.is_stale = pool, cache, is_stale
        self.signals = _PreviewSignals()

    def run(self) -> None:
        if self.is_stale():
            return
        try:
            s = self.settings
            preview_layout = "side_by_side" if s.layout == "dual_streams" else s.layout
            render_s = tc.RenderSettings(**{**s.__dict__, "layout": preview_layout})
            rendered = tc.render_timepoint(
                self.pair, render_s, number=self.number, total=self.total, panel_size=self.panel_size,
                max_edge=tc.PREVIEW_EDGE, pool=self.pool, cache=self.cache, should_cancel=self.is_stale,
            )
            if self.is_stale():
                return
            frame = tc.compose(preview_layout, rendered.raw, rendered.fused, split=self.split, swap_sides=s.swap_sides)
            if not sip.isdeleted(self.signals) and not self.is_stale():
                self.signals.finished.emit(self.generation, (frame, rendered.info, rendered.panel_size), "")
        except tc.TimeseriesCompareCancelled:
            return
        except Exception as exc:
            logger.debug("Time-series preview render failed: %s", exc)
            if not sip.isdeleted(self.signals) and not self.is_stale():
                self.signals.finished.emit(self.generation, None, str(exc))


class _ExportWorker(QThread):
    progress = pyqtSignal(int, int)
    completed = pyqtSignal(bool, object, str)

    def __init__(self, pairs, output_path: str, settings: tc.RenderSettings, video_opts: sve.VideoExportOptions,
                 hold_frames: int, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self.pairs, self.output_path, self.settings = pairs, output_path, settings
        self.video_opts, self.hold_frames = video_opts, hold_frames

    def run(self) -> None:
        try:
            result = tc.export_comparison_video(
                self.pairs, self.output_path, self.settings, self.video_opts, hold_frames=self.hold_frames,
                progress_callback=lambda done, total: self.progress.emit(done, total),
                should_cancel=self.isInterruptionRequested,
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
        self.source_px_um = float(cfg.get("px_um") or 0.0) or None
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
        sections = (
            ("ts_mismatch_unmatched_raw", [r.name for r in report.unmatched_raw]),
            ("ts_mismatch_invalid_raw", [f"{r.name} ({r.error})" for r in report.invalid_raw]),
            ("ts_mismatch_dup_raw", [r.name for r in report.duplicate_raw]),
            ("ts_mismatch_unmatched_fused", [f.name for f in report.unmatched_fused]),
            ("ts_mismatch_dup_fused", [f.name for f in report.duplicate_fused]),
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
