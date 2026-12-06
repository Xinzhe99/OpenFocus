"""Retouch workspace: compare a render's source frames with its result.

The left canvas is read-only; the right canvas is the only writable one.
Both share one zoom/center state, so the same image coordinate always sits
at the same screen position.  Every stroke is locked to the source frame
and brush settings that were active when the pointer went down.

The dialog publishes through `apply_callback(record, image)`: it never
mutates the output list itself.  A failed publish keeps the buffer and the
dialog open.
"""
from __future__ import annotations

import os
import re
from collections import OrderedDict
from functools import lru_cache, partial
from math import ceil
from typing import Optional
import weakref

import cv2
import numpy as np
from PyQt6.QtCore import (QEasingCurve, QEvent, QPointF, QPropertyAnimation,
                          QRect, QRectF, QSize, Qt, QThread, QTimer, pyqtSignal)
from PyQt6.QtGui import (QBrush, QColor, QIcon, QImage, QPainter, QPainterPath, QPen, QPixmap,
                         QPolygonF)
from utils.file_dialogs import FileDialog
from PyQt6.QtWidgets import (
    QAbstractItemView, QAbstractSpinBox, QApplication, QButtonGroup, QCheckBox, QComboBox, QDialog,
    QFrame, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem,
    QMessageBox, QProgressBar, QPushButton, QRadioButton, QScrollArea, QSizePolicy,
    QSlider, QSpinBox, QSplitter, QStyle, QStyledItemDelegate, QStyleOptionButton,
    QStyleOptionViewItem, QStylePainter, QToolTip, QVBoxLayout, QWidget,
)

from locales import trans
from ui.context_help import ContextHelpBeacon, ContextHelpManager, register_help_target
from ui.styles import tokens
from utils.colormap import get_lut, lut_preview_bgr
from utils.design_tokens import SPACE, palette
from utils.image_utils import thumbnail_bgr, to_display_uint8
from utils.path_identity import same_path
from utils.platform_utils import configure_native_worker_stack
from constants import (RETOUCH_UNDO_DEFAULT_MIB, RETOUCH_UNDO_DEFAULT_STROKES,
                       RETOUCH_UNDO_MAX_MIB, RETOUCH_UNDO_MAX_STROKES)
from utils import memory
from utils.retouch import (RetouchDocument, _STRIP_EDGE, adjust_tones,
                           prepare_retouch_document, retouch_filmstrip_preview)
from core.source_frames import PREVIEW_EDGE, display_image
from utils.frame_pixels import is_qobject_alive, run_pixel_worker, safe_disconnect
from widgets.wipe_compare import WipeCompareWidget
from dialogs.render_settings import _OptionLabel


_EXPOSURE_KEY = Qt.Key.Key_X
_TONES_KEY = Qt.Key.Key_T
_AUTO_BACKGROUND_KEY = Qt.Key.Key_A


def _canvas_shortcut_tip(hint: str, key: Qt.Key) -> str:
    return f"{trans.t(hint)} ({chr(key)})"


def _add_wrapped_option(layout, option):
    """Use the render-settings label convention for narrow option columns."""
    text = option.text()
    option.setText("")
    option.setAccessibleName(text)
    label = _OptionLabel(option)
    label.setText(text)
    label.setToolTip(option.toolTip())
    label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
    # Theme padding gives an empty native control a taller sizeHint than a
    # text line. Bound it to the first line so its indicator shares the label's
    # centre even when the translated label wraps onto several lines.
    option.setStyleSheet('QCheckBox, QRadioButton { padding: 0; margin: 0; spacing: 0; }')
    style = option.style()
    radio = isinstance(option, QRadioButton)
    width = style.pixelMetric(QStyle.PixelMetric.PM_ExclusiveIndicatorWidth if radio
                              else QStyle.PixelMetric.PM_IndicatorWidth)
    height = style.pixelMetric(QStyle.PixelMetric.PM_ExclusiveIndicatorHeight if radio
                               else QStyle.PixelMetric.PM_IndicatorHeight)
    # The theme's 16px indicator also has a 1px border on each side.
    option.setFixedSize(max(width, 18), max(height, 18, label.fontMetrics().height()))
    row = QWidget()
    row_layout = QHBoxLayout(row)
    row_layout.setContentsMargins(0, 0, 0, 0)
    row_layout.setSpacing(8)
    row_layout.addWidget(option, 0, Qt.AlignmentFlag.AlignTop)
    row_layout.addWidget(label, 1)
    layout.addWidget(row)
    return row

_SHARPNESS_WORKERS = set()
_DEPTH_MAP_WORKERS = set()
_SOURCE_WORKERS = set()
_FILMSTRIP_WORKERS = set()
_FILMSTRIP_SIZE_MIN = 48
_FILMSTRIP_SIZE_MAX = 112
_FILMSTRIP_SIZE_STEP = 16


class _SourceWorker(QThread):
    """Load just the selected source and prepare its display off the GUI thread."""

    # request, index, bounded display published before the full-resolution load
    preview_ready = pyqtSignal(int, int, object)

    def __init__(self, frame, index, request, metadata, prepared, develop_threads=1, *,
                 navigation_edge=0, proxy_only: bool = False, display_edge: int = 0):
        super().__init__()
        configure_native_worker_stack(self)
        self.input_frame = frame
        self.index = index
        self.request = request
        self.metadata = metadata
        self.prepared = prepared
        self.develop_threads = develop_threads
        # Nonzero when the dialog has no bounded display for this frame yet.
        self.navigation_edge = max(0, int(navigation_edge or 0))
        self.proxy_only = bool(proxy_only)
        self.display_edge = max(0, int(display_edge or 0))
        self.navigation = None
        self.pixels = None
        self.display = None
        self.masked_display = None
        self.valid = None
        self.display_valid = None
        self.error = None

    def _bounded_preview(self, edge: int | None = None):
        """Registered display at most ``edge`` (or navigation_edge), or None when unavailable."""
        from core.aligned_previews import can_preview, registered_preview
        from core.render_context import _SourceRegion, _sample_source_region
        from core.source_frames import ProcessedFrame, SourceFrame, _decode_raw_preview, ensure_preview
        from core.source_previews import (_acquire_preview_turn, _priority_preview_request,
                                          _release_preview_turn)

        image = self.input_frame.image
        if not can_preview(image):
            return None
        target_edge = self.navigation_edge if edge is None else max(1, int(edge))
        cancelled = self.isInterruptionRequested
        replay = partial(registered_preview, image, should_cancel=cancelled,
                         captured_only=True, edge=target_edge)
        preview = replay()
        if preview is None:
            root = image
            while isinstance(root, ProcessedFrame):
                root = root.source
            regions = []
            while isinstance(root, _SourceRegion):
                regions.append(root)
                root = root.source
            if not isinstance(root, SourceFrame):
                return None

            with _priority_preview_request():
                if not _acquire_preview_turn(cancelled, True):
                    return None
                try:
                    pixels = ensure_preview(root, should_cancel=cancelled)
                    is_display = root.preview_is_display
                    if not root.preview_is_available or not can_preview(image, is_display=is_display):
                        # The captured display could not replay the full chain.
                        # Stay in camera-linear codes through gain and geometry.
                        pixels = _decode_raw_preview(root, cancelled, develop=False)
                        is_display = root.linear_metadata is None
                finally:
                    _release_preview_turn()
            if pixels is None or cancelled():
                return None
            for region in reversed(regions):
                if cancelled():
                    return None
                pixels = _sample_source_region(pixels, region.source.shape, *region.region)
            preview = replay(source_capture=(pixels, is_display))
        if preview is None:
            return None
        pixels, is_display = preview
        if not is_display and self.metadata is not None:
            from utils.linear_dng import develop_linear
            pixels = develop_linear(pixels, self.metadata, should_cancel=cancelled)
        if cancelled():
            return None
        return to_display_uint8(pixels)

    def run(self):
        try:
            from core.registration import deferred_warp_threads
            from core.render_context import _alignment_valid_mask
            from core.source_frames import _small, validate_frame_source, without_source_cache_growth
            cancelled = self.isInterruptionRequested
            target_edge = max(self.navigation_edge, self.display_edge)
            if self.prepared is None and self.proxy_only and target_edge > 0:
                try:
                    preview = self._bounded_preview(edge=target_edge)
                except Exception:
                    preview = None
                if cancelled():
                    return
                if preview is not None:
                    if preview.ndim == 2:
                        preview = cv2.cvtColor(preview, cv2.COLOR_GRAY2BGR)
                    elif preview.shape[2] == 4:
                        preview = cv2.cvtColor(preview, cv2.COLOR_BGRA2BGR)
                    display = np.ascontiguousarray(preview)
                    if self.navigation_edge:
                        self.navigation = _small(display, self.navigation_edge) if max(display.shape[:2]) > self.navigation_edge else display
                        self.preview_ready.emit(self.request, self.index, self.navigation)
                    valid = None
                    masked = None
                    if self.input_frame.aligned:
                        valid = _alignment_valid_mask(display, should_cancel=cancelled)
                        if valid is not None:
                            if cancelled():
                                return
                            masked = display.copy()
                            masked[~valid] = (80, 80, 160)
                    if not cancelled():
                        self.valid = None
                        self.display_valid = valid
                        self.display = display
                        self.masked_display = masked
                    return

            if self.prepared is None and self.navigation_edge:
                try:
                    preview = self._bounded_preview()
                except Exception:
                    # The full-resolution load below reports real failures.
                    preview = None
                if cancelled():
                    return
                if preview is not None:
                    self.navigation = preview
                    self.preview_ready.emit(self.request, self.index, preview)
            if cancelled():
                return
            if self.prepared is None:
                # Resolve with OpenCV's current thread setting. Changing it
                # here would affect concurrent OpenCV work across the app.
                with without_source_cache_growth(), deferred_warp_threads(None):
                    frame = RetouchDocument.resolve_source_frame(self.input_frame, cancelled)
                self.pixels = frame.image
                self.valid = frame.valid_mask(should_cancel=cancelled)
            else:
                validate_frame_source(self.input_frame.image)
                self.pixels, self.valid = self.prepared
            if cancelled():
                return
            image = self.pixels
            valid_for_display = self.valid
            if self.display_edge > 0 and max(image.shape[:2]) > self.display_edge:
                image = _small(image, self.display_edge)
                if valid_for_display is not None:
                    valid_for_display = cv2.resize(
                        valid_for_display.astype(np.uint8),
                        (image.shape[1], image.shape[0]),
                        interpolation=cv2.INTER_NEAREST,
                    ) > 0
            if self.metadata is not None:
                from utils.linear_dng import develop_linear
                image = develop_linear(image, self.metadata, workers=self.develop_threads,
                                       should_cancel=cancelled)
            if cancelled():
                return
            display = to_display_uint8(image)
            if cancelled():
                return
            if display.ndim == 2:
                display = cv2.cvtColor(display, cv2.COLOR_GRAY2BGR)
            elif display.shape[2] == 4:
                display = cv2.cvtColor(display, cv2.COLOR_BGRA2BGR)
            display = np.ascontiguousarray(display)
            if self.navigation_edge and self.navigation is None:
                self.navigation = _small(display, self.navigation_edge)
            masked = None
            if valid_for_display is not None:
                if cancelled():
                    return
                masked = display.copy()
                masked[~valid_for_display] = (80, 80, 160)
            if not cancelled():
                self.display_valid = valid_for_display
                self.display = display
                self.masked_display = masked
        except Exception as exc:
            if not self.isInterruptionRequested():
                self.error = exc


class _StandaloneRetouchWorker(QThread):
    progress = pyqtSignal(int, int)

    def __init__(self, result_path, source_paths):
        super().__init__()
        configure_native_worker_stack(self)
        self.result_path = result_path
        self.source_paths = tuple(source_paths)
        self.result = None
        self.error = None
        self.cancelled = False

    def run(self):
        from utils.standalone_retouch import load_standalone_retouch
        try:
            def progress(index, total):
                self.progress.emit(index, total)
                return not self.isInterruptionRequested()

            self.result = load_standalone_retouch(
                self.result_path, self.source_paths, progress=progress,
                cancelled=self.isInterruptionRequested)
            self.cancelled = self.isInterruptionRequested() or self.result is None
            if self.cancelled:
                self.result = None
        except Exception as exc:
            self.cancelled = self.isInterruptionRequested()
            if not self.cancelled:
                self.error = exc


class StandaloneRetouchLoadDialog(QDialog):
    """Keep the loader and its parent alive until native decoding stops."""

    def __init__(self, result_path, source_paths, parent=None):
        super().__init__(parent)
        self.setWindowTitle(trans.t('standalone_retouch_action'))
        self.setModal(True)
        layout = QVBoxLayout(self)
        self.label = QLabel(trans.t('standalone_retouch_sources'))
        layout.addWidget(self.label)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, len(source_paths) + 1)
        layout.addWidget(self.progress_bar)
        self.cancel_button = QPushButton(trans.t('btn_cancel'))
        self.cancel_button.clicked.connect(self.reject)
        layout.addWidget(self.cancel_button)
        self._cancel_requested = False
        self.worker = _StandaloneRetouchWorker(result_path, source_paths)
        self.worker.progress.connect(self._progress)
        self.worker.finished.connect(self._finished)

    def _progress(self, index, total):
        self.progress_bar.setMaximum(total)
        self.progress_bar.setValue(index)

    def _finished(self):
        if self._cancel_requested:
            self.worker.cancelled = True
            self.worker.result = None
            super().reject()
        else:
            self.accept()

    def start(self):
        if self._cancel_requested:
            self.worker.cancelled = True
            return QDialog.DialogCode.Rejected
        self.worker.start()
        return self.exec()

    def reject(self):
        self._cancel_requested = True
        if self.worker.isRunning():
            self.worker.requestInterruption()
            self.cancel_button.setEnabled(False)
            self.cancel_button.setText(trans.t('compare_stopping'))
            self.label.setText(trans.t('compare_stopping'))
        else:
            self.worker.cancelled = True
            self.worker.result = None
            super().reject()

    def closeEvent(self, event):
        if self.worker.isRunning():
            self.reject()
            event.ignore()
        else:
            super().closeEvent(event)

def _release_dialog_buffers(dialog_ref):
    """Drop large Python-owned buffers even if a Qt callback retains the wrapper."""
    dialog = dialog_ref()
    if dialog is None:
        return
    dialog._closing = True
    if dialog._source_worker is not None:
        dialog._source_worker.requestInterruption()
    for name in ("doc", "record", "_source_qimage", "_pure_source_qimage",
                 "_source_display", "_source_clean_display", "_source_masked_display",
                 "_source_valid", "_source_geometry", "_source_display_index", "_source_published",
                 "_before_qimage", "_result_display", "_result_qimage",
                 "_sharpness_maps", "_depth_overlay_levels", "_depth_overlay_valid",
                 "_depth_overlay_pixmap", "_depth_overlay_bounds"):
        setattr(dialog, name, None)
    dialog._display_previews = {}
    dialog._display_preview_bytes = 0
    if hasattr(dialog, "_display_proxy_cache") and isinstance(dialog._display_proxy_cache, dict):
        dialog._display_proxy_cache.clear()
    dialog._display_proxy_cache_bytes = 0
    dialog._project_saved_operations = None


_DEPTH_COLORMAP_KEY = "retouch/depth_colormap"
_DEPTH_OPACITY_KEY = "retouch/depth_opacity_percent"
_DEPTH_OPACITY_DEFAULT = 45


@lru_cache(maxsize=16)
def _depth_legend_pixmap(bar_w: int, bar_h: int, palette_id: str) -> QPixmap:
    ramp = np.linspace(0, 255, bar_w, dtype=np.uint8)
    strip = get_lut(palette_id)[ramp]
    return QPixmap.fromImage(_qimage_from_bgr(np.repeat(strip[None, ...], bar_h, axis=0)))


class _ColorSwatchWidget(QWidget):
    """Lightweight live color swatch for Color Tolerance without stylesheet repolish."""

    def __init__(self, size: int = 18, parent=None):
        super().__init__(parent)
        self._rgb = None
        self._locked = False
        self._active = False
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
        if state == (self._rgb, self._locked, self._active):
            return
        self._rgb, self._locked, self._active = state
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        t = tokens()
        rect = QRectF(1.5, 1.5, self.width() - 3.0, self.height() - 3.0)
        if self._active and self._rgb is not None:
            r, g, b = self._rgb
            painter.setBrush(QColor(r, g, b))
            border_color = QColor(t["accent"]) if self._locked else QColor(t["borderStrong"])
            border_w = 2.0 if self._locked else 1.2
            painter.setPen(QPen(border_color, border_w))
            painter.drawRoundedRect(rect, 4.0, 4.0)
        else:
            bg = QColor(t["surface"])
            painter.setBrush(bg)
            border_color = QColor(t["borderStrong"] if self._active else t["border"])
            painter.setPen(QPen(border_color, 1.0, Qt.PenStyle.DashLine))
            painter.drawRoundedRect(rect, 4.0, 4.0)
            if not self._active:
                slash_pen = QPen(QColor(t["textMuted"]), 1.0)
                painter.setPen(slash_pen)
                painter.drawLine(QPointF(rect.left() + 3.0, rect.bottom() - 3.0),
                                 QPointF(rect.right() - 3.0, rect.top() + 3.0))
        painter.end()


def _qimage_from_bgr(bgr8: np.ndarray, copy: bool = True) -> QImage:
    arr = np.ascontiguousarray(bgr8)
    if arr.ndim == 2:
        h, w = arr.shape
        image = QImage(arr.data, w, h, w, QImage.Format.Format_Grayscale8)
    else:
        h, w = arr.shape[:2]
        image = QImage(arr.data, w, h, 3 * w, QImage.Format.Format_BGR888)
    return image.copy() if copy else image


class _FilmstripPreviewWorker(QThread):
    def __init__(self, requests, metadata, edge, dpr):
        super().__init__()
        configure_native_worker_stack(self)
        self.requests = requests
        self.metadata = metadata
        self.edge = edge
        self.dpr = dpr
        self.images = {}

    def run(self):
        for row, image in self.requests:
            if self.isInterruptionRequested():
                return
            try:
                preview = retouch_filmstrip_preview(
                    image, self.metadata, self.edge, cancelled=self.isInterruptionRequested,
                )
            except InterruptedError:
                return
            except (OSError, MemoryError, cv2.error):
                preview = None
            self.images[row] = preview


class _FilmstripDelegate(QStyledItemDelegate):
    _CACHE_BYTES = 16 << 20
    _BATCH_SIZE = 32

    def __init__(self, view, document):
        super().__init__(view)
        self._view = view
        self._frames = document.frames
        self._base = document.source_previews
        self._navigation = document.source_navigation_previews
        self._metadata = document.context.linear_dng_metadata
        self._icons = OrderedDict()
        self._icon_bytes = 0
        self._dpr = 1.0
        self._wanted = set()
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
            self._dpr = dpr
            self._icons.clear()
            self._icon_bytes = 0
        row = index.row()
        edge = min(PREVIEW_EDGE, ceil(_FILMSTRIP_SIZE_MAX * dpr))
        needs_detail = view.iconSize().width() * dpr > _STRIP_EDGE
        if row not in self._icons:
            navigation = self._navigation[row]
            if needs_detail and navigation is not None and max(navigation.shape[:2]) >= edge:
                self._store(row, thumbnail_bgr(navigation, edge), dpr, True)
            else:
                self._store(row, self._base[row], 1.0, False)
        icon, _, complete = self._icons[row]
        self._icons.move_to_end(row)
        if needs_detail and not complete and len(self._wanted) < self._BATCH_SIZE:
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
        if not rows or not view.isVisible() or view.iconSize().width() * self._dpr <= _STRIP_EDGE:
            return
        edge = min(PREVIEW_EDGE, ceil(_FILMSTRIP_SIZE_MAX * self._dpr))
        worker = _FilmstripPreviewWorker(tuple((row, self._frames[row].image) for row in rows),
                                         self._metadata, edge, self._dpr)
        self._worker = worker
        _FILMSTRIP_WORKERS.add(worker)
        worker.finished.connect(self._load_finished)
        worker.finished.connect(lambda w=worker: _FILMSTRIP_WORKERS.discard(w))
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def _load_finished(self):
        worker = self.sender()
        if worker is not self._worker:
            return
        self._worker = None
        if worker.dpr == self._dpr:
            for row, image in worker.images.items():
                if image is None:
                    self._store(row, self._base[row], 1.0, True)
                else:
                    self._store(row, image, worker.dpr, True)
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
            if not self.isEnabled():
                fg = QColor(colors["textFaint"])
            elif self.isChecked():
                fg = QColor(colors["accentSoftText"])
            else:
                fg = QColor(colors["text"])
            p.setPen(QPen(fg, 1.65, Qt.PenStyle.SolidLine,
                          Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            p.setBrush(Qt.BrushStyle.NoBrush)
            r = QRectF(self.rect()).adjusted(8.0, 8.0, -8.0, -8.0)
            cx, cy = r.center().x(), r.center().y()
            w, h = r.width(), r.height()
            k = self._kind
            if k in ("undo", "redo"):
                d = -1.0 if k == "undo" else 1.0
                tip = QPointF(cx + d * w * 0.40, cy - h * 0.14)
                tail = QPointF(cx - d * w * 0.28, cy + h * 0.34)
                arc = QPainterPath()
                arc.moveTo(tip)
                arc.cubicTo(
                    QPointF(cx - d * w * 0.10, cy - h * 0.42),
                    QPointF(cx - d * w * 0.42, cy - h * 0.05),
                    tail,
                )
                p.drawPath(arc)
                p.drawLine(tip, QPointF(tip.x() - d * 4.2, tip.y() - 1.5))
                p.drawLine(tip, QPointF(tip.x() - d * 1.4, tip.y() + 4.0))
            elif k == "save_checkpoint":
                box = QRectF(r.left() + 1.0, r.top() + 1.0, w - 2.0, h - 2.0)
                p.drawRoundedRect(box, 2.5, 2.5)
                p.drawRect(QRectF(box.left() + 3.0, box.top(), w * 0.42, h * 0.34))
                p.drawLine(QPointF(cx, cy + 0.5), QPointF(cx, box.bottom() - 2.5))
                p.drawLine(QPointF(cx - 3.0, box.bottom() - 5.2), QPointF(cx, box.bottom() - 2.2))
                p.drawLine(QPointF(cx + 3.0, box.bottom() - 5.2), QPointF(cx, box.bottom() - 2.2))
            elif k == "load_checkpoint":
                folder = QPainterPath()
                folder.moveTo(r.left() + 1.0, r.top() + h * 0.24)
                folder.lineTo(r.left() + w * 0.38, r.top() + h * 0.24)
                folder.lineTo(r.left() + w * 0.50, r.top() + h * 0.36)
                folder.lineTo(r.right() - 1.0, r.top() + h * 0.36)
                folder.lineTo(r.right() - 1.0, r.bottom() - 1.5)
                folder.lineTo(r.left() + 1.0, r.bottom() - 1.5)
                folder.closeSubpath()
                p.drawPath(folder)
                p.drawLine(QPointF(cx, r.top() + 1.5), QPointF(cx, cy + 3.5))
                p.drawLine(QPointF(cx - 2.8, r.top() + 4.3), QPointF(cx, r.top() + 1.5))
                p.drawLine(QPointF(cx + 2.8, r.top() + 4.3), QPointF(cx, r.top() + 1.5))
            elif k == "before":
                box = QRectF(r.left() + 1.0, r.top() + 1.5, w - 2.0, h - 3.0)
                p.drawRoundedRect(box, 2.5, 2.5)
                p.drawLine(QPointF(cx, box.top()), QPointF(cx, box.bottom()))
                p.setBrush(QColor(fg.red(), fg.green(), fg.blue(), 65))
                p.setPen(Qt.PenStyle.NoPen)
                p.drawRect(QRectF(box.left() + 1.5, box.top() + 1.5, box.width() * 0.5 - 2.0, box.height() - 3.0))
            elif k == "locate_frame":
                ring = QRectF(cx - w * 0.30, cy - h * 0.30, w * 0.60, h * 0.60)
                p.drawEllipse(ring)
                p.drawLine(QPointF(cx, r.top()), QPointF(cx, ring.top() + 1.5))
                p.drawLine(QPointF(cx, ring.bottom() - 1.5), QPointF(cx, r.bottom()))
                p.drawLine(QPointF(r.left(), cy), QPointF(ring.left() + 1.5, cy))
                p.drawLine(QPointF(ring.right() - 1.5, cy), QPointF(r.right(), cy))
                p.setBrush(fg)
                p.drawEllipse(QPointF(cx, cy), 1.6, 1.6)
            elif k == "shortcuts":
                kb = QRectF(r.left() + 0.5, cy - h * 0.34, w - 1.0, h * 0.68)
                p.drawRoundedRect(kb, 2.5, 2.5)
                for kx in (kb.left() + 3.2, cx - 1.2, kb.right() - 5.2):
                    p.drawLine(QPointF(kx, kb.top() + 3.4), QPointF(kx + 2.0, kb.top() + 3.4))
                p.drawLine(QPointF(kb.left() + 3.5, kb.bottom() - 3.4),
                           QPointF(kb.right() - 3.5, kb.bottom() - 3.4))
            elif k == "source":
                # Paint brush stroke representing source painting
                p.drawLine(QPointF(r.left() + 2.0, r.bottom() - 2.0),
                           QPointF(r.right() - 2.5, r.top() + 2.5))
                tip = QPainterPath()
                tip.moveTo(r.left() + 1.0, r.bottom() - 0.5)
                tip.lineTo(r.left() + 2.0, r.bottom() - 5.2)
                tip.lineTo(r.left() + 5.6, r.bottom() - 1.8)
                tip.closeSubpath()
                p.setBrush(fg)
                p.drawPath(tip)
            elif k == "restore":
                # Eraser parallelogram
                body = QPolygonF([
                    QPointF(r.left() + 4.5, r.top() + 2.0),
                    QPointF(r.right() - 1.5, r.top() + 2.0),
                    QPointF(r.right() - 4.5, r.bottom() - 2.0),
                    QPointF(r.left() + 1.5, r.bottom() - 2.0),
                ])
                p.drawPolygon(body)
                p.drawLine(QPointF(r.left() + 3.0, cy + 1.0), QPointF(r.right() - 3.0, cy + 1.0))
            elif k == "exposure":
                core = QRectF(cx - w * 0.22, cy - h * 0.22, w * 0.44, h * 0.44)
                p.drawEllipse(core)
                for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0),
                               (-0.7, -0.7), (0.7, -0.7), (-0.7, 0.7), (0.7, 0.7)):
                    p.drawLine(
                        QPointF(cx + dx * w * 0.34, cy + dy * h * 0.34),
                        QPointF(cx + dx * w * 0.47, cy + dy * h * 0.47),
                    )
            elif k == "clone":
                # Twin overlapping circles representing source + stamped destination
                p.drawEllipse(QRectF(r.left() + 1.0, r.top() + 1.5, w * 0.54, h * 0.54))
                p.drawEllipse(QRectF(r.right() - w * 0.54 - 1.0, r.bottom() - h * 0.54 - 1.5,
                                     w * 0.54, h * 0.54))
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
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        row.addWidget(self.slider, 1)
        row.addWidget(self.spin)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(1)
        if header_widget is not None:
            hdr = QHBoxLayout()
            hdr.setContentsMargins(0, 0, 0, 0)
            hdr.setSpacing(6)
            hdr.addWidget(self._label, 1)
            hdr.addWidget(header_widget, 0, Qt.AlignmentFlag.AlignVCenter)
            layout.addLayout(hdr)
        else:
            layout.addWidget(self._label)
        layout.addLayout(row)
        self.setValue(value)
        self.slider.valueChanged.connect(self._from_slider)
        self.spin.valueChanged.connect(self._from_spin)

    def value(self) -> int:
        return int(self.spin.value())

    def setValue(self, value: int) -> None:
        self._sync = True
        self.slider.setValue(int(value))
        self.spin.setValue(int(value))
        self._sync = False

    def set_label(self, text: str) -> None:
        self._label.setText(text)

    def _from_slider(self, value: int) -> None:
        if self._sync:
            return
        self._sync = True
        self.spin.setValue(value)
        self._sync = False
        self.valueChanged.emit(int(value))

    def _from_spin(self, value: int) -> None:
        if self._sync:
            return
        self._sync = True
        self.slider.setValue(value)
        self._sync = False
        self.valueChanged.emit(int(value))


class _SharpnessWorker(QThread):
    """Compute one shared-scale detail map for every source frame."""

    ready = pyqtSignal(int, object)
    progress = pyqtSignal(int, int, int)
    failed = pyqtSignal(int, str)

    def __init__(
        self,
        frames,
        request_id: int,
        preview_side: int = 768,
        *,
        navigation_previews=None,
        linear_dng_metadata=None,
    ):
        super().__init__()
        configure_native_worker_stack(self)
        self.frames = list(frames)
        self.request_id = int(request_id)
        self.preview_side = int(preview_side)
        self.navigation_previews = (
            list(navigation_previews) if navigation_previews is not None else None
        )
        self.linear_dng_metadata = linear_dng_metadata

    def _bounded_frame_display(self, index: int, frame):
        from core.aligned_previews import registered_preview
        from core.source_frames import ProcessedFrame, SourceFrame, resolve_frame

        if (
            self.navigation_previews is not None
            and 0 <= index < len(self.navigation_previews)
        ):
            cached = self.navigation_previews[index]
            if isinstance(cached, np.ndarray) and cached.size > 0:
                sh, sw = frame.image.shape[:2] if hasattr(frame.image, "shape") else (0, 0)
                target_min = min(self.preview_side, max(sh, sw, 1)) if (sh and sw) else self.preview_side
                if max(cached.shape[:2]) >= min(target_min, 256):
                    return cached

        raw = frame.image
        if isinstance(raw, (ProcessedFrame, SourceFrame)):
            preview = None
            try:
                preview = registered_preview(
                    raw,
                    should_cancel=self.isInterruptionRequested,
                    captured_only=False,
                    edge=self.preview_side,
                )
            except (OSError, ValueError):
                preview = registered_preview(
                    raw,
                    should_cancel=self.isInterruptionRequested,
                    captured_only=True,
                    edge=self.preview_side,
                )
            if preview is None:
                from core.aligned_previews import can_preview
                from core.render_context import _SourceRegion, _sample_source_region
                from core.source_frames import _decode_raw_preview

                if can_preview(raw):
                    root = raw
                    while isinstance(root, ProcessedFrame):
                        root = root.source
                    regions = []
                    while isinstance(root, _SourceRegion):
                        regions.append(root)
                        root = root.source
                    if isinstance(root, SourceFrame):
                        pixels = _decode_raw_preview(
                            root, self.isInterruptionRequested, develop=False
                        )
                        if pixels is not None:
                            is_display = root.linear_metadata is None
                            for region in reversed(regions):
                                if self.isInterruptionRequested():
                                    return None
                                pixels = _sample_source_region(
                                    pixels, region.source.shape, *region.region
                                )
                            preview = registered_preview(
                                raw,
                                should_cancel=self.isInterruptionRequested,
                                captured_only=True,
                                edge=self.preview_side,
                                source_capture=(pixels, is_display),
                            )
            if preview is not None:
                pixels, is_display = preview
                if pixels is not None and pixels.size > 0:
                    if not is_display and self.linear_dng_metadata is not None:
                        from utils.linear_dng import develop_linear
                        pixels = develop_linear(pixels, self.linear_dng_metadata)
                    return to_display_uint8(pixels)

        image = (
            resolve_frame(raw, should_cancel=self.isInterruptionRequested)
            if isinstance(raw, ProcessedFrame)
            else display_image(raw)
        )
        if image is None or image.size == 0:
            return None
        return to_display_uint8(image)

    def run(self) -> None:
        try:
            detail = {}
            total = len(self.frames)
            for index, frame in enumerate(self.frames):
                if self.isInterruptionRequested():
                    return
                image = self._bounded_frame_display(index, frame)
                if image is None or image.size == 0:
                    self.progress.emit(self.request_id, index + 1, total)
                    continue
                h, w = image.shape[:2]
                scale = min(1.0, self.preview_side / float(max(h, w, 1)))
                if scale < 1.0:
                    image = cv2.resize(
                        image, (max(1, int(round(w * scale))),
                                max(1, int(round(h * scale)))),
                        interpolation=cv2.INTER_AREA)
                display = to_display_uint8(image)
                if display.ndim == 2:
                    display = cv2.cvtColor(display, cv2.COLOR_GRAY2BGR)
                gray = cv2.cvtColor(display, cv2.COLOR_BGR2GRAY)
                lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
                energy = cv2.GaussianBlur(
                    np.abs(lap), (0, 0), max(1.0, display.shape[1] / 300.0))
                detail[index] = energy
                self.progress.emit(self.request_id, index + 1, total)
            if not detail:
                self.ready.emit(self.request_id, {})
                return
            peak = max(float(np.percentile(m, 99.5))
                       for m in detail.values())
            peak = max(1e-6, peak)
            maps = {}
            for index, energy in detail.items():
                if self.isInterruptionRequested():
                    return
                norm = np.clip(energy / peak, 0.0, 1.0)
                maps[index] = cv2.applyColorMap(
                    (norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
            self.ready.emit(self.request_id, maps)
        except Exception as exc:
            self.failed.emit(self.request_id, str(exc))


class _DepthMapWorker(QThread):
    """Compute a compact per-pixel contributing source frame index map."""

    ready = pyqtSignal(int, object, object, object)
    failed = pyqtSignal(int, str)

    def __init__(self, doc, request_id: int, max_side: int = 512):
        super().__init__()
        configure_native_worker_stack(self)
        self.doc = doc
        self.request_id = int(request_id)
        self.max_side = int(max_side)

    def run(self) -> None:
        try:
            idx_map, origin, valid_mask = self.doc.source_index_map(
                max_side=self.max_side, cancelled=self.isInterruptionRequested)
            if self.isInterruptionRequested():
                return
            self.ready.emit(self.request_id, idx_map, origin, valid_mask)
        except Exception as exc:
            if not self.isInterruptionRequested():
                self.failed.emit(self.request_id, str(exc))


class _ToneWorker(QThread):
    def __init__(self, doc, exposure, contrast, **adjustments):
        super().__init__()
        self.doc = doc
        self.exposure = exposure
        self.contrast = contrast
        self.adjustments = adjustments
        self.status = ""
        self.error = ""

    def run(self):
        try:
            self.status = self.doc.adjust_tones(
                self.exposure, self.contrast, self.isInterruptionRequested, **self.adjustments)
        except Exception as exc:
            self.error = str(exc)


_CHECKPOINT_SAVE_KEY = "Ctrl+Shift+K"
_CHECKPOINT_LOAD_KEY = "Ctrl+Shift+L"


class _CheckpointWorker(QThread):
    def __init__(self, doc, operation, path=None, *, approved=None):
        super().__init__()
        self.doc = doc
        self.operation = operation
        self.path = path
        self.approved = approved
        self.result = None
        self.error = None
        self.cancelled = False

    def run(self):
        try:
            if self.operation == "summary":
                from utils.retouch_checkpoint import checkpoint_summary
                self.result = checkpoint_summary(self.doc, self.path, self.isInterruptionRequested)
                self.cancelled = self.isInterruptionRequested()
                return
            if not self.doc.checkpoint_ready:
                self.doc.initialize_checkpoint(self.isInterruptionRequested)
            if self.operation == "save":
                self.doc.save_checkpoint(self.path, self.isInterruptionRequested)
            else:
                self.doc.load_checkpoint(self.path, self.isInterruptionRequested, approved=self.approved)
            self.result = True
        except Exception as exc:
            self.error = exc
            self.cancelled = self.isInterruptionRequested()


class _RetouchProgressDialog(QDialog):
    """Keep the parent alive until retouch I/O finishes or cancels."""
    def __init__(self, title, message, worker, parent):
        super().__init__(parent)
        self.setWindowTitle(title)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(message))
        self.cancel_button = QPushButton(trans.t("btn_cancel"))
        self.cancel_button.clicked.connect(self.reject)
        layout.addWidget(self.cancel_button)
        self.worker = worker
        self.worker.finished.connect(self.accept)

    def start(self):
        self.worker.start()
        self.exec()

    def reject(self):
        if self.worker.isRunning():
            self.worker.requestInterruption()
            self.cancel_button.setEnabled(False)
            self.cancel_button.setText(trans.t("compare_stopping"))
        else:
            super().reject()

    def closeEvent(self, event):
        if self.worker.isRunning():
            self.reject()
            event.ignore()
        else:
            super().closeEvent(event)


class _CheckpointDialog(_RetouchProgressDialog):
    def __init__(self, doc, path, parent, operation="load", *, approved=None):
        title = "save" if operation == "save" else "load"
        message = {"save": "saving", "load": "loading", "summary": "reading"}[operation]
        super().__init__(trans.t("retouch_checkpoint_" + title),
                         trans.t("retouch_checkpoint_" + message),
                         _CheckpointWorker(doc, operation, path, approved=approved), parent)


class _RetouchProjectWorker(QThread):
    def __init__(self, action):
        super().__init__()
        self.action = action
        self.result = None
        self.error = None
        self.cancelled = False

    def run(self):
        try:
            self.result = self.action(cancelled=self.isInterruptionRequested)
        except Exception as exc:
            self.cancelled = self.isInterruptionRequested()
            if not self.cancelled:
                self.error = str(exc) or type(exc).__name__
        finally:
            self.action = None


def _load_project_workspace(path, state, *, cancelled):
    from utils.retouch_project import load_retouch_project
    from core.frame_storage import frame_region
    from core.resource_policy import require_memory

    document, context, label = load_retouch_project(path, state, cancelled=cancelled)
    # The initial Before and result views are the only full display buffers
    # the workspace needs. In particular, avoid camera RAW development on Qt.
    require_memory(document.width * document.height * 6)
    displays = []
    for image in (document.base, document.working):
        if cancelled():
            raise InterruptedError("Retouch project loading cancelled")
        if context.linear_dng_metadata is None and image.dtype == np.uint8 and image.ndim == 3:
            display = image
        else:
            with frame_region(image) as pixels:
                display = _display_retouch_image(pixels, context.linear_dng_metadata, cancelled)
                if display.ndim == 2:
                    display = cv2.cvtColor(display, cv2.COLOR_GRAY2BGR)
        displays.append(display)
    if cancelled():
        raise InterruptedError("Retouch project loading cancelled")
    return document, context, label, displays


class RetouchProjectLoadDialog(_RetouchProgressDialog):
    def __init__(self, path, state, parent):
        self.cancel_requested = False
        worker = _RetouchProjectWorker(partial(_load_project_workspace, path, state))
        super().__init__(trans.t("retouch_project_open"), trans.t("retouch_project_loading"),
                         worker, parent)

    def reject(self):
        self.cancel_requested = True
        super().reject()


class _ToneDialog(QDialog):
    """Preview a sampled current result, then commit one history entry."""

    def __init__(self, doc, parent=None):
        super().__init__(parent)
        self.doc = doc
        self.worker = None
        self.setWindowTitle(trans.t("retouch_tones_title"))
        self.setModal(True)
        stride = max(1, int(np.ceil(max(doc.height, doc.width) / 1280)))
        self.sample = np.array(doc.working[::stride, ::stride], copy=True, order="C")
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(40)
        self._preview_timer.timeout.connect(self._refresh_preview)

        layout = QVBoxLayout(self)
        columns = QSplitter(Qt.Orientation.Horizontal)
        columns.setChildrenCollapsible(False)
        settings = QWidget()
        settings_layout = QVBoxLayout(settings)
        settings_layout.setContentsMargins(0, 0, 4, 0)
        settings_header = QHBoxLayout()
        settings_title = QLabel(trans.t("retouch_tones_title"))
        font = settings_title.font()
        font.setBold(True)
        settings_title.setFont(font)
        settings_header.addWidget(settings_title, 1)
        self.reset_button = QPushButton(trans.t("btn_reset"))
        self.reset_button.setAutoDefault(False)
        self.reset_button.clicked.connect(self._reset_adjustments)
        settings_header.addWidget(self.reset_button)
        settings_layout.addLayout(settings_header)

        self.controls = QScrollArea()
        self.controls.setWidgetResizable(True)
        self.controls.setFrameShape(QFrame.Shape.NoFrame)
        page = QWidget()
        rows = QVBoxLayout(page)
        rows.setContentsMargins(0, 0, 8, 0)
        self.exposure = _NumberRow(trans.t("retouch_exposure_amount"), -200, 200, 0)
        self.contrast = _NumberRow(trans.t("retouch_tones_contrast"), -100, 100, 0)
        self.highlights = _NumberRow(trans.t("retouch_tones_highlights"), -100, 100, 0)
        self.shadows = _NumberRow(trans.t("retouch_tones_shadows"), -100, 100, 0)
        self.saturation = _NumberRow(trans.t("retouch_tones_saturation"), -100, 100, 0)
        self.temperature = _NumberRow(trans.t("retouch_tones_temperature"), -100, 100, 0)
        self.tone_rows = (self.exposure, self.contrast, self.highlights, self.shadows,
                          self.saturation, self.temperature)
        for row in self.tone_rows:
            row.valueChanged.connect(self._schedule_preview)
            rows.addWidget(row)
        rows.addStretch(1)
        self.controls.setWidget(page)
        settings_layout.addWidget(self.controls, 1)
        settings.setMinimumWidth(250)
        settings.setMaximumWidth(400)
        columns.addWidget(settings)

        preview_panel = QWidget()
        preview_layout = QVBoxLayout(preview_panel)
        preview_layout.setContentsMargins(4, 0, 0, 0)
        header = QHBoxLayout()
        preview_title = QLabel(trans.t("retouch_tones_preview"))
        font = preview_title.font()
        font.setBold(True)
        preview_title.setFont(font)
        header.addWidget(preview_title, 1)
        self.compare_box = QCheckBox(trans.t("retouch_tones_wipe"))
        self.compare_box.setToolTip(trans.t("wipe_hint"))
        header.addWidget(self.compare_box)
        preview_layout.addLayout(header)
        self.preview = WipeCompareWidget()
        self.preview.setMinimumSize(260, 220)
        self.preview.setToolTip(trans.t("wipe_hint"))
        self.preview.set_comparison_enabled(False)
        self.compare_box.toggled.connect(self.preview.set_comparison_enabled)
        preview_layout.addWidget(self.preview, 1)
        columns.addWidget(preview_panel)
        columns.setStretchFactor(0, 0)
        columns.setStretchFactor(1, 1)
        columns.setSizes([300, 780])
        layout.addWidget(columns, 1)

        buttons = QHBoxLayout()
        self.apply_button = QPushButton(trans.t("btn_ok"))
        self.apply_button.setObjectName("primaryButton")
        self.apply_button.setAutoDefault(False)
        self.apply_button.clicked.connect(self._apply)
        self.cancel_button = QPushButton(trans.t("btn_cancel"))
        self.cancel_button.setAutoDefault(False)
        self.cancel_button.clicked.connect(self.reject)
        buttons.addStretch(1)
        buttons.addWidget(self.apply_button)
        buttons.addWidget(self.cancel_button)
        layout.addLayout(buttons)
        from utils.ui_utils import size_dialog_to_content
        size_dialog_to_content(self, self.controls, preferred_width=1080)
        screen = self.screen() or QApplication.primaryScreen()
        if screen is not None:
            frame = self.style().pixelMetric(QStyle.PixelMetric.PM_DefaultFrameWidth, None, self)
            title = self.style().pixelMetric(QStyle.PixelMetric.PM_TitleBarHeight, None, self)
            max_height = max(1, screen.availableGeometry().height() - title - 2 * frame)
            self.resize(self.width(), min(max_height, max(self.height(), 680)))
        self._before_pixmap = self._make_preview(self.sample)
        self._refresh_preview()

    def _make_preview(self, image):
        metadata = getattr(getattr(self.parent(), "record", None), "context", None)
        metadata = getattr(metadata, "linear_dng_metadata", None)
        if metadata is not None:
            from utils.linear_dng import develop_linear
            image = develop_linear(image, metadata)
        display = to_display_uint8(image)
        if display.ndim == 3 and display.shape[2] == 4:
            display = display[..., :3]
        return QPixmap.fromImage(_qimage_from_bgr(display))

    def _schedule_preview(self, *_args):
        if not self._preview_timer.isActive():
            self._preview_timer.start()

    def _refresh_preview(self):
        exposure = self.exposure.value() / 100.0
        contrast = self.contrast.value() / 100.0
        adjustments = self._adjustments()
        if any((exposure, contrast, *adjustments.values())):
            image = adjust_tones(self.sample, exposure, contrast, **adjustments)
            after = self._make_preview(image)
        else:
            after = self._before_pixmap
        self.preview.set_images(self._before_pixmap, after,
                                trans.t("retouch_tones_before"),
                                trans.t("retouch_tones_after"))

    def _reset_adjustments(self):
        self._preview_timer.stop()
        for row in self.tone_rows:
            row.setValue(0)
        self._refresh_preview()

    def _adjustments(self):
        return {name: getattr(self, name).value() / 100.0 for name in
                ("highlights", "shadows", "saturation", "temperature")}

    def _apply(self):
        if self.worker is not None:
            return
        if not any(row.value() for row in self.tone_rows):
            self.accept()
            return
        if self.doc.working.nbytes > self.doc.history.max_bytes:
            QMessageBox.warning(self, trans.t("msg_warning"),
                                trans.t("retouch_tones_oversize"))
            return
        self._preview_timer.stop()
        for row in self.tone_rows:
            row.setEnabled(False)
        self.compare_box.setEnabled(False)
        self.reset_button.setEnabled(False)
        self.apply_button.setEnabled(False)
        self.worker = _ToneWorker(self.doc, self.exposure.value() / 100.0,
                                  self.contrast.value() / 100.0, **self._adjustments())
        self.worker.finished.connect(self._finished)
        self.worker.start()

    def _finished(self):
        worker = self.worker
        self.worker = None
        worker.deleteLater()
        if worker.error:
            QMessageBox.critical(self, trans.t("msg_error"), worker.error)
            for row in self.tone_rows:
                row.setEnabled(True)
            self.compare_box.setEnabled(True)
            self.reset_button.setEnabled(True)
            self.apply_button.setEnabled(True)
            self.cancel_button.setEnabled(True)
            self.cancel_button.setText(trans.t("btn_cancel"))
            self._schedule_preview()
        elif worker.status in ("committed", "empty"):
            self.accept()
        elif worker.status == "record_limit":
            QMessageBox.warning(self, trans.t("msg_warning"),
                                trans.t("retouch_checkpoint_record_limit"))
            super().reject()
        else:
            super().reject()

    def reject(self):
        if self.worker is not None:
            self.worker.requestInterruption()
            self.cancel_button.setEnabled(False)
            self.cancel_button.setText(trans.t("compare_stopping"))
        else:
            self._preview_timer.stop()
            super().reject()

    def closeEvent(self, event):
        if self.worker is not None:
            self.reject()
            event.ignore()
        else:
            self._preview_timer.stop()
            super().closeEvent(event)


class _AutoBackgroundWorker(QThread):
    progressed = pyqtSignal(float, str)
    resource_notice = pyqtSignal(str)

    def __init__(self, doc, preset, clean, keep_soft_parts, use_gpu, thread_count=1,
                 *, resource_preference="balanced"):
        super().__init__()
        configure_native_worker_stack(self)
        self.doc = doc
        self.preset = preset
        self.clean = clean
        self.keep_soft_parts = keep_soft_parts
        self.use_gpu = use_gpu
        self.thread_count = thread_count
        self.resource_preference = resource_preference
        self.status = ""
        self.error = ""
        self.memory_error = False

    def run(self):
        try:
            self.status = self.doc.auto_background(
                self.preset, self.clean, self.isInterruptionRequested,
                self.progressed.emit, keep_soft_parts=self.keep_soft_parts, use_gpu=self.use_gpu,
                thread_count=self.thread_count, resource_preference=self.resource_preference,
                resource_notice=self.resource_notice.emit)
        except Exception as exc:
            if self.isInterruptionRequested():
                self.status = "cancelled"
            else:
                self.memory_error = isinstance(exc, MemoryError)
                self.error = str(exc) or trans.t("retouch_auto_bg_failed")


class _AutoBackgroundDialog(QDialog):
    """Choose the background preset, then replace the background as one
    history entry (core.background_fill via RetouchDocument)."""

    _STAGES = {
        "waiting for processing": "retouch_auto_bg_waiting",
        "preparing source frames": "render_stage_prepare",
        "checking aligned frames": "retouch_auto_bg_checking",
        "analysing focus": "stack_review_working",
        "finding the subject's outline": "retouch_auto_bg_outline",
        "protecting smooth subject": "retouch_auto_bg_outline",
        "refining the outline": "retouch_auto_bg_outline",
        "matching the background frame": "retouch_auto_bg_matching",
        "rebuilding the background beside the subject": "retouch_auto_bg_matching",
        "matching the stack's shading": "retouch_auto_bg_matching",
        "mapping missing data": "retouch_auto_bg_mapping",
        "classifying unseen subject": "retouch_auto_bg_mapping",
        "cleaning edge flaws": "retouch_auto_bg_cleaning",
        "compositing": "retouch_auto_bg_applying",
        "done": "retouch_auto_bg_applying",
        "saving the retouch": "retouch_auto_bg_applying",
    }
    _RESOURCE_NOTICES = {
        'disk_focus': 'retouch_auto_bg_disk_focus',
        'cpu_focus': 'render_gpu_cpu_fallback',
        'source_on_demand': 'retouch_auto_bg_on_demand',
    }

    def __init__(self, doc, parent=None):
        super().__init__(parent)
        from utils.settings_store import get_settings
        self.doc = doc
        self.worker = None
        self.setWindowTitle(trans.t("retouch_auto_bg"))
        self.setModal(True)
        layout = QVBoxLayout(self)
        margin = SPACE["lg"]
        layout.setContentsMargins(margin, margin, margin, margin)
        layout.setSpacing(SPACE["md"])
        self.options_scroll = QScrollArea()
        self.options_scroll.setWidgetResizable(True)
        self.options_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.options_scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        options = QWidget()
        option_layout = QVBoxLayout(options)
        option_layout.setContentsMargins(0, 0, 0, 0)
        option_layout.setSpacing(SPACE["sm"])

        def section(title):
            card = QFrame()
            card.setObjectName("card")
            card.setAccessibleName(title)
            inner = QVBoxLayout(card)
            inset = SPACE["md"]
            inner.setContentsMargins(inset, inset, inset, inset)
            inner.setSpacing(SPACE["sm"])
            heading = QLabel(title)
            font = heading.font()
            font.setBold(True)
            heading.setFont(font)
            inner.addWidget(heading)
            option_layout.addWidget(card)
            return inner

        guidance = "\n\n".join(
            trans.t(key)
            for key in ("retouch_auto_bg_when", "retouch_auto_bg_suitable", "retouch_auto_bg_manual")
        )
        self.setToolTip(guidance)
        register_help_target(self, "retouch_overlays")

        source_layout = section(trans.t("retouch_auto_bg_source"))
        edge_layout = section(trans.t("retouch_auto_bg_edges"))
        settings = get_settings()
        self.rb_auto = QRadioButton(trans.t("retouch_auto_bg_auto_short"))
        self.rb_soft = QRadioButton(trans.t("retouch_auto_bg_soft"))
        self.rb_sharp = QRadioButton(trans.t("retouch_auto_bg_sharp"))
        group = QButtonGroup(self)
        for button, control in ((self.rb_auto, "auto_background_auto"),
                                (self.rb_soft, "auto_background_soft"),
                                (self.rb_sharp, "auto_background_sharp")):
            button.setProperty("controlId", control)
            group.addButton(button)
            hint = trans.t("retouch_auto_bg_hint")
            if button is self.rb_auto:
                hint = trans.t("retouch_auto_bg_auto") + "\n\n" + hint
            button.setToolTip(hint)
            source_layout.addWidget(button)
        mode = str(settings.value("retouch/auto_bg_mode", "auto"))
        {"soft": self.rb_soft, "sharp": self.rb_sharp}.get(mode, self.rb_auto).setChecked(True)
        self.chk_clean = QCheckBox(trans.t("retouch_auto_bg_clean"))
        self.chk_clean.setProperty("controlId", "auto_background_clean")
        self.chk_clean.setToolTip(trans.t("retouch_auto_bg_clean_hint"))
        self.chk_clean.setChecked(str(settings.value("retouch/auto_bg_clean", "true")).lower()
                                  not in ("false", "0"))
        edge_layout.addWidget(self.chk_clean)
        self.chk_soft_parts = QCheckBox(trans.t("retouch_auto_bg_soft_parts"))
        self.chk_soft_parts.setProperty("controlId", "auto_background_keep_soft")
        self.chk_soft_parts.setToolTip(trans.t("retouch_auto_bg_soft_parts_hint"))
        self.chk_soft_parts.setChecked(str(settings.value("retouch/auto_bg_soft_parts", "false")).lower()
                                       in ("true", "1"))
        edge_layout.addWidget(self.chk_soft_parts)
        option_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.options_scroll.setWidget(options)
        layout.addWidget(self.options_scroll, 1)
        self.progress_box = QFrame()
        self.progress_box.setObjectName("card")
        working = QVBoxLayout(self.progress_box)
        working.setContentsMargins(margin, margin, margin, margin)
        working.setSpacing(SPACE["sm"])
        progress_heading = QHBoxLayout()
        self.stage_label = QLabel()
        self.stage_label.setWordWrap(True)
        stage_font = self.stage_label.font()
        stage_font.setBold(True)
        self.stage_label.setFont(stage_font)
        progress_heading.addWidget(self.stage_label, 1)
        self.lbl_progress = QLabel()
        self.lbl_progress.setMinimumWidth(self.lbl_progress.fontMetrics().horizontalAdvance("100%") + SPACE["xs"])
        self.lbl_progress.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        progress_heading.addWidget(self.lbl_progress)
        working.addLayout(progress_heading)
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(SPACE["sm"])
        working.addWidget(self.progress)
        self.selection_label = QLabel()
        self.selection_label.setWordWrap(True)
        working.addWidget(self.selection_label)
        self.resource_notice_label = QLabel()
        self.resource_notice_label.setObjectName('mutedLabel')
        self.resource_notice_label.setWordWrap(True)
        self.resource_notice_label.hide()
        working.addWidget(self.resource_notice_label)
        self.progress_box.hide()
        # The dialog keeps the options height while working; stay compact at the top.
        layout.addWidget(self.progress_box, 0, Qt.AlignmentFlag.AlignTop)
        buttons = QHBoxLayout()
        self.run_button = QPushButton(trans.t("retouch_auto_bg_run"))
        self.run_button.setProperty("controlId", "auto_background_run")
        self.run_button.setObjectName("primaryButton")
        self.run_button.setDefault(True)
        hint = trans.t("retouch_auto_bg_hint")
        if getattr(doc, "stacked_image", None) is not None:
            hint += "\n" + trans.t("retouch_auto_bg_from_stacked")
        self.run_button.setToolTip(hint)
        self.run_button.clicked.connect(self._run)
        self.cancel_button = QPushButton(trans.t("dialog_close"))
        self.cancel_button.setAutoDefault(False)
        self.cancel_button.setProperty("controlId", "auto_background_cancel")
        self.cancel_button.clicked.connect(self.reject)
        buttons.addStretch(1)
        buttons.addWidget(self.cancel_button)
        buttons.addWidget(self.run_button)
        layout.addLayout(buttons)
        self.status = ""
        self.preset = ""
        self._fit_options()
        group.checkedButton().setFocus()

    def _fit_options(self):
        from utils.ui_utils import size_dialog_to_content
        size_dialog_to_content(self, self.options_scroll, preferred_width=500)

    def _run(self):
        if self.worker is not None:
            return
        from utils.settings_store import get_settings
        preset = ("sharp" if self.rb_sharp.isChecked()
                  else "soft" if self.rb_soft.isChecked() else "auto")
        clean = self.chk_clean.isChecked()
        settings = get_settings()
        settings.setValue("retouch/auto_bg_mode", preset)
        settings.setValue("retouch/auto_bg_clean", "true" if clean else "false")
        soft_parts = self.chk_soft_parts.isChecked()
        settings.setValue("retouch/auto_bg_soft_parts", "true" if soft_parts else "false")
        self.preset = preset
        selected = [self.rb_auto.group().checkedButton().text()]
        selected.extend(box.text() for box in (self.chk_clean, self.chk_soft_parts)
                        if box.isChecked())
        self.selection_label.setText(" · ".join(selected))
        self.resource_notice_label.clear()
        self.resource_notice_label.hide()
        self.options_scroll.hide()
        self.run_button.hide()
        self.progress_box.show()
        self.cancel_button.setText(trans.t("btn_cancel"))
        self.cancel_button.setFocus()
        self._show_progress(0.0, "preparing source frames")
        # Keep the window size. Shrinking it here raced the worker's first
        # seconds: a compositor that keeps a floating window's size (Hyprland)
        # showed stale frames of both layouts while the starved GUI thread caught up.
        window = getattr(self.parentWidget(), "window_main", None)
        use_gpu = (window.use_gpu if hasattr(window, "use_gpu")
                   else settings.value("rendering/use_gpu", True, type=bool))
        raw_threads = (window.thread_count if hasattr(window, "thread_count")
                       else settings.value("rendering/thread_count", 0, type=int))
        thread_count = max(0, int(raw_threads or 0))
        resource_preference = (window.resource_preference if hasattr(window, "resource_preference")
                               else settings.value("rendering/resource_preference", "balanced", type=str))
        self.worker = _AutoBackgroundWorker(self.doc, preset, clean, soft_parts, use_gpu, thread_count,
                                            resource_preference=resource_preference)
        self.worker.progressed.connect(self._show_progress)
        self.worker.resource_notice.connect(self._show_resource_notice)
        self.worker.finished.connect(self._finished)
        self.worker.start()

    def _show_resource_notice(self, reason):
        if not self.cancel_button.isEnabled():
            return
        message = trans.t(self._RESOURCE_NOTICES[reason])
        previous = self.resource_notice_label.text()
        self.resource_notice_label.setText(f"{previous}\n{message}" if previous else message)
        self.resource_notice_label.show()

    def _show_progress(self, fraction, message):
        # Ignore progress already queued when Cancel or the title-bar close was pressed.
        if not self.cancel_button.isEnabled():
            return
        stage = trans.t(self._STAGES.get(message, "retouch_auto_bg_applying"))
        self.stage_label.setText(stage)
        self.progress.setAccessibleName(stage)
        if fraction <= 0 or message == "waiting for processing":
            from ui.progress import show_waiting
            show_waiting(self.progress)
            self.lbl_progress.clear()
        else:
            self.progress.setRange(0, 1000)
            self.progress.setValue(round(fraction * 1000))
            self.lbl_progress.setText(f"{int(fraction * 100)}%" if fraction >= 0.01 else "<1%")

    def _finished(self):
        worker = self.worker
        self.worker = None
        self.status = worker.status
        worker.deleteLater()
        if worker.error:
            self.progress_box.hide()
            self.options_scroll.show()
            self.run_button.setText(trans.t("btn_retry"))
            self.run_button.show()
            self.cancel_button.setEnabled(True)
            self.cancel_button.setText(trans.t("dialog_close"))
            self.run_button.setFocus()
            failure = trans.t("retouch_auto_bg_failed")
            detail = failure if worker.error == failure else f"{failure}\n\n{worker.error}"
            if worker.memory_error:
                detail += f"\n\n{trans.t('retouch_auto_bg_memory_help')}"
            QMessageBox.critical(self, trans.t("msg_error"), detail)
        elif worker.status in ("committed", "empty"):
            self.accept()
        elif worker.status in ("unsupported", "oversize", "record_limit"):
            key = {"unsupported": "retouch_auto_bg_unsupported",
                   "oversize": "retouch_auto_bg_oversize",
                   "record_limit": "retouch_checkpoint_record_limit"}[worker.status]
            QMessageBox.warning(self, trans.t("msg_warning"), trans.t(key))
            super().reject()
        else:
            super().reject()

    def reject(self):
        if self.worker is not None:
            self.worker.requestInterruption()
            self.stage_label.setText(trans.t("depth_cancelling"))
            self.progress.setAccessibleName(self.stage_label.text())
            self.lbl_progress.clear()
            self.cancel_button.setEnabled(False)
        else:
            super().reject()

    def closeEvent(self, event):
        if self.worker is not None:
            self.reject()
            event.ignore()
        else:
            super().closeEvent(event)


class _RetouchCanvas(QWidget):
    """One synchronized image canvas with a brush cursor."""

    def __init__(self, dialog: "RetouchDialog", role: str):
        super().__init__()
        self.dlg = dialog
        self.role = role
        self.setProperty("controlId", f"retouch_{role}")
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setSizePolicy(QSizePolicy.Policy.Expanding,
                           QSizePolicy.Policy.Expanding)
        self.setMinimumSize(180, 180)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self._pan_from = None
        self._drawing = False
        self._hud_text = ""
        self._hud_opacity = 0.0
        self._hud_hold_ticks = 0
        self._hud_timer = QTimer(self)
        self._hud_timer.setInterval(30)
        self._hud_timer.timeout.connect(self._tick_hud)

    # ------------------------------------------------------------ HUD pill
    def hud_rect(self) -> QRect:
        if not self._hud_text or self._hud_opacity <= 0.0:
            return QRect()
        fm = self.fontMetrics()
        text_w = fm.horizontalAdvance(self._hud_text)
        pill_w = text_w + 34
        pill_h = max(28, fm.height() + 12)
        x = max(8, int((self.width() - pill_w) / 2))
        y = 12
        return QRect(x - 2, y - 2, pill_w + 4, pill_h + 4).intersected(self.rect())

    def flash_hud(self, text: str) -> None:
        old = self.hud_rect()
        self._hud_text = str(text or "")
        self._hud_opacity = 1.0 if self._hud_text else 0.0
        self._hud_hold_ticks = 36  # ~1.08s hold before smooth fade
        if self._hud_text:
            self._hud_timer.start()
        else:
            self._hud_timer.stop()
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

    # ------------------------------------------------------------ coords
    def image_rect(self, width: int, height: int,
                   offset_x: int = 0, offset_y: int = 0) -> QRectF:
        s = self.dlg.view.scale
        cx = self.dlg.view.center.x()
        cy = self.dlg.view.center.y()
        x = self.width() / 2.0 - cx * s + offset_x * s
        y = self.height() / 2.0 - cy * s + offset_y * s
        return QRectF(x, y, width * s, height * s)

    def widget_rect_for_image_rect(self, rect, offset_x=0, offset_y=0) -> QRect:
        x0, y0, x1, y1 = rect
        s = self.dlg.view.scale
        cx = self.dlg.view.center.x()
        cy = self.dlg.view.center.y()
        bx = self.width() / 2.0 - cx * s + offset_x * s
        by = self.height() / 2.0 - cy * s + offset_y * s
        return QRect(int(bx + x0 * s) - 2, int(by + y0 * s) - 2,
                     max(1, int((x1 - x0) * s)) + 4,
                     max(1, int((y1 - y0) * s)) + 4)

    def widget_to_image(self, pos: QPointF) -> QPointF:
        s = max(1e-9, self.dlg.view.scale)
        cx = self.dlg.view.center.x()
        cy = self.dlg.view.center.y()
        return QPointF((pos.x() - self.width() / 2.0) / s + cx,
                       (pos.y() - self.height() / 2.0) / s + cy)

    def image_to_widget(self, x: float, y: float,
                        offset_x=0, offset_y=0) -> QPointF:
        rect = self.image_rect(1, 1, offset_x, offset_y)
        return QPointF(rect.x() + x * self.dlg.view.scale,
                       rect.y() + y * self.dlg.view.scale)

    def cursor_rect(self):
        rect = QRect()
        pos = self.dlg.cursor_pos
        if (pos is not None and not self.dlg.preview_active
                and self.dlg.image_contains(pos.x(), pos.y())):
            if self.role == "source":
                sox = self.dlg.doc.source_offset_x if self.dlg.doc.tool == "source" else 0
                soy = self.dlg.doc.source_offset_y if self.dlg.doc.tool == "source" else 0
                sx, sy = pos.x() - sox, pos.y() - soy
                if self.dlg.source_frame_contains(sx, sy):
                    center = self.image_to_widget(sx, sy)
                    radius = max(2.0, self.dlg.doc.diameter * self.dlg.view.scale) / 2.0 + 3.0
                    rect = QRectF(center.x() - radius, center.y() - radius,
                                  radius * 2, radius * 2).toAlignedRect().intersected(self.rect())
            else:
                center = self.image_to_widget(pos.x(), pos.y())
                radius = max(2.0, self.dlg.doc.diameter * self.dlg.view.scale) / 2.0 + 3.0
                rect = QRectF(center.x() - radius, center.y() - radius,
                              radius * 2, radius * 2).toAlignedRect().intersected(self.rect())
        if self.role == "result" and not self.dlg.preview_active:
            clone_pt = self.dlg.live_clone_source_point()
            if clone_pt is not None:
                c = self.image_to_widget(clone_pt[0], clone_pt[1])
                clone_radius = max(18.0, self.dlg.doc.diameter * self.dlg.view.scale / 2.0 + 4.0)
                cross = QRectF(
                    c.x() - clone_radius, c.y() - clone_radius,
                    clone_radius * 2.0, clone_radius * 2.0,
                ).toAlignedRect().intersected(self.rect())
                rect = cross if rect.isEmpty() else rect.united(cross)
        return rect

    # ------------------------------------------------------------ paint
    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        clip_rect = event.rect()
        painter.fillRect(clip_rect, QColor(tokens()['retouchCanvas']))
        qimage, width, height, ox, oy = self.dlg.canvas_image(self.role)
        if qimage is not None and width > 0 and height > 0:
            rect = self.image_rect(width, height, ox, oy)
            # Sample only the dirty/visible sub-rectangle of large 45MP–102MP QImages
            # (with a 2px bilinear margin) so 120Hz partial repaints stay sub-millisecond.
            draw_target = QRectF(clip_rect).adjusted(-2.0, -2.0, 2.0, 2.0).intersected(rect)
            if not draw_target.isEmpty() and rect.width() > 0 and rect.height() > 0:
                sx = qimage.width() / rect.width()
                sy = qimage.height() / rect.height()
                src_rect = QRectF(
                    (draw_target.x() - rect.x()) * sx,
                    (draw_target.y() - rect.y()) * sy,
                    draw_target.width() * sx,
                    draw_target.height() * sy,
                )
                painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
                painter.drawImage(draw_target, qimage, src_rect)
            if (self.role == "result" and not self.dlg.preview_active
                    and self.dlg.chk_depth_map.isChecked()
                    and self.dlg._depth_overlay_pixmap is not None
                    and self.dlg._depth_overlay_bounds is not None):
                dox, doy, dw, dh = self.dlg._depth_overlay_bounds
                ov_rect = self.image_rect(dw, dh, dox, doy)
                ov_target = QRectF(clip_rect).intersected(ov_rect)
                if not ov_target.isEmpty() and ov_rect.width() > 0 and ov_rect.height() > 0:
                    ov_pix = self.dlg._depth_overlay_pixmap
                    osx = ov_pix.width() / ov_rect.width()
                    osy = ov_pix.height() / ov_rect.height()
                    ov_src = QRectF(
                        (ov_target.x() - ov_rect.x()) * osx,
                        (ov_target.y() - ov_rect.y()) * osy,
                        ov_target.width() * osx,
                        ov_target.height() * osy,
                    )
                    opacity = max(0.0, min(1.0, self.dlg.depth_opacity.value() / 100.0))
                    if opacity > 0.0:
                        painter.save()
                        painter.setOpacity(opacity)
                        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
                        painter.drawPixmap(ov_target, ov_pix, ov_src)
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
        n = max(1, self.dlg.doc.frame_count)
        pad = 8
        bar_w = 110
        bar_h = 10
        left_text = "1"
        right_text = str(n)
        fm = painter.fontMetrics()
        lw = fm.horizontalAdvance(left_text)
        rw = fm.horizontalAdvance(right_text)
        box_w = lw + rw + bar_w + 26
        box_h = max(24, fm.height() + 8)
        x = pad
        y = max(pad, self.height() - box_h - pad)
        t = tokens()
        bg = QColor(t["surface"])
        bg.setAlpha(215)
        border = QColor(t["borderStrong"])
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setBrush(bg)
        painter.setPen(QPen(border, 1.0))
        painter.drawRoundedRect(QRectF(x, y, box_w, box_h), 6, 6)
        painter.setPen(QColor(t["text"]))
        text_y = int(y + (box_h + fm.ascent() - fm.descent()) / 2)
        painter.drawText(x + 8, text_y, left_text)
        bx = x + 8 + lw + 5
        by = int(y + (box_h - bar_h) / 2)
        painter.drawPixmap(bx, by, _depth_legend_pixmap(bar_w, bar_h, self.dlg._depth_overlay_palette))
        painter.setPen(QPen(border, 1.0))
        painter.drawRect(bx, by, bar_w, bar_h)
        painter.setPen(QColor(t["text"]))
        painter.drawText(bx + bar_w + 5, text_y, right_text)
        painter.restore()

    def _paint_hud_pill(self, painter: QPainter) -> None:
        if not self._hud_text or self._hud_opacity <= 0.0:
            return
        fm = painter.fontMetrics()
        text_w = fm.horizontalAdvance(self._hud_text)
        pill_w = text_w + 34
        pill_h = max(28, fm.height() + 12)
        x = max(8.0, (self.width() - pill_w) / 2.0)
        y = 12.0
        t = tokens()
        bg = QColor(t["surface"])
        bg.setAlpha(232)
        border = QColor(t["borderStrong"])
        accent = QColor(t["accent"])
        text_col = QColor(t["text"])
        painter.save()
        painter.setOpacity(self._hud_opacity)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setBrush(bg)
        painter.setPen(QPen(border, 1.0))
        painter.drawRoundedRect(QRectF(x, y, pill_w, pill_h), pill_h / 2.0, pill_h / 2.0)
        # Subtle accent indicator dot
        dot_r = 3.5
        dot_cx = x + 13.0
        dot_cy = y + pill_h / 2.0
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(accent)
        painter.drawEllipse(QPointF(dot_cx, dot_cy), dot_r, dot_r)
        # Crisp label text
        font = painter.font()
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(text_col)
        text_y = int(y + (pill_h + fm.ascent() - fm.descent()) / 2.0)
        painter.drawText(int(x + 22), text_y, self._hud_text)
        painter.restore()

    def _paint_clone_crosshair(self, painter: QPainter) -> None:
        if self.dlg.preview_active:
            return
        pt = self.dlg.live_clone_source_point()
        if pt is None:
            return
        center = self.image_to_widget(pt[0], pt[1])
        diameter = max(2.0, self.dlg.doc.diameter * self.dlg.view.scale)
        radius = diameter / 2.0
        arm = 10.0
        gap = 3.5
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        accent = QColor(tokens()["accent"])
        # Dual-Circle Clone Cursor: subtle synchronized brush-size source circle
        # so the user always sees the exact source footprint being cloned.
        ring_halo = QPen(QColor(0, 0, 0, 145), 2.8, Qt.PenStyle.DashLine)
        ring_halo.setCosmetic(True)
        ring_color = QColor(accent)
        ring_color.setAlpha(205)
        ring_pen = QPen(ring_color, 1.3, Qt.PenStyle.DashLine)
        ring_pen.setCosmetic(True)
        painter.setPen(ring_halo)
        painter.drawEllipse(center, radius, radius)
        painter.setPen(ring_pen)
        painter.drawEllipse(center, radius, radius)
        # High-contrast dark halo + bright crisp source-point reticle crosshair.
        for pen in (QPen(QColor(0, 0, 0, 220), 3.0), QPen(accent, 1.5)):
            pen.setCosmetic(True)
            painter.setPen(pen)
            painter.drawLine(QPointF(center.x() - arm, center.y()), QPointF(center.x() - gap, center.y()))
            painter.drawLine(QPointF(center.x() + gap, center.y()), QPointF(center.x() + arm, center.y()))
            painter.drawLine(QPointF(center.x(), center.y() - arm), QPointF(center.x(), center.y() - gap))
            painter.drawLine(QPointF(center.x(), center.y() + gap), QPointF(center.x(), center.y() + arm))
            painter.drawEllipse(center, 3.5, 3.5)
            if self.dlg.doc.clone_mode == "pattern":
                half_sq = max(7.0, min(radius, 11.0))
                painter.drawRect(QRectF(center.x() - half_sq, center.y() - half_sq,
                                        half_sq * 2.0, half_sq * 2.0))
        painter.restore()

    def _paint_cursor(self, painter: QPainter) -> None:
        pos = self.dlg.cursor_pos
        if pos is None or self.dlg.preview_active:
            return
        if not self.dlg.image_contains(pos.x(), pos.y()):
            return
        sox = self.dlg.doc.source_offset_x if (self.role == "source" and self.dlg.doc.tool == "source") else 0
        soy = self.dlg.doc.source_offset_y if (self.role == "source" and self.dlg.doc.tool == "source") else 0
        draw_x = pos.x() - sox
        draw_y = pos.y() - soy
        if self.role == "source" and not self.dlg.source_frame_contains(draw_x, draw_y):
            return
        frame = self.dlg.doc.active_frame
        ox, oy = (frame.offset_x, frame.offset_y) if self.role == "source" else (0, 0)
        # The cursor is expressed in result coordinates; `image_to_widget`
        # expects frame-local coordinates plus the frame offset.
        center = self.image_to_widget(draw_x - ox, draw_y - oy, ox, oy)
        diameter = max(2.0, self.dlg.doc.diameter * self.dlg.view.scale)
        valid = self.dlg.cursor_source_valid()
        color = QColor(255, 88, 88, 240) if not valid else QColor(255, 255, 255, 235)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        outline = QPen(QColor(0, 0, 0, 220), 3.4)
        outline.setCosmetic(True)
        painter.setPen(outline)
        painter.drawEllipse(center, diameter / 2.0, diameter / 2.0)
        pen = QPen(color, 1.4)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.drawEllipse(center, diameter / 2.0, diameter / 2.0)
        inner = diameter * float(np.clip(self.dlg.doc.hardness, 0.0, 1.0))
        if inner > 1.0:
            inner_pen = QPen(color, 1.0, Qt.PenStyle.DashLine)
            inner_pen.setCosmetic(True)
            painter.setPen(inner_pen)
            painter.drawEllipse(center, inner / 2.0, inner / 2.0)

    # ------------------------------------------------------------ mouse
    def mousePressEvent(self, event) -> None:
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        pos = event.position()
        pan = (event.button() in (Qt.MouseButton.RightButton,
                                  Qt.MouseButton.MiddleButton)
               or (event.button() == Qt.MouseButton.LeftButton
                   and self.dlg.space_down))
        if pan:
            if self.dlg.doc.stroke_active:
                return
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
                    return
                if self.dlg.begin_stroke(image_pos.x(), image_pos.y()):
                    self._drawing = True

    def mouseMoveEvent(self, event) -> None:
        pos = event.position()
        image_pos = self.widget_to_image(pos)
        self.dlg.set_cursor(image_pos.x(), image_pos.y())
        if self._pan_from is not None:
            delta = pos - self._pan_from
            self._pan_from = pos
            self.dlg.pan_by(delta.x(), delta.y())
            return
        if self._drawing and (event.buttons() & Qt.MouseButton.LeftButton):
            self.dlg.stroke_to(image_pos.x(), image_pos.y())

    def mouseReleaseEvent(self, event) -> None:
        if self._pan_from is not None:
            self._pan_from = None
            self.setCursor(Qt.CursorShape.CrossCursor)
            return
        if event.button() == Qt.MouseButton.LeftButton and self._drawing:
            # A release can arrive without a preceding move at the same
            # position; explicitly include it so the last segment is not lost.
            pos = self.widget_to_image(event.position())
            self.dlg.stroke_to(pos.x(), pos.y())
            self._drawing = False
            self.dlg.end_stroke()

    def wheelEvent(self, event) -> None:
        delta = event.angleDelta().y()
        modifiers = event.modifiers()
        if modifiers & (Qt.KeyboardModifier.ControlModifier
                        | Qt.KeyboardModifier.MetaModifier):
            # Some trackpads supply pixel deltas instead of angle deltas.
            delta = delta or event.pixelDelta().y()
            if delta:
                self.dlg._bump_diameter(1.25 if delta > 0 else 0.8)
            event.accept()
            return
        if delta == 0:
            return
        factor = 1.25 if delta > 0 else 0.8
        self.dlg.zoom_at(self, event.position(), factor)
        event.accept()

    def leaveEvent(self, event) -> None:
        if not self._drawing and self._pan_from is None:
            self.dlg.clear_cursor()
        super().leaveEvent(event)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.dlg.canvas_resized()


class RetouchDialog(QDialog):
    """Interactive retouch workspace for brush-based focus plane painting."""

    def __init__(self, window_main, *, record, apply_callback, parent=None,
                 input_paths=(), document=None, project_path=None, initial_displays=None):
        self.cursor_pos = None
        self.space_down = False
        self.preview_mode = None
        self._preview_owner = None
        self._held_keys = set()
        self._applied = False
        self._applying = False
        self._allow_close = False
        self._closing = False
        self._confirm_box = None
        self._confirm_apply_button = None
        self._syncing_frames = False
        self._syncing_tools = False
        self._source_ready = False
        self._source_request = 0
        self._source_published = None
        self._source_loading = False
        self._source_worker = None
        # Bounded displays this dialog made for frames that arrived without one,
        # held within the document's navigation budget.
        self._display_previews = {}
        self._display_preview_bytes = 0
        self._display_proxy_cache = OrderedDict()
        self._display_proxy_cache_bytes = 0
        self._source_qimage = None
        self._pure_source_qimage = None
        self._source_display = None
        self._source_clean_display = None
        self._source_masked_display = None
        self._source_valid = None
        self._source_geometry = None
        self._source_display_index = None
        self._before_qimage = None
        self._result_display = None
        self._result_qimage = None
        self._sharpness_maps = {}
        self._sharpness_worker = None
        self._sharpness_started = False
        self._sharpness_request = 0
        self._depth_overlay_levels = None
        self._depth_overlay_valid = None
        self._depth_overlay_bounds = None
        self._depth_overlay_pixmap = None
        self._depth_overlay_palette = "turbo"
        self._depth_map_worker = None
        self._depth_map_started = False
        self._depth_map_request = 0
        self._picking_clone_origin = False
        self._last_tolerance_rgb = None
        self._f9_scroll_anim = None
        self._f9_flash_row = None
        self._f9_flash_timer = None
        self._notice = ""
        self._notice_timer = None
        self._eviction_announced = False
        self._was_maximized = False
        self._normal_geometry = None
        self._stroke_lock_widgets = []
        self._checkpoint_dialog = None
        self._edit_dialog = None
        self._ui_ready = False
        super().__init__(parent or window_main)
        self._source_timer = QTimer(self)
        self._source_timer.setSingleShot(True)
        self._source_timer.timeout.connect(self._finish_source_request)
        self._notice_timer = QTimer(self)
        self._notice_timer.setSingleShot(True)
        self._notice_timer.timeout.connect(self._clear_notice)
        self._f9_flash_timer = QTimer(self)
        self._f9_flash_timer.setSingleShot(True)
        self._f9_flash_timer.timeout.connect(self._clear_f9_frame_highlight)
        self.window_main = window_main
        self.record = record
        self.apply_callback = apply_callback
        self.input_paths = tuple(input_paths)
        self._resumable_project_path = project_path
        # Retouching an already retouched output: Auto background works from
        # the stacked result and keeps the brushing on the subject.
        manager = getattr(window_main, "output_manager", None)
        stacked_source = getattr(manager, "stacked_source", None)
        stacked = stacked_source(record) if callable(stacked_source) else None

        def prepare():
            strokes = getattr(window_main, "retouch_undo_strokes", RETOUCH_UNDO_DEFAULT_STROKES)
            mib = getattr(window_main, "retouch_undo_mib", RETOUCH_UNDO_DEFAULT_MIB)
            max_strokes = max(1, min(strokes, RETOUCH_UNDO_MAX_STROKES))
            max_bytes = max(1, min(mib, RETOUCH_UNDO_MAX_MIB)) * 1024**2
            if mib != RETOUCH_UNDO_DEFAULT_MIB:
                available, _, commit, job = memory.admission_memory_bytes()
                headroom = min(value for value in (available, commit, job) if value is not None)
                # Leave room for the edit and its rollback tile copies.
                max_bytes = min(max_bytes, max(1, headroom // 4))
            document = prepare_retouch_document(record.image, record.context,
                                                undo_limits=(max_strokes, max_bytes))
            if stacked is not None:
                from core.source_frames import resolve_frame
                document.stacked_image = resolve_frame(stacked.image)
            return document

        self.doc = (document if document is not None else
                    run_pixel_worker(self, trans.t("retouch_title"), prepare))
        self._project_saved_operations = self.doc._operations if project_path else None
        self.view = _ViewState()
        self.view.center = QPointF(self.doc.width / 2.0, self.doc.height / 2.0)


        self.setWindowTitle(trans.t("retouch_title"))
        self.setModal(True)
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, True)
        self.setMinimumSize(900, 600)
        self.resize(1280, 820)
        self._depth_style_timer = QTimer(self, singleShot=True, interval=35)
        self._depth_style_timer.timeout.connect(self._render_depth_overlay)
        self._build_ui()
        self._ui_ready = True
        for _attribute, _control in (
                ("btn_undo", "retouch_undo"),
                ("btn_redo", "retouch_redo"),
                ("btn_save_checkpoint", "retouch_save_checkpoint"),
                ("btn_load_checkpoint", "retouch_load_checkpoint"),
                ("btn_save_project", "retouch_save_project"),
                ("btn_before", "retouch_before"),
                ("btn_locate_frame", "retouch_locate_frame"),
                ("btn_shortcuts", "retouch_shortcuts"),
                ("chk_sharp", "retouch_sharpness"),
                ("chk_depth_map", "retouch_depth_map"),
                ("rb_clone", "retouch_tool_clone"),
                ("btn_pick_clone", "retouch_clone_pick"),
                ("chk_auto_brightness", "retouch_brightness_auto"),
                ("color_tolerance_swatch", "retouch_color_tolerance_swatch"),
                ("btn_auto_align", "retouch_auto_align_patch"),
                ("btn_reset_offset", "retouch_reset_offset"),
                ("btn_auto_bg", "retouch_auto_background"),
                ("chk_missing", "retouch_missing_data"),
                ("btn_save_missing", "retouch_save_missing"),
                ("btn_restore_all", "retouch_restore"),
                ("btn_apply", "retouch_apply"),
                ("btn_cancel", "retouch_cancel"),
                ("frame_slider", "retouch_frame")):
            _widget = getattr(self, _attribute, None)
            if _widget is not None:
                _widget.setProperty("controlId", _control)
        for _name, _row in (("diameter", self.num_diameter),
                            ("hardness", self.num_hardness),
                            ("opacity", self.num_opacity),
                            ("color_tolerance", self.num_color_tolerance),
                            ("brightness", self.num_brightness)):
            _row.slider.setProperty("controlId", f"retouch_{_name}_slider")
            _row.spin.setProperty("controlId", f"retouch_{_name}_spin")
        self._install_filters()
        self._restore_geometry()
        self._populate_frames()
        before, result = initial_displays if initial_displays is not None else (None, None)
        self._refresh_before_display(before)
        self._refresh_result_display(result)
        self._select_frame(self.doc.frame_index, initial=True)
        self._update_titles()
        self._update_brush_labels()
        self._update_dirty_ui()
        self._update_controls()
        if self.doc.stacked_image is not None:
            self._set_notice(trans.t("retouch_from_retouched"))
        self._focus_signal = QApplication.instance().focusChanged
        self._focus_signal.connect(self._on_focus_changed)
        self.finished.connect(self._finish_close)
        self.destroyed.connect(
            lambda _object=None, ref=weakref.ref(self): _release_dialog_buffers(ref))

    # ------------------------------------------------------------- build
    def _build_ui(self) -> None:
        from ui.right_panel import ElidingButton

        outer = QVBoxLayout(self)
        outer.setContentsMargins(8, 6, 8, 4)
        outer.setSpacing(3)

        top = QHBoxLayout()
        top.setSpacing(8)
        self.lbl_title = QLabel()
        font = self.lbl_title.font()
        font.setBold(True)
        self.lbl_title.setFont(font)
        self.lbl_title.setSizePolicy(QSizePolicy.Policy.Ignored,
                                     QSizePolicy.Policy.Preferred)
        # Compact provenance line: the source domain must stay visible even
        # in focus mode, where the source canvas is hidden.
        self.lbl_source_summary = QLabel("")
        self.lbl_source_summary.setObjectName("mutedLabel")
        self.lbl_source_summary.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.lbl_unsaved = QLabel()
        self.lbl_unsaved.setObjectName("mutedLabel")
        title_column = QVBoxLayout()
        title_column.setContentsMargins(0, 0, 0, 0)
        title_column.setSpacing(0)
        title_column.addWidget(self.lbl_title)
        title_column.addWidget(self.lbl_source_summary)
        top.addLayout(title_column, 1)
        top.addWidget(self.lbl_unsaved)

        toolbar = QWidget()
        toolbar_layout = QHBoxLayout(toolbar)
        toolbar_layout.setContentsMargins(0, 0, 0, 0)
        toolbar_layout.setSpacing(4)
        no_key = trans.t("retouch_no_shortcut")
        self.btn_undo = _RetouchIconButton("undo", trans.t("retouch_undo"), parent=toolbar)
        self.btn_undo.clicked.connect(self._undo)
        self.btn_redo = _RetouchIconButton("redo", trans.t("retouch_redo"), parent=toolbar)
        self.btn_redo.clicked.connect(self._redo)
        self.btn_save_checkpoint = _RetouchIconButton(
            "save_checkpoint", trans.t("retouch_checkpoint_save"), parent=toolbar)
        self.btn_save_checkpoint.clicked.connect(self._save_checkpoint)
        self.btn_load_checkpoint = _RetouchIconButton(
            "load_checkpoint", trans.t("retouch_checkpoint_load"), parent=toolbar)
        self.btn_load_checkpoint.clicked.connect(self._load_checkpoint)
        self.btn_save_project = QPushButton(trans.t("retouch_project_save"), toolbar)
        self.btn_save_project.setObjectName("secondaryButton")
        self.btn_save_project.setAutoDefault(False)
        self.btn_save_project.setToolTip(trans.t("retouch_project_save_tip"))
        self.btn_save_project.clicked.connect(self._save_resumable_project)
        register_help_target(self.btn_save_project, "retouch_resumable_project")
        self.btn_before = _RetouchIconButton(
            "before", trans.t("retouch_before_short"), parent=toolbar)
        self.btn_before.pressed.connect(lambda: self._press_preview("before"))
        self.btn_before.released.connect(lambda: self._release_preview("before"))
        self.btn_locate_frame = _RetouchIconButton(
            "locate_frame", trans.t("retouch_locate_frame_short"), parent=toolbar)
        self.btn_locate_frame.clicked.connect(self._locate_contributing_frame)
        self.btn_shortcuts = _RetouchIconButton(
            "shortcuts", trans.t("retouch_open_shortcuts"), parent=toolbar)
        self.btn_shortcuts.clicked.connect(self._show_shortcuts)
        self.btn_context_help = ContextHelpBeacon(toolbar)
        parent_mgr = getattr(self.parent(), "_context_help_manager", None)
        if parent_mgr is not None:
            self._owned_help_manager = None
            self.btn_context_help._manager = parent_mgr
        else:
            self._owned_help_manager = ContextHelpManager(self)
            self.btn_context_help._manager = self._owned_help_manager

        self.btn_undo.setToolTip(trans.t("retouch_tip_undo") + " (Ctrl+Z)")
        self.btn_redo.setToolTip(trans.t("retouch_tip_redo") + " (Ctrl+Y / Ctrl+Shift+Z)")
        self.btn_save_checkpoint.setToolTip(
            trans.t("retouch_tip_save") + f" ({_CHECKPOINT_SAVE_KEY})\n"
            + trans.t("retouch_shortcut_scope"))
        self.btn_load_checkpoint.setToolTip(
            trans.t("retouch_tip_load") + f" ({_CHECKPOINT_LOAD_KEY})\n"
            + trans.t("retouch_shortcut_scope"))
        self.btn_before.setToolTip(trans.t("retouch_shortcut_before") + " (Tab)\n"
                                   + trans.t("retouch_shortcut_scope"))
        self.btn_locate_frame.setToolTip(trans.t("retouch_locate_frame_hint") + " (F9)")
        self.btn_shortcuts.setToolTip(trans.t("retouch_tip_shortcuts") + "\n" + no_key)

        def _make_divider() -> QFrame:
            sep = QFrame(toolbar)
            sep.setFrameShape(QFrame.Shape.VLine)
            sep.setFrameShadow(QFrame.Shadow.Sunken)
            sep.setFixedHeight(20)
            return sep

        for widget in (self.btn_undo, self.btn_redo):
            toolbar_layout.addWidget(widget)
        toolbar_layout.addWidget(_make_divider())
        for widget in (self.btn_save_checkpoint, self.btn_load_checkpoint, self.btn_save_project):
            toolbar_layout.addWidget(widget)
        toolbar_layout.addWidget(_make_divider())
        for widget in (self.btn_before, self.btn_locate_frame):
            toolbar_layout.addWidget(widget)
        toolbar_layout.addStretch(1)
        toolbar_layout.addWidget(self.btn_shortcuts)
        toolbar_layout.addWidget(self.btn_context_help)
        register_help_target(toolbar, "retouch_toolbar")
        register_help_target(self, "retouch_tools")

        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setChildrenCollapsible(False)

        self.left_panel = QWidget()
        left_layout = QVBoxLayout(self.left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(3)
        self.lbl_source_header = QLabel(trans.t("retouch_stack"))
        self.lbl_source_header.setObjectName("mutedLabel")
        self.lbl_source_header.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.source_canvas = _RetouchCanvas(self, "source")
        left_layout.addWidget(self.lbl_source_header)
        left_layout.addWidget(self.source_canvas, 1)
        self.splitter.addWidget(self.left_panel)

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(3)
        self.lbl_result_header = QLabel(trans.t("retouch_result_title"))
        self.lbl_result_header.setObjectName("mutedLabel")
        self.lbl_result_header.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.lbl_zoom = QLabel(trans.t("retouch_zoom_level").format(percent=100))
        self.lbl_zoom.setObjectName("retouchZoom")
        self.lbl_zoom.setProperty("controlId", "retouch_zoom")
        result_heading = QHBoxLayout()
        result_heading.setContentsMargins(0, 0, 0, 0)
        result_heading.addWidget(self.lbl_result_header, 1)
        result_heading.addWidget(self.lbl_zoom, 0, Qt.AlignmentFlag.AlignRight)
        self.result_canvas = _RetouchCanvas(self, "result")
        right_layout.addLayout(result_heading)
        self.lbl_zoom.ensurePolished()
        self.lbl_source_header.setMinimumHeight(self.lbl_zoom.sizeHint().height())
        right_layout.addWidget(self.result_canvas, 1)
        self.splitter.addWidget(right_panel)

        self.side_scroll = QScrollArea()
        self.side_scroll.setWidgetResizable(True)
        self.side_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.side_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.side_scroll.setMinimumWidth(240)
        self.side_scroll.setMaximumWidth(340)
        self.side_panel = QWidget()
        side = QVBoxLayout(self.side_panel)
        side.setContentsMargins(6, 0, 12, 4)
        side.setSpacing(6)

        tools_card = QFrame()
        tools_card.setObjectName("card")
        tools_layout = QVBoxLayout(tools_card)
        tools_layout.setContentsMargins(SPACE["sm"], SPACE["sm"], SPACE["sm"], SPACE["sm"])
        tools_layout.setSpacing(SPACE["xs"])
        tools_hdr = QHBoxLayout()
        tools_hdr.setContentsMargins(0, 0, 0, 0)
        tools_hdr.setSpacing(6)
        lbl_tools = QLabel(trans.t("retouch_tools"))
        font = lbl_tools.font()
        font.setBold(True)
        lbl_tools.setFont(font)
        self.lbl_active_tool = QLabel(trans.t("retouch_tool_source"))
        self.lbl_active_tool.setObjectName("mutedLabel")
        self.lbl_active_tool.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        tools_hdr.addWidget(lbl_tools)
        tools_hdr.addWidget(self.lbl_active_tool, 1)
        tools_layout.addLayout(tools_hdr)

        self.rb_source = _RetouchIconButton(
            "source", trans.t("retouch_tool_source"), checkable=True, size=34)
        self.rb_restore = _RetouchIconButton(
            "restore", trans.t("retouch_tool_restore"), checkable=True, size=34)
        self.rb_exposure = _RetouchIconButton(
            "exposure", trans.t("retouch_tool_exposure"), checkable=True, size=34)
        self.rb_clone = _RetouchIconButton(
            "clone", trans.t("retouch_tool_clone"), checkable=True, size=34)
        self.tool_group = QButtonGroup(self)
        self.tool_group.setExclusive(True)
        self.tool_group.addButton(self.rb_source, 0)
        self.tool_group.addButton(self.rb_restore, 1)
        self.tool_group.addButton(self.rb_exposure, 2)
        self.tool_group.addButton(self.rb_clone, 3)
        self.rb_source.toggled.connect(
            lambda on: self._set_tool("source") if on else None)
        self.rb_restore.toggled.connect(
            lambda on: self._set_tool("restore") if on else None)
        self.rb_exposure.toggled.connect(
            lambda on: self._set_tool("exposure") if on else None)
        self.rb_clone.toggled.connect(
            lambda on: self._set_tool("clone") if on else None)
        self.rb_source.setToolTip(trans.t("retouch_help") + " (B)")
        self.rb_restore.setToolTip(trans.t("retouch_help_restore") + " (E)")
        self.rb_exposure.setToolTip(_canvas_shortcut_tip("retouch_exposure_hint", _EXPOSURE_KEY))
        self.rb_clone.setToolTip(trans.t("retouch_clone_hint") + " (S)")
        tool_strip = QHBoxLayout()
        tool_strip.setContentsMargins(0, 0, 0, 0)
        tool_strip.setSpacing(6)
        for btn in (self.rb_source, self.rb_restore, self.rb_exposure, self.rb_clone):
            tool_strip.addWidget(btn)
        tool_strip.addStretch(1)
        tools_layout.addLayout(tool_strip)
        side.addWidget(tools_card)
        register_help_target(tools_card, "retouch_tools")

        brush_card = QFrame()
        brush_card.setObjectName("card")
        brush_layout = QVBoxLayout(brush_card)
        brush_layout.setContentsMargins(SPACE["sm"], SPACE["sm"], SPACE["sm"], SPACE["sm"])
        brush_layout.setSpacing(SPACE["xs"])
        self.num_exposure = _NumberRow(trans.t("retouch_exposure_amount"),
                                       -200, 200, 50)
        self.num_exposure.setToolTip(trans.t("retouch_exposure_hint") + "\n" + no_key)
        self.num_exposure.valueChanged.connect(self._on_exposure_changed)
        brush_layout.addWidget(self.num_exposure)

        self.num_diameter = _NumberRow(trans.t("retouch_diameter"),
                                       1, 2048, self.doc.diameter)
        self.num_hardness = _NumberRow("", 0, 100,
                                       int(round(self.doc.hardness * 100)))
        self.num_opacity = _NumberRow("", 1, 100,
                                      int(round(self.doc.opacity * 100)))
        self.num_diameter.setToolTip(trans.t("retouch_brush_wheel_hint") + " ([ / ])")
        self.num_hardness.setToolTip(trans.t("retouch_tip_hardness") + "\n" + no_key)
        self.num_opacity.setToolTip(trans.t("retouch_tip_opacity") + "\n" + no_key)
        for row in (self.num_exposure, self.num_diameter, self.num_hardness, self.num_opacity):
            for child in (row.slider, row.spin, row._label):
                child.setToolTip(row.toolTip())
        for control in (self.num_diameter, self.num_hardness, self.num_opacity):
            control.valueChanged.connect(self._on_brush_changed)
            brush_layout.addWidget(control)
        side.addWidget(brush_card)
        register_help_target(brush_card, "retouch_brush_params")

        # Tool-specific precision options for the Source Brush (hidden for other tools)
        self.source_options_box = QFrame()
        self.source_options_box.setObjectName("card")
        src_opts = QVBoxLayout(self.source_options_box)
        src_opts.setContentsMargins(SPACE["sm"], SPACE["sm"], SPACE["sm"], SPACE["sm"])
        src_opts.setSpacing(SPACE["xs"])
        self.color_tolerance_swatch = _ColorSwatchWidget(size=18)
        self.color_tolerance_swatch.setToolTip(trans.t("retouch_color_swatch_empty"))
        self.num_color_tolerance = _NumberRow(
            "", 0, 100, self.doc.color_tolerance, header_widget=self.color_tolerance_swatch)
        self.num_color_tolerance.setToolTip(trans.t("retouch_color_tolerance_hint") + "\n" + no_key)
        for child in (self.num_color_tolerance.slider, self.num_color_tolerance.spin, self.num_color_tolerance._label):
            child.setToolTip(self.num_color_tolerance.toolTip())
        self.num_color_tolerance.valueChanged.connect(self._on_color_tolerance_changed)
        src_opts.addWidget(self.num_color_tolerance)

        self.num_brightness = _NumberRow("", -50, 50, self.doc.brush_brightness)
        self.num_brightness.setToolTip(trans.t("retouch_brightness_hint") + "\n" + no_key)
        for child in (self.num_brightness.slider, self.num_brightness.spin, self.num_brightness._label):
            child.setToolTip(self.num_brightness.toolTip())
        self.num_brightness.valueChanged.connect(self._on_brightness_changed)
        src_opts.addWidget(self.num_brightness)

        self.chk_auto_brightness = QCheckBox(trans.t("retouch_brightness_auto"))
        self.chk_auto_brightness.setToolTip(trans.t("retouch_brightness_auto_hint") + "\n" + no_key)
        self.chk_auto_brightness.toggled.connect(self._on_auto_brightness_toggled)
        _add_wrapped_option(src_opts, self.chk_auto_brightness)

        lbl_offset = QLabel(trans.t("retouch_local_offset"))
        lbl_offset.setWordWrap(True)
        lbl_offset.setToolTip(trans.t("retouch_local_offset_hint"))
        src_opts.addWidget(lbl_offset)
        offset_row = QHBoxLayout()
        offset_row.setContentsMargins(0, 0, 0, 0)
        offset_row.setSpacing(SPACE["xs"])
        self.spin_offset_x = QSpinBox()
        self.spin_offset_x.setProperty("compactSpin", True)
        self.spin_offset_x.setRange(-self.doc.MAX_SOURCE_OFFSET, self.doc.MAX_SOURCE_OFFSET)
        self.spin_offset_x.setPrefix("X ")
        self.spin_offset_x.setMinimumWidth(68)
        self.spin_offset_x.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.spin_offset_x.setKeyboardTracking(False)
        self.spin_offset_x.setToolTip(trans.t("retouch_local_offset_hint"))
        self.spin_offset_x.valueChanged.connect(self._on_source_offset_changed)
        self.spin_offset_y = QSpinBox()
        self.spin_offset_y.setProperty("compactSpin", True)
        self.spin_offset_y.setRange(-self.doc.MAX_SOURCE_OFFSET, self.doc.MAX_SOURCE_OFFSET)
        self.spin_offset_y.setPrefix("Y ")
        self.spin_offset_y.setMinimumWidth(68)
        self.spin_offset_y.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.spin_offset_y.setKeyboardTracking(False)
        self.spin_offset_y.setToolTip(trans.t("retouch_local_offset_hint"))
        self.spin_offset_y.valueChanged.connect(self._on_source_offset_changed)
        offset_row.addWidget(self.spin_offset_x, 1)
        offset_row.addWidget(self.spin_offset_y, 1)
        src_opts.addLayout(offset_row)

        offset_btns = QHBoxLayout()
        offset_btns.setContentsMargins(0, 0, 0, 0)
        offset_btns.setSpacing(SPACE["xs"])
        self.btn_auto_align = ElidingButton(trans.t("retouch_auto_align_patch"))
        self.btn_auto_align.setAutoDefault(False)
        self.btn_auto_align.setToolTip(trans.t("retouch_auto_align_patch_hint"))
        self.btn_auto_align.clicked.connect(self._auto_align_patch)
        self.btn_reset_offset = ElidingButton(trans.t("retouch_reset_offset"))
        self.btn_reset_offset.setAutoDefault(False)
        self.btn_reset_offset.setToolTip(trans.t("retouch_reset_offset_hint"))
        self.btn_reset_offset.clicked.connect(self._reset_source_offset)
        offset_btns.addWidget(self.btn_auto_align, 2)
        offset_btns.addWidget(self.btn_reset_offset, 1)
        src_opts.addLayout(offset_btns)
        side.addWidget(self.source_options_box)
        register_help_target(self.source_options_box, "retouch_source_options")

        # Tool-specific options for the Clone Stamp (hidden for other tools)
        self.clone_options_box = QFrame()
        self.clone_options_box.setObjectName("card")
        clone_opts = QVBoxLayout(self.clone_options_box)
        clone_opts.setContentsMargins(SPACE["sm"], SPACE["sm"], SPACE["sm"], SPACE["sm"])
        clone_opts.setSpacing(SPACE["xs"])
        self.rb_clone_area = QRadioButton(trans.t("retouch_clone_mode_area"))
        self.rb_clone_pattern = QRadioButton(trans.t("retouch_clone_mode_pattern"))
        self.clone_mode_group = QButtonGroup(self)
        self.clone_mode_group.addButton(self.rb_clone_area, 0)
        self.clone_mode_group.addButton(self.rb_clone_pattern, 1)
        self.rb_clone_area.setChecked(True)
        self.rb_clone_area.setToolTip(trans.t("retouch_clone_mode_area_hint"))
        self.rb_clone_pattern.setToolTip(trans.t("retouch_clone_mode_pattern_hint"))
        self.rb_clone_area.toggled.connect(
            lambda on: self._set_clone_mode("area") if on else None)
        self.rb_clone_pattern.toggled.connect(
            lambda on: self._set_clone_mode("pattern") if on else None)
        _add_wrapped_option(clone_opts, self.rb_clone_area)
        _add_wrapped_option(clone_opts, self.rb_clone_pattern)
        self.btn_pick_clone = ElidingButton(trans.t("retouch_clone_pick"))
        self.btn_pick_clone.setCheckable(True)
        self.btn_pick_clone.setAutoDefault(False)
        self.btn_pick_clone.setToolTip(trans.t("retouch_clone_pick_hint"))
        self.btn_pick_clone.toggled.connect(self._toggle_pick_clone)
        clone_opts.addWidget(self.btn_pick_clone)
        self.lbl_clone_origin = QLabel(trans.t("retouch_clone_origin_unset"))
        self.lbl_clone_origin.setObjectName("mutedLabel")
        self.lbl_clone_origin.setWordWrap(True)
        clone_opts.addWidget(self.lbl_clone_origin)
        side.addWidget(self.clone_options_box)
        register_help_target(self.clone_options_box, "retouch_clone_options")

        overlays_card = QFrame()
        overlays_card.setObjectName("card")
        ov_layout = QVBoxLayout(overlays_card)
        ov_layout.setContentsMargins(SPACE["sm"], SPACE["sm"], SPACE["sm"], SPACE["sm"])
        ov_layout.setSpacing(SPACE["xs"])
        self.chk_sharp = QCheckBox(trans.t("retouch_show_sharpness"))
        self.chk_sharp.setToolTip(trans.t("retouch_show_sharpness_hint") + "\n"
                                  + trans.t("retouch_sharpness_legend") + "\n" + no_key)
        self.chk_sharp.toggled.connect(self._toggle_sharpness)
        _add_wrapped_option(ov_layout, self.chk_sharp)
        self.lbl_sharp_state = QLabel("")
        self.lbl_sharp_state.setObjectName("mutedLabel")
        self.lbl_sharp_state.setWordWrap(True)
        self.lbl_sharp_state.setVisible(False)
        ov_layout.addWidget(self.lbl_sharp_state)

        self.chk_depth_map = QCheckBox(trans.t("retouch_show_depth_map"))
        self.chk_depth_map.setToolTip(trans.t("retouch_show_depth_map_hint") + "\n" + no_key)
        self.chk_depth_map.toggled.connect(self._toggle_depth_map)
        _add_wrapped_option(ov_layout, self.chk_depth_map)
        self.lbl_depth_state = QLabel("")
        self.lbl_depth_state.setObjectName("mutedLabel")
        self.lbl_depth_state.setWordWrap(True)
        self.lbl_depth_state.setVisible(False)
        ov_layout.addWidget(self.lbl_depth_state)
        self.depth_overlay_controls = self._build_depth_overlay_controls()
        ov_layout.addWidget(self.depth_overlay_controls)

        self.btn_auto_bg = ElidingButton(trans.t("retouch_auto_bg") + "…")
        self.btn_auto_bg.setToolTip(_canvas_shortcut_tip("retouch_auto_bg_hint", _AUTO_BACKGROUND_KEY))
        self.btn_auto_bg.clicked.connect(self._auto_background)
        ov_layout.addWidget(self.btn_auto_bg)
        self.chk_missing = QCheckBox(trans.t("retouch_missing_show"))
        self.chk_missing.setToolTip(trans.t("retouch_missing_legend") + "\n" + no_key)
        self.chk_missing.toggled.connect(self._toggle_missing)
        self.missing_option_row = _add_wrapped_option(ov_layout, self.chk_missing)
        self.btn_save_missing = ElidingButton(trans.t("retouch_missing_save"))
        self.btn_save_missing.setToolTip(trans.t("retouch_missing_save") + "\n"
                                         + trans.t("retouch_missing_legend") + "\n" + no_key)
        self.btn_save_missing.clicked.connect(self._save_missing)
        self.btn_save_missing.setVisible(False)
        ov_layout.addWidget(self.btn_save_missing)
        self.btn_tones = ElidingButton(trans.t("retouch_tones_title") + "…")
        self.btn_tones.setToolTip(_canvas_shortcut_tip("retouch_tones_hint", _TONES_KEY))
        self.btn_tones.clicked.connect(self._adjust_tones)
        ov_layout.addWidget(self.btn_tones)
        self.btn_restore_all = ElidingButton(trans.t("retouch_restore_all"))
        self.btn_restore_all.setToolTip(trans.t("retouch_restore_all_confirm") + "\n" + no_key)
        self.btn_restore_all.clicked.connect(self._restore_all)
        side.addWidget(overlays_card)
        register_help_target(overlays_card, "retouch_overlays")
        side.addStretch(1)

        self.btn_apply = ElidingButton(trans.t("retouch_apply"))
        self.btn_apply.setObjectName("primaryButton")
        self.btn_apply.setToolTip(trans.t("retouch_apply_hint") + " (Ctrl+Enter)")
        # Only the explicit shortcut may apply: an implicit default button
        # would let a plain Enter publish while the visible button is disabled.
        self.btn_apply.setAutoDefault(False)
        self.btn_apply.setDefault(False)
        self.btn_apply.clicked.connect(self._apply)
        self.btn_cancel = QPushButton(trans.t("btn_cancel"))
        self.btn_cancel.setToolTip(trans.t("retouch_tip_cancel") + " (Esc)")
        self.btn_cancel.setAutoDefault(False)
        self.btn_cancel.clicked.connect(self.reject)

        self.side_scroll.setWidget(self.side_panel)
        self.side_container = QWidget()
        side_outer = QVBoxLayout(self.side_container)
        side_outer.setContentsMargins(0, 0, 0, 0)
        side_outer.setSpacing(4)
        side_outer.addWidget(self.side_scroll, 1)
        footer = QWidget()
        footer_layout = QVBoxLayout(footer)
        footer_layout.setContentsMargins(6, 0, 12, 0)
        footer_layout.setSpacing(4)
        footer_layout.addWidget(self.btn_restore_all)
        footer_actions = QHBoxLayout()
        footer_actions.setContentsMargins(0, 0, 0, 0)
        footer_actions.setSpacing(6)
        footer_actions.addWidget(self.btn_apply, 2)
        footer_actions.addWidget(self.btn_cancel, 1)
        footer_layout.addLayout(footer_actions)
        side_outer.addWidget(footer)
        self.side_container.setMinimumWidth(240)
        self.side_container.setMaximumWidth(340)
        self.splitter.addWidget(self.side_container)
        self.splitter.setStretchFactor(0, 1)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setStretchFactor(2, 0)
        self.splitter.setSizes([470, 470, 276])

        strip = QWidget()
        self._filmstrip = strip
        strip_layout = QVBoxLayout(strip)
        strip_layout.setContentsMargins(4, 2, 4, 2)
        strip_layout.setSpacing(2)
        strip_row = QHBoxLayout()
        strip_row.setSpacing(4)
        self.btn_prev = QPushButton("◀")
        self.btn_prev.setObjectName("retouchStripNav")
        self.btn_prev.setFixedWidth(32)
        self.btn_prev.clicked.connect(self._prev_frame)
        self.frame_list = QListWidget()
        self.frame_list.setObjectName("retouchFilmstrip")
        self.frame_list.setViewMode(QListWidget.ViewMode.IconMode)
        self.frame_list.setFlow(QListWidget.Flow.LeftToRight)
        self.frame_list.setWrapping(False)
        self.frame_list.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.frame_list.setMovement(QListWidget.Movement.Static)
        self.frame_list.setUniformItemSizes(True)
        self.frame_list.setToolTip(trans.t('retouch_filmstrip_size_hint'))
        self.frame_list.setAccessibleDescription(self.frame_list.toolTip())
        self._filmstrip_delegate = _FilmstripDelegate(self.frame_list, self.doc)
        self.frame_list.setItemDelegate(self._filmstrip_delegate)
        self.frame_list.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.frame_list.setSelectionMode(
            QListWidget.SelectionMode.SingleSelection)
        self.frame_list.currentRowChanged.connect(self._on_frame_selected)
        self.btn_next = QPushButton("▶")
        self.btn_next.setObjectName("retouchStripNav")
        self.btn_next.setFixedWidth(32)
        self.btn_next.clicked.connect(self._next_frame)
        self.frame_spin = QSpinBox()
        self.frame_spin.setProperty("compactSpin", True)
        self.frame_spin.setRange(1, 1)
        self.frame_spin.setKeyboardTracking(False)
        self.frame_spin.ensurePolished()
        self.frame_spin.setFixedWidth(self.frame_spin.minimumSizeHint().width())
        self.frame_spin.valueChanged.connect(self._on_frame_spin)
        strip_row.addWidget(self.btn_prev)
        strip_row.addWidget(self.frame_list, 1)
        strip_row.addWidget(self.btn_next)
        strip_row.addWidget(self.frame_spin)
        strip_layout.addLayout(strip_row)
        self.frame_slider = QSlider(Qt.Orientation.Horizontal)
        self.frame_slider.setRange(0, 0)
        self.frame_slider.setSingleStep(1)
        self.frame_slider.setPageStep(1)
        self.frame_slider.setToolTip(trans.t("retouch_stack_hint"))
        self.frame_slider.valueChanged.connect(self._on_frame_slider)
        strip_layout.addWidget(self.frame_slider)
        self._size_filmstrip(_STRIP_EDGE)
        strip.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        register_help_target(strip, "retouch_filmstrip")

        status = QVBoxLayout()
        status.setContentsMargins(6, 0, 6, 0)
        status.setSpacing(2)
        status_row = QHBoxLayout()
        self.lbl_coords = QLabel("")
        self.lbl_frame_status = QLabel("")
        self.lbl_state = QLabel("")
        self.lbl_state.setWordWrap(True)
        self.lbl_undo_status = QLabel("")
        self.lbl_undo_status.setProperty("controlId", "retouch_undo_status")
        self.lbl_undo_status.setWordWrap(True)
        self.lbl_state.setSizePolicy(QSizePolicy.Policy.Expanding,
                                     QSizePolicy.Policy.Preferred)
        status_row.addWidget(self.lbl_coords)
        status_row.addWidget(self.lbl_frame_status, 1)
        status_row.addWidget(self.lbl_state)
        status.addLayout(status_row)
        status.addWidget(self.lbl_undo_status)

        outer.addLayout(top)
        outer.addWidget(toolbar)
        outer.addWidget(self.splitter, 1)
        outer.addWidget(strip)
        outer.addLayout(status)

        self._stroke_lock_widgets = [
            self.btn_undo, self.btn_redo, self.btn_save_checkpoint,
            self.btn_load_checkpoint, self.btn_save_project, self.btn_before, self.btn_locate_frame,
            self.btn_shortcuts,
            self.frame_list, self.frame_spin, self.frame_slider,
            self.btn_prev, self.btn_next,
            self.rb_source, self.rb_restore, self.rb_exposure, self.rb_clone,
            self.num_exposure, self.num_diameter, self.num_hardness, self.num_opacity,
            self.num_color_tolerance, self.num_brightness, self.chk_auto_brightness,
            self.spin_offset_x, self.spin_offset_y, self.btn_auto_align, self.btn_reset_offset,
            self.rb_clone_area, self.rb_clone_pattern, self.btn_pick_clone,
            self.chk_sharp, self.chk_depth_map, self.depth_overlay_controls,
            self.btn_restore_all, self.btn_tones, self.btn_auto_bg, self.chk_missing,
            self.btn_save_missing, self.btn_apply,
        ]

    def _size_filmstrip(self, size):
        view = self.frame_list
        label_height = max(18, view.fontMetrics().height() + 4)
        grid_height = size + label_height + 12
        scrollbar_height = max(14, view.horizontalScrollBar().sizeHint().height())
        list_height = grid_height + scrollbar_height + 6
        view.setIconSize(QSize(size, size))
        view.setGridSize(QSize(size + 16, grid_height))
        view.setFixedHeight(list_height)
        self._filmstrip.setFixedHeight(list_height + max(20, self.frame_slider.sizeHint().height()) + 8)

    def _zoom_filmstrip(self, event):
        from utils.settings_store import RETOUCH_FILMSTRIP_SIZE_KEY, get_settings

        delta = event.angleDelta().y() or event.pixelDelta().y()
        if not delta:
            return
        view = self.frame_list
        size = view.iconSize().width()
        steps = max(1, abs(delta) // 120)
        target = size + (_FILMSTRIP_SIZE_STEP * steps if delta > 0 else -_FILMSTRIP_SIZE_STEP * steps)
        target = max(_FILMSTRIP_SIZE_MIN, min(_FILMSTRIP_SIZE_MAX, target))
        if target != size:
            row = view.indexAt(event.position().toPoint()).row()
            self._size_filmstrip(target)
            item = view.item(row) if row >= 0 else view.currentItem()
            if item is not None:
                view.scrollToItem(item, QAbstractItemView.ScrollHint.PositionAtCenter)
            get_settings().setValue(RETOUCH_FILMSTRIP_SIZE_KEY, target)

    # ---------------------------------------------------------- lifecycle
    def _restore_geometry(self) -> None:
        from utils.settings_store import RETOUCH_FILMSTRIP_SIZE_KEY, get_settings
        settings = get_settings()
        try:
            size = settings.value(RETOUCH_FILMSTRIP_SIZE_KEY, _STRIP_EDGE, type=int)
        except (TypeError, ValueError):
            size = _STRIP_EDGE
        self._size_filmstrip(max(_FILMSTRIP_SIZE_MIN, min(_FILMSTRIP_SIZE_MAX, size)))
        geometry = settings.value("retouch/geometry")
        restored = False
        if geometry is not None:
            restored = self.restoreGeometry(geometry)
        screen = self.screen() or QApplication.primaryScreen()
        if screen is not None:
            available = screen.availableGeometry()
            style = self.style()
            frame = style.pixelMetric(QStyle.PixelMetric.PM_DefaultFrameWidth, None, self)
            title = style.pixelMetric(QStyle.PixelMetric.PM_TitleBarHeight, None, self)
            max_width = max(1, available.width() - 2 * frame)
            max_height = max(1, available.height() - title - 2 * frame)
            self.setMinimumSize(min(900, max_width), min(600, max_height))
            if not restored:
                self.resize(min(1280, max(900, available.width() - 80)),
                            min(820, max(600, available.height() - 100)))
            self.resize(min(self.width(), max_width), min(self.height(), max_height))
        state = settings.value("retouch/splitter")
        if state is not None:
            self.splitter.restoreState(state)
            sizes = self.splitter.sizes()
            if len(sizes) >= 2 and min(sizes[:2]) == 0:
                self.splitter.setSizes([1, 1, max(240, sizes[2])])

    def _save_geometry(self) -> None:
        try:
            from utils.settings_store import get_settings
            settings = get_settings()
            if not self.isFullScreen():
                settings.setValue("retouch/geometry", self.saveGeometry())
            settings.setValue("retouch/splitter", self.splitter.saveState())
        except Exception:
            pass

    def _install_filters(self) -> None:
        self.installEventFilter(self)
        for widget in self.findChildren(QWidget):
            widget.installEventFilter(self)

    def _populate_frames(self) -> None:
        self.frame_list.blockSignals(True)
        self.frame_list.clear()
        for index, frame in enumerate(self.doc.frames):
            item = QListWidgetItem(str(index + 1))
            item.setToolTip(frame.name)
            item.setTextAlignment(Qt.AlignmentFlag.AlignHCenter
                                  | Qt.AlignmentFlag.AlignBottom)
            self.frame_list.addItem(item)
        self.frame_list.blockSignals(False)
        self.frame_spin.setRange(1, max(1, self.doc.frame_count))
        self.frame_spin.setSuffix(f" / {max(1, self.doc.frame_count)}")
        self.frame_spin.ensurePolished()
        spin_text_w = self.frame_spin.fontMetrics().horizontalAdvance(
            f"{max(1, self.doc.frame_count)} / {max(1, self.doc.frame_count)}")
        self.frame_spin.setFixedWidth(max(
            self.frame_spin.minimumSizeHint().width(),
            spin_text_w + 38))
        self.frame_slider.blockSignals(True)
        self.frame_slider.setRange(0, max(0, self.doc.frame_count - 1))
        self.frame_slider.setValue(self.doc.frame_index)
        self.frame_slider.blockSignals(False)

    def _update_titles(self) -> None:
        depth = "16-bit" if self.doc.base.dtype == np.uint16 else (
            "8-bit" if self.doc.base.dtype == np.uint8 else str(self.doc.base.dtype))
        text = (f"{self.record.display_label} · {self.doc.width}×{self.doc.height}"
                f" · {depth}")
        self._full_title = text
        self._elide_title()
        self.lbl_title.setToolTip(text)
        self.lbl_result_header.setText(trans.t("retouch_result_title"))
        self.lbl_result_header.setToolTip(self.record.display_label)
        self._update_source_summary()
        self._update_dirty_ui()

    def _update_source_summary(self) -> None:
        """Compact provenance: method, registration, frame count and domain.

        The information was already recorded in RenderContext, but the header
        only showed the output name, size and depth, so a ROI paste and a full
        registration looked identical.
        """
        label = getattr(self, "lbl_source_summary", None)
        if label is None:
            return
        context = getattr(self.record, "context", None)
        parts = []
        algorithm = getattr(context, "algorithm", "") if context else ""
        if algorithm:
            parts.append(str(algorithm))
        alignment = getattr(context, "alignment", "") if context else ""
        parts.append(trans.t("retouch_source_aligned") if alignment
                     and alignment != "none"
                     else trans.t("retouch_source_unaligned"))
        count = int(getattr(context, "source_count", 0) or 0) if context else 0
        if count:
            parts.append(trans.t("retouch_source_frames").format(n=count))
        roi = getattr(context, "roi_rect", None) if context else None
        parts.append(trans.t("retouch_source_roi") if roi
                     else trans.t("retouch_source_full"))
        label.setText(" · ".join(parts))
        details = [self.record.display_label]
        if context is not None:
            details.extend(frame.name for frame in context.frames)
            if context.roi_rect:
                details.append(f"ROI: {context.roi_rect}")
        label.setToolTip("\n".join(details))
        if self.doc.frame_count:
            frame = self.doc.active_frame
            self.lbl_source_header.setToolTip(
                f"{os.path.basename(frame.name)}")

    def _elide_title(self) -> None:
        if self._closing or not is_qobject_alive(self) or not hasattr(self, "_full_title"):
            return
        width = max(120, self.lbl_title.width())
        self.lbl_title.setText(self.lbl_title.fontMetrics().elidedText(
            self._full_title, Qt.TextElideMode.ElideMiddle, width))

    # -------------------------------------------------------------- frame
    def _select_frame(self, index: int, initial: bool = False) -> None:
        if not initial and (self.doc.stroke_active or
                            (index == self.doc.frame_index and self._source_ready)):
            return
        if not self.doc.set_frame(index):
            return
        index = self.doc.frame_index
        self._syncing_frames = True
        self.frame_list.setCurrentRow(index)
        self.frame_spin.setValue(index + 1)
        self.frame_slider.setValue(index)
        self._syncing_frames = False
        self.btn_prev.setEnabled(index > 0)
        self.btn_next.setEnabled(index < self.doc.frame_count - 1)
        frame = self.doc.frames[index]
        self.lbl_source_header.setText(trans.t("retouch_frame").format(
            i=index + 1, n=self.doc.frame_count,
            name=os.path.basename(frame.name)) + "…")
        self.lbl_source_header.setToolTip(os.path.basename(frame.name))
        self._source_ready = False
        self._source_published = None
        self._source_loading = True
        # Keep the previous frame's pixels (and their geometry) on screen until
        # the new frame's preview or decode replaces them, so scrubbing does not
        # blank the canvas. _source_published stays None, so nothing can be
        # painted from the stale image.
        preview = self._navigation_preview(index)
        if preview is not None:
            self._set_source_display(preview, None)
        self.source_canvas.update()
        self.result_canvas.update()
        if self._source_worker is not None:
            self._source_worker.requestInterruption()
        self._source_request += 1
        self._update_controls()
        self._update_status()
        # Let continuous scrubbing settle before starting another native decode.
        if index in self._display_proxy_cache:
            self._source_timer.start(0)
        else:
            self._source_timer.start(0 if initial else 30)

    def _on_frame_selected(self, row: int) -> None:
        if self._syncing_frames or row < 0:
            return
        self._select_frame(row)

    def _on_frame_spin(self, value: int) -> None:
        if self._syncing_frames:
            return
        self._select_frame(int(value) - 1)

    def _on_frame_slider(self, value: int) -> None:
        if self._syncing_frames:
            return
        self._select_frame(int(value))

    def _prev_frame(self) -> None:
        self._select_frame(self.doc.frame_index - 1)

    def _next_frame(self) -> None:
        self._select_frame(self.doc.frame_index + 1)

    # ------------------------------------------------------------- display
    def _display_image(self, image, metadata=...):
        if metadata is ...:
            metadata = getattr(self.record.context, 'linear_dng_metadata', None)
        return _display_retouch_image(image, metadata)

    def _remember_display_proxy(self, index: int, display, valid, masked_display) -> None:
        if display is None:
            return
        budget = 64 * 1024 * 1024
        entry = (display, valid, masked_display)
        entry_bytes = (
            int(display.nbytes)
            + (int(valid.nbytes) if valid is not None else 0)
            + (int(masked_display.nbytes) if masked_display is not None else 0)
        )
        if entry_bytes > budget:
            return
        prev = self._display_proxy_cache.pop(index, None)
        if prev is not None:
            p_disp, p_val, p_mask = prev
            self._display_proxy_cache_bytes -= (
                int(p_disp.nbytes)
                + (int(p_val.nbytes) if p_val is not None else 0)
                + (int(p_mask.nbytes) if p_mask is not None else 0)
            )
        self._display_proxy_cache[index] = entry
        self._display_proxy_cache_bytes += entry_bytes
        while len(self._display_proxy_cache) > 1 and self._display_proxy_cache_bytes > budget:
            _, (ev_disp, ev_val, ev_mask) = self._display_proxy_cache.popitem(last=False)
            self._display_proxy_cache_bytes -= (
                int(ev_disp.nbytes)
                + (int(ev_val.nbytes) if ev_val is not None else 0)
                + (int(ev_mask.nbytes) if ev_mask is not None else 0)
            )

    def _finish_source_request(self) -> None:
        if self._closing or self._source_ready or self._source_worker is not None:
            return
        from core.source_frames import ProcessedFrame, SourceFrame as LazySourceFrame

        index = self.doc.frame_index
        request = self._source_request
        cached = self._display_proxy_cache.get(index)
        if cached is not None:
            self._display_proxy_cache.move_to_end(index)
            display, valid, masked_display = cached
            self._source_loading = False
            self._set_source_display(display, valid, masked_display=masked_display)
            self._source_ready = True
            self._source_published = (index, request, self.doc.active_frame.frame_id, valid)
            self.source_canvas.update()
            self.result_canvas.update()
            frame = self.doc.frames[index]
            self.lbl_source_header.setText(trans.t("retouch_frame").format(
                i=index + 1, n=self.doc.frame_count,
                name=os.path.basename(frame.name)))
            self._update_controls()
            self._update_status()
            return

        metadata = getattr(self.record.context, 'linear_dng_metadata', None)
        frame = self.doc.frames[index]
        is_lazy = isinstance(frame.image, (LazySourceFrame, ProcessedFrame))
        large_lazy = is_lazy and (
            int(getattr(frame.image, 'nbytes', 0) or 0) > 8 * 1024 * 1024
            or max(frame.height, frame.width) > 2048
        )
        display_edge = max(1024, self._display_preview_edge()) if (
            large_lazy or max(frame.height, frame.width) > 2048
        ) else 0
        worker = _SourceWorker(self.doc.frames[index], index, request, metadata,
                               self.doc.prepared_source(index), self._source_develop_threads(metadata),
                               navigation_edge=(0 if self._navigation_preview(index) is not None
                                                else self._display_preview_edge()),
                               proxy_only=large_lazy,
                               display_edge=display_edge)
        self._source_worker = worker
        self._source_loading = True
        self._update_controls()
        _SOURCE_WORKERS.add(worker)
        dialog_ref = weakref.ref(self)
        def finished():
            _SOURCE_WORKERS.discard(worker)
            dialog = dialog_ref()
            try:
                if dialog is not None:
                    dialog._source_finished(worker)
            finally:
                worker.input_frame = worker.prepared = worker.pixels = None
                worker.display = worker.masked_display = worker.valid = worker.error = worker.navigation = None
                worker.deleteLater()

        def preview_ready(request, index, display):
            dialog = dialog_ref()
            if dialog is not None:
                dialog._source_preview_ready(request, index, display)
        worker.preview_ready.connect(preview_ready)
        worker.finished.connect(finished)
        worker.start()

    def _navigation_preview(self, index):
        preview = self.doc.source_navigation_previews[index]
        return preview if preview is not None else self._display_previews.get(index)

    def _display_preview_edge(self) -> int:
        from core.source_frames import PREVIEW_EDGE
        from utils.retouch import _navigation_edge
        return max(1, min(PREVIEW_EDGE, _navigation_edge(self.doc.frames)))

    def _remember_display_preview(self, index, display) -> None:
        if display is None or self._navigation_preview(index) is not None:
            return
        from utils.retouch import _NAVIGATION_PREVIEW_BYTES
        used = sum(p.nbytes for p in self.doc.source_navigation_previews if p is not None)
        if used + self._display_preview_bytes + display.nbytes > _NAVIGATION_PREVIEW_BYTES:
            return
        self._display_previews[index] = display
        self._display_preview_bytes += display.nbytes

    def _source_preview_ready(self, request, index, display) -> None:
        if (self._closing or request != self._source_request
                or index != self.doc.frame_index or self._source_ready):
            return
        self._remember_display_preview(index, display)
        # Approximate pixels for orientation only: _source_published stays None
        # until the full-resolution frame arrives, so nothing samples them.
        self._set_source_display(display, None)
        self.source_canvas.update()
        self.result_canvas.update()

    def _source_develop_threads(self, metadata) -> int:
        """Apply the user's thread setting to the selected frame's RAW development."""
        if metadata is None:
            return 1
        configured = getattr(self.window_main, 'thread_count', 0)
        try:
            configured = int(configured or 0)
        except (TypeError, ValueError):
            configured = 0
        if configured > 0:
            return configured
        try:
            from utils.platform_utils import cpu_limits
            return max(1, int(cpu_limits()[0] or 1))
        except Exception:
            return 1

    def _source_finished(self, worker):
        if self._source_worker is not worker:
            return
        self._source_worker = None
        if self._closing:
            return
        if worker.request != self._source_request or worker.index != self.doc.frame_index:
            if not self._source_timer.isActive():
                self._finish_source_request()
            return
        self._remember_display_preview(worker.index, worker.navigation)
        self._source_loading = False
        if worker.error is not None or worker.display is None:
            if self._source_display_index != worker.index:
                self._clear_source_display()
            if worker.error is not None:
                self._set_notice(trans.t('retouch_source_failed').format(error=str(worker.error)))
            self._update_controls()
            return
        if worker.pixels is not None:
            self.doc.retain_prepared_source(worker.index, worker.pixels, worker.valid)
        display_valid = worker.display_valid if worker.display_valid is not None else worker.valid
        self._remember_display_proxy(worker.index, worker.display, display_valid, worker.masked_display)
        if self.doc.source_previews[worker.index] is None:
            self.doc.source_previews[worker.index] = thumbnail_bgr(worker.display, _STRIP_EDGE)
            self._filmstrip_delegate.invalidate(worker.index)
            self.frame_list.viewport().update()
        self._set_source_display(worker.display, display_valid, masked_display=worker.masked_display)
        self._source_ready = True
        self._source_published = (worker.index, worker.request, self.doc.active_frame.frame_id, display_valid)
        self.source_canvas.update()
        self.result_canvas.update()
        frame = self.doc.frames[worker.index]
        self.lbl_source_header.setText(trans.t("retouch_frame").format(
            i=worker.index + 1, n=self.doc.frame_count,
            name=os.path.basename(frame.name)))
        self._update_controls()
        self._update_status()

    def _clear_source_display(self) -> None:
        self._source_qimage = None
        self._pure_source_qimage = None
        self._source_display = None
        self._source_clean_display = None
        self._source_masked_display = None
        self._source_valid = None
        self._source_geometry = None
        self._source_display_index = None
        self.source_canvas.update()
        if self.preview_mode == "source":
            self.result_canvas.update()

    def _set_source_display(self, display, valid, *, masked_display=None):
        if display.ndim == 2:
            display = cv2.cvtColor(display, cv2.COLOR_GRAY2BGR)
        elif display.shape[2] == 4:
            display = cv2.cvtColor(display, cv2.COLOR_BGRA2BGR)
        self._source_clean_display = np.ascontiguousarray(display)
        self._source_masked_display = masked_display
        self._source_valid = valid
        frame = self.doc.active_frame
        self._source_geometry = (frame.width, frame.height, frame.offset_x, frame.offset_y)
        self._source_display_index = self.doc.frame_index
        self._pure_source_qimage = _qimage_from_bgr(self._source_clean_display, copy=False)
        self._render_source_overlay()

    def _render_source_overlay(self):
        display = self._source_clean_display
        if display is None:
            return
        sharp_heat = None
        if self.chk_sharp.isChecked() and self._sharpness_maps:
            sharp_heat = self._sharpness_maps.get(self._source_display_index)
        if sharp_heat is not None:
            heat = cv2.resize(sharp_heat, (display.shape[1], display.shape[0]),
                              interpolation=cv2.INTER_LINEAR)
            display = cv2.addWeighted(display, 0.45, heat, 0.55, 0)
            if self._source_valid is not None:
                display = display.copy()
                display[~self._source_valid] = (80, 80, 160)
        elif self._source_valid is not None:
            if self._source_masked_display is not None:
                display = self._source_masked_display
            else:
                display = display.copy()
                display[~self._source_valid] = (80, 80, 160)
        self._source_display = display
        self._source_qimage = (self._pure_source_qimage if display is self._source_clean_display
                               else _qimage_from_bgr(display, copy=False))
        self.source_canvas.update()
        if self.preview_mode == "source":
            self.result_canvas.update()

    def _refresh_before_display(self, display=None) -> None:
        if display is None:
            display = self._display_image(self.doc.base)
            if display.ndim == 2:
                display = cv2.cvtColor(display, cv2.COLOR_GRAY2BGR)
        self._before_qimage = _qimage_from_bgr(display)

    def _refresh_result_display(self, display=None) -> None:
        if display is None:
            display = self._tint_missing(self._display_image(self.doc.working))
            if display.ndim == 2:
                display = cv2.cvtColor(display, cv2.COLOR_GRAY2BGR)
        self._result_display = np.ascontiguousarray(display)
        self._result_qimage = _qimage_from_bgr(self._result_display, copy=False)
        self.result_canvas.update()
        self._update_status()

    def _patch_result(self, rect) -> None:
        if self._result_qimage is None or self._result_display is None:
            self._refresh_result_display()
            return
        x0, y0, x1, y1 = rect
        missing_on = self.doc.background_fill is not None and self.chk_missing.isChecked()
        if self._result_display is self.doc.working and not missing_on:
            # uint8 fast path: working was updated in place; wrap pointer to bump cacheKey.
            self._result_qimage = _qimage_from_bgr(self._result_display, copy=False)
        else:
            patch = self.doc.working[y0:y1, x0:x1]
            display = self._display_image(patch)
            if self._result_display.ndim == 3 and display.ndim == 2:
                display = cv2.cvtColor(display, cv2.COLOR_GRAY2BGR)
            display = self._tint_missing(display, (y0, y1, x0, x1))
            self._result_display[y0:y1, x0:x1] = display
            self._result_qimage = _qimage_from_bgr(self._result_display, copy=False)
        self.result_canvas.update(
            self.result_canvas.widget_rect_for_image_rect(rect))

    def canvas_image(self, role: str):
        """(qimage, width, height, offset_x, offset_y) for one canvas."""
        if role == "source":
            if self._source_qimage is None:
                return None, 0, 0, 0, 0
            return (self._source_qimage, *self._source_geometry)
        if self.preview_mode == "before":
            return (self._before_qimage, self.doc.width, self.doc.height, 0, 0)
        if self.preview_mode == "source":
            if self._source_qimage is None:
                return None, 0, 0, 0, 0
            return (self._pure_source_qimage, *self._source_geometry)
        return (self._result_qimage, self.doc.width, self.doc.height, 0, 0)

    # --------------------------------------------------------------- zoom
    def _fit(self) -> None:
        if self._closing or self.doc is None or not is_qobject_alive(self) or self.doc.stroke_active:
            return
        self.view.center = QPointF(self.doc.width / 2.0, self.doc.height / 2.0)
        self.view.fit = True
        scales = []
        for canvas in (self.source_canvas, self.result_canvas):
            if not canvas.isVisible() or canvas.width() < 2 or canvas.height() < 2:
                continue
            scales.append(min((canvas.width() - 6) / float(self.doc.width),
                              (canvas.height() - 6) / float(self.doc.height)))
        if scales:
            self.view.scale = max(1e-6, min(scales))
        self._update_views()

    def _zoom_100(self) -> None:
        if self.doc.stroke_active:
            return
        dpr = max(1.0, self.result_canvas.devicePixelRatioF())
        self.view.fit = False
        self.view.scale = 1.0 / dpr
        self._update_views()

    def _zoom_step(self, direction: int) -> None:
        """Keyboard zoom around the canvas centre (same clamp as the wheel)."""
        if self.doc.stroke_active:
            return
        canvas = self.result_canvas
        centre = QPointF(canvas.width() / 2.0, canvas.height() / 2.0)
        self.zoom_at(canvas, centre, 1.25 if direction > 0 else 0.8)

    def zoom_at(self, canvas: _RetouchCanvas, pos: QPointF,
                factor: float) -> None:
        if self.doc.stroke_active:
            return
        old = self.view.scale
        dpr = max(1.0, canvas.devicePixelRatioF())
        new = min(max(old * factor, 0.05 / dpr), 16.0 / dpr)
        if abs(new - old) < 1e-9:
            return
        before = canvas.widget_to_image(pos)
        self.view.scale = new
        self.view.fit = False
        after = canvas.widget_to_image(pos)
        self.view.center += before - after
        self._update_views()

    def pan_by(self, dx: float, dy: float) -> None:
        if self.doc.stroke_active or self.view.scale <= 0:
            return
        self.view.center -= QPointF(dx / self.view.scale, dy / self.view.scale)
        self.view.fit = False
        self._update_views()

    def _update_views(self) -> None:
        self.source_canvas.update()
        self.result_canvas.update()
        self._update_status()

    def canvas_resized(self) -> None:
        if not self._ui_ready or self._closing or self.doc is None or not is_qobject_alive(self):
            return
        if self.view.fit:
            self._fit()
        else:
            self._update_status()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if not self._ui_ready:
            return
        self._elide_title()
        QTimer.singleShot(0, self._elide_title)
        if self.view.fit:
            self._fit()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not self._ui_ready:
            return
        QTimer.singleShot(0, self._elide_title)
        QTimer.singleShot(0, self._fit)

    # -------------------------------------------------------------- cursor
    def set_cursor(self, x: float, y: float) -> None:
        old = [canvas.cursor_rect() for canvas in (self.source_canvas, self.result_canvas)]
        self.cursor_pos = QPointF(x, y)
        for canvas, rect in zip((self.source_canvas, self.result_canvas), old):
            dirty = rect.united(canvas.cursor_rect())
            if not dirty.isEmpty():
                canvas.update(dirty)
        self._update_tolerance_swatch()
        self._update_status()

    def clear_cursor(self) -> None:
        if self.cursor_pos is None:
            return
        old = [canvas.cursor_rect() for canvas in (self.source_canvas, self.result_canvas)]
        self.cursor_pos = None
        for canvas, rect in zip((self.source_canvas, self.result_canvas), old):
            if not rect.isEmpty():
                canvas.update(rect)
        self._update_tolerance_swatch()
        self._update_status()

    def _sample_rgb_at(self, x: float, y: float):
        if self.doc is None or not self.image_contains(x, y):
            return None
        bgr = self.doc._sample_color_255(x, y)
        if len(bgr) >= 3:
            return (int(round(bgr[2])), int(round(bgr[1])), int(round(bgr[0])))
        v = int(round(bgr[0])) if bgr else 0
        return (v, v, v)

    def _update_tolerance_swatch(self) -> None:
        swatch = getattr(self, "color_tolerance_swatch", None)
        if swatch is None or self.doc is None:
            return
        active = self.doc.tool == "source" and self.doc.color_tolerance > 0
        if not active:
            swatch.set_swatch(None, locked=False, active=False)
            swatch.setToolTip(trans.t("retouch_color_swatch_empty"))
            return
        if (self.doc.stroke_active and self.doc._stroke is not None
                and "tolerance_ref" in self.doc._stroke):
            ref = self.doc._stroke["tolerance_ref"]
            if len(ref) >= 3:
                rgb = (int(round(ref[2])), int(round(ref[1])), int(round(ref[0])))
            else:
                v = int(round(ref[0])) if ref else 0
                rgb = (v, v, v)
            self._last_tolerance_rgb = rgb
            swatch.set_swatch(rgb, locked=True, active=True)
            swatch.setToolTip(trans.t("retouch_color_swatch_active").format(r=rgb[0], g=rgb[1], b=rgb[2]))
            return
        rgb = None
        if self.cursor_pos is not None and self.image_contains(self.cursor_pos.x(), self.cursor_pos.y()):
            rgb = self._sample_rgb_at(self.cursor_pos.x(), self.cursor_pos.y())
            if rgb is not None:
                self._last_tolerance_rgb = rgb
        else:
            rgb = self._last_tolerance_rgb
        if rgb is not None:
            swatch.set_swatch(rgb, locked=False, active=True)
            swatch.setToolTip(trans.t("retouch_color_swatch_preview").format(r=rgb[0], g=rgb[1], b=rgb[2]))
        else:
            swatch.set_swatch(None, locked=False, active=True)
            swatch.setToolTip(trans.t("retouch_color_swatch_empty"))

    def image_contains(self, x: float, y: float) -> bool:
        return 0 <= x < self.doc.width and 0 <= y < self.doc.height

    def source_frame_contains(self, x: float, y: float) -> bool:
        return self.doc.active_frame.contains(x, y)

    def _has_current_source(self):
        published = self._source_published
        return (self._source_ready and not self._source_loading and published is not None
                and published[0] == self.doc.frame_index and published[1] == self._source_request
                and published[2] == self.doc.active_frame.frame_id)

    def live_clone_source_point(self):
        if self.doc is None or self.doc.tool != "clone" or self.doc.clone_origin is None:
            return None
        if (self.doc.stroke_active and self.doc._stroke is not None
                and self.doc._stroke.get("clone_mode") == "area"
                and self.cursor_pos is not None):
            origin = self.doc._stroke["clone_origin"]
            start = self.doc._stroke["points"][0]
            return (self.cursor_pos.x() + (origin[0] - start[0]),
                    self.cursor_pos.y() + (origin[1] - start[1]))
        return self.doc.clone_origin

    def cursor_source_valid(self) -> bool:
        if self.cursor_pos is None:
            return True
        x, y = self.cursor_pos.x(), self.cursor_pos.y()
        if not self.image_contains(x, y):
            return False
        if self.doc.tool == "clone":
            return self.doc.clone_origin is not None
        if self.doc.tool != 'source':
            return True
        if not self._has_current_source():
            return False
        frame, mask = self.doc.active_frame, self._source_published[3]
        sx = x - self.doc.source_offset_x
        sy = y - self.doc.source_offset_y
        if not frame.contains(sx, sy):
            return False
        if mask is None:
            return True
        lx, ly = frame.local_point(sx, sy)
        mh, mw = mask.shape[:2]
        if (mh, mw) != (frame.height, frame.width):
            mx = min(mw - 1, max(0, int(lx * mw / max(1, frame.width))))
            my = min(mh - 1, max(0, int(ly * mh / max(1, frame.height))))
            return bool(mask[my, mx])
        return bool(mask[int(ly), int(lx)])

    def _update_status(self) -> None:
        if self._closing or self.doc is None or not is_qobject_alive(self):
            return
        dpr = max(1.0, self.result_canvas.devicePixelRatioF())
        percent = int(round(self.view.scale * dpr * 100))
        self.lbl_zoom.setText(trans.t("retouch_zoom_level").format(percent=percent))
        if self.cursor_pos is None:
            self.lbl_coords.setText("")
        else:
            self.lbl_coords.setText(
                f"x: {int(self.cursor_pos.x())}  y: {int(self.cursor_pos.y())}")
        frame = self.doc.active_frame
        self.lbl_frame_status.setText(trans.t("retouch_frame").format(
            i=self.doc.frame_index + 1, n=self.doc.frame_count,
            name=os.path.basename(frame.name)))
        tool = trans.t({"source": "retouch_tool_source", "restore": "retouch_tool_restore",
                        "exposure": "retouch_tool_exposure",
                        "clone": "retouch_tool_clone"}[self.doc.tool])
        if self.doc.tool == 'source' and self._source_loading:
            tool = self.lbl_source_header.text()
        elif self.doc.tool == "clone" and self.doc.clone_origin is None:
            tool = trans.t("retouch_clone_origin_unset")
        elif self.cursor_pos is not None and self.doc.tool == "source" and not self.cursor_source_valid():
            sx = self.cursor_pos.x() - self.doc.source_offset_x
            sy = self.cursor_pos.y() - self.doc.source_offset_y
            tool = (trans.t("retouch_source_roi") + " · "
                    if not frame.contains(sx, sy) else "")
            tool += trans.t("retouch_source_unavailable")
        self.lbl_state.setText(self._notice or tool)

    def _set_notice(self, text: str) -> None:
        if self._closing or self.doc is None:
            return
        self._notice = text
        self._update_status()
        self._notice_timer.stop()
        self._notice_timer.start(7000)

    def _clear_notice(self) -> None:
        self._notice = ""
        if self._closing or self.doc is None:
            return
        self._update_status()

    # -------------------------------------------------------------- brush
    def _set_tool(self, tool: str) -> None:
        if self.doc.stroke_active or not self.doc.set_tool(tool):
            self._sync_tool_buttons()
            return
        if tool != "clone" and self._picking_clone_origin:
            self._picking_clone_origin = False
            self.btn_pick_clone.blockSignals(True)
            self.btn_pick_clone.setChecked(False)
            self.btn_pick_clone.blockSignals(False)
        self._sync_tool_buttons()
        self._update_tolerance_swatch()
        self._update_status()
        self.source_canvas.update()
        self.result_canvas.update()
        # Show only controls that apply to the active tool so the sidebar stays clean.
        self._update_controls()

    def _show_shortcuts(self) -> None:
        dialog = QDialog(self)
        dialog.setWindowTitle(trans.t('retouch_shortcuts_help'))
        dialog.setProperty('controlId', 'retouch_shortcuts_dialog')
        root = QVBoxLayout(dialog)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        page = QWidget()
        content = QVBoxLayout(page)
        note = QLabel(trans.t('retouch_shortcut_scope'))
        note.setWordWrap(True)
        content.addWidget(note)
        groups = (
            ('retouch_shortcut_navigation', (
                ('F', 'retouch_fit'), ('1', 'retouch_zoom_100'),
                ('+ / −', 'retouch_shortcut_zoom'),
                (', / .', 'retouch_shortcut_frames'),
                ('F9', 'retouch_locate_frame_hint'),
                ('F11', 'compare_fullscreen'))),
            ('retouch_tools', (
                ('B', 'retouch_tool_source'), ('E', 'retouch_tool_restore'),
                ('S', 'retouch_tool_clone'),
                (chr(_EXPOSURE_KEY), 'retouch_tool_exposure'),
                ('Alt + Click', 'retouch_clone_pick_hint'),
                ('Shift + ↑↓←→', 'retouch_local_offset_hint'),
                ('[ / ]', 'retouch_diameter'),
                (trans.t('retouch_shortcut_ctrl_wheel'), 'retouch_diameter'),
                (trans.t('retouch_shortcut_left_drag'), 'retouch_shortcut_paint'))),
            ('retouch_shortcut_preview', (
                ('Tab', 'retouch_shortcut_before'), ('Alt', 'retouch_shortcut_source'),
                (trans.t('retouch_shortcut_wheel'), 'retouch_shortcut_zoom'),
                (trans.t('retouch_shortcut_pan_keys'), 'retouch_shortcut_pan'))),
            ('retouch_shortcut_actions', (
                (chr(_TONES_KEY), 'retouch_tones_title'),
                (chr(_AUTO_BACKGROUND_KEY), 'retouch_auto_bg'),
                ('Ctrl+Z', 'retouch_undo'), ('Ctrl+Y / Ctrl+Shift+Z', 'retouch_redo'),
                (_CHECKPOINT_SAVE_KEY, 'retouch_checkpoint_save'),
                (_CHECKPOINT_LOAD_KEY, 'retouch_checkpoint_load'),
                ('Ctrl+Enter', 'retouch_apply'), ('Esc', 'retouch_shortcut_escape'))),
        )
        for title, entries in groups:
            heading = QLabel(trans.t(title))
            font = heading.font()
            font.setBold(True)
            heading.setFont(font)
            content.addWidget(heading)
            grid = QGridLayout()
            grid.setHorizontalSpacing(20)
            grid.setVerticalSpacing(8)
            grid.setColumnStretch(1, 1)
            for row, (keys, key) in enumerate(entries):
                shortcut, description = QLabel(keys), QLabel(trans.t(key))
                shortcut.setTextFormat(Qt.TextFormat.PlainText)
                description.setWordWrap(True)
                grid.addWidget(shortcut, row, 0, Qt.AlignmentFlag.AlignTop)
                grid.addWidget(description, row, 1)
            content.addLayout(grid)
        content.addStretch()
        scroll.setWidget(page)
        root.addWidget(scroll, 1)
        close = QPushButton(trans.t('dialog_close'))
        close.clicked.connect(dialog.accept)
        root.addWidget(close, 0, Qt.AlignmentFlag.AlignRight)
        dialog.resize(680, 650)
        dialog.exec()
        dialog.deleteLater()


    def _sync_tool_buttons(self) -> None:
        self._syncing_tools = True
        self.rb_source.setChecked(self.doc.tool == "source")
        self.rb_restore.setChecked(self.doc.tool == "restore")
        self.rb_exposure.setChecked(self.doc.tool == "exposure")
        self.rb_clone.setChecked(self.doc.tool == "clone")
        self.rb_clone_area.setChecked(self.doc.clone_mode == "area")
        self.rb_clone_pattern.setChecked(self.doc.clone_mode == "pattern")
        if hasattr(self, "lbl_active_tool"):
            tool_key = {
                "source": "retouch_tool_source",
                "restore": "retouch_tool_restore",
                "exposure": "retouch_tool_exposure",
                "clone": "retouch_tool_clone",
            }.get(self.doc.tool, "retouch_tool_source")
            self.lbl_active_tool.setText(trans.t(tool_key))
        self._syncing_tools = False

    def _on_exposure_changed(self, value: int) -> None:
        if not self.doc.stroke_active:
            self.doc.exposure = value / 100.0

    def _on_color_tolerance_changed(self, value: int) -> None:
        if not self.doc.stroke_active:
            self.doc.set_color_tolerance(value)
            self._update_brush_labels()
            self._update_tolerance_swatch()

    def _on_brightness_changed(self, value: int) -> None:
        if not self.doc.stroke_active:
            self.doc.set_brush_brightness(value)
            self._update_brush_labels()

    def _on_auto_brightness_toggled(self, checked: bool) -> None:
        if not self.doc.stroke_active:
            self.doc.set_brush_auto_brightness(checked)

    def _on_source_offset_changed(self, _value: int = 0) -> None:
        if self.doc.stroke_active:
            return
        self.doc.set_source_offset(self.spin_offset_x.value(), self.spin_offset_y.value())
        self.source_canvas.update()
        self.result_canvas.update()
        self._update_controls()
        self._update_status()

    def _nudge_source_offset(self, dx: int, dy: int) -> None:
        if self.doc.stroke_active or self.doc.tool != "source":
            return
        nx = max(-self.doc.MAX_SOURCE_OFFSET, min(self.doc.MAX_SOURCE_OFFSET, self.doc.source_offset_x + dx))
        ny = max(-self.doc.MAX_SOURCE_OFFSET, min(self.doc.MAX_SOURCE_OFFSET, self.doc.source_offset_y + dy))
        self.spin_offset_x.blockSignals(True)
        self.spin_offset_y.blockSignals(True)
        self.spin_offset_x.setValue(nx)
        self.spin_offset_y.setValue(ny)
        self.spin_offset_x.blockSignals(False)
        self.spin_offset_y.blockSignals(False)
        self.doc.set_source_offset(nx, ny)
        self._set_notice(trans.t("retouch_offset_status").format(x=nx, y=ny))
        self.source_canvas.update()
        self.result_canvas.update()
        self._update_controls()

    def _reset_source_offset(self) -> None:
        if self.doc.stroke_active:
            return
        self.spin_offset_x.blockSignals(True)
        self.spin_offset_y.blockSignals(True)
        self.spin_offset_x.setValue(0)
        self.spin_offset_y.setValue(0)
        self.spin_offset_x.blockSignals(False)
        self.spin_offset_y.blockSignals(False)
        self.doc.reset_source_offset()
        self.source_canvas.update()
        self.result_canvas.update()
        self._update_controls()
        self._update_status()

    def _auto_align_patch(self) -> None:
        if self._action_blocked() or self.doc.tool != "source" or not self._has_current_source():
            return
        if self.cursor_pos is not None and self.image_contains(self.cursor_pos.x(), self.cursor_pos.y()):
            cx, cy = self.cursor_pos.x(), self.cursor_pos.y()
        else:
            cx, cy = self.view.center.x(), self.view.center.y()
        cx = min(self.doc.width - 1, max(0.0, cx))
        cy = min(self.doc.height - 1, max(0.0, cy))
        window = max(64, min(256, self.doc.diameter * 2))
        dx, dy, _resp = self.doc.auto_align_patch(cx, cy, window_size=window)
        self.spin_offset_x.blockSignals(True)
        self.spin_offset_y.blockSignals(True)
        self.spin_offset_x.setValue(dx)
        self.spin_offset_y.setValue(dy)
        self.spin_offset_x.blockSignals(False)
        self.spin_offset_y.blockSignals(False)
        self._set_notice(trans.t("retouch_offset_aligned").format(x=dx, y=dy))
        self.source_canvas.update()
        self.result_canvas.update()
        self._update_controls()

    def _set_clone_mode(self, mode: str) -> None:
        if self.doc.stroke_active or not self.doc.set_clone_mode(mode):
            self._sync_tool_buttons()
            return
        self.result_canvas.update()

    def _toggle_pick_clone(self, checked: bool) -> None:
        self._picking_clone_origin = bool(checked)
        if checked:
            self._set_notice(trans.t("retouch_clone_pick_hint"))

    def _pick_clone_origin(self, x: float, y: float) -> bool:
        if self.doc.stroke_active or not self.doc.set_clone_origin(x, y):
            return False
        self._picking_clone_origin = False
        self.btn_pick_clone.blockSignals(True)
        self.btn_pick_clone.setChecked(False)
        self.btn_pick_clone.blockSignals(False)
        self.lbl_clone_origin.setText(
            trans.t("retouch_clone_origin_set").format(x=int(round(x)), y=int(round(y))))
        self._set_notice(
            trans.t("retouch_clone_origin_set").format(x=int(round(x)), y=int(round(y))))
        self.result_canvas.update()
        self._update_status()
        return True

    def _smooth_scroll_frame_list(self, idx: int) -> None:
        item = self.frame_list.item(idx)
        if item is None:
            return
        hbar = self.frame_list.horizontalScrollBar()
        if hbar is None or hbar.maximum() <= hbar.minimum():
            self.frame_list.scrollToItem(item, QAbstractItemView.ScrollHint.PositionAtCenter)
            return
        item_rect = self.frame_list.visualItemRect(item)
        viewport_w = max(1, self.frame_list.viewport().width())
        target = hbar.value() + item_rect.center().x() - viewport_w // 2
        target = max(hbar.minimum(), min(hbar.maximum(), int(target)))
        if target == hbar.value():
            return
        if self._f9_scroll_anim is not None:
            self._f9_scroll_anim.stop()
        anim = QPropertyAnimation(hbar, b"value", self)
        anim.setDuration(180)
        anim.setStartValue(hbar.value())
        anim.setEndValue(target)
        anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._f9_scroll_anim = anim
        anim.start()

    def _flash_f9_frame_highlight(self, idx: int) -> None:
        self._clear_f9_frame_highlight()
        item = self.frame_list.item(idx)
        if item is None:
            return
        accent = QColor(tokens()["accent"])
        accent.setAlpha(68)
        item.setBackground(QBrush(accent))
        self._f9_flash_row = idx
        if self._f9_flash_timer is not None:
            self._f9_flash_timer.start(1350)

    def _clear_f9_frame_highlight(self) -> None:
        if self._f9_flash_row is None:
            return
        item = self.frame_list.item(self._f9_flash_row)
        if item is not None:
            item.setBackground(QBrush())
        self._f9_flash_row = None

    def _locate_contributing_frame(self) -> Optional[int]:
        if self._action_blocked() or self.doc.frame_count <= 0:
            return None
        prev_focus = self.focusWidget()
        if self.cursor_pos is not None and self.image_contains(self.cursor_pos.x(), self.cursor_pos.y()):
            x, y = self.cursor_pos.x(), self.cursor_pos.y()
        else:
            x = min(self.doc.width - 1, max(0.0, self.view.center.x()))
            y = min(self.doc.height - 1, max(0.0, self.view.center.y()))
        idx = self.doc.locate_contributing_frame(x, y)
        if idx is None:
            self._set_notice(trans.t("retouch_locate_frame_unavailable"))
            return None
        self._select_frame(idx)
        self._smooth_scroll_frame_list(idx)
        self._flash_f9_frame_highlight(idx)
        # Never steal canvas focus when jumping via F9.
        if prev_focus in (self.result_canvas, self.source_canvas) and self.focusWidget() is not prev_focus:
            prev_focus.setFocus(Qt.FocusReason.OtherFocusReason)
        self.result_canvas.flash_hud(
            trans.t("retouch_f9_hud_pill").format(i=idx + 1, n=self.doc.frame_count))
        self._set_notice(
            trans.t("retouch_located_frame").format(i=idx + 1, n=self.doc.frame_count))
        return idx

    def _on_brush_changed(self, _value=None) -> None:
        if self.doc.stroke_active:
            return
        self.doc.set_brush(self.num_diameter.value(),
                           self.num_hardness.value() / 100.0,
                           self.num_opacity.value() / 100.0)
        self._update_brush_labels()
        self.source_canvas.update()
        self.result_canvas.update()

    def _update_brush_labels(self) -> None:
        self.num_hardness.set_label(
            trans.t("retouch_hardness").format(self.num_hardness.value()))
        self.num_opacity.set_label(
            trans.t("retouch_opacity").format(self.num_opacity.value()))
        tol = self.num_color_tolerance.value()
        self.num_color_tolerance.set_label(
            trans.t("retouch_color_tolerance_off") if tol == 0
            else trans.t("retouch_color_tolerance_val").format(tol))
        br = self.num_brightness.value()
        sign = "+" if br > 0 else ""
        self.num_brightness.set_label(
            trans.t("retouch_brightness_val").format(f"{sign}{br}"))

    def _bump_diameter(self, factor: float) -> None:
        """Resize the brush from a shortcut.

        `_NumberRow.setValue` intentionally does not emit valueChanged (it is
        also used to seed the controls), so calling it alone left the document
        at the old diameter: the number changed, the next stroke did not.
        """
        if self.doc.stroke_active:
            return
        value = self.num_diameter.value()
        new = int(round(value * factor))
        if factor > 1.0 and new <= value:
            new = value + 1
        if factor < 1.0 and new >= value:
            new = value - 1
        new = max(1, min(2048, new))
        if new == value:
            return
        self.num_diameter.setValue(new)
        self._on_brush_changed()

    # ------------------------------------------------------------- strokes
    def _action_blocked(self, *, allow_stroke: bool = False) -> bool:
        """True while a modal child, preview hold, or active stroke blocks edits."""
        return (self.preview_mode is not None
                or self._edit_dialog is not None
                or self._checkpoint_dialog is not None
                or (not allow_stroke and self.doc.stroke_active))

    def begin_stroke(self, x: float, y: float) -> bool:
        if (self._applying or self._confirm_box is not None
                or self._action_blocked()
                or (self.doc.tool == 'source' and not self._has_current_source())):
            return False
        if not self.doc.source_valid_at(x, y):
            if self.doc.tool == "clone" and self.doc.clone_origin is None:
                self._set_notice(trans.t("retouch_clone_pick_required"))
            else:
                self._set_notice(trans.t("retouch_source_unavailable"))
            return False
        try:
            started = self.doc.begin_stroke(x, y)
        except (MemoryError, OSError) as exc:
            self._stroke_failed(exc)
            return False
        if not started:
            if self.doc.last_status == "record_limit":
                self._show_record_limit()
            return False
        self._set_stroke_ui(True)
        self._update_tolerance_swatch()
        if self.doc.stroke_start_rect is not None:
            self._patch_result(self.doc.stroke_start_rect)
        self._update_dirty_ui()
        return True

    def stroke_to(self, x: float, y: float) -> None:
        if not self.doc.stroke_active:
            return
        failed_before = self.doc._stroke_failure is not None
        try:
            dirty = self.doc.stroke_to(x, y)
        except (MemoryError, OSError) as exc:
            self._stroke_failed(exc)
            return
        if not failed_before and self.doc._stroke_failure is not None:
            self._refresh_result_display()
        elif dirty is not None:
            self._patch_result(dirty)

    def end_stroke(self) -> None:
        if not self.doc.stroke_active:
            return
        try:
            status = self.doc.end_stroke()
        except (MemoryError, OSError) as exc:
            self._stroke_failed(exc)
            return
        self._set_stroke_ui(False)
        self._update_tolerance_swatch()
        if status == "oversize":
            self._refresh_result_display()
            self._set_notice(trans.t("retouch_stroke_too_large"))
            QMessageBox.warning(self, trans.t("msg_warning"),
                                trans.t("retouch_stroke_too_large"))
        elif status == "record_limit":
            self._refresh_result_display()
            self._show_record_limit()
        self._update_dirty_ui()
        self._update_controls()

    def _stroke_failed(self, error):
        try:
            if self.doc.stroke_active:
                self.doc.cancel_stroke()
        finally:
            self.source_canvas._drawing = False
            self.result_canvas._drawing = False
            self._set_stroke_ui(False)
            self._refresh_result_display()
            self._update_dirty_ui()
            self._update_controls()
        QMessageBox.critical(self, trans.t('msg_error'), str(error))

    def _cancel_stroke(self) -> None:
        if not self.doc.stroke_active:
            return
        self.doc.cancel_stroke()
        self._set_stroke_ui(False)
        self._update_tolerance_swatch()
        self._refresh_result_display()
        self._update_dirty_ui()
        self._update_controls()

    def _set_stroke_ui(self, active: bool) -> None:
        for widget in self._stroke_lock_widgets:
            widget.setEnabled(not active)
        if not active:
            self._update_controls()

    # ------------------------------------------------------------- history
    def _patch_dirty(self, rect, *, force_full: bool = False) -> None:
        """Refresh only the tiles a history step changed."""
        if (not force_full and isinstance(rect, tuple)
                and rect != (0, 0, self.doc.width, self.doc.height)):
            self._patch_result(rect)
            self._update_status()
        else:
            self._refresh_result_display()

    def _undo(self) -> None:
        self._step_history(self.doc.undo)

    def _redo(self) -> None:
        self._step_history(self.doc.redo)

    def _step_history(self, step) -> None:
        if self._action_blocked(allow_stroke=True):
            return
        was_stroke = self.doc.stroke_active
        before_fill = self.doc.background_fill
        rect = step(return_rect=True)
        if was_stroke or rect:
            fill_changed = self.chk_missing.isChecked() and self.doc.background_fill is not before_fill
            # Finalizing a stroke can also roll back pixels outside the history entry.
            self._patch_dirty(rect, force_full=was_stroke or fill_changed)
        if was_stroke:
            self.result_canvas._drawing = False
            self._set_stroke_ui(False)
        self._update_dirty_ui()
        self._update_controls()

    def _adjust_tones(self) -> None:
        if self._action_blocked():
            return
        dialog = _ToneDialog(self.doc, self)
        self._edit_dialog = dialog
        try:
            accepted = dialog.exec() == QDialog.DialogCode.Accepted
        finally:
            self._edit_dialog = None
            dialog.deleteLater()
        if accepted:
            self._refresh_result_display()
            self._update_dirty_ui()
            self._update_controls()

    def _auto_background(self) -> None:
        if self._action_blocked():
            return
        dialog = _AutoBackgroundDialog(self.doc, self)
        self._edit_dialog = dialog
        try:
            accepted = dialog.exec() == QDialog.DialogCode.Accepted
        finally:
            self._edit_dialog = None
            dialog.deleteLater()
        if accepted:
            self._refresh_result_display()
            fill = self.doc.background_fill
            if dialog.status == "empty" or (fill is not None and not fill.changed):
                self._set_notice(trans.t("retouch_auto_bg_unchanged"))
            elif fill is not None and dialog.preset == "auto":
                self._set_notice(trans.t("retouch_auto_bg_used_sharp" if fill.preset_used == "sharp"
                                         else "retouch_auto_bg_used_soft"))
            self._update_dirty_ui()
            self._update_controls()

    def _tint_missing(self, display, region=None):
        """Tint the missing-data classes into an 8-bit display patch."""
        fill = self.doc.background_fill
        if fill is None or not self.chk_missing.isChecked():
            return display
        y0, y1, x0, x1 = region or (0, display.shape[0], 0, display.shape[1])
        out = display.astype(np.float32)
        if out.ndim == 2:
            out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
        for _name, layer, colour in fill.missing.layers():
            amount = layer[y0:y1, x0:x1].astype(np.float32) * (0.6 / 255.0)
            if not amount.any():
                continue
            out += (np.array(colour, np.float32) - out) * amount[..., None]
        return np.clip(out, 0, 255).astype(np.uint8)

    def _toggle_missing(self, checked: bool) -> None:
        self._refresh_result_display()
        self._update_controls()

    def _save_missing(self) -> None:
        fill = self.doc.background_fill
        if fill is None or self._action_blocked():
            return
        from utils.settings_store import image_save_default, remember_image_save
        path, _ = FileDialog.getSaveFileName(
            self, trans.t("retouch_missing_save"), image_save_default("missing-data.png"),
            "PNG (*.png)")
        if not path:
            return
        remember_image_save(path)
        selected_path = path
        if not path.lower().endswith(".png"):
            path += ".png"
        # The tinted preview, plus one exact 8-bit mask per class: the masks
        # are the record of where no frame backs the result.
        stem = path[:-4]
        layers = list(fill.missing.layers())
        targets = [path, *(f"{stem}-{name}.png" for name, _layer, _c in layers)]
        try:
            sources = self._checkpoint_sources()
            for target in targets:
                if any(same_path(target, source) for source in sources):
                    raise ValueError(trans.t("retouch_missing_input"))
            existing_siblings = [target for target in targets[1:] if os.path.exists(target)]
            if selected_path != path and os.path.exists(path):
                existing_siblings.insert(0, path)
            if existing_siblings and QMessageBox.question(
                    self, trans.t("retouch_missing_save"),
                    trans.t("retouch_missing_replace").format(
                        files="\n".join(existing_siblings)),
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                    QMessageBox.StandardButton.Cancel) != QMessageBox.StandardButton.Yes:
                return
            from dialogs.retouch_export import MissingDataExportDialog

            dialog = MissingDataExportDialog(self.doc.working, fill.missing, targets, self)
            self._edit_dialog = dialog
            self._update_controls()
            try:
                accepted = dialog.exec() == QDialog.DialogCode.Accepted
            finally:
                self._edit_dialog = None
                self._update_controls()
                dialog.deleteLater()
            if dialog.worker.error is not None:
                raise dialog.worker.error
            if not accepted:
                return
            warning = getattr(dialog.worker, 'warning', None)
            if warning:
                QMessageBox.warning(self, trans.t('msg_warning'), str(warning))
        except Exception as exc:
            QMessageBox.critical(self, trans.t("msg_error"), str(exc))
            return
        self._set_notice(trans.t("retouch_missing_saved"))

    def _restore_all(self) -> None:
        if self._action_blocked() or not self.doc.is_dirty:
            return
        box = QMessageBox(self)
        from utils.ui_utils import style_message_box
        style_message_box(box)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle(trans.t("retouch_restore_all"))
        box.setText(trans.t("retouch_restore_all_confirm"))
        box.setStandardButtons(QMessageBox.StandardButton.Yes
                               | QMessageBox.StandardButton.Cancel)
        if box.exec() != QMessageBox.StandardButton.Yes:
            return
        if self.doc.restore_all():
            self._refresh_result_display()
        elif self.doc.last_status == "record_limit":
            self._show_record_limit()
        elif self.doc.last_status == "oversize":
            QMessageBox.warning(self, trans.t("msg_warning"),
                                trans.t("retouch_stroke_too_large"))
        self._update_dirty_ui()
        self._update_controls()

    def _show_record_limit(self) -> None:
        QMessageBox.warning(self, trans.t("msg_warning"),
                            trans.t("retouch_checkpoint_record_limit"))


    def _checkpoint_sources(self):
        window = self.window_main
        paths = list(self.input_paths)
        paths.extend(getattr(self.record, "source_paths", ()) or ())
        paths.extend(getattr(getattr(self.record, "context", None), "source_paths", ()) or ())
        paths.extend(getattr(window, "image_source_paths", ()) or ())
        paths.extend(getattr(getattr(window, "image_loader", None), "image_paths", ()) or ())
        paths.extend(getattr(window, "_standalone_retouch_paths", ()) or ())
        paths.extend(frame.name for frame in self.doc.frames if os.path.isabs(frame.name))
        return paths

    def _retouch_file_directory(self):
        from utils.settings_store import get_last_dialog_dir

        if self.input_paths:
            return os.path.dirname(self.input_paths[0])
        return get_last_dialog_dir() or ""

    def _save_resumable_project(self) -> None:
        if self._action_blocked() or self._source_loading:
            return
        from controllers.export_manager import ExportManager
        from utils.project_file import PROJECT_SUFFIX
        from utils.retouch_project import save_retouch_project
        from utils.settings_store import set_last_dialog_dir

        suggested = self._resumable_project_path
        if suggested is None:
            stem = ExportManager.filename_from_label(os.path.splitext(self.record.label)[0])
            suggested = os.path.join(self._retouch_file_directory(), stem + "-retouch" + PROJECT_SUFFIX)
        title = trans.t("retouch_project_save")
        path, _ = FileDialog.getSaveFileName(
            self, title, suggested, f"OpenFocus Project (*{PROJECT_SUFFIX})")
        if not path:
            return
        if not path.casefold().endswith(PROJECT_SUFFIX):
            path += PROJECT_SUFFIX
        worker = _RetouchProjectWorker(partial(save_retouch_project, self.doc, self.record, path,
                                               protected_paths=self._checkpoint_sources()))
        dialog = _RetouchProgressDialog(title, trans.t("retouch_project_saving"), worker, self)
        self._checkpoint_dialog = dialog
        try:
            dialog.start()
            error, cancelled = worker.error, worker.cancelled
        finally:
            self._checkpoint_dialog = None
            worker.deleteLater()
            dialog.deleteLater()
        if cancelled:
            return
        if error is not None:
            QMessageBox.critical(self, trans.t("msg_error"),
                                 trans.t("retouch_project_save_failed") + "\n\n" + error)
            return
        self._resumable_project_path = path
        self._project_saved_operations = self.doc._operations
        set_last_dialog_dir(path)
        add_recent = getattr(self.window_main, "add_recent_project", None)
        if callable(add_recent):
            add_recent(path)
        self._update_dirty_ui()
        self._set_notice(trans.t("retouch_project_saved"))

    def _save_checkpoint(self) -> None:
        if self._action_blocked() or self._source_loading:
            return
        from controllers.export_manager import ExportManager

        stem = ExportManager.filename_from_label(os.path.splitext(self.record.label)[0])
        # Dots can leave a reserved Windows device name before the extension.
        stem = re.sub(r"[.\x00-\x1f]", "_", stem)[:58]
        suggested = os.path.join(self._retouch_file_directory(), stem + "-retouch.ofretouch")
        path, _ = FileDialog.getSaveFileName(
            self, trans.t("retouch_checkpoint_save"), suggested,
            trans.t("retouch_checkpoint_filter"))
        if not path:
            return
        if not os.path.splitext(path)[1]:
            path += ".ofretouch"
        try:
            if any(same_path(path, source) for source in self._checkpoint_sources()):
                raise ValueError(trans.t("retouch_checkpoint_input"))
        except (ValueError, OSError) as exc:
            QMessageBox.critical(self, trans.t("msg_error"), str(exc))
            return
        self._run_checkpoint_dialog(path, "save")

    def _load_checkpoint(self) -> None:
        if self._action_blocked() or self._source_loading:
            return
        path, _ = FileDialog.getOpenFileName(
            self, trans.t("retouch_checkpoint_load"), "",
            trans.t("retouch_checkpoint_filter"))
        if not path:
            return
        summary = self._run_checkpoint_dialog(path, "summary")
        if summary is None:
            return
        (count, undo, redo, matches), approved = summary
        status = trans.t("retouch_checkpoint_sources_match" if matches else
                         "retouch_checkpoint_sources_differ")
        text = trans.t("retouch_checkpoint_summary").format(operations=count, undo=undo, redo=redo)
        text += "\n\n" + status
        if self.doc.is_dirty or self._has_unsaved_changes():
            text += "\n\n" + trans.t("retouch_checkpoint_replace")
        confirm = QMessageBox(QMessageBox.Icon.Question, trans.t("retouch_checkpoint_load"),
                              text, QMessageBox.StandardButton.Cancel, self)
        confirm.setTextFormat(Qt.TextFormat.PlainText)
        restore = confirm.addButton(trans.t("retouch_checkpoint_restore"),
                                    QMessageBox.ButtonRole.AcceptRole)
        confirm.setDefaultButton(QMessageBox.StandardButton.Cancel)
        self._checkpoint_dialog = confirm
        try:
            confirm.exec()
            accepted = confirm.clickedButton() == restore
        finally:
            self._checkpoint_dialog = None
            confirm.deleteLater()
        if not accepted or not self._run_checkpoint_dialog(path, "load", approved=approved):
            return
        self._refresh_result_display()
        self._update_dirty_ui()
        self._update_controls()
        self._update_status()

    def _run_checkpoint_dialog(self, path, operation, *, approved=None):
        from utils.retouch_checkpoint import CheckpointChangedError

        dialog = _CheckpointDialog(self.doc, path, self, operation=operation, approved=approved)
        self._checkpoint_dialog = dialog
        worker = dialog.worker
        try:
            dialog.start()
            result, error, cancelled = worker.result, worker.error, worker.cancelled
        finally:
            self._checkpoint_dialog = None
            worker.deleteLater()
            dialog.deleteLater()
        if error is not None and not cancelled:
            if isinstance(error, CheckpointChangedError):
                text = trans.t("retouch_checkpoint_changed")
            else:
                key = ("retouch_checkpoint_save_failed" if operation == "save" else
                       "retouch_checkpoint_load_failed")
                text = trans.t(key) + "\n\n" + str(error)
            QMessageBox.critical(self, trans.t("msg_error"), text)
        if not cancelled:
            return result

    def _has_unsaved_changes(self) -> bool:
        if self._project_saved_operations is None:
            return self.doc.is_dirty
        return self.doc._operations is not self._project_saved_operations

    def _update_dirty_ui(self) -> None:
        undo, redo, used = self.doc.undo_usage()
        history = self.doc.history
        self.lbl_undo_status.setText(trans.t("retouch_undo_status").format(
            undo=undo, redo=redo, steps=history.max_strokes,
            used=used / 1024**2, limit=history.max_bytes / 1024**2))
        if history.evicted and not self._eviction_announced:
            self._eviction_announced = True
            self._set_notice(trans.t("retouch_history_evicted"))
        dirty = self._has_unsaved_changes()
        self.lbl_unsaved.setText(trans.t("retouch_state_unsaved") if dirty else "")
        self.setWindowTitle(trans.t("retouch_title") + (" ●" if dirty else ""))
        self.btn_apply.setEnabled(self._can_apply())
        self.btn_restore_all.setEnabled(self.doc.is_dirty and not self.doc.stroke_active
                                        and self.preview_mode is None)
        self.btn_undo.setEnabled(self.doc.can_undo
                                 and not self.doc.stroke_active
                                 and self.preview_mode is None)
        self.btn_redo.setEnabled(self.doc.can_redo
                                 and not self.doc.stroke_active
                                 and self.preview_mode is None)

    def _update_controls(self) -> None:
        blocked = self.doc.stroke_active
        sources_busy = blocked or self._source_loading
        preview = self.preview_mode is not None
        self._sync_tool_buttons()
        self.btn_undo.setEnabled(self.doc.can_undo and not blocked and not preview)
        self.btn_redo.setEnabled(self.doc.can_redo and not blocked and not preview)
        self.btn_save_checkpoint.setEnabled(not sources_busy and not preview)
        self.btn_load_checkpoint.setEnabled(not sources_busy and not preview)
        self.btn_save_project.setEnabled(not sources_busy and not preview)
        self.btn_tones.setEnabled(not blocked and not preview)
        self.btn_auto_bg.setEnabled(not sources_busy and not preview
                                    and self.doc.auto_background_supported())
        has_missing = self.doc.background_fill is not None
        self.chk_missing.setVisible(has_missing)
        self.missing_option_row.setVisible(has_missing)
        self.chk_missing.setEnabled(has_missing and not blocked and not preview)
        self.btn_save_missing.setVisible(has_missing and self.chk_missing.isChecked())
        self.btn_save_missing.setEnabled(has_missing and not blocked and not preview)
        self.btn_restore_all.setEnabled(
            self.doc.is_dirty and not blocked and not preview)
        self.btn_apply.setEnabled(self._can_apply())
        if self._confirm_apply_button is not None:
            self._confirm_apply_button.setEnabled(self._can_apply())
        self.btn_before.setEnabled(not blocked and self.preview_mode != "source")
        self.btn_locate_frame.setEnabled(not blocked and not preview and self.doc.frame_count > 1)
        self.chk_sharp.setEnabled(not sources_busy)
        self.chk_depth_map.setEnabled(not blocked and not preview and self.doc.frame_count > 1)
        self.rb_source.setEnabled(not blocked)
        self.rb_restore.setEnabled(not blocked)
        self.rb_exposure.setEnabled(not blocked)
        self.rb_clone.setEnabled(not blocked)
        source_tool = self.doc.tool == "source"
        exposure_tool = self.doc.tool == "exposure"
        clone_tool = self.doc.tool == "clone"
        self.num_exposure.setVisible(exposure_tool)
        self.num_exposure.setEnabled(exposure_tool and not blocked)
        self.source_options_box.setVisible(source_tool)
        self.num_color_tolerance.setEnabled(source_tool and not blocked)
        self.num_brightness.setEnabled(source_tool and not blocked)
        self.chk_auto_brightness.setEnabled(source_tool and not blocked)
        self.spin_offset_x.setEnabled(source_tool and not blocked)
        self.spin_offset_y.setEnabled(source_tool and not blocked)
        self.btn_auto_align.setEnabled(source_tool and not sources_busy and not preview)
        has_offset = self.doc.source_offset_x != 0 or self.doc.source_offset_y != 0
        self.btn_reset_offset.setEnabled(source_tool and not blocked and has_offset)
        self.clone_options_box.setVisible(clone_tool)
        self.rb_clone_area.setEnabled(clone_tool and not blocked)
        self.rb_clone_pattern.setEnabled(clone_tool and not blocked)
        self.btn_pick_clone.setEnabled(clone_tool and not blocked and not preview)
        self.num_diameter.setEnabled(not blocked)
        self.num_hardness.setEnabled(not blocked)
        self.num_opacity.setEnabled(not blocked)
        frame_enabled = not self.doc.stroke_active and not preview
        self.frame_list.setEnabled(frame_enabled)
        self.frame_spin.setEnabled(frame_enabled)
        self.frame_slider.setEnabled(frame_enabled)
        self.btn_prev.setEnabled(
            frame_enabled and self.doc.frame_index > 0)
        self.btn_next.setEnabled(
            frame_enabled and self.doc.frame_index < self.doc.frame_count - 1)

    # ------------------------------------------------------------- preview
    def _press_preview(self, mode: str) -> None:
        if self.doc.stroke_active or self.preview_mode is not None:
            return
        self.preview_mode = mode
        self._preview_owner = mode
        self.btn_before.setDown(mode == "before")
        self.result_canvas.update()
        self._update_controls()

    def _release_preview(self, mode: str) -> None:
        if self.preview_mode != mode:
            return
        self.preview_mode = None
        self._preview_owner = None
        self.btn_before.setDown(False)
        self.result_canvas.update()
        self._update_controls()

    def _clear_preview(self) -> None:
        self._held_keys.discard(Qt.Key.Key_Tab)
        self._held_keys.discard(Qt.Key.Key_Alt)
        if self.preview_mode is None:
            return
        self.preview_mode = None
        self._preview_owner = None
        self.btn_before.setDown(False)
        self.result_canvas.update()
        self._update_controls()

    @property
    def preview_active(self) -> bool:
        return self.preview_mode is not None

    # ---------------------------------------------------------- sharpness
    def _toggle_sharpness(self, checked: bool) -> None:
        if checked and not self._sharpness_started:
            self._start_sharpness_worker()
        self._set_sharp_state(
            "computing" if checked and not self._sharpness_maps
            else ("ready" if checked else ""))
        self._render_source_overlay()

    def _set_sharp_state(self, state: str) -> None:
        """Show computing or failure; a finished overlay needs no extra label."""
        label = self.lbl_sharp_state
        if label is None:
            return
        if not state or state == "ready":
            label.setVisible(False)
            label.setText("")
            return
        key = {"computing": "retouch_sharp_computing",
               "failed": "retouch_sharp_failed"}.get(state)
        if key is None:
            label.setVisible(False)
            return
        label.setText(trans.t(key))
        label.setStyleSheet(f"color: {tokens()['danger']};" if state == "failed" else "")
        label.setVisible(True)

    def _start_sharpness_worker(self) -> None:
        self._sharpness_started = True
        self._sharpness_request += 1
        worker = _SharpnessWorker(
            self.doc.frames,
            self._sharpness_request,
            navigation_previews=getattr(self.doc, "source_navigation_previews", None),
            linear_dng_metadata=getattr(getattr(self.doc, "context", None), "linear_dng_metadata", None),
        )
        self._sharpness_worker = worker
        worker.ready.connect(self._on_sharpness_ready)
        worker.progress.connect(self._on_sharpness_progress)
        worker.failed.connect(self._on_sharpness_failed)
        _SHARPNESS_WORKERS.add(worker)
        worker.finished.connect(lambda w=worker: _SHARPNESS_WORKERS.discard(w))
        dialog_ref = weakref.ref(self)
        request = self._sharpness_request
        def finished():
            dialog = dialog_ref()
            if dialog is not None and not dialog._closing:
                dialog._on_sharpness_finished(request)
        self._sharpness_finished_callback = finished
        worker.finished.connect(self._sharpness_finished_callback)
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def _on_sharpness_progress(self, request: int, done: int, total: int) -> None:
        if self._closing or request != self._sharpness_request:
            return
        if self.chk_sharp.isChecked() and not self._sharpness_maps and self.lbl_sharp_state is not None:
            self.lbl_sharp_state.setText(f"{trans.t('retouch_sharp_computing')} ({done}/{total})")
            self.lbl_sharp_state.setStyleSheet("")
            self.lbl_sharp_state.setVisible(True)

    def _on_sharpness_failed(self, request: int, error: str) -> None:
        if self._closing or request != self._sharpness_request:
            return
        self._set_sharp_state("failed")
        self.lbl_sharp_state.setToolTip(error)

    def _on_sharpness_finished(self, request: int) -> None:
        if self._closing or request != self._sharpness_request:
            return
        if self._sharpness_worker is not None:
            self._sharpness_worker = None
        if not self._sharpness_maps:
            # A finished worker without maps means the computation failed;
            # the checkbox used to stay ticked with nothing drawn and no
            # explanation, and there was no way to retry.
            self._sharpness_started = False
            self._set_sharp_state("failed")
        else:
            self._set_sharp_state(
                "ready" if self.chk_sharp.isChecked() else "")

    def _on_sharpness_ready(self, request: int, maps) -> None:
        if self._closing or request != self._sharpness_request:
            return
        self._sharpness_maps = maps or {}
        if self.chk_sharp.isChecked() and self._source_display is not None:
            self._set_sharp_state("ready")
            self._render_source_overlay()

    # ----------------------------------------------------- depth/source map
    @staticmethod
    def _depth_colormap_label(name: str) -> str:
        table = trans.translations.get(trans.current_lang, {})
        return str(table.get(f"depth_colormap_{name}") or name.title())

    def _build_depth_overlay_controls(self) -> QWidget:
        from utils.settings_store import get_settings

        settings = get_settings()
        self.depth_colormap = QComboBox()
        for name in ("turbo", "viridis", "plasma", "inferno", "magma"):
            strip = lut_preview_bgr(get_lut(name), width=40, height=10)
            rgb = cv2.cvtColor(strip, cv2.COLOR_BGR2RGB)
            qimg = QImage(rgb.data, rgb.shape[1], rgb.shape[0],
                          3 * rgb.shape[1], QImage.Format.Format_RGB888).copy()
            self.depth_colormap.addItem(
                QIcon(QPixmap.fromImage(qimg)),
                self._depth_colormap_label(name),
                name,
            )
        saved_map = settings.value(_DEPTH_COLORMAP_KEY, "turbo")
        self.depth_colormap.setCurrentIndex(max(0, self.depth_colormap.findData(saved_map)))

        self.depth_opacity = QSpinBox()
        self.depth_opacity.setRange(0, 100)
        self.depth_opacity.setSingleStep(5)
        self.depth_opacity.setSuffix("%")
        self.depth_opacity.setKeyboardTracking(False)
        try:
            opacity = settings.value(_DEPTH_OPACITY_KEY, _DEPTH_OPACITY_DEFAULT, type=int)
        except (TypeError, ValueError):
            opacity = _DEPTH_OPACITY_DEFAULT
        self.depth_opacity.setValue(opacity)

        controls = QWidget()
        rows = QGridLayout(controls)
        rows.setContentsMargins(0, 0, 0, 0)
        rows.setSpacing(SPACE["xs"])
        rows.setColumnStretch(1, 1)
        for row, (key, widget) in enumerate((("depth_colormap", self.depth_colormap),
                                             ("watermark_opacity", self.depth_opacity))):
            label = QLabel(trans.t(key))
            label.setWordWrap(True)
            label.setBuddy(widget)
            rows.addWidget(label, row, 0)
            rows.addWidget(widget, row, 1)
        self.depth_colormap.currentIndexChanged.connect(self._depth_colormap_changed)
        self.depth_opacity.valueChanged.connect(self._depth_opacity_changed)
        controls.hide()
        return controls

    def _depth_colormap_changed(self) -> None:
        from utils.settings_store import get_settings

        get_settings().setValue(_DEPTH_COLORMAP_KEY, self.depth_colormap.currentData())
        self._depth_style_timer.start()

    def _depth_opacity_changed(self) -> None:
        from utils.settings_store import get_settings

        get_settings().setValue(_DEPTH_OPACITY_KEY, self.depth_opacity.value())
        # Opacity is applied directly via QPainter.setOpacity() in paintEvent
        # without rebuilding or re-uploading the cached colormap QPixmap.
        self.result_canvas.update()

    def _depth_style_changed(self) -> None:
        self._depth_colormap_changed()
        self._depth_opacity_changed()

    def _toggle_depth_map(self, checked: bool) -> None:
        if checked and self._depth_overlay_pixmap is None:
            overlay = self.doc.overlay_depth_index(max_side=1024)
            if overlay is not None:
                self._apply_depth_map_data(*overlay)
            elif not self._depth_map_started:
                self._start_depth_map_worker()
        self._set_depth_state(
            "computing" if checked and self._depth_overlay_pixmap is None
            else ("ready" if checked else ""))
        # Composite cached overlay QPixmap directly in paintEvent — zero full-frame
        # buffer copy or QImage re-upload on 45MP–102MP canvases.
        self.result_canvas.update()
        self._update_status()

    def _set_depth_state(self, state: str) -> None:
        label = getattr(self, "lbl_depth_state", None)
        if label is None:
            return
        self.depth_overlay_controls.setVisible(state == "ready")
        if not state or state == "ready":
            label.setVisible(False)
            label.setText("")
            return
        key = {"computing": "retouch_depth_computing",
               "failed": "retouch_depth_failed"}.get(state)
        if key is None:
            label.setVisible(False)
            return
        label.setText(trans.t(key))
        label.setStyleSheet(f"color: {tokens()['danger']};" if state == "failed" else "")
        label.setVisible(True)

    def _apply_depth_map_data(self, idx_map, origin, valid_mask) -> None:
        if idx_map is None or self.doc is None:
            return
        ih, iw = idx_map.shape[:2]
        # Keep the cached overlay compact (<= 1024px) so 45MP–102MP canvases
        # never allocate hundreds of megabytes or stall colormapping.
        step = max(1, (max(ih, iw) + 1023) // 1024)
        idx_small = idx_map[::step, ::step] if step > 1 else idx_map
        valid_small = (valid_mask[::step, ::step]
                       if (valid_mask is not None and step > 1) else valid_mask)
        n = max(1, self.doc.frame_count)
        if n <= 1:
            norm = np.zeros(idx_small.shape[:2], dtype=np.uint8)
        else:
            norm = np.clip(
                idx_small.astype(np.float32) * np.float32(255.0 / float(n - 1)),
                np.float32(0.0), np.float32(255.0),
            ).astype(np.uint8)
        ox, oy = int(origin[0]), int(origin[1])
        if getattr(self.doc.context, "rendered_depth", None) is not None and self.doc.frames:
            target_w, target_h = self.doc.frames[0].width, self.doc.frames[0].height
        else:
            target_w, target_h = self.doc.width - ox, self.doc.height - oy
        ch, cw = norm.shape
        if valid_small is not None and valid_small.shape[:2] != (ch, cw):
            valid_small = cv2.resize(
                valid_small.astype(np.uint8), (cw, ch), interpolation=cv2.INTER_NEAREST,
            )
        self._depth_overlay_levels = norm
        self._depth_overlay_valid = (None if valid_small is None
                                     else np.ascontiguousarray(valid_small, dtype=bool))
        self._depth_overlay_bounds = (ox, oy, int(target_w), int(target_h))
        self._render_depth_overlay()

    def _render_depth_overlay(self) -> None:
        levels = self._depth_overlay_levels
        if levels is None or self._closing:
            return
        palette_id = self.depth_colormap.currentData()
        if (self._depth_overlay_pixmap is not None
                and self._depth_overlay_palette == palette_id):
            self.result_canvas.update()
            return
        ch, cw = levels.shape
        image = QImage(cw, ch, QImage.Format.Format_RGBA8888)
        pixels = image.bits()
        pixels.setsize(image.sizeInBytes())
        rgba = np.frombuffer(pixels, dtype=np.uint8).reshape(ch, cw, 4)
        color = cv2.applyColorMap(levels, get_lut(palette_id).reshape(256, 1, 3))
        cv2.cvtColor(color, cv2.COLOR_BGR2RGBA, dst=rgba)
        if self._depth_overlay_valid is None:
            rgba[..., 3] = 255
        else:
            np.multiply(self._depth_overlay_valid, np.uint8(255), out=rgba[..., 3])
        self._depth_overlay_pixmap = QPixmap.fromImage(image)
        self._depth_overlay_palette = palette_id
        self.result_canvas.update()

    def _start_depth_map_worker(self) -> None:
        self._depth_map_started = True
        self._depth_map_request += 1
        worker = _DepthMapWorker(self.doc, self._depth_map_request)
        self._depth_map_worker = worker
        worker.ready.connect(self._on_depth_map_ready)
        worker.failed.connect(self._on_depth_map_failed)
        _DEPTH_MAP_WORKERS.add(worker)
        worker.finished.connect(lambda w=worker: _DEPTH_MAP_WORKERS.discard(w))
        dialog_ref = weakref.ref(self)
        request = self._depth_map_request

        def finished():
            dialog = dialog_ref()
            if dialog is not None and not dialog._closing:
                dialog._on_depth_map_finished(request)

        self._depth_map_finished_callback = finished
        worker.finished.connect(self._depth_map_finished_callback)
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def _on_depth_map_ready(self, request: int, idx_map, origin, valid_mask) -> None:
        if self._closing or request != self._depth_map_request:
            return
        self._apply_depth_map_data(idx_map, origin, valid_mask)
        if self.chk_depth_map.isChecked():
            self._set_depth_state("ready")
            self._update_status()

    def _on_depth_map_failed(self, request: int, error: str) -> None:
        if self._closing or request != self._depth_map_request:
            return
        self._set_depth_state("failed")
        self.lbl_depth_state.setToolTip(error)

    def _on_depth_map_finished(self, request: int) -> None:
        if self._closing or request != self._depth_map_request:
            return
        if self._depth_map_worker is not None:
            self._depth_map_worker = None
        if self._depth_overlay_pixmap is None:
            self._depth_map_started = False
            self._set_depth_state("failed")
        else:
            self._set_depth_state("ready" if self.chk_depth_map.isChecked() else "")

    def _on_focus_changed(self, old, new) -> None:
        if self._closing:
            return
        left_canvas = old in (self.source_canvas, self.result_canvas)
        if new is None or (new is not self and not self.isAncestorOf(new)) \
                or left_canvas:
            # A held preview/pan must not survive the move into a numeric
            # field: the modifier release is ignored while typing, so the
            # canvas would stay frozen on the "before" image.
            self._clear_preview()
            self._held_keys.clear()
            self.space_down = False
            self.source_canvas.setCursor(Qt.CursorShape.CrossCursor)
            self.result_canvas.setCursor(Qt.CursorShape.CrossCursor)

    def _finish_close(self) -> None:
        self._closing = True
        if getattr(self, "_owned_help_manager", None) is not None:
            self._owned_help_manager.uninstall()
            self._owned_help_manager = None
        self._save_geometry()
        self._source_timer.stop()
        self._filmstrip_delegate.stop()
        if self._notice_timer is not None:
            self._notice_timer.stop()
        if self._f9_flash_timer is not None:
            self._f9_flash_timer.stop()
        if self._f9_scroll_anim is not None:
            self._f9_scroll_anim.stop()
            self._f9_scroll_anim = None
        if hasattr(self, "result_canvas") and self.result_canvas is not None:
            self.result_canvas._hud_timer.stop()
        self._held_keys.clear()
        self.space_down = False
        if self._source_worker is not None:
            self._source_worker.requestInterruption()
        self._source_ready = False
        self._source_published = None
        safe_disconnect(self._focus_signal, self._on_focus_changed)
        worker = self._sharpness_worker
        self._sharpness_worker = None
        if worker is not None:
            safe_disconnect(worker.ready, self._on_sharpness_ready)
            safe_disconnect(worker.failed, self._on_sharpness_failed)
            safe_disconnect(worker.finished, getattr(self, "_sharpness_finished_callback", None))
            worker.requestInterruption()
            self._sharpness_request += 1
        self._depth_style_timer.stop()
        dworker = self._depth_map_worker
        self._depth_map_worker = None
        if dworker is not None:
            safe_disconnect(dworker.ready, self._on_depth_map_ready)
            safe_disconnect(dworker.failed, self._on_depth_map_failed)
            safe_disconnect(dworker.finished, getattr(self, "_depth_map_finished_callback", None))
            dworker.requestInterruption()
            self._depth_map_request += 1
        self.hide()
        _release_dialog_buffers(weakref.ref(self))
        self.deleteLater()

    # ----------------------------------------------------------- layout/fs

    def _toggle_fullscreen(self) -> None:
        if self.doc.stroke_active:
            return
        if self.isFullScreen():
            if self._was_maximized:
                self.showMaximized()
            else:
                self.showNormal()
                if self._normal_geometry is not None:
                    self.setGeometry(self._normal_geometry)
        else:
            self._normal_geometry = self.geometry()
            self._was_maximized = self.isMaximized()
            self.showFullScreen()
        # Fit mode follows the new viewport; a manual zoom keeps its scale.
        QTimer.singleShot(0, self.canvas_resized)

    # ------------------------------------------------------------- apply
    def _can_apply(self) -> bool:
        """Single condition shared by the button and the shortcut.

        Ctrl+Enter used to clear a held preview and publish, even though the
        visible Apply button was disabled during preview.
        """
        return (not self._applied and not self._applying and not self._closing
                and not self._action_blocked() and self.doc.is_dirty)

    def _apply(self, *, close_on_success=True):
        if not self._can_apply():
            return False
        self.btn_apply.setEnabled(False)
        self._applying = True
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self.setEnabled(False)
            ok, error = self.apply_callback(self.record, self.doc.working)
        except Exception as exc:
            ok, error = False, str(exc)
        finally:
            self.setEnabled(True)
            QApplication.restoreOverrideCursor()
            self._applying = False
        if ok:
            self._applied = True
            if close_on_success:
                self.accept()
            return True
        self.btn_apply.setEnabled(True)
        QMessageBox.critical(self, trans.t("msg_error"),
                             error or trans.t("msg_proc_error"))
        self._update_controls()
        return False

    def _ask_to_close(self) -> None:
        box = QMessageBox(self)
        from utils.ui_utils import style_message_box
        style_message_box(box)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle(trans.t("retouch_close_title"))
        box.setText(trans.t("retouch_close_text"))
        # A narrow message box clipped the first button's last glyph
        # ("作为新输出应用") even though the action was fully explained.
        box.setMinimumWidth(620)
        apply_btn = box.addButton(trans.t("retouch_apply_close"),
                                  QMessageBox.ButtonRole.AcceptRole)
        discard_btn = box.addButton(trans.t("btn_discard_changes"),
                                    QMessageBox.ButtonRole.DestructiveRole)
        continue_btn = box.addButton(trans.t("btn_continue"),
                                     QMessageBox.ButtonRole.RejectRole)
        for button in (apply_btn, discard_btn, continue_btn):
            button.setMinimumWidth(120)
        self._confirm_box = box
        self._confirm_apply_button = apply_btn
        apply_btn.setEnabled(self._can_apply())
        box.setDefaultButton(continue_btn)
        def confirmed(_result):
            clicked = box.clickedButton()
            self._confirm_apply_button = None
            self._confirm_box = None
            box.deleteLater()
            if self._closing:
                return
            if clicked is discard_btn or (
                    clicked is apply_btn and self._apply(close_on_success=False)):
                self._allow_close = True
                self.close()

        # Closing is also a control command. Return to the event loop so the
        # same connection can discover and answer the modal confirmation.
        box.finished.connect(confirmed)
        box.setWindowModality(Qt.WindowModality.ApplicationModal)
        box.show()


    def reject(self) -> None:
        self.close()

    def closeEvent(self, event) -> None:
        if self._edit_dialog is not None:
            self._edit_dialog.reject()
            event.ignore()
            return
        if self._checkpoint_dialog is not None:
            self._checkpoint_dialog.reject()
            event.ignore()
            return
        if self._applying or (self._confirm_box is not None and not self._allow_close):
            event.ignore()
            return
        if self._closing:
            event.accept()
            return
        if not (self._applied or self._allow_close):
            if self.doc.stroke_active:
                self.end_stroke()
            if self._has_unsaved_changes():
                event.ignore()
                self._ask_to_close()
                return
        self._closing = True
        if self._confirm_box is not None:
            self._confirm_box.reject()
        self._finish_close()
        event.accept()

    def changeEvent(self, event) -> None:
        if not self._ui_ready or self._closing:
            super().changeEvent(event)
            return
        if event.type() == QEvent.Type.ActivationChange and not self.isActiveWindow():
            if self.doc.stroke_active:
                self.end_stroke()
            self._clear_preview()
            self._held_keys.clear()
            self.space_down = False
            self.source_canvas.setCursor(Qt.CursorShape.CrossCursor)
            self.result_canvas.setCursor(Qt.CursorShape.CrossCursor)
        super().changeEvent(event)

    # ----------------------------------------------------------- keyboard
    def _editing_text(self) -> bool:
        focused = QApplication.focusWidget()
        if isinstance(focused, (QLineEdit, QAbstractSpinBox)):
            return True
        parent = focused.parent() if focused is not None else None
        return isinstance(parent, QAbstractSpinBox)

    def _canvas_focused(self) -> bool:
        focused = QApplication.focusWidget()
        return focused in (self.source_canvas, self.result_canvas, self)

    def _handle_key(self, event) -> bool:
        key = event.key()
        mods = event.modifiers()
        ctrl = bool(mods & (Qt.KeyboardModifier.ControlModifier
                            | Qt.KeyboardModifier.MetaModifier))
        shift = bool(mods & Qt.KeyboardModifier.ShiftModifier)
        if self._confirm_box is not None or self._applying:
            return True
        if event.isAutoRepeat() and key in (Qt.Key.Key_Tab, Qt.Key.Key_Alt, Qt.Key.Key_Space):
            return key in self._held_keys
        if event.type() == QEvent.Type.KeyRelease:
            if key not in self._held_keys:
                return False
            self._held_keys.discard(key)
            if key == Qt.Key.Key_Tab:
                self._release_preview("before")
                return True
            if key == Qt.Key.Key_Alt:
                self._release_preview("source")
                return True
            if key == Qt.Key.Key_Space:
                self.space_down = False
                self.source_canvas.setCursor(Qt.CursorShape.CrossCursor)
                self.result_canvas.setCursor(Qt.CursorShape.CrossCursor)
                return True
            return False
        if event.type() != QEvent.Type.KeyPress or event.isAutoRepeat():
            return False

        if key == Qt.Key.Key_Escape:
            if self.doc.stroke_active:
                self._cancel_stroke()
            elif self.preview_mode is not None:
                self._clear_preview()
            elif self.isFullScreen():
                self._toggle_fullscreen()
            else:
                self.close()
            return True
        if key == Qt.Key.Key_F11:
            self._toggle_fullscreen()
            return True
        if key == Qt.Key.Key_F9:
            self._locate_contributing_frame()
            return True
        if ctrl and key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self._apply()
            return True
        if ctrl and key == Qt.Key.Key_Z:
            self._redo() if shift else self._undo()
            return True
        if ctrl and key == Qt.Key.Key_Y:
            self._redo()
            return True
        # Shift+Tab must remain a normal focus-navigation key: the "hold to
        # see the result before editing" preview is plain Tab on the canvas.
        if key == Qt.Key.Key_Tab and not shift and self._canvas_focused():
            if self.preview_mode is not None or self.doc.stroke_active:
                return False
            self._press_preview("before")
            if self.preview_mode == 'before':
                self._held_keys.add(key)
            return True
        if key == Qt.Key.Key_Alt and self._canvas_focused():
            # Keep Alt available for Alt+Click clone source picking.
            if self.doc.tool == "clone":
                return False
            if self.preview_mode is not None or self.doc.stroke_active:
                return False
            self._press_preview("source")
            if self.preview_mode == 'source':
                self._held_keys.add(key)
            return True
        if key == Qt.Key.Key_Space and self._canvas_focused():
            self._held_keys.add(key)
            self.space_down = True
            self.source_canvas.setCursor(Qt.CursorShape.OpenHandCursor)
            self.result_canvas.setCursor(Qt.CursorShape.OpenHandCursor)
            return True
        # Canvas letters and punctuation stay inside the canvas: typing in a
        # numeric field must never resize the brush or change frames.
        if not self._canvas_focused():
            return False
        if mods == (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier):
            if key == Qt.Key.Key_K:
                self._save_checkpoint()
                return True
            if key == Qt.Key.Key_L:
                self._load_checkpoint()
                return True
        if shift and self.doc.tool == "source" and key in (
                Qt.Key.Key_Left, Qt.Key.Key_Right, Qt.Key.Key_Up, Qt.Key.Key_Down):
            step = {
                Qt.Key.Key_Left: (-1, 0),
                Qt.Key.Key_Right: (1, 0),
                Qt.Key.Key_Up: (0, -1),
                Qt.Key.Key_Down: (0, 1),
            }[key]
            self._nudge_source_offset(*step)
            return True
        if key == Qt.Key.Key_F:
            self._fit()
            return True
        if key == Qt.Key.Key_1:
            self._zoom_100()
            return True
        if key in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
            self._zoom_step(1)
            return True
        if key == Qt.Key.Key_Minus:
            self._zoom_step(-1)
            return True
        if key == Qt.Key.Key_B:
            self._set_tool("source")
            return True
        if key == Qt.Key.Key_E:
            self._set_tool("restore")
            return True
        if key == Qt.Key.Key_S:
            self._set_tool("clone")
            return True
        if key in (_EXPOSURE_KEY, _TONES_KEY, _AUTO_BACKGROUND_KEY):
            modal = QApplication.activeModalWidget()
            if (mods != Qt.KeyboardModifier.NoModifier or self._action_blocked()
                    or (modal is not None and modal is not self)):
                return False
            if key == _EXPOSURE_KEY:
                self.rb_exposure.click()
            elif key == _TONES_KEY:
                self.btn_tones.click()
            else:
                self.btn_auto_bg.click()
            return True
        if key == Qt.Key.Key_BracketLeft:
            self._bump_diameter(0.8)
            return True
        if key == Qt.Key.Key_BracketRight:
            self._bump_diameter(1.25)
            return True
        if key == Qt.Key.Key_Comma:
            self._prev_frame()
            return True
        if key == Qt.Key.Key_Period:
            self._next_frame()
            return True
        return False

    def eventFilter(self, obj, event) -> bool:
        if self._closing or self._edit_dialog is not None or self._checkpoint_dialog is not None:
            return super().eventFilter(obj, event)
        if (event.type() == QEvent.Type.Wheel and obj is self.frame_list.viewport()
                and self.frame_list.isEnabled() and self._confirm_box is None and not self._applying
                and event.modifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.MetaModifier)):
            self._zoom_filmstrip(event)
            event.accept()
            return True
        if event.type() in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease):
            if self._confirm_box is not None or self._applying:
                return True
            if event.type() == QEvent.Type.KeyRelease:
                # Releasing a temporarily held key is cleanup, not editing:
                # it must run even when a field grabbed focus meanwhile.
                if (event.key() in (Qt.Key.Key_Tab, Qt.Key.Key_Alt, Qt.Key.Key_Space)
                        and self._handle_key(event)):
                    return True
            elif not self._editing_text() and self._handle_key(event):
                return True
        return super().eventFilter(obj, event)

    def keyPressEvent(self, event) -> None:
        if self._confirm_box is not None or self._applying:
            event.accept()
            return
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and not (
                event.modifiers() & (Qt.KeyboardModifier.ControlModifier
                                     | Qt.KeyboardModifier.MetaModifier)):
            event.accept()
            return
        if not self._editing_text() and self._handle_key(event):
            event.accept()
            return
        super().keyPressEvent(event)


