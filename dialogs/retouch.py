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
from PyQt6.QtWidgets import (
    QAbstractItemView, QAbstractSpinBox, QApplication, QButtonGroup, QCheckBox, QComboBox, QDialog,
    QFrame, QGridLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem,
    QMessageBox, QProgressBar, QPushButton, QRadioButton, QScrollArea, QSizePolicy,
    QSlider, QSpinBox, QSplitter, QStyle, QStyledItemDelegate, QStyleOptionButton,
    QStyleOptionViewItem, QStylePainter, QToolTip, QWidget,
)

from constants import (RETOUCH_UNDO_DEFAULT_MIB, RETOUCH_UNDO_DEFAULT_STROKES,
                       RETOUCH_UNDO_MAX_MIB, RETOUCH_UNDO_MAX_STROKES)
from core.source_frames import PREVIEW_EDGE, display_image
from dialogs.render_settings import _OptionLabel
from locales import trans
from ui._qt_builders import (button_bar, make_button, make_card, make_hbox, make_vbox)
from ui.context_help import ContextHelpBeacon, ContextHelpManager, register_help_target
from ui.styles import tokens
from utils import memory
from utils.colormap import get_lut, lut_preview_bgr
from utils.design_tokens import SPACE, palette
from utils.file_dialogs import FileDialog
from utils.frame_pixels import is_qobject_alive, run_pixel_worker, safe_disconnect
from utils.image_utils import thumbnail_bgr, to_display_uint8
from utils.path_identity import same_path
from utils.platform_utils import configure_native_worker_stack
from utils.retouch import (RetouchDocument, _STRIP_EDGE, adjust_tones,
                           prepare_retouch_document, retouch_filmstrip_preview)
from widgets.wipe_compare import WipeCompareWidget


_EXPOSURE_KEY = Qt.Key.Key_X
_TONES_KEY = Qt.Key.Key_T
_AUTO_BACKGROUND_KEY = Qt.Key.Key_A
_CHECKPOINT_SAVE_KEY = "Ctrl+Shift+K"
_CHECKPOINT_LOAD_KEY = "Ctrl+Shift+L"
_DEPTH_COLORMAP_KEY = "retouch/depth_colormap"
_DEPTH_OPACITY_KEY = "retouch/depth_opacity_percent"
_DEPTH_OPACITY_DEFAULT = 45

_SHARPNESS_WORKERS = set()
_DEPTH_MAP_WORKERS = set()
_SOURCE_WORKERS = set()
_FILMSTRIP_WORKERS = set()
_FILMSTRIP_SIZE_MIN = 48
_FILMSTRIP_SIZE_MAX = 112
_FILMSTRIP_SIZE_STEP = 16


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
    option.setStyleSheet('QCheckBox, QRadioButton { padding: 0; margin: 0; spacing: 0; }')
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


def _decode_region_preview(image, edge: int, cancelled, metadata, *,
                           use_preview_queue: bool = False):
    """Extract a bounded registered display preview from a raw/processed frame."""
    from core.aligned_previews import can_preview, registered_preview
    from core.render_context import _SourceRegion, _sample_source_region
    from core.source_frames import ProcessedFrame, SourceFrame, _decode_raw_preview, ensure_preview
    from core.source_previews import (_acquire_preview_turn, _priority_preview_request,
                                      _release_preview_turn)

    if not can_preview(image):
        return None
    replay = partial(registered_preview, image, should_cancel=cancelled, captured_only=True, edge=edge)
    if use_preview_queue:
        preview = replay()
    else:
        try:
            preview = registered_preview(image, should_cancel=cancelled, captured_only=False, edge=edge)
        except (OSError, ValueError):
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
        if use_preview_queue:
            with _priority_preview_request():
                if not _acquire_preview_turn(cancelled, True):
                    return None
                try:
                    pixels = ensure_preview(root, should_cancel=cancelled)
                    is_display = root.preview_is_display
                    if not root.preview_is_available or not can_preview(image, is_display=is_display):
                        pixels = _decode_raw_preview(root, cancelled, develop=False)
                        is_display = root.linear_metadata is None
                finally:
                    _release_preview_turn()
        else:
            pixels = _decode_raw_preview(root, cancelled, develop=False)
            is_display = root.linear_metadata is None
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
    if pixels is None or pixels.size == 0:
        return None
    if not is_display and metadata is not None:
        from utils.linear_dng import develop_linear
        pixels = develop_linear(pixels, metadata, should_cancel=cancelled)
    return None if cancelled() else to_display_uint8(pixels)


class _WorkerDialogMixin:
    """Shared worker-interruption guard for modal progress/task dialogs."""

    def _reject_running_worker(self, worker) -> bool:
        if worker is not None and worker.isRunning():
            worker.requestInterruption()
            self.cancel_button.setEnabled(False)
            self.cancel_button.setText(trans.t("compare_stopping"))
            return True
        return False

    def _handle_worker_close(self, event, running: bool) -> None:
        if running:
            self.reject()
            event.ignore()
        else:
            QDialog.closeEvent(self, event)


class _SourceWorker(QThread):
    """Load just the selected source and prepare its display off the GUI thread."""

    preview_ready = pyqtSignal(int, int, object)

    def __init__(self, frame, index, request, metadata, prepared, develop_threads=1, *,
                 navigation_edge=0, proxy_only: bool = False, display_edge: int = 0):
        super().__init__()
        configure_native_worker_stack(self)
        self.input_frame, self.index, self.request = frame, index, request
        self.metadata, self.prepared, self.develop_threads = metadata, prepared, develop_threads
        self.navigation_edge = max(0, int(navigation_edge or 0))
        self.proxy_only = bool(proxy_only)
        self.display_edge = max(0, int(display_edge or 0))
        self.navigation = self.pixels = self.display = self.masked_display = None
        self.valid = self.display_valid = self.error = None
        self.native_valid_ready = False

    def _bounded_preview(self, edge: int | None = None):
        """Registered display at most ``edge`` (or navigation_edge), or None when unavailable."""
        target_edge = self.navigation_edge if edge is None else max(1, int(edge))
        return _decode_region_preview(
            self.input_frame.image, target_edge, self.isInterruptionRequested,
            self.metadata, use_preview_queue=True)

    def _try_bounded(self, edge: int | None = None):
        try:
            return self._bounded_preview() if edge is None else self._bounded_preview(edge=edge)
        except (OSError, ValueError, RuntimeError, cv2.error):
            return None

    def run(self):
        try:
            from core.registration import deferred_warp_threads
            from core.source_frames import _small, validate_frame_source, without_source_cache_growth
            cancelled = self.isInterruptionRequested
            target_edge = max(self.navigation_edge, self.display_edge)
            if self.prepared is None and self.proxy_only and target_edge > 0:
                preview = self._try_bounded(edge=target_edge)
                if cancelled():
                    return
                if preview is not None:
                    display = _ensure_bgr(preview, contiguous=True)
                    if self.navigation_edge:
                        self.navigation = (_small(display, self.navigation_edge)
                                           if max(display.shape[:2]) > self.navigation_edge else display)
                        self.preview_ready.emit(self.request, self.index, self.navigation)
                    valid = self.input_frame.valid_mask(display=display, should_cancel=cancelled)
                    if cancelled():
                        return
                    masked = _apply_invalid_tint(display, valid) if valid is not None else None
                    if not cancelled():
                        self.valid, self.display_valid = None, valid
                        self.display, self.masked_display = display, masked
                    return

            if self.prepared is None and self.navigation_edge:
                preview = self._try_bounded()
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
                if not (self.proxy_only and frame.coverage is not None):
                    self.valid = frame.valid_mask(should_cancel=cancelled)
                    self.native_valid_ready = True
            else:
                validate_frame_source(self.input_frame.image)
                self.pixels, self.valid = self.prepared
                self.native_valid_ready = True
            if cancelled():
                return
            image, valid_for_display = self.pixels, self.valid
            if self.display_edge > 0 and max(image.shape[:2]) > self.display_edge:
                image = _small(image, self.display_edge)
                if self.input_frame.coverage is not None:
                    valid_for_display = self.input_frame.valid_mask(display=image, should_cancel=cancelled)
                elif valid_for_display is not None:
                    valid_for_display = cv2.resize(
                        valid_for_display.astype(np.uint8), (image.shape[1], image.shape[0]),
                        interpolation=cv2.INTER_NEAREST) > 0
            elif self.proxy_only and self.input_frame.coverage is not None:
                valid_for_display = self.input_frame.valid_mask(display=image, should_cancel=cancelled)
            if self.metadata is not None:
                from utils.linear_dng import develop_linear
                image = develop_linear(image, self.metadata, workers=self.develop_threads,
                                       should_cancel=cancelled)
            if cancelled():
                return
            display = _ensure_bgr(to_display_uint8(image), contiguous=True)
            if cancelled():
                return
            if self.navigation_edge and self.navigation is None:
                self.navigation = _small(display, self.navigation_edge)
            masked = _apply_invalid_tint(display, valid_for_display) if valid_for_display is not None else None
            if not cancelled():
                self.display_valid, self.display, self.masked_display = valid_for_display, display, masked
        except Exception as exc:
            if not self.isInterruptionRequested():
                self.error = exc


class _StandaloneRetouchWorker(QThread):
    progress = pyqtSignal(int, int)

    def __init__(self, result_path, source_paths):
        super().__init__()
        configure_native_worker_stack(self)
        self.result_path, self.source_paths = result_path, tuple(source_paths)
        self.result = self.error = None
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


class _RetouchProgressDialog(_WorkerDialogMixin, QDialog):
    """Keep the parent alive until retouch I/O finishes or cancels."""

    def __init__(self, title, message, worker, parent, *, modal: bool = False,
                 progress_total: int | None = None):
        super().__init__(parent)
        self.setWindowTitle(title)
        if modal:
            self.setModal(True)
        layout = make_vbox(self)
        self.label = QLabel(message)
        layout.addWidget(self.label)
        self.progress_bar = None
        if progress_total is not None:
            self.progress_bar = QProgressBar()
            self.progress_bar.setRange(0, progress_total)
            layout.addWidget(self.progress_bar)
        self.cancel_button = make_button(trans.t("btn_cancel"), self.reject)
        layout.addWidget(self.cancel_button)
        self._cancel_requested = False
        self.worker = worker
        self.worker.finished.connect(self._on_worker_finished)

    def _on_worker_finished(self):
        self.accept()

    def start(self):
        if self._cancel_requested:
            return QDialog.DialogCode.Rejected
        self.worker.start()
        return self.exec()

    def reject(self):
        self._cancel_requested = True
        if not self._reject_running_worker(self.worker):
            super().reject()

    def closeEvent(self, event):
        self._handle_worker_close(event, self.worker.isRunning())


class StandaloneRetouchLoadDialog(_RetouchProgressDialog):
    """Keep the loader and its parent alive until native decoding stops."""

    def __init__(self, result_path, source_paths, parent=None):
        super().__init__(
            trans.t('standalone_retouch_action'), trans.t('standalone_retouch_sources'),
            _StandaloneRetouchWorker(result_path, source_paths),
            parent, modal=True, progress_total=len(source_paths) + 1)
        self.worker.progress.connect(self._progress)

    def _progress(self, index, total):
        self.progress_bar.setMaximum(total)
        self.progress_bar.setValue(index)

    def _on_worker_finished(self):
        if self._cancel_requested:
            self.worker.cancelled = True
            self.worker.result = None
            QDialog.reject(self)
        else:
            self.accept()

    def start(self):
        if self._cancel_requested:
            self.worker.cancelled = True
            return QDialog.DialogCode.Rejected
        return super().start()

    def reject(self):
        self._cancel_requested = True
        if self.worker.isRunning():
            self.label.setText(trans.t('compare_stopping'))
            super().reject()
        else:
            self.worker.cancelled = True
            self.worker.result = None
            QDialog.reject(self)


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


class _FilmstripPreviewWorker(QThread):
    def __init__(self, requests, metadata, edge, dpr):
        super().__init__()
        configure_native_worker_stack(self)
        self.requests, self.metadata, self.edge, self.dpr = requests, metadata, edge, dpr
        self.images = {}

    def run(self):
        for row, image in self.requests:
            if self.isInterruptionRequested():
                return
            try:
                preview = retouch_filmstrip_preview(
                    image, self.metadata, self.edge, cancelled=self.isInterruptionRequested)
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
                self._store(row, self._base[row] if image is None else image,
                            1.0 if image is None else worker.dpr, True)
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


class _SharpnessWorker(QThread):
    """Compute one shared-scale detail map for every source frame."""

    ready = pyqtSignal(int, object)
    progress = pyqtSignal(int, int, int)
    failed = pyqtSignal(int, str)

    def __init__(self, frames, request_id: int, preview_side: int = 768, *,
                 navigation_previews=None, linear_dng_metadata=None):
        super().__init__()
        configure_native_worker_stack(self)
        self.frames = list(frames)
        self.request_id, self.preview_side = int(request_id), int(preview_side)
        self.navigation_previews = list(navigation_previews) if navigation_previews is not None else None
        self.linear_dng_metadata = linear_dng_metadata

    def _bounded_frame_display(self, index: int, frame):
        from core.source_frames import ProcessedFrame, SourceFrame, resolve_frame

        if self.navigation_previews is not None and 0 <= index < len(self.navigation_previews):
            cached = self.navigation_previews[index]
            if isinstance(cached, np.ndarray) and cached.size > 0:
                sh, sw = frame.image.shape[:2] if hasattr(frame.image, "shape") else (0, 0)
                target_min = min(self.preview_side, max(sh, sw, 1)) if (sh and sw) else self.preview_side
                if max(cached.shape[:2]) >= min(target_min, 256):
                    return cached

        raw = frame.image
        if isinstance(raw, (ProcessedFrame, SourceFrame)):
            preview = _decode_region_preview(
                raw, self.preview_side, self.isInterruptionRequested,
                self.linear_dng_metadata, use_preview_queue=False)
            if preview is not None:
                return preview

        image = (resolve_frame(raw, should_cancel=self.isInterruptionRequested)
                 if isinstance(raw, ProcessedFrame) else display_image(raw))
        return None if (image is None or image.size == 0) else to_display_uint8(image)

    def run(self) -> None:
        try:
            detail, total = {}, len(self.frames)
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
                        image, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                        interpolation=cv2.INTER_AREA)
                display = _ensure_bgr(to_display_uint8(image))
                lap = cv2.Laplacian(cv2.cvtColor(display, cv2.COLOR_BGR2GRAY), cv2.CV_32F, ksize=3)
                detail[index] = cv2.GaussianBlur(np.abs(lap), (0, 0), max(1.0, display.shape[1] / 300.0))
                self.progress.emit(self.request_id, index + 1, total)
            if not detail:
                self.ready.emit(self.request_id, {})
                return
            peak = max(1e-6, max(float(np.percentile(m, 99.5)) for m in detail.values()))
            maps = {}
            for index, energy in detail.items():
                if self.isInterruptionRequested():
                    return
                maps[index] = cv2.applyColorMap(
                    (np.clip(energy / peak, 0.0, 1.0) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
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
        self.doc, self.request_id, self.max_side = doc, int(request_id), int(max_side)

    def run(self) -> None:
        try:
            idx_map, origin, valid_mask = self.doc.source_index_map(
                max_side=self.max_side, cancelled=self.isInterruptionRequested)
            if not self.isInterruptionRequested():
                self.ready.emit(self.request_id, idx_map, origin, valid_mask)
        except Exception as exc:
            if not self.isInterruptionRequested():
                self.failed.emit(self.request_id, str(exc))


class _TaskWorker(QThread):
    def __init__(self):
        super().__init__()
        self.result = self.error = None
        self.cancelled = False


class _ToneWorker(_TaskWorker):
    def __init__(self, doc, exposure, contrast, **adjustments):
        super().__init__()
        self.doc, self.exposure, self.contrast, self.adjustments = doc, exposure, contrast, adjustments
        self.status, self.error = "", ""

    def run(self):
        try:
            self.status = self.doc.adjust_tones(
                self.exposure, self.contrast, self.isInterruptionRequested, **self.adjustments)
        except Exception as exc:
            self.error = str(exc)


class _CheckpointWorker(_TaskWorker):
    def __init__(self, doc, operation, path=None, *, approved=None):
        super().__init__()
        self.doc, self.operation, self.path, self.approved = doc, operation, path, approved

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


class _CheckpointDialog(_RetouchProgressDialog):
    def __init__(self, doc, path, parent, operation="load", *, approved=None):
        title = "save" if operation == "save" else "load"
        message = {"save": "saving", "load": "loading", "summary": "reading"}[operation]
        super().__init__(trans.t("retouch_checkpoint_" + title), trans.t("retouch_checkpoint_" + message),
                         _CheckpointWorker(doc, operation, path, approved=approved), parent)


class _RetouchProjectWorker(_TaskWorker):
    def __init__(self, action):
        super().__init__()
        self.action = action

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
    from core.frame_storage import frame_region
    from core.resource_policy import require_memory
    from utils.retouch_project import load_retouch_project

    document, context, label = load_retouch_project(path, state, cancelled=cancelled)
    require_memory(document.width * document.height * 6)
    displays = []
    for image in (document.base, document.working):
        if cancelled():
            raise InterruptedError("Retouch project loading cancelled")
        if context.linear_dng_metadata is None and image.dtype == np.uint8 and image.ndim == 3:
            display = image
        else:
            with frame_region(image) as pixels:
                display = _ensure_bgr(_display_retouch_image(pixels, context.linear_dng_metadata, cancelled))
        displays.append(display)
    if cancelled():
        raise InterruptedError("Retouch project loading cancelled")
    return document, context, label, displays


class RetouchProjectLoadDialog(_RetouchProgressDialog):
    def __init__(self, path, state, parent):
        self.cancel_requested = False
        super().__init__(trans.t("retouch_project_open"), trans.t("retouch_project_loading"),
                         _RetouchProjectWorker(partial(_load_project_workspace, path, state)), parent)

    def reject(self):
        self.cancel_requested = True
        super().reject()


class _ToneDialog(_WorkerDialogMixin, QDialog):
    """Preview a sampled current result, then commit one history entry."""

    _SLIDER_SPECS = (
        ("exposure", "retouch_exposure_amount", -200, 200),
        ("contrast", "retouch_tones_contrast", -100, 100),
        ("highlights", "retouch_tones_highlights", -100, 100),
        ("shadows", "retouch_tones_shadows", -100, 100),
        ("saturation", "retouch_tones_saturation", -100, 100),
        ("temperature", "retouch_tones_temperature", -100, 100),
    )

    def __init__(self, doc, parent=None):
        super().__init__(parent)
        self.doc, self.worker = doc, None
        self.setWindowTitle(trans.t("retouch_tones_title"))
        self.setModal(True)
        stride = max(1, int(np.ceil(max(doc.height, doc.width) / 1280)))
        self.sample = np.array(doc.working[::stride, ::stride], copy=True, order="C")
        self._preview_timer = QTimer(self, singleShot=True, interval=40)
        self._preview_timer.timeout.connect(self._refresh_preview)

        layout = make_vbox(self)
        columns = QSplitter(Qt.Orientation.Horizontal)
        columns.setChildrenCollapsible(False)

        settings = QWidget()
        settings_layout = make_vbox(settings, margins=(0, 0, 4, 0))
        settings_header = make_hbox()
        settings_header.addWidget(_make_bold_label(trans.t("retouch_tones_title")), 1)
        self.reset_button = make_button(trans.t("btn_reset"), self._reset_adjustments, auto_default=False)
        settings_header.addWidget(self.reset_button)
        settings_layout.addLayout(settings_header)

        self.controls = QScrollArea()
        self.controls.setWidgetResizable(True)
        self.controls.setFrameShape(QFrame.Shape.NoFrame)
        page = QWidget()
        rows = make_vbox(page, margins=(0, 0, 8, 0))
        tone_rows = []
        for attr, key, lo, hi in self._SLIDER_SPECS:
            row = _NumberRow(trans.t(key), lo, hi, 0)
            row.valueChanged.connect(self._schedule_preview)
            rows.addWidget(row)
            setattr(self, attr, row)
            tone_rows.append(row)
        self.tone_rows = tuple(tone_rows)
        rows.addStretch(1)
        self.controls.setWidget(page)
        settings_layout.addWidget(self.controls, 1)
        settings.setMinimumWidth(250)
        settings.setMaximumWidth(400)
        columns.addWidget(settings)

        preview_panel = QWidget()
        preview_layout = make_vbox(preview_panel, margins=(4, 0, 0, 0))
        header = make_hbox()
        header.addWidget(_make_bold_label(trans.t("retouch_tones_preview")), 1)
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

        buttons, (self.apply_button, self.cancel_button) = button_bar((
            (trans.t("btn_ok"), self._apply, {"object_name": "primaryButton", "auto_default": False}),
            (trans.t("btn_cancel"), self.reject, {"auto_default": False}),
        ))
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
        exposure, contrast = self.exposure.value() / 100.0, self.contrast.value() / 100.0
        adjustments = self._adjustments()
        after = (self._make_preview(adjust_tones(self.sample, exposure, contrast, **adjustments))
                 if any((exposure, contrast, *adjustments.values())) else self._before_pixmap)
        self.preview.set_images(self._before_pixmap, after,
                                trans.t("retouch_tones_before"), trans.t("retouch_tones_after"))

    def _reset_adjustments(self):
        self._preview_timer.stop()
        for row in self.tone_rows:
            row.setValue(0)
        self._refresh_preview()

    def _adjustments(self):
        return {name: getattr(self, name).value() / 100.0
                for name in ("highlights", "shadows", "saturation", "temperature")}

    def _set_controls_enabled(self, enabled: bool) -> None:
        for widget in (*self.tone_rows, self.compare_box, self.reset_button, self.apply_button):
            widget.setEnabled(enabled)

    def _apply(self):
        if self.worker is not None:
            return
        if not any(row.value() for row in self.tone_rows):
            self.accept()
            return
        if self.doc.working.nbytes > self.doc.history.max_bytes:
            QMessageBox.warning(self, trans.t("msg_warning"), trans.t("retouch_tones_oversize"))
            return
        self._preview_timer.stop()
        self._set_controls_enabled(False)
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
            self._set_controls_enabled(True)
            self.cancel_button.setEnabled(True)
            self.cancel_button.setText(trans.t("btn_cancel"))
            self._schedule_preview()
        elif worker.status in ("committed", "empty"):
            self.accept()
        elif worker.status == "record_limit":
            QMessageBox.warning(self, trans.t("msg_warning"), trans.t("retouch_checkpoint_record_limit"))
            super().reject()
        else:
            super().reject()

    def reject(self):
        if not self._reject_running_worker(self.worker):
            self._preview_timer.stop()
            super().reject()

    def closeEvent(self, event):
        if self.worker is None:
            self._preview_timer.stop()
        self._handle_worker_close(event, self.worker is not None)


class _AutoBackgroundWorker(QThread):
    progressed = pyqtSignal(float, str)
    resource_notice = pyqtSignal(str)

    def __init__(self, doc, preset, clean, keep_soft_parts, use_gpu, thread_count=1,
                 *, resource_preference="balanced"):
        super().__init__()
        configure_native_worker_stack(self)
        self.doc, self.preset, self.clean = doc, preset, clean
        self.keep_soft_parts, self.use_gpu = keep_soft_parts, use_gpu
        self.thread_count, self.resource_preference = thread_count, resource_preference
        self.status = self.error = ""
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


class _AutoBackgroundDialog(_WorkerDialogMixin, QDialog):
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
        self.doc, self.worker = doc, None
        self.setWindowTitle(trans.t("retouch_auto_bg"))
        self.setModal(True)
        margin = SPACE["lg"]
        layout = make_vbox(self, margins=margin, spacing=SPACE["md"])
        self.options_scroll = QScrollArea()
        self.options_scroll.setWidgetResizable(True)
        self.options_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.options_scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        options = QWidget()
        option_layout = make_vbox(options, margins=0, spacing=SPACE["sm"])

        def section(title):
            card, inner = make_card("card", margins=SPACE["md"], spacing=SPACE["sm"])
            card.setAccessibleName(title)
            inner.addWidget(_make_bold_label(title))
            option_layout.addWidget(card)
            return inner

        self.setToolTip("\n\n".join(
            trans.t(key) for key in ("retouch_auto_bg_when", "retouch_auto_bg_suitable", "retouch_auto_bg_manual")))
        register_help_target(self, "retouch_overlays")

        source_layout = section(trans.t("retouch_auto_bg_source"))
        edge_layout = section(trans.t("retouch_auto_bg_edges"))
        settings = get_settings()
        group = QButtonGroup(self)
        for attr, key, control in (("rb_auto", "retouch_auto_bg_auto_short", "auto_background_auto"),
                                   ("rb_soft", "retouch_auto_bg_soft", "auto_background_soft"),
                                   ("rb_sharp", "retouch_auto_bg_sharp", "auto_background_sharp")):
            btn = QRadioButton(trans.t(key))
            btn.setProperty("controlId", control)
            hint = trans.t("retouch_auto_bg_hint")
            if attr == "rb_auto":
                hint = trans.t("retouch_auto_bg_auto") + "\n\n" + hint
            btn.setToolTip(hint)
            group.addButton(btn)
            source_layout.addWidget(btn)
            setattr(self, attr, btn)
        mode = str(settings.value("retouch/auto_bg_mode", "auto"))
        {"soft": self.rb_soft, "sharp": self.rb_sharp}.get(mode, self.rb_auto).setChecked(True)

        for attr, key, control, tip, skey, default in (
            ("chk_clean", "retouch_auto_bg_clean", "auto_background_clean",
             "retouch_auto_bg_clean_hint", "retouch/auto_bg_clean", "true"),
            ("chk_soft_parts", "retouch_auto_bg_soft_parts", "auto_background_keep_soft",
             "retouch_auto_bg_soft_parts_hint", "retouch/auto_bg_soft_parts", "false"),
        ):
            box = QCheckBox(trans.t(key))
            box.setProperty("controlId", control)
            box.setToolTip(trans.t(tip))
            box.setChecked(str(settings.value(skey, default)).lower() in ("true", "1"))
            edge_layout.addWidget(box)
            setattr(self, attr, box)
        option_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.options_scroll.setWidget(options)
        layout.addWidget(self.options_scroll, 1)

        self.progress_box, working = make_card("card", margins=margin, spacing=SPACE["sm"])
        progress_heading = make_hbox()
        self.stage_label = _make_bold_label()
        self.stage_label.setWordWrap(True)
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
        self.resource_notice_label = _muted_label(wrap=True, visible=False)
        working.addWidget(self.resource_notice_label)
        self.progress_box.hide()
        layout.addWidget(self.progress_box, 0, Qt.AlignmentFlag.AlignTop)

        hint = trans.t("retouch_auto_bg_hint")
        if getattr(doc, "stacked_image", None) is not None:
            hint += "\n" + trans.t("retouch_auto_bg_from_stacked")
        buttons, (self.cancel_button, self.run_button) = button_bar((
            (trans.t("dialog_close"), self.reject,
             {"auto_default": False, "control_id": "auto_background_cancel"}),
            (trans.t("retouch_auto_bg_run"), self._run,
             {"object_name": "primaryButton", "control_id": "auto_background_run", "tooltip": hint}),
        ))
        self.run_button.setDefault(True)
        layout.addLayout(buttons)
        self.status = self.preset = ""
        self._fit_options()
        group.checkedButton().setFocus()

    def _fit_options(self):
        from utils.ui_utils import size_dialog_to_content
        size_dialog_to_content(self, self.options_scroll, preferred_width=500)

    def _run(self):
        if self.worker is not None:
            return
        from utils.settings_store import get_settings
        preset = "sharp" if self.rb_sharp.isChecked() else ("soft" if self.rb_soft.isChecked() else "auto")
        clean, soft_parts = self.chk_clean.isChecked(), self.chk_soft_parts.isChecked()
        settings = get_settings()
        settings.setValue("retouch/auto_bg_mode", preset)
        settings.setValue("retouch/auto_bg_clean", "true" if clean else "false")
        settings.setValue("retouch/auto_bg_soft_parts", "true" if soft_parts else "false")
        self.preset = preset
        selected = [self.rb_auto.group().checkedButton().text(),
                    *(box.text() for box in (self.chk_clean, self.chk_soft_parts) if box.isChecked())]
        self.selection_label.setText(" · ".join(selected))
        self.resource_notice_label.clear()
        self.resource_notice_label.hide()
        self.options_scroll.hide()
        self.run_button.hide()
        self.progress_box.show()
        self.cancel_button.setText(trans.t("btn_cancel"))
        self.cancel_button.setFocus()
        self._show_progress(0.0, "preparing source frames")
        window = getattr(self.parentWidget(), "window_main", None)
        use_gpu = (window.use_gpu if hasattr(window, "use_gpu")
                   else settings.value("rendering/use_gpu", True, type=bool))
        raw_threads = (window.thread_count if hasattr(window, "thread_count")
                       else settings.value("rendering/thread_count", 0, type=int))
        resource_preference = (window.resource_preference if hasattr(window, "resource_preference")
                               else settings.value("rendering/resource_preference", "balanced", type=str))
        self.worker = _AutoBackgroundWorker(
            self.doc, preset, clean, soft_parts, use_gpu, max(0, int(raw_threads or 0)),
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
        from utils.feature_telemetry import record_feature_event
        worker = self.worker
        self.worker = None
        self.status = worker.status
        worker.deleteLater()
        outcome = ("failed" if (worker.error or worker.status in ("unsupported", "oversize", "record_limit"))
                   else ("success" if worker.status in ("committed", "empty") else "cancelled"))
        record_feature_event(feature="auto_background", outcome=outcome, source="gui")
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
        self._handle_worker_close(event, self.worker is not None)


class _RetouchCanvas(QWidget):
    """One synchronized image canvas with a brush cursor."""

    def __init__(self, dialog: "RetouchDialog", role: str):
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

    def _view_origin(self, offset_x: int = 0, offset_y: int = 0) -> tuple[float, float, float]:
        s = self.dlg.view.scale
        return (s,
                self.width() / 2.0 - self.dlg.view.center.x() * s + offset_x * s,
                self.height() / 2.0 - self.dlg.view.center.y() * s + offset_y * s)

    def hud_rect(self) -> QRect:
        if not self._hud_text or self._hud_opacity <= 0.0:
            return QRect()
        fm = self.fontMetrics()
        pill_w, pill_h = fm.horizontalAdvance(self._hud_text) + 34, max(28, fm.height() + 12)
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
        painter.fillRect(clip_rect, QColor(tokens()['retouchCanvas']))
        qimage, width, height, ox, oy = self.dlg.canvas_image(self.role)
        if qimage is not None and width > 0 and height > 0:
            rect = self.image_rect(width, height, ox, oy)
            draw_target = QRectF(clip_rect).adjusted(-2.0, -2.0, 2.0, 2.0).intersected(rect)
            if not draw_target.isEmpty() and rect.width() > 0 and rect.height() > 0:
                painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
                painter.drawImage(draw_target, qimage,
                                  self._mapped_src_rect(draw_target, rect, qimage.width(), qimage.height()))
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
        painter.drawPixmap(bx, by, _depth_legend_pixmap(bar_w, bar_h, self.dlg._depth_overlay_palette))
        painter.drawRect(bx, by, bar_w, bar_h)
        painter.setPen(QColor(t["text"]))
        painter.drawText(x + 8, text_y, left_text)
        painter.drawText(bx + bar_w + 5, text_y, right_text)
        painter.restore()

    def _paint_hud_pill(self, painter: QPainter) -> None:
        if not self._hud_text or self._hud_opacity <= 0.0:
            return
        fm = painter.fontMetrics()
        pill_w, pill_h = fm.horizontalAdvance(self._hud_text) + 34, max(28, fm.height() + 12)
        x, y = max(8.0, (self.width() - pill_w) / 2.0), 12.0
        painter.save()
        painter.setOpacity(self._hud_opacity)
        t = self._begin_pill(painter, QRectF(x, y, pill_w, pill_h), pill_h / 2.0, 232)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(t["accent"]))
        painter.drawEllipse(QPointF(x + 13.0, y + pill_h / 2.0), 3.5, 3.5)
        font = painter.font()
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(QColor(t["text"]))
        painter.drawText(int(x + 22), int(y + (pill_h + fm.ascent() - fm.descent()) / 2.0), self._hud_text)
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
        color = QColor(255, 255, 255, 235) if self.dlg.cursor_source_valid() else QColor(255, 88, 88, 240)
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


class RetouchDialog(QDialog):
    """Interactive retouch workspace for brush-based focus plane painting."""

    def __init__(self, window_main, *, record, apply_callback, parent=None,
                 input_paths=(), document=None, project_path=None, initial_displays=None):
        self.cursor_pos = self.preview_mode = self._preview_owner = None
        self.space_down = False
        self._held_keys = set()
        self._applied = self._applying = self._allow_close = self._closing = False
        self._confirm_box = self._confirm_apply_button = None
        self._syncing_frames = self._syncing_tools = False
        self._source_ready = self._source_loading = False
        self._source_request = 0
        self._source_published = self._source_worker = None
        self._display_previews, self._display_preview_bytes = {}, 0
        self._display_proxy_cache, self._display_proxy_cache_bytes = OrderedDict(), 0
        self._source_qimage = self._pure_source_qimage = None
        self._source_display = self._source_clean_display = self._source_masked_display = None
        self._source_valid = self._source_geometry = self._source_display_index = None
        self._before_qimage = self._result_display = self._result_qimage = None
        self._sharpness_maps, self._sharpness_worker = {}, None
        self._sharpness_started, self._sharpness_request = False, 0
        self._depth_overlay_levels = self._depth_overlay_valid = None
        self._depth_overlay_bounds = self._depth_overlay_pixmap = None
        self._depth_overlay_palette = "turbo"
        self._depth_map_worker, self._depth_map_started, self._depth_map_request = None, False, 0
        self._picking_clone_origin = self._eviction_announced = self._was_maximized = self._ui_ready = False
        self._last_tolerance_rgb = self._f9_scroll_anim = self._f9_flash_row = self._normal_geometry = None
        self._checkpoint_dialog = self._edit_dialog = None
        self._notice, self._stroke_lock_widgets = "", []
        super().__init__(parent or window_main)

        self._source_timer = self._make_timer(self._finish_source_request)
        self._notice_timer = self._make_timer(self._clear_notice)
        self._f9_flash_timer = self._make_timer(self._clear_f9_frame_highlight)
        self._depth_style_timer = self._make_timer(self._render_depth_overlay, 35)

        self.window_main, self.record, self.apply_callback = window_main, record, apply_callback
        self.input_paths, self._resumable_project_path = tuple(input_paths), project_path
        stacked_source = getattr(getattr(window_main, "output_manager", None), "stacked_source", None)
        stacked = stacked_source(record) if callable(stacked_source) else None

        def prepare():
            strokes = getattr(window_main, "retouch_undo_strokes", RETOUCH_UNDO_DEFAULT_STROKES)
            mib = getattr(window_main, "retouch_undo_mib", RETOUCH_UNDO_DEFAULT_MIB)
            max_strokes = max(1, min(strokes, RETOUCH_UNDO_MAX_STROKES))
            max_bytes = max(1, min(mib, RETOUCH_UNDO_MAX_MIB)) * 1024**2
            if mib != RETOUCH_UNDO_DEFAULT_MIB:
                available, _, commit, job = memory.admission_memory_bytes()
                headroom = min(value for value in (available, commit, job) if value is not None)
                max_bytes = min(max_bytes, max(1, headroom // 4))
            doc = prepare_retouch_document(record.image, record.context, undo_limits=(max_strokes, max_bytes))
            if stacked is not None:
                from core.source_frames import resolve_frame
                doc.stacked_image = resolve_frame(stacked.image)
            return doc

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
        self._build_ui()
        self._ui_ready = True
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
        self.destroyed.connect(lambda _object=None, ref=weakref.ref(self): _release_dialog_buffers(ref))

    def _make_timer(self, slot, interval: int | None = None) -> QTimer:
        timer = QTimer(self, singleShot=True) if interval is None else QTimer(self, singleShot=True, interval=interval)
        timer.timeout.connect(slot)
        return timer

    @staticmethod
    def _make_number_row(label: str, lo: int, hi: int, val: int, tooltip: str,
                         on_change, *, control_prefix: str | None = None,
                         header_widget: QWidget | None = None) -> _NumberRow:
        row = _NumberRow(label, lo, hi, val, header_widget=header_widget)
        row.setToolTip(tooltip)
        for child in (row.slider, row.spin, row._label):
            child.setToolTip(tooltip)
        if control_prefix:
            row.slider.setProperty("controlId", f"{control_prefix}_slider")
            row.spin.setProperty("controlId", f"{control_prefix}_spin")
        row.valueChanged.connect(on_change)
        return row

    def _build_ui(self) -> None:
        from ui.right_panel import ElidingLabel

        outer = make_vbox(self, margins=(8, 6, 8, 4), spacing=3)
        no_key = trans.t("retouch_no_shortcut")

        # Top header
        top = make_hbox(spacing=8)
        self.lbl_title = _make_bold_label()
        self.lbl_title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.lbl_source_summary = _muted_label(ignored=True)
        self.lbl_unsaved = _muted_label()
        title_col = make_vbox(margins=0, spacing=0)
        title_col.addWidget(self.lbl_title)
        title_col.addWidget(self.lbl_source_summary)
        top.addLayout(title_col, 1)
        top.addWidget(self.lbl_unsaved)

        # Toolbar
        toolbar = QWidget()
        toolbar_layout = make_hbox(toolbar, margins=0, spacing=4)
        for attr, kind, name_key, cid, tip, slot in (
            ("btn_undo", "undo", "retouch_undo", "retouch_undo",
             trans.t("retouch_tip_undo") + " (Ctrl+Z)", self._undo),
            ("btn_redo", "redo", "retouch_redo", "retouch_redo",
             trans.t("retouch_tip_redo") + " (Ctrl+Y / Ctrl+Shift+Z)", self._redo),
            ("btn_save_checkpoint", "save_checkpoint", "retouch_checkpoint_save", "retouch_save_checkpoint",
             f"{trans.t('retouch_tip_save')} ({_CHECKPOINT_SAVE_KEY})\n{trans.t('retouch_shortcut_scope')}",
             self._save_checkpoint),
            ("btn_load_checkpoint", "load_checkpoint", "retouch_checkpoint_load", "retouch_load_checkpoint",
             f"{trans.t('retouch_tip_load')} ({_CHECKPOINT_LOAD_KEY})\n{trans.t('retouch_shortcut_scope')}",
             self._load_checkpoint),
            ("btn_before", "before", "retouch_before_short", "retouch_before",
             f"{trans.t('retouch_shortcut_before')} (Tab)\n{trans.t('retouch_shortcut_scope')}", None),
            ("btn_locate_frame", "locate_frame", "retouch_locate_frame_short", "retouch_locate_frame",
             trans.t("retouch_locate_frame_hint") + " (F9)", self._locate_contributing_frame),
            ("btn_shortcuts", "shortcuts", "retouch_open_shortcuts", "retouch_shortcuts",
             trans.t("retouch_tip_shortcuts") + "\n" + no_key, self._show_shortcuts),
        ):
            btn = _RetouchIconButton(kind, trans.t(name_key), parent=toolbar)
            btn.setProperty("controlId", cid)
            btn.setToolTip(tip)
            if slot is not None:
                btn.clicked.connect(slot)
            setattr(self, attr, btn)
        self.btn_before.pressed.connect(lambda: self._press_preview("before"))
        self.btn_before.released.connect(lambda: self._release_preview("before"))
        self.btn_save_project = make_button(
            trans.t("retouch_project_save"), self._save_resumable_project,
            object_name="secondaryButton", auto_default=False, control_id="retouch_save_project",
            tooltip=trans.t("retouch_project_save_tip"), parent=toolbar)
        register_help_target(self.btn_save_project, "retouch_resumable_project")
        self.btn_context_help = ContextHelpBeacon(toolbar)
        parent_mgr = getattr(self.parent(), "_context_help_manager", None)
        self._owned_help_manager = None if parent_mgr is not None else ContextHelpManager(self)
        self.btn_context_help._manager = parent_mgr or self._owned_help_manager

        for group in ((self.btn_undo, self.btn_redo),
                      (self.btn_save_checkpoint, self.btn_load_checkpoint, self.btn_save_project),
                      (self.btn_before, self.btn_locate_frame)):
            for widget in group:
                toolbar_layout.addWidget(widget)
            if group[0] is not self.btn_before:
                sep = QFrame(toolbar)
                sep.setFrameShape(QFrame.Shape.VLine)
                sep.setFrameShadow(QFrame.Shadow.Sunken)
                sep.setFixedHeight(20)
                toolbar_layout.addWidget(sep)
        toolbar_layout.addStretch(1)
        toolbar_layout.addWidget(self.btn_shortcuts)
        toolbar_layout.addWidget(self.btn_context_help)
        register_help_target(toolbar, "retouch_toolbar")
        register_help_target(self, "retouch_tools")

        # Canvases + Splitter
        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setChildrenCollapsible(False)
        self.left_panel = QWidget()
        left_layout = make_vbox(self.left_panel, margins=0, spacing=3)
        self.lbl_source_header = _muted_label(trans.t("retouch_stack"), ignored=True)
        self.source_canvas = _RetouchCanvas(self, "source")
        left_layout.addWidget(self.lbl_source_header)
        left_layout.addWidget(self.source_canvas, 1)

        right_panel = QWidget()
        right_layout = make_vbox(right_panel, margins=0, spacing=3)
        self.lbl_result_header = _muted_label(trans.t("retouch_result_title"), ignored=True)
        self.lbl_zoom = QLabel(trans.t("retouch_zoom_level").format(percent=100))
        self.lbl_zoom.setObjectName("retouchZoom")
        self.lbl_zoom.setProperty("controlId", "retouch_zoom")
        result_heading = make_hbox(margins=0)
        result_heading.addWidget(self.lbl_result_header, 1)
        result_heading.addWidget(self.lbl_zoom, 0, Qt.AlignmentFlag.AlignRight)
        self.result_canvas = _RetouchCanvas(self, "result")
        right_layout.addLayout(result_heading)
        self.lbl_zoom.ensurePolished()
        self.lbl_source_header.setMinimumHeight(self.lbl_zoom.sizeHint().height())
        right_layout.addWidget(self.result_canvas, 1)
        for panel in (self.left_panel, right_panel):
            self.splitter.addWidget(panel)

        # Side panel
        self.side_scroll = QScrollArea()
        self.side_scroll.setWidgetResizable(True)
        self.side_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.side_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.side_scroll.setMinimumWidth(240)
        self.side_scroll.setMaximumWidth(340)
        self.side_panel = QWidget()
        side = make_vbox(self.side_panel, margins=(6, 0, 12, 4), spacing=6)

        tools_card, tools_layout = make_card("card", margins=SPACE["sm"], spacing=SPACE["xs"])
        tools_hdr = make_hbox(margins=0, spacing=6)
        self.lbl_active_tool = _muted_label(trans.t("retouch_tool_source"))
        self.lbl_active_tool.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        tools_hdr.addWidget(_make_bold_label(trans.t("retouch_tools")))
        tools_hdr.addWidget(self.lbl_active_tool, 1)
        tools_layout.addLayout(tools_hdr)
        self.tool_group = QButtonGroup(self)
        self.tool_group.setExclusive(True)
        tool_strip = make_hbox(margins=0, spacing=6)
        for idx, (attr, tool, name_key, tip, cid) in enumerate((
            ("rb_source", "source", "retouch_tool_source", trans.t("retouch_help") + " (B)", None),
            ("rb_restore", "restore", "retouch_tool_restore", trans.t("retouch_help_restore") + " (E)", None),
            ("rb_exposure", "exposure", "retouch_tool_exposure",
             _canvas_shortcut_tip("retouch_exposure_hint", _EXPOSURE_KEY), None),
            ("rb_clone", "clone", "retouch_tool_clone", trans.t("retouch_clone_hint") + " (S)", "retouch_tool_clone"),
        )):
            btn = _RetouchIconButton(tool, trans.t(name_key), checkable=True, size=34)
            btn.setToolTip(tip)
            if cid:
                btn.setProperty("controlId", cid)
            btn.toggled.connect(lambda on, t=tool: self._set_tool(t) if on else None)
            self.tool_group.addButton(btn, idx)
            tool_strip.addWidget(btn)
            setattr(self, attr, btn)
        tool_strip.addStretch(1)
        tools_layout.addLayout(tool_strip)
        side.addWidget(tools_card)
        register_help_target(tools_card, "retouch_tools")

        brush_card, brush_layout = make_card("card", margins=SPACE["sm"], spacing=SPACE["xs"])
        for attr, label, lo, hi, val, tip, cb, cprefix in (
            ("num_exposure", trans.t("retouch_exposure_amount"), -200, 200, 50,
             trans.t("retouch_exposure_hint") + "\n" + no_key,
             lambda v: None if self.doc.stroke_active else setattr(self.doc, "exposure", v / 100.0), None),
            ("num_diameter", trans.t("retouch_diameter"), 1, 2048, self.doc.diameter,
             trans.t("retouch_brush_wheel_hint") + " ([ / ])", self._on_brush_changed, "retouch_diameter"),
            ("num_hardness", "", 0, 100, int(round(self.doc.hardness * 100)),
             trans.t("retouch_tip_hardness") + "\n" + no_key, self._on_brush_changed, "retouch_hardness"),
            ("num_opacity", "", 1, 100, int(round(self.doc.opacity * 100)),
             trans.t("retouch_tip_opacity") + "\n" + no_key, self._on_brush_changed, "retouch_opacity"),
        ):
            row = self._make_number_row(label, lo, hi, val, tip, cb, control_prefix=cprefix)
            brush_layout.addWidget(row)
            setattr(self, attr, row)
        side.addWidget(brush_card)
        register_help_target(brush_card, "retouch_brush_params")

        self.source_options_box, src_opts = make_card("card", margins=SPACE["sm"], spacing=SPACE["xs"])
        self.color_tolerance_swatch = _ColorSwatchWidget(size=18)
        self.color_tolerance_swatch.setProperty("controlId", "retouch_color_tolerance_swatch")
        self.color_tolerance_swatch.setToolTip(trans.t("retouch_color_swatch_empty"))
        self.num_color_tolerance = self._make_number_row(
            "", 0, 100, self.doc.color_tolerance,
            trans.t("retouch_color_tolerance_hint") + "\n" + no_key,
            self._on_color_tolerance_changed, control_prefix="retouch_color_tolerance",
            header_widget=self.color_tolerance_swatch)
        self.num_brightness = self._make_number_row(
            "", -50, 50, self.doc.brush_brightness,
            trans.t("retouch_brightness_hint") + "\n" + no_key,
            self._on_brightness_changed, control_prefix="retouch_brightness")
        src_opts.addWidget(self.num_color_tolerance)
        src_opts.addWidget(self.num_brightness)
        self.chk_auto_brightness, _ = _make_check_option(
            src_opts, "retouch_brightness_auto", trans.t("retouch_brightness_auto_hint") + "\n" + no_key,
            lambda on: None if self.doc.stroke_active else self.doc.set_brush_auto_brightness(on),
            control_id="retouch_brightness_auto")
        lbl_offset = QLabel(trans.t("retouch_local_offset"))
        lbl_offset.setWordWrap(True)
        lbl_offset.setToolTip(trans.t("retouch_local_offset_hint"))
        src_opts.addWidget(lbl_offset)
        offset_row = make_hbox(margins=0, spacing=SPACE["xs"])
        for attr, prefix in (("spin_offset_x", "X "), ("spin_offset_y", "Y ")):
            spin = QSpinBox()
            spin.setProperty("compactSpin", True)
            spin.setRange(-self.doc.MAX_SOURCE_OFFSET, self.doc.MAX_SOURCE_OFFSET)
            spin.setPrefix(prefix)
            spin.setMinimumWidth(68)
            spin.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            spin.setKeyboardTracking(False)
            spin.setToolTip(trans.t("retouch_local_offset_hint"))
            spin.valueChanged.connect(self._on_source_offset_changed)
            offset_row.addWidget(spin, 1)
            setattr(self, attr, spin)
        src_opts.addLayout(offset_row)
        offset_btns = make_hbox(margins=0, spacing=SPACE["xs"])
        self.btn_auto_align = _eliding_btn(
            trans.t("retouch_auto_align_patch"), self._auto_align_patch,
            tip=trans.t("retouch_auto_align_patch_hint"), layout=offset_btns, stretch=2,
            control_id="retouch_auto_align_patch")
        self.btn_reset_offset = _eliding_btn(
            trans.t("retouch_reset_offset"), self._reset_source_offset,
            tip=trans.t("retouch_reset_offset_hint"), layout=offset_btns, stretch=1,
            control_id="retouch_reset_offset")
        src_opts.addLayout(offset_btns)
        side.addWidget(self.source_options_box)
        register_help_target(self.source_options_box, "retouch_source_options")

        self.clone_options_box, clone_opts = make_card("card", margins=SPACE["sm"], spacing=SPACE["xs"])
        self.clone_mode_group = QButtonGroup(self)
        for idx, (attr, mode, key, tip) in enumerate((
            ("rb_clone_area", "area", "retouch_clone_mode_area", "retouch_clone_mode_area_hint"),
            ("rb_clone_pattern", "pattern", "retouch_clone_mode_pattern", "retouch_clone_mode_pattern_hint"),
        )):
            rb = QRadioButton(trans.t(key))
            rb.setToolTip(trans.t(tip))
            rb.toggled.connect(lambda on, m=mode: self._set_clone_mode(m) if on else None)
            self.clone_mode_group.addButton(rb, idx)
            _add_wrapped_option(clone_opts, rb)
            setattr(self, attr, rb)
        self.rb_clone_area.setChecked(True)
        self.btn_pick_clone = _eliding_btn(
            trans.t("retouch_clone_pick"), self._toggle_pick_clone, checkable=True,
            tip=trans.t("retouch_clone_pick_hint"), layout=clone_opts, control_id="retouch_clone_pick")
        self.lbl_clone_origin = _muted_label(trans.t("retouch_clone_origin_unset"), wrap=True)
        clone_opts.addWidget(self.lbl_clone_origin)
        side.addWidget(self.clone_options_box)
        register_help_target(self.clone_options_box, "retouch_clone_options")

        overlays_card, ov_layout = make_card("card", margins=SPACE["sm"], spacing=SPACE["xs"])
        self.chk_sharp, _ = _make_check_option(
            ov_layout, "retouch_show_sharpness",
            f"{trans.t('retouch_show_sharpness_hint')}\n{trans.t('retouch_sharpness_legend')}\n{no_key}",
            self._toggle_sharpness, control_id="retouch_sharpness")
        self.lbl_sharp_state = _muted_label(wrap=True, visible=False)
        ov_layout.addWidget(self.lbl_sharp_state)
        self.chk_depth_map, _ = _make_check_option(
            ov_layout, "retouch_show_depth_map", trans.t("retouch_show_depth_map_hint") + "\n" + no_key,
            self._toggle_depth_map, control_id="retouch_depth_map")
        self.lbl_depth_state = _muted_label(wrap=True, visible=False)
        ov_layout.addWidget(self.lbl_depth_state)
        self.depth_overlay_controls = self._build_depth_overlay_controls()
        ov_layout.addWidget(self.depth_overlay_controls)
        self.btn_auto_bg = _eliding_btn(
            trans.t("retouch_auto_bg") + "…", self._auto_background, layout=ov_layout,
            tip=_canvas_shortcut_tip("retouch_auto_bg_hint", _AUTO_BACKGROUND_KEY),
            control_id="retouch_auto_background")
        self.chk_missing, self.missing_option_row = _make_check_option(
            ov_layout, "retouch_missing_show", trans.t("retouch_missing_legend") + "\n" + no_key,
            self._toggle_missing, control_id="retouch_missing_data")
        self.btn_save_missing = _eliding_btn(
            trans.t("retouch_missing_save"), self._save_missing, layout=ov_layout, visible=False,
            tip=f"{trans.t('retouch_missing_save')}\n{trans.t('retouch_missing_legend')}\n{no_key}",
            control_id="retouch_save_missing")
        self.btn_tones = _eliding_btn(
            trans.t("retouch_tones_title") + "…", self._adjust_tones, layout=ov_layout,
            tip=_canvas_shortcut_tip("retouch_tones_hint", _TONES_KEY))
        self.btn_restore_all = _eliding_btn(
            trans.t("retouch_restore_all"), self._restore_all,
            tip=trans.t("retouch_restore_all_confirm") + "\n" + no_key, control_id="retouch_restore")
        side.addWidget(overlays_card)
        register_help_target(overlays_card, "retouch_overlays")
        side.addStretch(1)

        self.btn_apply = _eliding_btn(
            trans.t("retouch_apply"), self._apply, object_name="primaryButton",
            tip=trans.t("retouch_apply_hint") + " (Ctrl+Enter)", control_id="retouch_apply")
        self.btn_apply.setDefault(False)
        self.btn_cancel = make_button(
            trans.t("btn_cancel"), self.reject, control_id="retouch_cancel",
            tooltip=trans.t("retouch_tip_cancel") + " (Esc)", auto_default=False)

        self.side_scroll.setWidget(self.side_panel)
        self.side_container = QWidget()
        side_outer = make_vbox(self.side_container, margins=0, spacing=4)
        side_outer.addWidget(self.side_scroll, 1)
        footer = QWidget()
        footer_layout = make_vbox(footer, margins=(6, 0, 12, 0), spacing=4)
        footer_layout.addWidget(self.btn_restore_all)
        footer_actions = make_hbox(margins=0, spacing=6)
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

        # Filmstrip
        strip = QWidget()
        self._filmstrip = strip
        strip_layout = make_vbox(strip, margins=(4, 2, 4, 2), spacing=2)
        strip_row = make_hbox(spacing=4)
        self.btn_prev = make_button("◀", self._prev_frame, object_name="retouchStripNav")
        self.btn_prev.setFixedWidth(32)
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
        self.frame_list.setSelectionMode(QListWidget.SelectionMode.SingleSelection)
        self.frame_list.currentRowChanged.connect(
            lambda r: None if (self._syncing_frames or r < 0) else self._select_frame(r))
        self.btn_next = make_button("▶", self._next_frame, object_name="retouchStripNav")
        self.btn_next.setFixedWidth(32)
        self.frame_spin = QSpinBox()
        self.frame_spin.setProperty("compactSpin", True)
        self.frame_spin.setRange(1, 1)
        self.frame_spin.setKeyboardTracking(False)
        self.frame_spin.ensurePolished()
        self.frame_spin.setFixedWidth(self.frame_spin.minimumSizeHint().width())
        self.frame_spin.valueChanged.connect(
            lambda v: None if self._syncing_frames else self._select_frame(int(v) - 1))
        for w, st in ((self.btn_prev, 0), (self.frame_list, 1), (self.btn_next, 0), (self.frame_spin, 0)):
            strip_row.addWidget(w, st) if st else strip_row.addWidget(w)
        strip_layout.addLayout(strip_row)
        self.frame_slider = QSlider(Qt.Orientation.Horizontal)
        self.frame_slider.setProperty("controlId", "retouch_frame")
        self.frame_slider.setRange(0, 0)
        self.frame_slider.setSingleStep(1)
        self.frame_slider.setPageStep(1)
        self.frame_slider.setToolTip(trans.t("retouch_stack_hint"))
        self.frame_slider.valueChanged.connect(
            lambda v: None if self._syncing_frames else self._select_frame(int(v)))
        strip_layout.addWidget(self.frame_slider)
        self._size_filmstrip(_STRIP_EDGE)
        strip.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        register_help_target(strip, "retouch_filmstrip")

        # Keep changing status messages from resizing the workspace.
        status = make_vbox(margins=(6, 0, 6, 0), spacing=2)
        status_row = make_hbox()
        self.lbl_coords = QLabel()
        self.lbl_frame_status = ElidingLabel("", elide_mode=Qt.TextElideMode.ElideMiddle)
        self.lbl_state = ElidingLabel("")
        self.lbl_state.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.lbl_undo_status = ElidingLabel("")
        self.lbl_undo_status.setProperty("controlId", "retouch_undo_status")
        status_row.addWidget(self.lbl_coords)
        status_row.addWidget(self.lbl_frame_status, 1)
        status_row.addWidget(self.lbl_state, 1)
        status.addLayout(status_row)
        status.addWidget(self.lbl_undo_status)

        outer.addLayout(top)
        outer.addWidget(toolbar)
        outer.addWidget(self.splitter, 1)
        outer.addWidget(strip)
        outer.addLayout(status)

        self._stroke_lock_widgets = [
            self.btn_undo, self.btn_redo, self.btn_save_checkpoint,
            self.btn_load_checkpoint, self.btn_save_project, self.btn_before,
            self.btn_locate_frame, self.btn_shortcuts,
            self.frame_list, self.frame_spin, self.frame_slider, self.btn_prev, self.btn_next,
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
        grid_height = size + max(18, view.fontMetrics().height() + 4) + 12
        list_height = grid_height + max(14, view.horizontalScrollBar().sizeHint().height()) + 6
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
        target = max(_FILMSTRIP_SIZE_MIN, min(
            _FILMSTRIP_SIZE_MAX, size + (_FILMSTRIP_SIZE_STEP if delta > 0 else -_FILMSTRIP_SIZE_STEP) * steps))
        if target != size:
            row = view.indexAt(event.position().toPoint()).row()
            self._size_filmstrip(target)
            item = view.item(row) if row >= 0 else view.currentItem()
            if item is not None:
                view.scrollToItem(item, QAbstractItemView.ScrollHint.PositionAtCenter)
            get_settings().setValue(RETOUCH_FILMSTRIP_SIZE_KEY, target)

    def _restore_geometry(self) -> None:
        from utils.settings_store import RETOUCH_FILMSTRIP_SIZE_KEY, get_settings
        settings = get_settings()
        try:
            size = settings.value(RETOUCH_FILMSTRIP_SIZE_KEY, _STRIP_EDGE, type=int)
        except (TypeError, ValueError):
            size = _STRIP_EDGE
        self._size_filmstrip(max(_FILMSTRIP_SIZE_MIN, min(_FILMSTRIP_SIZE_MAX, size)))
        geometry = settings.value("retouch/geometry")
        restored = self.restoreGeometry(geometry) if geometry is not None else False
        screen = self.screen() or QApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            style = self.style()
            frame = style.pixelMetric(QStyle.PixelMetric.PM_DefaultFrameWidth, None, self)
            title = style.pixelMetric(QStyle.PixelMetric.PM_TitleBarHeight, None, self)
            max_w, max_h = max(1, avail.width() - 2 * frame), max(1, avail.height() - title - 2 * frame)
            self.setMinimumSize(min(900, max_w), min(600, max_h))
            if not restored:
                self.resize(min(1280, max(900, avail.width() - 80)), min(820, max(600, avail.height() - 100)))
            self.resize(min(self.width(), max_w), min(self.height(), max_h))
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
            item.setTextAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignBottom)
            self.frame_list.addItem(item)
        self.frame_list.blockSignals(False)
        count = max(1, self.doc.frame_count)
        self.frame_spin.setRange(1, count)
        self.frame_spin.setSuffix(f" / {count}")
        self.frame_spin.ensurePolished()
        spin_w = self.frame_spin.fontMetrics().horizontalAdvance(f"{count} / {count}") + 38
        self.frame_spin.setFixedWidth(max(self.frame_spin.minimumSizeHint().width(), spin_w))
        self.frame_slider.blockSignals(True)
        self.frame_slider.setRange(0, max(0, self.doc.frame_count - 1))
        self.frame_slider.setValue(self.doc.frame_index)
        self.frame_slider.blockSignals(False)

    def _update_titles(self) -> None:
        depth = ("16-bit" if self.doc.base.dtype == np.uint16
                 else ("8-bit" if self.doc.base.dtype == np.uint8 else str(self.doc.base.dtype)))
        self._full_title = f"{self.record.display_label} · {self.doc.width}×{self.doc.height} · {depth}"
        self._elide_title()
        self.lbl_title.setToolTip(self._full_title)
        self.lbl_result_header.setText(trans.t("retouch_result_title"))
        self.lbl_result_header.setToolTip(self.record.display_label)
        self._update_source_summary()
        self._update_dirty_ui()

    def _update_source_summary(self) -> None:
        """Compact provenance: method, registration, frame count and domain."""
        label = getattr(self, "lbl_source_summary", None)
        if label is None:
            return
        context = getattr(self.record, "context", None)
        parts = []
        algorithm = getattr(context, "algorithm", "") if context else ""
        if algorithm:
            parts.append(str(algorithm))
        alignment = getattr(context, "alignment", "") if context else ""
        parts.append(trans.t("retouch_source_aligned" if alignment and alignment != "none"
                             else "retouch_source_unaligned"))
        count = int(getattr(context, "source_count", 0) or 0) if context else 0
        if count:
            parts.append(trans.t("retouch_source_frames").format(n=count))
        parts.append(trans.t("retouch_source_roi" if (context and getattr(context, "roi_rect", None))
                             else "retouch_source_full"))
        label.setText(" · ".join(parts))
        details = [self.record.display_label]
        if context is not None:
            details.extend(frame.name for frame in context.frames)
            if context.roi_rect:
                details.append(f"ROI: {context.roi_rect}")
        label.setToolTip("\n".join(details))
        if self.doc.frame_count:
            self.lbl_source_header.setToolTip(os.path.basename(self.doc.active_frame.name))

    def _elide_title(self) -> None:
        if self._closing or not is_qobject_alive(self) or not hasattr(self, "_full_title"):
            return
        self.lbl_title.setText(self.lbl_title.fontMetrics().elidedText(
            self._full_title, Qt.TextElideMode.ElideMiddle, max(120, self.lbl_title.width())))

    def _update_canvases(self) -> None:
        self.source_canvas.update()
        self.result_canvas.update()

    def _set_source_header(self, index: int, *, loading: bool = False) -> None:
        name = os.path.basename(self.doc.frames[index].name)
        text = trans.t("retouch_frame").format(i=index + 1, n=self.doc.frame_count, name=name)
        self.lbl_source_header.setText(text + ("…" if loading else ""))
        self.lbl_source_header.setToolTip(name)

    def _publish_source(self, index: int, request: int, display, valid, masked_display) -> None:
        self._source_loading = False
        self._set_source_display(display, valid, masked_display=masked_display)
        self._source_ready = True
        self._source_published = (index, request, self.doc.active_frame.frame_id, valid)
        self._update_canvases()
        self._set_source_header(index, loading=False)
        self._update_controls()
        self._update_status()

    def _select_frame(self, index: int, initial: bool = False) -> None:
        if not initial and (self.doc.stroke_active or (index == self.doc.frame_index and self._source_ready)):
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
        self._set_source_header(index, loading=True)
        self._source_ready, self._source_published, self._source_loading = False, None, True
        preview = self._navigation_preview(index)
        if preview is not None:
            self._set_source_display(preview, None)
        self._update_canvases()
        if self._source_worker is not None:
            self._source_worker.requestInterruption()
        self._source_request += 1
        self._update_controls()
        self._update_status()
        self._source_timer.start(0 if (initial or index in self._display_proxy_cache) else 30)

    def _prev_frame(self) -> None:
        self._select_frame(self.doc.frame_index - 1)

    def _next_frame(self) -> None:
        self._select_frame(self.doc.frame_index + 1)

    def _display_image(self, image, metadata=...):
        if metadata is ...:
            metadata = getattr(self.record.context, 'linear_dng_metadata', None)
        return _display_retouch_image(image, metadata)

    @staticmethod
    def _proxy_entry_bytes(entry) -> int:
        disp, val, mask = entry
        return int(disp.nbytes) + (int(val.nbytes) if val is not None else 0) + (
            int(mask.nbytes) if mask is not None else 0)

    def _remember_display_proxy(self, index: int, display, valid, masked_display) -> None:
        if display is None:
            return
        budget, entry = 64 * 1024 * 1024, (display, valid, masked_display)
        entry_bytes = self._proxy_entry_bytes(entry)
        if entry_bytes > budget:
            return
        prev = self._display_proxy_cache.pop(index, None)
        if prev is not None:
            self._display_proxy_cache_bytes -= self._proxy_entry_bytes(prev)
        self._display_proxy_cache[index] = entry
        self._display_proxy_cache_bytes += entry_bytes
        while len(self._display_proxy_cache) > 1 and self._display_proxy_cache_bytes > budget:
            _, evicted = self._display_proxy_cache.popitem(last=False)
            self._display_proxy_cache_bytes -= self._proxy_entry_bytes(evicted)

    def _finish_source_request(self) -> None:
        if self._closing or self._source_ready or self._source_worker is not None:
            return
        from core.source_frames import ProcessedFrame, SourceFrame as LazySourceFrame

        index, request = self.doc.frame_index, self._source_request
        cached = self._display_proxy_cache.get(index)
        if cached is not None:
            self._display_proxy_cache.move_to_end(index)
            self._publish_source(index, request, *cached)
            return

        metadata = getattr(self.record.context, 'linear_dng_metadata', None)
        frame = self.doc.frames[index]
        is_lazy = isinstance(frame.image, (LazySourceFrame, ProcessedFrame))
        large_lazy = is_lazy and (int(getattr(frame.image, 'nbytes', 0) or 0) > 8 * 1024 * 1024
                                  or max(frame.height, frame.width) > 2048)
        reduced = large_lazy or max(frame.height, frame.width) > 2048
        display_edge = max(1024, self._display_preview_edge()) if reduced else 0
        worker = _SourceWorker(
            frame, index, request, metadata, self.doc.prepared_source(index),
            self._source_develop_threads(metadata),
            navigation_edge=(0 if self._navigation_preview(index) is not None else self._display_preview_edge()),
            proxy_only=large_lazy or (reduced and frame.coverage is not None), display_edge=display_edge)
        self._source_worker, self._source_loading = worker, True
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

        worker.preview_ready.connect(
            lambda req, idx, disp: dialog_ref() and dialog_ref()._source_preview_ready(req, idx, disp))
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
        if used + self._display_preview_bytes + display.nbytes <= _NAVIGATION_PREVIEW_BYTES:
            self._display_previews[index] = display
            self._display_preview_bytes += display.nbytes

    def _source_preview_ready(self, request, index, display) -> None:
        if (self._closing or request != self._source_request
                or index != self.doc.frame_index or self._source_ready):
            return
        self._remember_display_preview(index, display)
        self._set_source_display(display, None)
        self._update_canvases()

    def _source_develop_threads(self, metadata) -> int:
        """Apply the user's thread setting to the selected frame's RAW development."""
        if metadata is None:
            return 1
        try:
            configured = int(getattr(self.window_main, 'thread_count', 0) or 0)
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
            self.doc.retain_prepared_source(worker.index, worker.pixels, worker.valid,
                                            mask_ready=worker.native_valid_ready)
        display_valid = worker.display_valid
        self._remember_display_proxy(worker.index, worker.display, display_valid, worker.masked_display)
        if self.doc.source_previews[worker.index] is None:
            self.doc.source_previews[worker.index] = thumbnail_bgr(worker.display, _STRIP_EDGE)
            self._filmstrip_delegate.invalidate(worker.index)
            self.frame_list.viewport().update()
        self._publish_source(worker.index, worker.request, worker.display, display_valid, worker.masked_display)

    def _clear_source_display(self) -> None:
        self._source_qimage = self._pure_source_qimage = None
        self._source_display = self._source_clean_display = self._source_masked_display = None
        self._source_valid = self._source_geometry = self._source_display_index = None
        self.source_canvas.update()
        if self.preview_mode == "source":
            self.result_canvas.update()

    def _set_source_display(self, display, valid, *, masked_display=None):
        self._source_clean_display = _ensure_bgr(display, contiguous=True)
        self._source_masked_display, self._source_valid = masked_display, valid
        frame = self.doc.active_frame
        self._source_geometry = (frame.width, frame.height, frame.offset_x, frame.offset_y)
        self._source_display_index = self.doc.frame_index
        self._pure_source_qimage = _qimage_from_bgr(self._source_clean_display, copy=False)
        self._render_source_overlay()

    def _render_source_overlay(self):
        display = self._source_clean_display
        if display is None:
            return
        sharp_heat = (self._sharpness_maps.get(self._source_display_index)
                      if (self.chk_sharp.isChecked() and self._sharpness_maps) else None)
        if sharp_heat is not None:
            heat = cv2.resize(sharp_heat, (display.shape[1], display.shape[0]), interpolation=cv2.INTER_LINEAR)
            display = cv2.addWeighted(display, 0.45, heat, 0.55, 0)
            if self._source_valid is not None:
                display = _apply_invalid_tint(display, self._source_valid)
        elif self._source_valid is not None:
            display = (self._source_masked_display if self._source_masked_display is not None
                       else _apply_invalid_tint(display, self._source_valid))
        self._source_display = display
        self._source_qimage = (self._pure_source_qimage if display is self._source_clean_display
                               else _qimage_from_bgr(display, copy=False))
        self.source_canvas.update()
        if self.preview_mode == "source":
            self.result_canvas.update()

    def _refresh_before_display(self, display=None) -> None:
        self._before_qimage = _qimage_from_bgr(
            _ensure_bgr(self._display_image(self.doc.base)) if display is None else display)

    def _refresh_result_display(self, display=None) -> None:
        if display is None:
            display = _ensure_bgr(self._tint_missing(self._display_image(self.doc.working)))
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
        if not (self._result_display is self.doc.working and not missing_on):
            display = self._display_image(self.doc.working[y0:y1, x0:x1])
            if self._result_display.ndim == 3 and display.ndim == 2:
                display = cv2.cvtColor(display, cv2.COLOR_GRAY2BGR)
            self._result_display[y0:y1, x0:x1] = self._tint_missing(display, (y0, y1, x0, x1))
        self._result_qimage = _qimage_from_bgr(self._result_display, copy=False)
        self.result_canvas.update(self.result_canvas.widget_rect_for_image_rect(rect))

    def canvas_image(self, role: str):
        """(qimage, width, height, offset_x, offset_y) for one canvas."""
        if role == "source":
            return (None, 0, 0, 0, 0) if self._source_qimage is None else (self._source_qimage, *self._source_geometry)
        if self.preview_mode == "before":
            return (self._before_qimage, self.doc.width, self.doc.height, 0, 0)
        if self.preview_mode == "source":
            return (None, 0, 0, 0, 0) if self._source_qimage is None else (self._pure_source_qimage, *self._source_geometry)
        return (self._result_qimage, self.doc.width, self.doc.height, 0, 0)

    def _fit(self) -> None:
        if self._closing or self.doc is None or not is_qobject_alive(self) or self.doc.stroke_active:
            return
        self.view.center = QPointF(self.doc.width / 2.0, self.doc.height / 2.0)
        self.view.fit = True
        scales = [min((c.width() - 6) / float(self.doc.width), (c.height() - 6) / float(self.doc.height))
                  for c in (self.source_canvas, self.result_canvas)
                  if c.isVisible() and c.width() >= 2 and c.height() >= 2]
        if scales:
            self.view.scale = max(1e-6, min(scales))
        self._update_views()

    def _zoom_100(self) -> None:
        if not self.doc.stroke_active:
            self.view.fit = False
            self.view.scale = 1.0 / max(1.0, self.result_canvas.devicePixelRatioF())
            self._update_views()

    def _zoom_step(self, direction: int) -> None:
        """Keyboard zoom around the canvas centre (same clamp as the wheel)."""
        if not self.doc.stroke_active:
            c = self.result_canvas
            self.zoom_at(c, QPointF(c.width() / 2.0, c.height() / 2.0), 1.25 if direction > 0 else 0.8)

    def zoom_at(self, canvas: _RetouchCanvas, pos: QPointF, factor: float) -> None:
        if self.doc.stroke_active:
            return
        old, dpr = self.view.scale, max(1.0, canvas.devicePixelRatioF())
        new = min(max(old * factor, 0.05 / dpr), 16.0 / dpr)
        if abs(new - old) < 1e-9:
            return
        before = canvas.widget_to_image(pos)
        self.view.scale, self.view.fit = new, False
        self.view.center += before - canvas.widget_to_image(pos)
        self._update_views()

    def pan_by(self, dx: float, dy: float) -> None:
        if not self.doc.stroke_active and self.view.scale > 0:
            self.view.center -= QPointF(dx / self.view.scale, dy / self.view.scale)
            self.view.fit = False
            self._update_views()

    def _update_views(self) -> None:
        self._update_canvases()
        self._update_status()

    def canvas_resized(self) -> None:
        if self._ui_ready and not self._closing and self.doc is not None and is_qobject_alive(self):
            self._fit() if self.view.fit else self._update_status()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._ui_ready:
            self._elide_title()
            QTimer.singleShot(0, self._elide_title)
            if self.view.fit:
                self._fit()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self._ui_ready:
            QTimer.singleShot(0, self._elide_title)
            QTimer.singleShot(0, self._fit)

    def set_cursor(self, x: float, y: float) -> None:
        old = [c.cursor_rect() for c in (self.source_canvas, self.result_canvas)]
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
        old = [c.cursor_rect() for c in (self.source_canvas, self.result_canvas)]
        self.cursor_pos = None
        for canvas, rect in zip((self.source_canvas, self.result_canvas), old):
            if not rect.isEmpty():
                canvas.update(rect)
        self._update_tolerance_swatch()
        self._update_status()

    @staticmethod
    def _bgr_to_rgb_tuple(bgr) -> tuple[int, int, int]:
        if len(bgr) >= 3:
            return (int(round(bgr[2])), int(round(bgr[1])), int(round(bgr[0])))
        v = int(round(bgr[0])) if bgr else 0
        return (v, v, v)

    def _update_tolerance_swatch(self) -> None:
        swatch = getattr(self, "color_tolerance_swatch", None)
        if swatch is None or self.doc is None:
            return
        if not (self.doc.tool == "source" and self.doc.color_tolerance > 0):
            swatch.set_swatch(None, locked=False, active=False)
            swatch.setToolTip(trans.t("retouch_color_swatch_empty"))
            return
        if self.doc.stroke_active and self.doc._stroke is not None and "tolerance_ref" in self.doc._stroke:
            rgb = self._bgr_to_rgb_tuple(self.doc._stroke["tolerance_ref"])
            self._last_tolerance_rgb = rgb
            swatch.set_swatch(rgb, locked=True, active=True)
            swatch.setToolTip(trans.t("retouch_color_swatch_active").format(r=rgb[0], g=rgb[1], b=rgb[2]))
            return
        if self.cursor_pos is not None and self.image_contains(self.cursor_pos.x(), self.cursor_pos.y()):
            rgb = self._bgr_to_rgb_tuple(self.doc._sample_color_255(self.cursor_pos.x(), self.cursor_pos.y()))
            self._last_tolerance_rgb = rgb
        else:
            rgb = self._last_tolerance_rgb
        swatch.set_swatch(rgb, locked=False, active=True)
        swatch.setToolTip(
            trans.t("retouch_color_swatch_preview").format(r=rgb[0], g=rgb[1], b=rgb[2])
            if rgb is not None else trans.t("retouch_color_swatch_empty"))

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
            origin, start = self.doc._stroke["clone_origin"], self.doc._stroke["points"][0]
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
        sx, sy = x - self.doc.source_offset_x, y - self.doc.source_offset_y
        if not frame.contains(sx, sy):
            return False
        lx, ly = frame.local_point(sx, sy)
        if frame.coverage is not None:
            return frame.coverage.valid_at(int(lx), int(ly))
        if mask is None:
            return True
        mh, mw = mask.shape[:2]
        if (mh, mw) != (frame.height, frame.width):
            return bool(mask[min(mh - 1, max(0, int(ly * mh / max(1, frame.height)))),
                             min(mw - 1, max(0, int(lx * mw / max(1, frame.width))))])
        return bool(mask[int(ly), int(lx)])

    def _update_status(self) -> None:
        if self._closing or self.doc is None or not is_qobject_alive(self):
            return
        dpr = max(1.0, self.result_canvas.devicePixelRatioF())
        self.lbl_zoom.setText(trans.t("retouch_zoom_level").format(percent=int(round(self.view.scale * dpr * 100))))
        self.lbl_coords.setText("" if self.cursor_pos is None else
                                f"x: {int(self.cursor_pos.x())}  y: {int(self.cursor_pos.y())}")
        frame = self.doc.active_frame
        self.lbl_frame_status.setText(trans.t("retouch_frame").format(
            i=self.doc.frame_index + 1, n=self.doc.frame_count, name=os.path.basename(frame.name)))
        tool = trans.t(f"retouch_tool_{self.doc.tool}")
        if self.doc.tool == 'source' and self._source_loading:
            tool = self.lbl_source_header.text()
        elif self.doc.tool == "clone" and self.doc.clone_origin is None:
            tool = trans.t("retouch_clone_origin_unset")
        elif self.cursor_pos is not None and self.doc.tool == "source" and not self.cursor_source_valid():
            sx = self.cursor_pos.x() - self.doc.source_offset_x
            sy = self.cursor_pos.y() - self.doc.source_offset_y
            prefix = trans.t("retouch_source_roi") + " · " if not frame.contains(sx, sy) else ""
            tool = prefix + trans.t("retouch_source_unavailable")
        self.lbl_state.setText((self._notice or tool).replace("\n", " "))

    def _set_notice(self, text: str) -> None:
        if self._closing or self.doc is None:
            return
        self._notice = text
        self._update_status()
        self._notice_timer.stop()
        self._notice_timer.start(7000)

    def _clear_notice(self) -> None:
        self._notice = ""
        if not self._closing and self.doc is not None:
            self._update_status()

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
        self._update_canvases()
        self._update_controls()

    def _show_shortcuts(self) -> None:
        dialog = QDialog(self)
        dialog.setWindowTitle(trans.t('retouch_shortcuts_help'))
        dialog.setProperty('controlId', 'retouch_shortcuts_dialog')
        root = make_vbox(dialog)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        page = QWidget()
        content = make_vbox(page)
        note = QLabel(trans.t('retouch_shortcut_scope'))
        note.setWordWrap(True)
        content.addWidget(note)
        for title, entries in (
            ('retouch_shortcut_navigation', (
                ('F', 'retouch_fit'), ('1', 'retouch_zoom_100'), ('+ / −', 'retouch_shortcut_zoom'),
                (', / .', 'retouch_shortcut_frames'), ('F9', 'retouch_locate_frame_hint'),
                ('F11', 'compare_fullscreen'))),
            ('retouch_tools', (
                ('B', 'retouch_tool_source'), ('E', 'retouch_tool_restore'), ('S', 'retouch_tool_clone'),
                (chr(_EXPOSURE_KEY), 'retouch_tool_exposure'), ('Alt + Click', 'retouch_clone_pick_hint'),
                ('Shift + ↑↓←→', 'retouch_local_offset_hint'), ('[ / ]', 'retouch_diameter'),
                (trans.t('retouch_shortcut_ctrl_wheel'), 'retouch_diameter'),
                (trans.t('retouch_shortcut_left_drag'), 'retouch_shortcut_paint'))),
            ('retouch_shortcut_preview', (
                ('Tab', 'retouch_shortcut_before'), ('Alt', 'retouch_shortcut_source'),
                (trans.t('retouch_shortcut_wheel'), 'retouch_shortcut_zoom'),
                (trans.t('retouch_shortcut_pan_keys'), 'retouch_shortcut_pan'))),
            ('retouch_shortcut_actions', (
                (chr(_TONES_KEY), 'retouch_tones_title'), (chr(_AUTO_BACKGROUND_KEY), 'retouch_auto_bg'),
                ('Ctrl+Z', 'retouch_undo'), ('Ctrl+Y / Ctrl+Shift+Z', 'retouch_redo'),
                (_CHECKPOINT_SAVE_KEY, 'retouch_checkpoint_save'),
                (_CHECKPOINT_LOAD_KEY, 'retouch_checkpoint_load'),
                ('Ctrl+Enter', 'retouch_apply'), ('Esc', 'retouch_shortcut_escape'))),
        ):
            content.addWidget(_make_bold_label(trans.t(title)))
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
        root.addWidget(make_button(trans.t('dialog_close'), dialog.accept), 0, Qt.AlignmentFlag.AlignRight)
        dialog.resize(680, 650)
        dialog.exec()
        dialog.deleteLater()

    def _sync_tool_buttons(self) -> None:
        self._syncing_tools = True
        for btn, name in ((self.rb_source, "source"), (self.rb_restore, "restore"),
                          (self.rb_exposure, "exposure"), (self.rb_clone, "clone")):
            btn.setChecked(self.doc.tool == name)
        self.rb_clone_area.setChecked(self.doc.clone_mode == "area")
        self.rb_clone_pattern.setChecked(self.doc.clone_mode == "pattern")
        if hasattr(self, "lbl_active_tool"):
            self.lbl_active_tool.setText(trans.t(f"retouch_tool_{self.doc.tool}"))
        self._syncing_tools = False

    def _on_color_tolerance_changed(self, value: int) -> None:
        if not self.doc.stroke_active:
            self.doc.set_color_tolerance(value)
            self._update_brush_labels()
            self._update_tolerance_swatch()

    def _on_brightness_changed(self, value: int) -> None:
        if not self.doc.stroke_active:
            self.doc.set_brush_brightness(value)
            self._update_brush_labels()

    def _sync_offset_spins(self, dx: int, dy: int) -> None:
        _set_blocked_value(self.spin_offset_x, dx)
        _set_blocked_value(self.spin_offset_y, dy)

    def _on_source_offset_changed(self, _value: int = 0) -> None:
        if not self.doc.stroke_active:
            self.doc.set_source_offset(self.spin_offset_x.value(), self.spin_offset_y.value())
            self._update_views()
            self._update_controls()

    def _nudge_source_offset(self, dx: int, dy: int) -> None:
        if self.doc.stroke_active or self.doc.tool != "source":
            return
        lim = self.doc.MAX_SOURCE_OFFSET
        nx = max(-lim, min(lim, self.doc.source_offset_x + dx))
        ny = max(-lim, min(lim, self.doc.source_offset_y + dy))
        self._sync_offset_spins(nx, ny)
        self.doc.set_source_offset(nx, ny)
        self._set_notice(trans.t("retouch_offset_status").format(x=nx, y=ny))
        self._update_canvases()
        self._update_controls()

    def _reset_source_offset(self) -> None:
        if not self.doc.stroke_active:
            self._sync_offset_spins(0, 0)
            self.doc.reset_source_offset()
            self._update_views()
            self._update_controls()

    def _auto_align_patch(self) -> None:
        if self._action_blocked() or self.doc.tool != "source" or not self._has_current_source():
            return
        cx, cy = ((self.cursor_pos.x(), self.cursor_pos.y())
                  if (self.cursor_pos is not None and self.image_contains(self.cursor_pos.x(), self.cursor_pos.y()))
                  else (self.view.center.x(), self.view.center.y()))
        dx, dy, _resp = self.doc.auto_align_patch(
            min(self.doc.width - 1, max(0.0, cx)), min(self.doc.height - 1, max(0.0, cy)),
            window_size=max(64, min(256, self.doc.diameter * 2)))
        self._sync_offset_spins(dx, dy)
        self._set_notice(trans.t("retouch_offset_aligned").format(x=dx, y=dy))
        self._update_canvases()
        self._update_controls()

    def _set_clone_mode(self, mode: str) -> None:
        if self.doc.stroke_active or not self.doc.set_clone_mode(mode):
            self._sync_tool_buttons()
        else:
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
        msg = trans.t("retouch_clone_origin_set").format(x=int(round(x)), y=int(round(y)))
        self.lbl_clone_origin.setText(msg)
        self._set_notice(msg)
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
        target = max(hbar.minimum(), min(hbar.maximum(), int(
            hbar.value() + self.frame_list.visualItemRect(item).center().x()
            - max(1, self.frame_list.viewport().width()) // 2)))
        if target == hbar.value():
            return
        if self._f9_scroll_anim is not None:
            self._f9_scroll_anim.stop()
        anim = QPropertyAnimation(hbar, b"value", self, duration=180,
                                  startValue=hbar.value(), endValue=target,
                                  easingCurve=QEasingCurve.Type.OutCubic)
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
        if self._f9_flash_row is not None:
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
        if prev_focus in (self.result_canvas, self.source_canvas) and self.focusWidget() is not prev_focus:
            prev_focus.setFocus(Qt.FocusReason.OtherFocusReason)
        self.result_canvas.flash_hud(trans.t("retouch_f9_hud_pill").format(i=idx + 1, n=self.doc.frame_count))
        self._set_notice(trans.t("retouch_located_frame").format(i=idx + 1, n=self.doc.frame_count))
        return idx

    def _on_brush_changed(self, _value=None) -> None:
        if not self.doc.stroke_active:
            self.doc.set_brush(self.num_diameter.value(),
                               self.num_hardness.value() / 100.0,
                               self.num_opacity.value() / 100.0)
            self._update_brush_labels()
            self._update_canvases()

    def _update_brush_labels(self) -> None:
        self.num_hardness.set_label(trans.t("retouch_hardness").format(self.num_hardness.value()))
        self.num_opacity.set_label(trans.t("retouch_opacity").format(self.num_opacity.value()))
        tol = self.num_color_tolerance.value()
        self.num_color_tolerance.set_label(
            trans.t("retouch_color_tolerance_off") if tol == 0
            else trans.t("retouch_color_tolerance_val").format(tol))
        br = self.num_brightness.value()
        self.num_brightness.set_label(trans.t("retouch_brightness_val").format(f"{'+' if br > 0 else ''}{br}"))

    def _bump_diameter(self, factor: float) -> None:
        """Resize the brush from a shortcut (`_NumberRow.setValue` is silent)."""
        if self.doc.stroke_active:
            return
        value = self.num_diameter.value()
        new = int(round(value * factor))
        if factor > 1.0 and new <= value:
            new = value + 1
        elif factor < 1.0 and new >= value:
            new = value - 1
        new = max(1, min(2048, new))
        if new != value:
            self.num_diameter.setValue(new)
            self._on_brush_changed()

    def _action_blocked(self, *, allow_stroke: bool = False) -> bool:
        """True while a modal child, preview hold, or active stroke blocks edits."""
        return (self.preview_mode is not None or self._edit_dialog is not None
                or self._checkpoint_dialog is not None or (not allow_stroke and self.doc.stroke_active))

    def begin_stroke(self, x: float, y: float) -> bool:
        if (self._applying or self._confirm_box is not None or self._action_blocked()
                or (self.doc.tool == 'source' and not self._has_current_source())):
            return False
        if not self.doc.source_valid_at(x, y):
            self._set_notice(trans.t("retouch_clone_pick_required" if (
                self.doc.tool == "clone" and self.doc.clone_origin is None) else "retouch_source_unavailable"))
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

    def _reset_after_stroke(self, *, refresh: bool = True) -> None:
        self._set_stroke_ui(False)
        self._update_tolerance_swatch()
        if refresh:
            self._refresh_result_display()
        self._update_dirty_ui()
        self._update_controls()

    def end_stroke(self) -> None:
        if not self.doc.stroke_active:
            return
        try:
            status = self.doc.end_stroke()
        except (MemoryError, OSError) as exc:
            self._stroke_failed(exc)
            return
        self._reset_after_stroke(refresh=status in ("oversize", "record_limit"))
        if status == "oversize":
            self._set_notice(trans.t("retouch_stroke_too_large"))
            QMessageBox.warning(self, trans.t("msg_warning"), trans.t("retouch_stroke_too_large"))
        elif status == "record_limit":
            self._show_record_limit()

    def _stroke_failed(self, error):
        try:
            if self.doc.stroke_active:
                self.doc.cancel_stroke()
        finally:
            self.source_canvas._drawing = self.result_canvas._drawing = False
            self._reset_after_stroke(refresh=True)
        QMessageBox.critical(self, trans.t('msg_error'), str(error))

    def _cancel_stroke(self) -> None:
        if self.doc.stroke_active:
            self.doc.cancel_stroke()
            self._reset_after_stroke(refresh=True)

    def _set_stroke_ui(self, active: bool) -> None:
        for widget in self._stroke_lock_widgets:
            widget.setEnabled(not active)
        if not active:
            self._update_controls()

    def _patch_dirty(self, rect, *, force_full: bool = False) -> None:
        """Refresh only the tiles a history step changed."""
        if not force_full and isinstance(rect, tuple) and rect != (0, 0, self.doc.width, self.doc.height):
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
        was_stroke, before_fill = self.doc.stroke_active, self.doc.background_fill
        rect = step(return_rect=True)
        if was_stroke or rect:
            fill_changed = self.chk_missing.isChecked() and self.doc.background_fill is not before_fill
            self._patch_dirty(rect, force_full=was_stroke or fill_changed)
        if was_stroke:
            self.result_canvas._drawing = False
            self._set_stroke_ui(False)
        self._update_dirty_ui()
        self._update_controls()

    def _exec_modal_child(self, attr: str, dialog, *, lock_controls: bool = False) -> bool:
        setattr(self, attr, dialog)
        if lock_controls:
            self._update_controls()
        try:
            return dialog.exec() == QDialog.DialogCode.Accepted
        finally:
            setattr(self, attr, None)
            if lock_controls:
                self._update_controls()
            dialog.deleteLater()

    def _adjust_tones(self) -> None:
        if not self._action_blocked() and self._exec_modal_child("_edit_dialog", _ToneDialog(self.doc, self)):
            self._refresh_result_display()
            self._update_dirty_ui()
            self._update_controls()

    def _auto_background(self) -> None:
        if self._action_blocked():
            return
        dialog = _AutoBackgroundDialog(self.doc, self)
        if self._exec_modal_child("_edit_dialog", dialog):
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
            if amount.any():
                out += (np.array(colour, np.float32) - out) * amount[..., None]
        return np.clip(out, 0, 255).astype(np.uint8)

    def _toggle_missing(self, _checked: bool) -> None:
        self._refresh_result_display()
        self._update_controls()

    def _save_missing(self) -> None:
        fill = self.doc.background_fill
        if fill is None or self._action_blocked():
            return
        from utils.settings_store import image_save_default, remember_image_save
        path, _ = FileDialog.getSaveFileName(
            self, trans.t("retouch_missing_save"), image_save_default("missing-data.png"), "PNG (*.png)")
        if not path:
            return
        remember_image_save(path)
        selected_path = path
        if not path.lower().endswith(".png"):
            path += ".png"
        stem = path[:-4]
        targets = [path, *(f"{stem}-{name}.png" for name, _layer, _c in fill.missing.layers())]
        try:
            sources = self._checkpoint_sources()
            for target in targets:
                if any(same_path(target, source) for source in sources):
                    raise ValueError(trans.t("retouch_missing_input"))
            existing = [t for t in targets[1:] if os.path.exists(t)]
            if selected_path != path and os.path.exists(path):
                existing.insert(0, path)
            if existing and QMessageBox.question(
                    self, trans.t("retouch_missing_save"),
                    trans.t("retouch_missing_replace").format(files="\n".join(existing)),
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                    QMessageBox.StandardButton.Cancel) != QMessageBox.StandardButton.Yes:
                return
            from dialogs.retouch_export import MissingDataExportDialog
            dialog = MissingDataExportDialog(self.doc.working, fill.missing, targets, self)
            accepted = self._exec_modal_child("_edit_dialog", dialog, lock_controls=True)
            if dialog.worker.error is not None:
                raise dialog.worker.error
            if not accepted:
                return
            if getattr(dialog.worker, 'warning', None):
                QMessageBox.warning(self, trans.t('msg_warning'), str(dialog.worker.warning))
        except Exception as exc:
            QMessageBox.critical(self, trans.t("msg_error"), str(exc))
            return
        self._set_notice(trans.t("retouch_missing_saved"))

    def _restore_all(self) -> None:
        if self._action_blocked() or not self.doc.is_dirty:
            return
        from utils.ui_utils import style_message_box
        box = QMessageBox(self)
        style_message_box(box)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle(trans.t("retouch_restore_all"))
        box.setText(trans.t("retouch_restore_all_confirm"))
        box.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel)
        if box.exec() != QMessageBox.StandardButton.Yes:
            return
        if self.doc.restore_all():
            self._refresh_result_display()
        elif self.doc.last_status == "record_limit":
            self._show_record_limit()
        elif self.doc.last_status == "oversize":
            QMessageBox.warning(self, trans.t("msg_warning"), trans.t("retouch_stroke_too_large"))
        self._update_dirty_ui()
        self._update_controls()

    def _show_record_limit(self) -> None:
        QMessageBox.warning(self, trans.t("msg_warning"), trans.t("retouch_checkpoint_record_limit"))

    def _checkpoint_sources(self):
        window, paths = self.window_main, list(self.input_paths)
        for seq in (
            getattr(self.record, "source_paths", ()),
            getattr(getattr(self.record, "context", None), "source_paths", ()),
            getattr(window, "image_source_paths", ()),
            getattr(getattr(window, "image_loader", None), "image_paths", ()),
            getattr(window, "_standalone_retouch_paths", ()),
        ):
            paths.extend(seq or ())
        paths.extend(frame.name for frame in self.doc.frames if os.path.isabs(frame.name))
        return paths

    def _retouch_file_directory(self):
        from utils.settings_store import get_last_dialog_dir
        return os.path.dirname(self.input_paths[0]) if self.input_paths else (get_last_dialog_dir() or "")

    def _suggested_retouch_stem(self) -> str:
        from controllers.export_manager import ExportManager
        return ExportManager.filename_from_label(os.path.splitext(self.record.label)[0])

    def _run_progress_task(self, dialog):
        self._checkpoint_dialog = dialog
        worker = dialog.worker
        try:
            dialog.start()
            return worker.result, worker.error, worker.cancelled
        finally:
            self._checkpoint_dialog = None
            worker.deleteLater()
            dialog.deleteLater()

    def _save_resumable_project(self) -> None:
        if self._action_blocked() or self._source_loading:
            return
        from utils.project_file import PROJECT_SUFFIX
        from utils.retouch_project import save_retouch_project
        from utils.settings_store import set_last_dialog_dir

        suggested = self._resumable_project_path or os.path.join(
            self._retouch_file_directory(), self._suggested_retouch_stem() + "-retouch" + PROJECT_SUFFIX)
        title = trans.t("retouch_project_save")
        path, _ = FileDialog.getSaveFileName(self, title, suggested, f"OpenFocus Project (*{PROJECT_SUFFIX})")
        if not path:
            return
        if not path.casefold().endswith(PROJECT_SUFFIX):
            path += PROJECT_SUFFIX
        worker = _RetouchProjectWorker(partial(save_retouch_project, self.doc, self.record, path,
                                               protected_paths=self._checkpoint_sources()))
        _result, error, cancelled = self._run_progress_task(
            _RetouchProgressDialog(title, trans.t("retouch_project_saving"), worker, self))
        if cancelled:
            return
        if error is not None:
            QMessageBox.critical(self, trans.t("msg_error"), trans.t("retouch_project_save_failed") + "\n\n" + error)
            return
        self._resumable_project_path, self._project_saved_operations = path, self.doc._operations
        set_last_dialog_dir(path)
        add_recent = getattr(self.window_main, "add_recent_project", None)
        if callable(add_recent):
            add_recent(path)
        self._update_dirty_ui()
        self._set_notice(trans.t("retouch_project_saved"))

    def _save_checkpoint(self) -> None:
        if self._action_blocked() or self._source_loading:
            return
        # Dots can leave a reserved Windows device name before the extension.
        stem = re.sub(r"[.\x00-\x1f]", "_", self._suggested_retouch_stem())[:58]
        suggested = os.path.join(self._retouch_file_directory(), stem + "-retouch.ofretouch")
        path, _ = FileDialog.getSaveFileName(
            self, trans.t("retouch_checkpoint_save"), suggested, trans.t("retouch_checkpoint_filter"))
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
            self, trans.t("retouch_checkpoint_load"), "", trans.t("retouch_checkpoint_filter"))
        if not path:
            return
        summary = self._run_checkpoint_dialog(path, "summary")
        if summary is None:
            return
        (count, undo, redo, matches), approved = summary
        status = trans.t("retouch_checkpoint_sources_match" if matches else "retouch_checkpoint_sources_differ")
        text = trans.t("retouch_checkpoint_summary").format(operations=count, undo=undo, redo=redo) + "\n\n" + status
        if self.doc.is_dirty or self._has_unsaved_changes():
            text += "\n\n" + trans.t("retouch_checkpoint_replace")
        confirm = QMessageBox(QMessageBox.Icon.Question, trans.t("retouch_checkpoint_load"),
                              text, QMessageBox.StandardButton.Cancel, self)
        confirm.setTextFormat(Qt.TextFormat.PlainText)
        restore = confirm.addButton(trans.t("retouch_checkpoint_restore"), QMessageBox.ButtonRole.AcceptRole)
        confirm.setDefaultButton(QMessageBox.StandardButton.Cancel)
        self._checkpoint_dialog = confirm
        try:
            confirm.exec()
            accepted = confirm.clickedButton() == restore
        finally:
            self._checkpoint_dialog = None
            confirm.deleteLater()
        if accepted and self._run_checkpoint_dialog(path, "load", approved=approved):
            self._refresh_result_display()
            self._update_dirty_ui()
            self._update_controls()
            self._update_status()

    def _run_checkpoint_dialog(self, path, operation, *, approved=None):
        from utils.retouch_checkpoint import CheckpointChangedError

        result, error, cancelled = self._run_progress_task(
            _CheckpointDialog(self.doc, path, self, operation=operation, approved=approved))
        if error is not None and not cancelled:
            msg = (trans.t("retouch_checkpoint_changed") if isinstance(error, CheckpointChangedError)
                   else trans.t("retouch_checkpoint_save_failed" if operation == "save"
                                else "retouch_checkpoint_load_failed") + "\n\n" + str(error))
            QMessageBox.critical(self, trans.t("msg_error"), msg)
        return result if not cancelled else None

    def _has_unsaved_changes(self) -> bool:
        return (self.doc.is_dirty if self._project_saved_operations is None
                else self.doc._operations is not self._project_saved_operations)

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
        idle = not self.doc.stroke_active and self.preview_mode is None
        self.btn_apply.setEnabled(self._can_apply())
        self.btn_restore_all.setEnabled(self.doc.is_dirty and idle)
        self.btn_undo.setEnabled(self.doc.can_undo and idle)
        self.btn_redo.setEnabled(self.doc.can_redo and idle)

    def _update_controls(self) -> None:
        blocked = self.doc.stroke_active
        sources_busy = blocked or self._source_loading
        preview = self.preview_mode is not None
        idle = not blocked and not preview
        self._sync_tool_buttons()
        self.btn_undo.setEnabled(self.doc.can_undo and idle)
        self.btn_redo.setEnabled(self.doc.can_redo and idle)
        for btn in (self.btn_save_checkpoint, self.btn_load_checkpoint, self.btn_save_project):
            btn.setEnabled(not sources_busy and not preview)
        self.btn_tones.setEnabled(idle)
        self.btn_auto_bg.setEnabled(not sources_busy and not preview and self.doc.auto_background_supported())
        has_missing = self.doc.background_fill is not None
        for w in (self.chk_missing, self.missing_option_row):
            w.setVisible(has_missing)
        self.btn_save_missing.setVisible(has_missing and self.chk_missing.isChecked())
        for w in (self.chk_missing, self.btn_save_missing):
            w.setEnabled(has_missing and idle)
        self.btn_restore_all.setEnabled(self.doc.is_dirty and idle)
        self.btn_apply.setEnabled(self._can_apply())
        if self._confirm_apply_button is not None:
            self._confirm_apply_button.setEnabled(self._can_apply())
        self.btn_before.setEnabled(not blocked and self.preview_mode != "source")
        self.btn_locate_frame.setEnabled(idle and self.doc.frame_count > 1)
        self.chk_sharp.setEnabled(not sources_busy)
        self.chk_depth_map.setEnabled(idle and self.doc.frame_count > 1)
        for w in (self.rb_source, self.rb_restore, self.rb_exposure, self.rb_clone,
                  self.num_diameter, self.num_hardness, self.num_opacity,
                  self.frame_list, self.frame_spin, self.frame_slider):
            w.setEnabled(idle if w in (self.frame_list, self.frame_spin, self.frame_slider) else not blocked)

        source_tool, exposure_tool, clone_tool = (self.doc.tool == "source",
                                                self.doc.tool == "exposure", self.doc.tool == "clone")
        self.num_exposure.setVisible(exposure_tool)
        self.num_exposure.setEnabled(exposure_tool and not blocked)
        self.source_options_box.setVisible(source_tool)
        for w in (self.num_color_tolerance, self.num_brightness, self.chk_auto_brightness,
                  self.spin_offset_x, self.spin_offset_y):
            w.setEnabled(source_tool and not blocked)
        self.btn_auto_align.setEnabled(source_tool and not sources_busy and not preview)
        self.btn_reset_offset.setEnabled(
            source_tool and not blocked and (self.doc.source_offset_x != 0 or self.doc.source_offset_y != 0))
        self.clone_options_box.setVisible(clone_tool)
        self.rb_clone_area.setEnabled(clone_tool and not blocked)
        self.rb_clone_pattern.setEnabled(clone_tool and not blocked)
        self.btn_pick_clone.setEnabled(clone_tool and idle)
        self.btn_prev.setEnabled(idle and self.doc.frame_index > 0)
        self.btn_next.setEnabled(idle and self.doc.frame_index < self.doc.frame_count - 1)

    def _set_preview_state(self, mode: str | None) -> None:
        self.preview_mode = self._preview_owner = mode
        self.btn_before.setDown(mode == "before")
        self.result_canvas.update()
        self._update_controls()

    def _press_preview(self, mode: str) -> None:
        if not self.doc.stroke_active and self.preview_mode is None:
            self._set_preview_state(mode)

    def _release_preview(self, mode: str) -> None:
        if self.preview_mode == mode:
            self._set_preview_state(None)

    def _clear_preview(self) -> None:
        self._held_keys.discard(Qt.Key.Key_Tab)
        self._held_keys.discard(Qt.Key.Key_Alt)
        if self.preview_mode is not None:
            self._set_preview_state(None)

    @property
    def preview_active(self) -> bool:
        return self.preview_mode is not None

    def _set_overlay_state(self, label, state: str, prefix: str) -> None:
        if label is None:
            return
        key = {"computing": f"{prefix}_computing", "failed": f"{prefix}_failed"}.get(state)
        if key is None:
            label.setVisible(False)
            label.setText("")
            return
        label.setText(trans.t(key))
        label.setStyleSheet(f"color: {tokens()['danger']};" if state == "failed" else "")
        label.setVisible(True)

    def _launch_overlay_worker(self, worker, worker_attr: str, req_attr: str, cb_attr: str,
                               registry: set, ready_slot, failed_slot, finished_slot,
                               progress_slot=None) -> None:
        setattr(self, worker_attr, worker)
        worker.ready.connect(ready_slot)
        worker.failed.connect(failed_slot)
        if progress_slot is not None:
            worker.progress.connect(progress_slot)
        registry.add(worker)
        worker.finished.connect(lambda w=worker: registry.discard(w))
        dialog_ref, request = weakref.ref(self), getattr(self, req_attr)

        def finished():
            dialog = dialog_ref()
            if dialog is not None and not dialog._closing:
                finished_slot(request)

        setattr(self, cb_attr, finished)
        worker.finished.connect(finished)
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def _on_overlay_failed(self, req_attr: str, state_fn, label, request: int, error: str) -> None:
        if not self._closing and request == getattr(self, req_attr):
            state_fn("failed")
            label.setToolTip(error)

    def _on_overlay_finished(self, req_attr: str, worker_attr: str, started_attr: str,
                             has_data: bool, checked: bool, state_fn, request: int) -> None:
        if self._closing or request != getattr(self, req_attr):
            return
        setattr(self, worker_attr, None)
        if not has_data:
            setattr(self, started_attr, False)
            state_fn("failed")
        else:
            state_fn("ready" if checked else "")

    def _toggle_sharpness(self, checked: bool) -> None:
        if checked and not self._sharpness_started:
            self._start_sharpness_worker()
        self._set_sharp_state("computing" if checked and not self._sharpness_maps
                              else ("ready" if checked else ""))
        self._render_source_overlay()

    def _set_sharp_state(self, state: str) -> None:
        """Show computing or failure; a finished overlay needs no extra label."""
        self._set_overlay_state(self.lbl_sharp_state, state, "retouch_sharp")

    def _start_sharpness_worker(self) -> None:
        self._sharpness_started = True
        self._sharpness_request += 1
        worker = _SharpnessWorker(
            self.doc.frames, self._sharpness_request,
            navigation_previews=getattr(self.doc, "source_navigation_previews", None),
            linear_dng_metadata=getattr(getattr(self.doc, "context", None), "linear_dng_metadata", None))
        self._launch_overlay_worker(
            worker, "_sharpness_worker", "_sharpness_request", "_sharpness_finished_callback",
            _SHARPNESS_WORKERS, self._on_sharpness_ready,
            lambda req, err: self._on_overlay_failed(
                "_sharpness_request", self._set_sharp_state, self.lbl_sharp_state, req, err),
            lambda req: self._on_overlay_finished(
                "_sharpness_request", "_sharpness_worker", "_sharpness_started",
                bool(self._sharpness_maps), self.chk_sharp.isChecked(), self._set_sharp_state, req),
            self._on_sharpness_progress)

    def _on_sharpness_progress(self, request: int, done: int, total: int) -> None:
        if (not self._closing and request == self._sharpness_request
                and self.chk_sharp.isChecked() and not self._sharpness_maps
                and self.lbl_sharp_state is not None):
            self.lbl_sharp_state.setText(f"{trans.t('retouch_sharp_computing')} ({done}/{total})")
            self.lbl_sharp_state.setStyleSheet("")
            self.lbl_sharp_state.setVisible(True)

    def _on_sharpness_ready(self, request: int, maps) -> None:
        if self._closing or request != self._sharpness_request:
            return
        self._sharpness_maps = maps or {}
        if self.chk_sharp.isChecked() and self._source_display is not None:
            self._set_sharp_state("ready")
            self._render_source_overlay()

    def _build_depth_overlay_controls(self) -> QWidget:
        from utils.settings_store import get_settings

        settings, table = get_settings(), trans.translations.get(trans.current_lang, {})
        self.depth_colormap = QComboBox()
        for name in ("turbo", "viridis", "plasma", "inferno", "magma"):
            rgb = cv2.cvtColor(lut_preview_bgr(get_lut(name), width=40, height=10), cv2.COLOR_BGR2RGB)
            qimg = QImage(rgb.data, rgb.shape[1], rgb.shape[0], 3 * rgb.shape[1],
                          QImage.Format.Format_RGB888).copy()
            self.depth_colormap.addItem(
                QIcon(QPixmap.fromImage(qimg)), str(table.get(f"depth_colormap_{name}") or name.title()), name)
        self.depth_colormap.setCurrentIndex(
            max(0, self.depth_colormap.findData(settings.value(_DEPTH_COLORMAP_KEY, "turbo"))))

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
        self.depth_colormap.currentIndexChanged.connect(
            lambda _i=0: (get_settings().setValue(_DEPTH_COLORMAP_KEY, self.depth_colormap.currentData()),
                          self._depth_style_timer.start()))
        self.depth_opacity.valueChanged.connect(
            lambda v=0: (get_settings().setValue(_DEPTH_OPACITY_KEY, v), self.result_canvas.update()))
        controls.hide()
        return controls

    def _toggle_depth_map(self, checked: bool) -> None:
        if checked and self._depth_overlay_pixmap is None:
            overlay = self.doc.overlay_depth_index(max_side=1024)
            if overlay is not None:
                self._apply_depth_map_data(*overlay)
            elif not self._depth_map_started:
                self._start_depth_map_worker()
        self._set_depth_state("computing" if checked and self._depth_overlay_pixmap is None
                              else ("ready" if checked else ""))
        self.result_canvas.update()
        self._update_status()

    def _set_depth_state(self, state: str) -> None:
        label = getattr(self, "lbl_depth_state", None)
        if label is not None:
            self.depth_overlay_controls.setVisible(state == "ready")
            self._set_overlay_state(label, state, "retouch_depth")

    def _apply_depth_map_data(self, idx_map, origin, valid_mask) -> None:
        if idx_map is None or self.doc is None:
            return
        ih, iw = idx_map.shape[:2]
        step = max(1, (max(ih, iw) + 1023) // 1024)
        idx_small = idx_map[::step, ::step] if step > 1 else idx_map
        valid_small = valid_mask[::step, ::step] if (valid_mask is not None and step > 1) else valid_mask
        n = max(1, self.doc.frame_count)
        norm = (np.zeros(idx_small.shape[:2], dtype=np.uint8) if n <= 1
                else np.clip(idx_small.astype(np.float32) * np.float32(255.0 / float(n - 1)),
                             np.float32(0.0), np.float32(255.0)).astype(np.uint8))
        ox, oy = int(origin[0]), int(origin[1])
        if getattr(self.doc.context, "rendered_depth", None) is not None and self.doc.frames:
            target_w, target_h = self.doc.frames[0].width, self.doc.frames[0].height
        else:
            target_w, target_h = self.doc.width - ox, self.doc.height - oy
        ch, cw = norm.shape
        if valid_small is not None and valid_small.shape[:2] != (ch, cw):
            valid_small = cv2.resize(valid_small.astype(np.uint8), (cw, ch), interpolation=cv2.INTER_NEAREST)
        self._depth_overlay_levels = norm
        self._depth_overlay_valid = None if valid_small is None else np.ascontiguousarray(valid_small, dtype=bool)
        self._depth_overlay_bounds = (ox, oy, int(target_w), int(target_h))
        self._render_depth_overlay()

    def _render_depth_overlay(self) -> None:
        levels = self._depth_overlay_levels
        if levels is None or self._closing:
            return
        palette_id = self.depth_colormap.currentData()
        if self._depth_overlay_pixmap is not None and self._depth_overlay_palette == palette_id:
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
        self._launch_overlay_worker(
            worker, "_depth_map_worker", "_depth_map_request", "_depth_map_finished_callback",
            _DEPTH_MAP_WORKERS, self._on_depth_map_ready,
            lambda req, err: self._on_overlay_failed(
                "_depth_map_request", self._set_depth_state, self.lbl_depth_state, req, err),
            lambda req: self._on_overlay_finished(
                "_depth_map_request", "_depth_map_worker", "_depth_map_started",
                self._depth_overlay_pixmap is not None, self.chk_depth_map.isChecked(),
                self._set_depth_state, req))

    def _on_depth_map_ready(self, request: int, idx_map, origin, valid_mask) -> None:
        if self._closing or request != self._depth_map_request:
            return
        self._apply_depth_map_data(idx_map, origin, valid_mask)
        if self.chk_depth_map.isChecked():
            self._set_depth_state("ready")
            self._update_status()

    def _reset_held_input(self) -> None:
        self._clear_preview()
        self._held_keys.clear()
        self.space_down = False
        self.source_canvas.setCursor(Qt.CursorShape.CrossCursor)
        self.result_canvas.setCursor(Qt.CursorShape.CrossCursor)

    def _on_focus_changed(self, old, new) -> None:
        if not self._closing and (old in (self.source_canvas, self.result_canvas)
                                  or new is None or (new is not self and not self.isAncestorOf(new))):
            self._reset_held_input()

    def _finish_close(self) -> None:
        self._closing = True
        if getattr(self, "_owned_help_manager", None) is not None:
            self._owned_help_manager.uninstall()
            self._owned_help_manager = None
        self._save_geometry()
        for timer in (self._source_timer, self._notice_timer, self._f9_flash_timer, self._depth_style_timer):
            if timer is not None:
                timer.stop()
        self._filmstrip_delegate.stop()
        if self._f9_scroll_anim is not None:
            self._f9_scroll_anim.stop()
            self._f9_scroll_anim = None
        if getattr(self, "result_canvas", None) is not None:
            self.result_canvas._hud_timer.stop()
        self._held_keys.clear()
        self.space_down = False
        if self._source_worker is not None:
            self._source_worker.requestInterruption()
        self._source_ready, self._source_published = False, None
        safe_disconnect(self._focus_signal, self._on_focus_changed)
        for worker_attr, req_attr, ready_slot, cb_attr in (
            ("_sharpness_worker", "_sharpness_request", self._on_sharpness_ready, "_sharpness_finished_callback"),
            ("_depth_map_worker", "_depth_map_request", self._on_depth_map_ready, "_depth_map_finished_callback"),
        ):
            worker = getattr(self, worker_attr, None)
            setattr(self, worker_attr, None)
            if worker is not None:
                safe_disconnect(worker.ready, ready_slot)
                safe_disconnect(worker.failed, None)
                safe_disconnect(worker.finished, getattr(self, cb_attr, None))
                worker.requestInterruption()
                setattr(self, req_attr, getattr(self, req_attr) + 1)
        self.hide()
        _release_dialog_buffers(weakref.ref(self))
        self.deleteLater()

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
            self._normal_geometry, self._was_maximized = self.geometry(), self.isMaximized()
            self.showFullScreen()
        QTimer.singleShot(0, self.canvas_resized)

    def _can_apply(self) -> bool:
        """Single condition shared by the button and the shortcut."""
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
        QMessageBox.critical(self, trans.t("msg_error"), error or trans.t("msg_proc_error"))
        self._update_controls()
        return False

    def _ask_to_close(self) -> None:
        from utils.ui_utils import style_message_box
        box = QMessageBox(self)
        style_message_box(box)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle(trans.t("retouch_close_title"))
        box.setText(trans.t("retouch_close_text"))
        box.setMinimumWidth(620)
        apply_btn = box.addButton(trans.t("retouch_apply_close"), QMessageBox.ButtonRole.AcceptRole)
        discard_btn = box.addButton(trans.t("btn_discard_changes"), QMessageBox.ButtonRole.DestructiveRole)
        continue_btn = box.addButton(trans.t("btn_continue"), QMessageBox.ButtonRole.RejectRole)
        for button in (apply_btn, discard_btn, continue_btn):
            button.setMinimumWidth(120)
        self._confirm_box, self._confirm_apply_button = box, apply_btn
        apply_btn.setEnabled(self._can_apply())
        box.setDefaultButton(continue_btn)

        def confirmed(_result):
            clicked = box.clickedButton()
            self._confirm_apply_button = self._confirm_box = None
            box.deleteLater()
            if not self._closing and (clicked is discard_btn or (
                    clicked is apply_btn and self._apply(close_on_success=False))):
                self._allow_close = True
                self.close()

        box.finished.connect(confirmed)
        box.setWindowModality(Qt.WindowModality.ApplicationModal)
        box.show()

    def reject(self) -> None:
        self.close()

    def closeEvent(self, event) -> None:
        for attr in ("_edit_dialog", "_checkpoint_dialog"):
            child = getattr(self, attr)
            if child is not None:
                child.reject()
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
        if (self._ui_ready and not self._closing
                and event.type() == QEvent.Type.ActivationChange and not self.isActiveWindow()):
            if self.doc.stroke_active:
                self.end_stroke()
            self._reset_held_input()
        super().changeEvent(event)

    def _editing_text(self) -> bool:
        focused = QApplication.focusWidget()
        return isinstance(focused, (QLineEdit, QAbstractSpinBox)) or isinstance(
            focused.parent() if focused is not None else None, QAbstractSpinBox)

    def _canvas_focused(self) -> bool:
        return QApplication.focusWidget() in (self.source_canvas, self.result_canvas, self)

    def _handle_key(self, event) -> bool:
        key, mods = event.key(), event.modifiers()
        ctrl = bool(mods & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.MetaModifier))
        shift = bool(mods & Qt.KeyboardModifier.ShiftModifier)
        if self._confirm_box is not None or self._applying:
            return True
        if event.isAutoRepeat() and key in (Qt.Key.Key_Tab, Qt.Key.Key_Alt, Qt.Key.Key_Space):
            return key in self._held_keys
        if event.type() == QEvent.Type.KeyRelease:
            if key not in self._held_keys:
                return False
            self._held_keys.discard(key)
            if key in (Qt.Key.Key_Tab, Qt.Key.Key_Alt):
                self._release_preview("before" if key == Qt.Key.Key_Tab else "source")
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
        if key in (Qt.Key.Key_F11, Qt.Key.Key_F9):
            (self._toggle_fullscreen if key == Qt.Key.Key_F11 else self._locate_contributing_frame)()
            return True
        if ctrl and key in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Z, Qt.Key.Key_Y):
            (self._apply() if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
             else (self._redo() if (shift or key == Qt.Key.Key_Y) else self._undo()))
            return True
        if not self._canvas_focused():
            return False
        if key in (Qt.Key.Key_Tab, Qt.Key.Key_Alt):
            if (key == Qt.Key.Key_Tab and shift) or (key == Qt.Key.Key_Alt and self.doc.tool == "clone"):
                return False
            if self.preview_mode is not None or self.doc.stroke_active:
                return False
            mode = "before" if key == Qt.Key.Key_Tab else "source"
            self._press_preview(mode)
            if self.preview_mode == mode:
                self._held_keys.add(key)
            return True
        if key == Qt.Key.Key_Space:
            self._held_keys.add(key)
            self.space_down = True
            self.source_canvas.setCursor(Qt.CursorShape.OpenHandCursor)
            self.result_canvas.setCursor(Qt.CursorShape.OpenHandCursor)
            return True
        if mods == (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier):
            if key in (Qt.Key.Key_K, Qt.Key.Key_L):
                (self._save_checkpoint if key == Qt.Key.Key_K else self._load_checkpoint)()
                return True
        nudge = {Qt.Key.Key_Left: (-1, 0), Qt.Key.Key_Right: (1, 0),
                 Qt.Key.Key_Up: (0, -1), Qt.Key.Key_Down: (0, 1)}
        if shift and self.doc.tool == "source" and key in nudge:
            self._nudge_source_offset(*nudge[key])
            return True
        if key in (_EXPOSURE_KEY, _TONES_KEY, _AUTO_BACKGROUND_KEY):
            modal = QApplication.activeModalWidget()
            if (mods != Qt.KeyboardModifier.NoModifier or self._action_blocked()
                    or (modal is not None and modal is not self)):
                return False
            {_EXPOSURE_KEY: self.rb_exposure, _TONES_KEY: self.btn_tones,
             _AUTO_BACKGROUND_KEY: self.btn_auto_bg}[key].click()
            return True
        handler = {
            Qt.Key.Key_F: self._fit, Qt.Key.Key_1: self._zoom_100,
            Qt.Key.Key_Plus: lambda: self._zoom_step(1), Qt.Key.Key_Equal: lambda: self._zoom_step(1),
            Qt.Key.Key_Minus: lambda: self._zoom_step(-1),
            Qt.Key.Key_B: lambda: self._set_tool("source"),
            Qt.Key.Key_E: lambda: self._set_tool("restore"),
            Qt.Key.Key_S: lambda: self._set_tool("clone"),
            Qt.Key.Key_BracketLeft: lambda: self._bump_diameter(0.8),
            Qt.Key.Key_BracketRight: lambda: self._bump_diameter(1.25),
            Qt.Key.Key_Comma: self._prev_frame, Qt.Key.Key_Period: self._next_frame,
        }.get(key)
        if handler is not None:
            handler()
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
                event.modifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.MetaModifier)):
            event.accept()
            return
        if not self._editing_text() and self._handle_key(event):
            event.accept()
            return
        super().keyPressEvent(event)
