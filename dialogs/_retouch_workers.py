"""Retouch worker QThreads, progress dialogs and tone/auto-background task dialogs.

Extracted from dialogs/retouch.py; every symbol is re-exported there for compatibility.
"""
from __future__ import annotations

from functools import lru_cache, partial

import cv2
import numpy as np
from PyQt6.QtCore import (QEvent, Qt, QThread, QTimer, pyqtSignal)
from PyQt6.QtGui import (QPixmap)
from PyQt6.QtWidgets import (
    QAbstractSpinBox, QApplication, QButtonGroup, QCheckBox, QDialog,
    QFrame, QLabel, QLineEdit, QMessageBox, QPlainTextEdit, QProgressBar, QRadioButton,
    QScrollArea, QSplitter, QStyle, QTextEdit, QWidget,
)

from constants import (RESOURCE_PREFERENCE_DEFAULT)
from core.source_frames import display_image
from locales import trans
from ui._qt_builders import (button_bar, make_button, make_card, make_hbox, make_vbox)
from ui.context_help import register_help_target
from utils.colormap import get_lut
from utils.design_tokens import SPACE
from utils.image_utils import to_display_uint8
from utils.logging_setup import get_logger
from utils.platform_utils import configure_native_worker_stack
from utils.retouch import (RetouchDocument, adjust_tones,
                           retouch_filmstrip_preview)
from widgets.wipe_compare import WipeCompareWidget, wipe_tooltip

_logger = get_logger(__name__)

def _bind_dialog_symbols():
    """Function-nested back-edges; the arch cycle graph counts only top-level imports."""
    from dialogs import _retouch_widgets as _widgets
    from dialogs import retouch as _retouch
    global _display_retouch_image, _NumberRow, _qimage_from_bgr
    global _apply_invalid_tint, _decode_region_preview, _ensure_bgr, _make_bold_label, _muted_label
    _display_retouch_image = _widgets._display_retouch_image
    _NumberRow = _widgets._NumberRow
    _qimage_from_bgr = _widgets._qimage_from_bgr
    _apply_invalid_tint = _retouch._apply_invalid_tint
    _decode_region_preview = _retouch._decode_region_preview
    _ensure_bgr = _retouch._ensure_bgr
    _make_bold_label = _retouch._make_bold_label
    _muted_label = _retouch._muted_label


_bind_dialog_symbols()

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
                 navigation_edge=0, proxy_only: bool = False, display_edge: int = 0, icc_profile: bytes = b""):
        super().__init__()
        configure_native_worker_stack(self)
        self.input_frame, self.index, self.request = frame, index, request
        self.metadata, self.prepared, self.develop_threads = metadata, prepared, develop_threads
        self.icc_profile = icc_profile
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
            self.metadata, use_preview_queue=True, icc_profile=self.icc_profile)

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
            else:
                from core.raw_look import finish_raw_look
                image = finish_raw_look(image, self.icc_profile, should_cancel=cancelled)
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


class _PhotoGainWorker(QThread):
    """Measure the shown photo's brightness before the first stroke needs it."""

    def __init__(self, photo_gains, index):
        super().__init__()
        configure_native_worker_stack(self)
        self.photo_gains, self.index, self.error = photo_gains, index, None

    def run(self):
        try:
            self.photo_gains.gain(self.index, self.isInterruptionRequested)
        except Exception as exc:
            if not self.isInterruptionRequested():
                _logger.debug("photo brightness not measured", exc_info=True)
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
    if (gain_worker := getattr(dialog, "_gain_worker", None)) is not None:
        gain_worker.requestInterruption()
    for name in ("doc", "record", "_source_qimage", "_pure_source_qimage",
                 "_source_display", "_source_clean_display", "_source_masked_display",
                 "_source_valid", "_source_geometry", "_source_display_index", "_source_published",
                 "_before_qimage", "_result_display", "_result_qimage",
                 "_sharpness_maps", "_depth_overlay_levels", "_depth_overlay_valid",
                 "_depth_overlay_pixmap", "_depth_overlay_bounds"):
        setattr(dialog, name, None)
    if (canvas := getattr(dialog, "result_canvas", None)) is not None and hasattr(canvas, "release_pyramid"):
        canvas.release_pyramid()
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


class _FilmstripPreviewWorker(QThread):
    def __init__(self, requests, metadata, edge, dpr, *, icc_profile=b""):
        super().__init__()
        configure_native_worker_stack(self)
        self.requests, self.metadata, self.edge, self.dpr = requests, metadata, edge, dpr
        self.icc_profile, self.images = icc_profile, {}

    def run(self):
        for row, image in self.requests:
            if self.isInterruptionRequested():
                return
            try:
                preview = retouch_filmstrip_preview(
                    image, self.metadata, self.edge, cancelled=self.isInterruptionRequested,
                    icc_profile=self.icc_profile)
            except InterruptedError:
                return
            except (OSError, MemoryError, cv2.error):
                preview = None
            self.images[row] = preview


class _SharpnessWorker(QThread):
    """Compute one shared-scale detail map for every source frame."""

    ready = pyqtSignal(int, object)
    progress = pyqtSignal(int, int, int)
    failed = pyqtSignal(int, str)

    def __init__(self, frames, request_id: int, preview_side: int = 768, *,
                 navigation_previews=None, linear_dng_metadata=None, icc_profile=b""):
        super().__init__()
        configure_native_worker_stack(self)
        self.frames = list(frames)
        self.request_id, self.preview_side = int(request_id), int(preview_side)
        self.navigation_previews = list(navigation_previews) if navigation_previews is not None else None
        self.linear_dng_metadata, self.icc_profile = linear_dng_metadata, icc_profile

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
                self.linear_dng_metadata, use_preview_queue=False, icc_profile=self.icc_profile)
            if preview is not None:
                return preview

        image = (resolve_frame(raw, should_cancel=self.isInterruptionRequested)
                 if isinstance(raw, ProcessedFrame) else display_image(raw))
        if image is None or image.size == 0:
            return None
        from core.raw_look import finish_raw_look, preview_profile
        embedded = not isinstance(raw, ProcessedFrame)
        return to_display_uint8(finish_raw_look(
            image, preview_profile(raw, self.icc_profile) if embedded else self.icc_profile))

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
            self.error = str(exc) or type(exc).__name__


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
    from core.raw_look import is_raw_look
    from core.resource_policy import require_memory
    from utils.retouch_project import load_retouch_project

    document, context, label = load_retouch_project(path, state, cancelled=cancelled)
    require_memory(document.width * document.height * 6)
    displays = []
    for image in (document.base, document.working):
        if cancelled():
            raise InterruptedError("Retouch project loading cancelled")
        if (context.linear_dng_metadata is None and image.dtype == np.uint8 and image.ndim == 3
                and not is_raw_look(context.icc_profile)):
            display = image
        else:
            with frame_region(image) as pixels:
                display = _ensure_bgr(_display_retouch_image(
                    pixels, context.linear_dng_metadata, cancelled, icc_profile=context.icc_profile))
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
        self.compare_box.setToolTip(wipe_tooltip())
        header.addWidget(self.compare_box)
        preview_layout.addLayout(header)
        self.preview = WipeCompareWidget()
        self.preview.setMinimumSize(260, 220)
        self.preview.set_comparison_enabled(False)
        self.compare_box.toggled.connect(self.preview.set_comparison_enabled)
        register_help_target(self.compare_box, "wipe_compare")
        register_help_target(self.preview, "wipe_compare")
        preview_layout.addWidget(self.preview, 1)
        columns.addWidget(preview_panel)
        columns.setStretchFactor(0, 0)
        columns.setStretchFactor(1, 1)
        columns.setSizes([300, 780])
        layout.addWidget(columns, 1)

        buttons, (self.cancel_button, self.apply_button) = button_bar((
            (trans.t("btn_cancel"), self.reject, {"auto_default": False}),
            (trans.t("btn_ok"), self._apply, {"object_name": "primaryButton", "auto_default": False}),
        ))
        layout.addLayout(buttons)
        from ui.ui_utils import size_dialog_to_content
        size_dialog_to_content(self, self.controls, preferred_width=1080)
        screen = self.screen() or QApplication.primaryScreen()
        if screen is not None:
            frame = self.style().pixelMetric(QStyle.PixelMetric.PM_DefaultFrameWidth, None, self)
            title = self.style().pixelMetric(QStyle.PixelMetric.PM_TitleBarHeight, None, self)
            max_height = max(1, screen.availableGeometry().height() - title - 2 * frame)
            self.resize(self.width(), min(max_height, max(self.height(), 680)))
        self._before_pixmap = self._make_preview(self.sample)
        self._refresh_preview()
        self._filter_target = QApplication.instance() or self
        self._filter_target.installEventFilter(self)

    def _detach_event_filter(self) -> None:
        target = getattr(self, "_filter_target", None)
        if target is not None:
            target.removeEventFilter(self)
            self._filter_target = None

    def eventFilter(self, obj, event):  # noqa: N802
        etype = event.type()
        if (etype == QEvent.Type.WindowDeactivate and obj is self) or etype == QEvent.Type.ApplicationDeactivate:
            self.preview.end_peek()
            return False
        if etype not in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease) or event.key() != Qt.Key.Key_Space:
            return super().eventFilter(obj, event)
        if obj is not self and not (isinstance(obj, QWidget) and obj.window() is self):
            return False
        if self.preview.peek_side():
            if etype == QEvent.Type.KeyRelease and not event.isAutoRepeat():
                self.preview.end_peek()
            return True
        if etype == QEvent.Type.KeyRelease or event.isAutoRepeat():
            return False
        if isinstance(self.focusWidget(), (QLineEdit, QTextEdit, QPlainTextEdit, QAbstractSpinBox)):
            return False
        return self.preview.peek_from_pointer()

    def _make_preview(self, image):
        context = getattr(getattr(self.parent(), "record", None), "context", None)
        metadata = getattr(context, "linear_dng_metadata", None)
        if metadata is not None:
            from utils.linear_dng import develop_linear
            image = develop_linear(image, metadata)
        else:
            from core.raw_look import finish_raw_look
            image = finish_raw_look(image, getattr(context, "icc_profile", b""))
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

    def done(self, result):
        self._detach_event_filter()
        super().done(result)

    def closeEvent(self, event):
        if self.worker is None:
            self._preview_timer.stop()
        self._handle_worker_close(event, self.worker is not None)
        if event.isAccepted():
            self._detach_event_filter()


class _AutoBackgroundWorker(QThread):
    progressed = pyqtSignal(float, str)
    resource_notice = pyqtSignal(str)

    def __init__(self, doc, preset, clean, keep_soft_parts, use_gpu, thread_count=1,
                 *, resource_preference=RESOURCE_PREFERENCE_DEFAULT):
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
        from ui.ui_utils import size_dialog_to_content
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
                               else settings.value("rendering/resource_preference", RESOURCE_PREFERENCE_DEFAULT, type=str))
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
