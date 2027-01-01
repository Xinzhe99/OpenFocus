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
from collections import OrderedDict
from functools import partial
import weakref

import cv2
import numpy as np
from PyQt6.QtCore import QEvent, QPointF, Qt, QTimer
from PyQt6.QtWidgets import (
    QAbstractSpinBox, QApplication, QDialog, QLineEdit, QListWidgetItem, QMessageBox, QWidget,
)

from constants import (RETOUCH_UNDO_DEFAULT_MIB, RETOUCH_UNDO_DEFAULT_STROKES,
                       RETOUCH_UNDO_MAX_MIB, RETOUCH_UNDO_MAX_STROKES)
from core.source_frames import PREVIEW_EDGE
from locales import trans
from ui.file_dialogs import FileDialog as FileDialog
from ui.frame_pixels import is_qobject_alive, run_pixel_worker, safe_disconnect
from ui.ui_utils import ask_confirmation as ask_confirmation, style_message_box
from utils import memory
from utils.image_utils import thumbnail_bgr, to_display_uint8
from utils.logging_setup import get_logger
from utils.retouch import (RetouchDocument as RetouchDocument, _STRIP_EDGE, prepare_retouch_document)

_logger = get_logger(__name__)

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
_DETAIL_WORKERS = set()
_FILMSTRIP_WORKERS = set()
_FILMSTRIP_SIZE_MIN = 48
_FILMSTRIP_SIZE_MAX = 112
_FILMSTRIP_SIZE_STEP = 16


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


# Re-exports: the worker and widget layers live in sibling modules; every symbol stays
# importable and monkeypatchable from dialogs.retouch.
from dialogs._retouch_widgets import (  # noqa: E402
    _ColorSwatchWidget as _ColorSwatchWidget,
    _FilmstripDelegate as _FilmstripDelegate,
    _NumberRow as _NumberRow,
    _RetouchCanvas as _RetouchCanvas,
    _RetouchIconButton as _RetouchIconButton,
    _ViewState as _ViewState,
    _add_wrapped_option as _add_wrapped_option,
    _apply_invalid_tint as _apply_invalid_tint,
    _canvas_shortcut_tip as _canvas_shortcut_tip,
    _cosmetic_pen as _cosmetic_pen,
    _display_retouch_image as _display_retouch_image,
    _eliding_btn as _eliding_btn,
    _ensure_bgr as _ensure_bgr,
    _make_bold_label as _make_bold_label,
    _make_check_option as _make_check_option,
    _muted_label as _muted_label,
    _qimage_from_bgr as _qimage_from_bgr,
    _set_blocked_value as _set_blocked_value,
)
from dialogs._retouch_workers import (  # noqa: E402
    _AutoBackgroundDialog as _AutoBackgroundDialog,
    _CheckpointDialog as _CheckpointDialog,
    _DepthMapWorker as _DepthMapWorker,
    _RetouchProgressDialog as _RetouchProgressDialog,
    _RetouchProjectWorker as _RetouchProjectWorker,
    _SharpnessWorker as _SharpnessWorker,
    _PhotoGainWorker as _PhotoGainWorker,
    _SourceWorker as _SourceWorker,
    _ToneDialog as _ToneDialog,
    _release_dialog_buffers as _release_dialog_buffers,
    RetouchProjectLoadDialog as RetouchProjectLoadDialog,
    StandaloneRetouchLoadDialog as StandaloneRetouchLoadDialog,
)
from dialogs._retouch_detail import _DetailWorker as _DetailWorker, _RetouchDetailMixin, _SHOW_WAIT_MS  # noqa: E402
from dialogs._retouch_sharp_source import _KEEP_BYTES, _REST_MS, _RetouchSharpSourceMixin  # noqa: E402
from dialogs._retouch_overlays import _RetouchOverlaysMixin  # noqa: E402
from dialogs._retouch_session_io import _RetouchSessionIOMixin  # noqa: E402
from dialogs._retouch_tools import _RetouchToolsMixin  # noqa: E402
from dialogs._retouch_ui import _RetouchUiMixin  # noqa: E402


class RetouchDialog(
    _RetouchUiMixin,
    _RetouchToolsMixin,
    _RetouchDetailMixin,
    _RetouchSharpSourceMixin,
    _RetouchOverlaysMixin,
    _RetouchSessionIOMixin,
    QDialog,
):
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
        self._source_published = self._source_worker = self._gain_worker = None
        self._display_previews, self._display_preview_bytes = {}, 0
        self._display_proxy_cache, self._display_proxy_cache_bytes = OrderedDict(), 0
        self._display_proxy_budget, self._sharp_failed = _KEEP_BYTES[0], set()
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
        self._detail_timer = self._make_timer(self._show_detail_wait, _SHOW_WAIT_MS)
        self._sharp_timer = self._make_timer(self._load_sharp_source, _REST_MS)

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
        self_ref = weakref.ref(self)
        self.destroyed.connect(lambda _object=None, ref=self_ref: _release_dialog_buffers(ref))

    def _make_timer(self, slot, interval: int | None = None) -> QTimer:
        timer = QTimer(self, singleShot=True) if interval is None else QTimer(self, singleShot=True, interval=interval)
        timer.timeout.connect(slot)
        return timer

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
        self._set_source_header(index, loading=self._gain_worker is not None)
        self._update_controls()
        self._update_status()
        self._update_sharp_source()

    def _select_frame(self, index: int, initial: bool = False) -> None:
        if not initial and (self.doc.stroke_active or (index == self.doc.frame_index and self._source_ready)):
            return
        self._cancel_waiting_stroke()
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
        self._stop_measuring()
        self._drop_sharp_source()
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
        budget, entry = self._display_proxy_budget, (display, valid, masked_display)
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
            self._measure_photo_gain(index)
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
            _logger.debug("CPU limits unavailable for RAW develop threads", exc_info=True)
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
        self._measure_photo_gain(worker.index)
        self._publish_source(worker.index, worker.request, worker.display, display_valid, worker.masked_display)

    def _stop_measuring(self) -> None:
        if self._gain_worker is not None:
            self._gain_worker.requestInterruption()
            self._gain_worker = None

    def _measure_photo_gain(self, index) -> None:
        self._stop_measuring()
        if self.doc.photo_gains.known(index):
            return
        worker = self._gain_worker = _PhotoGainWorker(self.doc.photo_gains, index)
        _SOURCE_WORKERS.add(worker)
        dialog_ref = weakref.ref(self)

        def finished():
            _SOURCE_WORKERS.discard(worker)
            dialog = dialog_ref()
            if dialog is not None and dialog._gain_worker is worker:
                dialog._gain_worker = None
                if dialog._has_current_source():
                    dialog._set_source_header(index)
                    dialog._update_canvases()
                    dialog._update_status()
                if worker.error is not None and not dialog._closing:
                    dialog._set_notice(trans.t('retouch_source_failed').format(error=str(worker.error)))
            worker.photo_gains = None
            worker.deleteLater()

        worker.finished.connect(finished)
        worker.start()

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
            display = _ensure_bgr(self._tint(self._display_image(self.doc.working)))
        self._result_display = np.ascontiguousarray(display)
        self._result_qimage = _qimage_from_bgr(self._result_display, copy=False)
        self.result_canvas.set_result_display(self._result_display)
        self._update_status()

    def _patch_result(self, rect) -> None:
        if self._result_qimage is None or self._result_display is None:
            self._refresh_result_display()
            return
        if self.chk_changes.isChecked():
            from utils._retouch_changes import reach
            rect = reach(rect, self.doc.width, self.doc.height)
        x0, y0, x1, y1 = rect
        missing_on = self.doc.background_fill is not None and self.chk_missing.isChecked()
        if not (self._result_display is self.doc.working and not missing_on):
            display = self._display_image(self.doc.working[y0:y1, x0:x1])
            if self._result_display.ndim == 3 and display.ndim == 2:
                display = cv2.cvtColor(display, cv2.COLOR_GRAY2BGR)
            self._result_display[y0:y1, x0:x1] = self._tint(display, (y0, y1, x0, x1))
        self._result_qimage = _qimage_from_bgr(self._result_display, copy=False)
        self.result_canvas.patch_result_display(self._result_display, rect)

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
        self._update_sharp_source()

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
        if self.doc.tool == 'source' and (self._source_loading or self._gain_worker is not None):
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
        self.btn_before.setEnabled(not self._stroke_busy and self.preview_mode != "source")
        self.btn_locate_frame.setEnabled(idle and self.doc.frame_count > 1)
        self.chk_sharp.setEnabled(not sources_busy)
        self.chk_depth_map.setEnabled(idle and not self._stroke_busy and self.doc.frame_count > 1)
        for w in (self.rb_source, self.rb_detail, self.rb_restore, self.rb_exposure, self.rb_clone,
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
        detail_tool = self.doc.tool == "detail"
        self.detail_options_box.setVisible(detail_tool)
        self.chk_detail_auto.setEnabled(detail_tool and not blocked)
        self.num_detail_strength.setEnabled(detail_tool and not self._stroke_busy)
        for w in (self.num_diameter, self.num_hardness, self.num_opacity):
            w.setEnabled(not self._stroke_busy)
        self.btn_detail_all.setEnabled(self._whole_picture_possible and idle and not sources_busy)
        self.clone_options_box.setVisible(clone_tool)
        self.rb_clone_area.setEnabled(clone_tool and not blocked)
        self.rb_clone_pattern.setEnabled(clone_tool and not blocked)
        self.btn_pick_clone.setEnabled(clone_tool and idle)
        self.btn_prev.setEnabled(idle and self.doc.frame_index > 0)
        self.btn_next.setEnabled(idle and self.doc.frame_index < self.doc.frame_count - 1)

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
        for timer in (self._source_timer, self._notice_timer, self._f9_flash_timer, self._depth_style_timer,
                      self._detail_timer):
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
        for worker in (self._source_worker, self._gain_worker):
            if worker is not None:
                worker.requestInterruption()
        self._drop_sharp_source()
        self._waiting_stroke = None
        self._detail_request += 1
        self._drop_detail_worker()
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
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle(trans.t("retouch_close_title"))
        box.setText(trans.t("retouch_close_text"))
        box.setMinimumWidth(620)
        apply_btn = box.addButton(trans.t("retouch_apply_close"), QMessageBox.ButtonRole.AcceptRole)
        discard_btn = box.addButton(trans.t("btn_discard_changes"), QMessageBox.ButtonRole.DestructiveRole)
        continue_btn = box.addButton(trans.t("btn_keep_editing"), QMessageBox.ButtonRole.RejectRole)
        for button in (apply_btn, discard_btn, continue_btn):
            button.setMinimumWidth(120)
        self._confirm_box, self._confirm_apply_button = box, apply_btn
        apply_btn.setEnabled(self._can_apply())
        box.setDefaultButton(continue_btn)
        style_message_box(box)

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
            self._cancel_waiting_stroke()       # what is painted of it stays, and counts as unsaved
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
            if self.doc.stroke_active or self._waiting_stroke is not None:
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
            if self.doc.stroke_active or self._waiting_stroke is not None:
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
            if self._waiting_stroke is not None:
                return True                     # the focus stays where it is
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
            Qt.Key.Key_D: lambda: self._set_tool("detail"),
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
