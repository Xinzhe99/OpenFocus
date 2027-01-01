"""Qt preview geometry, lifecycle guards, and background pixel workers."""
from contextlib import contextmanager

from PyQt6 import sip
from PyQt6.QtCore import QEvent, QEventLoop, QObject, QThread, QTimer, Qt, pyqtSlot
from PyQt6.QtGui import QShortcut
from PyQt6.QtWidgets import QApplication, QProgressBar, QProgressDialog, QPushButton, QWidget

from utils.frame_pixels import (  # noqa: F401
    PIXEL_PROGRESS_DELAY_MS,
    PREVIEW_MAX_SIDE,
    PixelProgress,
    preview_label_config,
    preview_scale_config,
    register_pixel_worker_runner,
)
from utils.platform_utils import configure_native_worker_stack

_INPUT_EVENTS = frozenset((
    QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease, QEvent.Type.MouseButtonDblClick,
    QEvent.Type.Wheel, QEvent.Type.KeyPress, QEvent.Type.KeyRelease, QEvent.Type.Shortcut,
    QEvent.Type.ShortcutOverride, QEvent.Type.ContextMenu, QEvent.Type.Drop,
))


def is_qobject_alive(obj) -> bool:
    """True when ``obj`` is present and not a destroyed Qt wrapper."""
    return obj is not None and not (isinstance(obj, QObject) and sip.isdeleted(obj))


def window_unavailable(window) -> bool:
    """True when a host window is missing, destroyed, or shutting down."""
    return not is_qobject_alive(window) or bool(getattr(window, "_shutting_down", False))


def safe_disconnect(signal, slot=None) -> None:
    """Disconnect a Qt signal without failing if already detached or deleted."""
    if signal is None:
        return
    try:
        signal.disconnect() if slot is None else signal.disconnect(slot)
    except (TypeError, RuntimeError):
        pass


@contextmanager
def block_signals(widget):
    """Temporarily block signals on a Qt widget or test double."""
    if widget is None or not hasattr(widget, "blockSignals"):
        yield
        return
    previous = bool(widget.blockSignals(True))
    try:
        yield
    finally:
        if is_qobject_alive(widget):
            widget.blockSignals(previous)


def window_look(window, frame, record=None, index=0, *, registered=False):
    """The RAW look that a stack frame or result still needs in a small preview."""
    from core.raw_look import pixel_look
    if registered and record is None:
        from controllers._export_helpers import _match_registered_record
        manager = getattr(window, "output_manager", None)
        item = getattr(getattr(window, "output_list", None), "currentItem", lambda: None)()
        record = _match_registered_record(window, manager.record_for_item(item) if manager is not None and item is not None else None)
    if record is not None:
        if getattr(record, "annotations_baked", False) or getattr(record, "kind", "") == "batch":
            return b""
        profiles = getattr(record, "frame_icc_profiles", ()) if registered else ()
        profile = ((profiles[index] if 0 <= index < len(profiles or ()) else b"") or getattr(record, "icc_profile", b"")
                   or getattr(getattr(record, "context", None), "icc_profile", b""))
    else:
        profiles = () if registered else getattr(window, "image_icc_profiles", ()) or ()
        profile = profiles[index] if 0 <= index < len(profiles) else b""
    return pixel_look(frame, profile)


class BoundedPreviewWorker(QThread):
    """Develop available fit pixels in the bounded preview lane."""

    def __init__(self, frame, metadata, key, *, preserve_alpha=False, edge=PREVIEW_MAX_SIDE, icc_profile=b""):
        super().__init__()
        configure_native_worker_stack(self)
        self.frame, self.metadata, self.key = frame, metadata, key
        self.preserve_alpha, self.edge, self.icc_profile = preserve_alpha, edge, icc_profile
        self.pixels = self.error = None

    @pyqtSlot()
    def request_cancel(self):
        self.requestInterruption()

    def _available(self, cancelled):
        import numpy as np
        from core.aligned_previews import registered_preview
        from core.resource_policy import require_memory
        from core.source_frames import (ProcessedFrame, RetainedFrame, SourceFrame,
                                        ensure_preview, resolve_frame, validate_frame_source)
        from core.source_previews import _PREVIEW_WORKING_BYTES

        frame = self.frame
        if isinstance(frame, np.ndarray):
            return frame, False
        if isinstance(frame, SourceFrame) and (frame.preview is None or not frame.preview_is_available):
            pixels = frame.cached_pixels()
            return (pixels, False) if pixels is not None else None
        require_memory(_PREVIEW_WORKING_BYTES)
        if isinstance(frame, SourceFrame):
            return ensure_preview(frame, should_cancel=cancelled), frame.preview_is_display
        if isinstance(frame, ProcessedFrame):
            validate_frame_source(frame)
            if (registered := registered_preview(frame, cancelled, captured_only=True, edge=self.edge)) is not None:
                return registered
        if isinstance(frame, RetainedFrame):
            return resolve_frame(frame, should_cancel=cancelled), False
        return None

    def _render(self, pixels, is_display):
        import numpy as np
        from core.source_previews import render_source_region
        if self.isInterruptionRequested():
            return
        from core.raw_look import is_raw_look, preview_profile
        profile = preview_profile(self.frame, self.icc_profile) if is_display else self.icc_profile
        height, width = pixels.shape[:2]
        scale = min(1.0, self.edge / max(width, height))
        metadata = (self.metadata if not is_display and pixels.dtype == np.uint16
                    and pixels.ndim == 3 and pixels.shape[2] == 3 else None)
        self.pixels, _ = render_source_region(
            pixels, (0, 0, width, height),
            (max(1, round(width * scale) - 2), max(1, round(height * scale) - 2)),
            metadata, preserve_alpha=self.preserve_alpha,
            icc_profile=profile if self.metadata is None and is_raw_look(profile) else b"")

    def run(self):
        from core.aligned_previews import registered_preview
        from core.resource_policy import ResourceLimitError, heavy_job
        from core.source_frames import ProcessedFrame, ensure_display_preview
        from core.source_previews import _acquire_preview_turn, _release_preview_turn

        cancelled = self.isInterruptionRequested
        try:
            if not _acquire_preview_turn(cancelled, True):
                return
            try:
                if (available := self._available(cancelled)) is not None:
                    self._render(*available)
                    return
            except ResourceLimitError:
                available = None
            finally:
                _release_preview_turn()

            with heavy_job(cancelled):
                if not _acquire_preview_turn(cancelled, True):
                    return
                try:
                    registered = (registered_preview(self.frame, cancelled, edge=self.edge)
                                  if isinstance(self.frame, ProcessedFrame) else None)
                    if registered is None:
                        registered = (ensure_display_preview(self.frame, should_cancel=cancelled),
                                      getattr(self.frame, 'preview_is_display', False))
                    self._render(*registered)
                finally:
                    _release_preview_turn()
        except Exception as exc:
            if not self.isInterruptionRequested():
                self.error = str(exc)
        finally:
            self.frame = self.metadata = None


class _PixelWorker(QThread):
    def __init__(self, operation):
        super().__init__()
        configure_native_worker_stack(self)
        self.operation = operation
        self.result = self.error = None

    def run(self):
        try:
            self.result = self.operation()
        except BaseException as exc:
            self.error = exc
        finally:
            self.operation = None


class _InputBlocker(QObject):
    """Swallow user input during the short window before the dialog appears."""

    def eventFilter(self, watched, event):
        return event.type() in _INPUT_EVENTS


class _PixelProgress(QProgressDialog):
    """Styled, indeterminate-by-default progress dialog for pixel workers."""

    def __init__(self, parent, title, *, cancellable=False):
        super().__init__(parent)
        from locales import trans
        from ui import styles as ui_styles
        from ui.progress import show_waiting

        self._base_title = title
        self._cancellable, self._cancelling, self._finished = bool(cancellable), False, False
        self._cancel_btn = None
        self.setStyleSheet(ui_styles.PROGRESS_DIALOG_STYLE)
        self.setWindowTitle(title)
        self.setLabelText(title)
        self._bar = QProgressBar(self)
        self.setBar(self._bar)
        show_waiting(self)
        self.setMinimumWidth(320)
        # Cancel Qt's built-in 4s reveal timer so fast operations never flash later.
        self.setMinimumDuration(2 ** 31 - 1)
        self.reset()
        self.setAutoClose(False)
        self.setAutoReset(False)
        self.setWindowModality(Qt.WindowModality.ApplicationModal)
        self.setWindowFlag(Qt.WindowType.WindowCloseButtonHint, False)
        self.setCancelButton(None)
        if self._cancellable:
            self._cancel_btn = QPushButton(trans.t("btn_cancel"))
            self.setCancelButton(self._cancel_btn)
            self.canceled.disconnect()
            self.canceled.connect(self.mark_cancelling)
        self._cancel_shortcut = self.findChild(QShortcut)

    def mark_cancelling(self):
        if self._cancelling:
            return
        self._cancelling = True
        from locales import trans
        self.setLabelText(trans.t("depth_cancelling"))
        for widget in (self._cancel_btn, self._cancel_shortcut):
            if widget is not None:
                widget.setEnabled(False)

    def finish(self):
        self._finished = True
        self.hide()

    def reject(self):
        if self._cancellable and not self._cancelling and not self._finished:
            self.canceled.emit()

    def closeEvent(self, event):
        event.ignore() if not self._finished else event.accept()

    def set_progress(self, done, total, message=None):
        if total > 0:
            total = max(done, total)
            if self.maximum() != total:
                self.setRange(0, total)
            clamped_done = max(0, done)
            self._bar.setValue(clamped_done)
            if 0 < clamped_done < total and total >= 100 and (clamped_done * 100) // total == 0:
                self._bar.setFormat(f"{clamped_done * 100.0 / total:.1f}%")
            else:
                self._bar.setFormat("%p%")
        else:
            from ui.progress import is_waiting, show_waiting
            if not is_waiting(self):
                show_waiting(self)
        if not self._cancelling:
            if message is None:
                message = f"{self._base_title} ({done}/{total})" if total > 0 else self._base_title
            self.setLabelText(message)


def run_pixel_worker(parent, title, operation, *, show_progress=True,
                     progress=None, cancellable=False, delay_ms=PIXEL_PROGRESS_DELAY_MS):
    """Keep Qt responsive while a synchronous caller awaits pixel I/O."""
    application = QApplication.instance()
    if application is None or QThread.currentThread() is not application.thread():
        return operation()
    if cancellable and progress is None:
        progress = PixelProgress()
    dialog = blocker = reveal_timer = poll = None
    completed = False
    waiter, worker = QEventLoop(), _PixelWorker(operation)
    if show_progress:
        dialog = _PixelProgress(parent if isinstance(parent, QWidget) else None, title, cancellable=cancellable)
        if cancellable:
            dialog.canceled.connect(progress.cancel)
        blocker = _InputBlocker()
        application.installEventFilter(blocker)

        def reveal():
            if not completed:
                if not worker.isFinished() and not sip.isdeleted(dialog):
                    dialog.show()
                application.removeEventFilter(blocker)

        reveal_timer = QTimer()
        reveal_timer.setSingleShot(True)
        reveal_timer.setInterval(max(0, int(delay_ms)))
        reveal_timer.timeout.connect(reveal)
        reveal_timer.start()
        if progress is not None:
            poll = QTimer()
            poll.setInterval(100)
            poll.timeout.connect(lambda: None if sip.isdeleted(dialog) else dialog.set_progress(*progress.snapshot()))
            poll.start()
    worker.finished.connect(waiter.quit)
    worker.start()
    waiter.exec()
    completed = True
    worker.wait()
    for timer in (reveal_timer, poll):
        if timer is not None:
            timer.stop()
            timer.deleteLater()
    if blocker is not None:
        application.removeEventFilter(blocker)
        blocker.deleteLater()
    if dialog is not None and not sip.isdeleted(dialog):
        dialog.finish()
        dialog.deleteLater()
    result, error = worker.result, worker.error
    worker.result = worker.error = None
    worker.deleteLater()
    waiter.deleteLater()
    if error is not None:
        raise error
    return result


def invoke_pixel_worker(worker_fn, parent, title, operation, *, progress=None,
                        cancellable=False, show_progress=True):
    """Call ``worker_fn`` passing progress kwargs only when supported."""
    if worker_fn is run_pixel_worker:
        return worker_fn(parent, title, operation, show_progress=show_progress,
                         progress=progress, cancellable=cancellable)
    return worker_fn(parent, title, operation)


def scan_sources_cancellable(parent, title, paths, *, worker_fn=None, linear_dng=False, on_error=None):
    """Scan ``paths`` via ``worker_fn`` with progress + cancel support; returns ``(items, cancelled)``."""
    progress = PixelProgress()

    def scan_all():
        import os
        from core.source_frames import ensure_display_preview, scan_source
        from utils.linear_dng import is_dng_file

        loaded, total = [], len(paths)
        for idx, path in enumerate(paths):
            if progress.cancelled:
                return []
            try:
                frame = None
                if linear_dng and (os.path.splitext(path)[1].lower() == ".dng" or is_dng_file(path)):
                    try:
                        frame = scan_source(path, page_index=0, linear=True)[0]
                        if not getattr(frame, "preview_is_available", True):
                            ensure_display_preview(frame, should_cancel=lambda: progress.cancelled)
                    except Exception:
                        frame = None
                if progress.cancelled:
                    return []
                loaded.append((path, frame if frame is not None else scan_source(path, page_index=0)[0]))
            except Exception as exc:
                if on_error is None:
                    raise
                on_error(path, exc)
            if total > 1:
                progress.update(idx + 1, total)
        return loaded

    items = invoke_pixel_worker(
        run_pixel_worker if worker_fn is None else worker_fn,
        parent, title, scan_all, progress=progress, cancellable=True,
    )
    return ([] if progress.cancelled else items), progress.cancelled


def preview_pixels(frame, parent=None):
    """Return bounded display pixels, generating missing previews off Qt."""
    from core.source_frames import ProcessedFrame, SourceFrame, display_image
    if isinstance(frame, ProcessedFrame) or (isinstance(frame, SourceFrame) and frame.preview is None):
        return run_pixel_worker(parent, "OpenFocus", lambda: display_image(frame))
    return display_image(frame)


def _dispatch_pixel_worker(*args, **kwargs):
    return run_pixel_worker(*args, **kwargs)


register_pixel_worker_runner(_dispatch_pixel_worker)
