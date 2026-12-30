from __future__ import annotations

from constants import RESOURCE_PREFERENCE_DEFAULT
from copy import deepcopy
import os
import time
from typing import Any, Iterable, Optional

from PyQt6.QtCore import QCoreApplication, QThread, QTimer, Qt
from PyQt6.QtWidgets import QMessageBox

from locales import trans
from ui import styles as ui_styles
from ui.frame_pixels import _PixelProgress, is_qobject_alive, window_unavailable
from utils.batch_eta import BatchEtaEstimator
from utils.logging_setup import get_logger
from utils.platform_utils import configure_native_worker_stack

_logger = get_logger(__name__)


def _get_batch_worker():
    worker_cls = globals().get('BatchWorker')
    if worker_cls is None:
        from ui.workers import BatchWorker as worker_cls
        globals()['BatchWorker'] = worker_cls
    return worker_cls


def __getattr__(name: str):
    if name == 'BatchWorker':
        return _get_batch_worker()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


_ORPHAN_WORKERS: list = []


def wait_orphan_workers(timeout_ms: int = 3000) -> int:
    """Cancel and bounded-join orphaned batch threads left running at shutdown."""
    waited = 0
    for thread, worker in tuple(_ORPHAN_WORKERS):
        waited += 1
        if is_qobject_alive(worker):
            worker.cancel()
        if is_qobject_alive(thread) and thread.isRunning():
            thread.quit()
            thread.wait(max(1, int(timeout_ms)))
        if not is_qobject_alive(thread) or not thread.isRunning():
            if (thread, worker) in _ORPHAN_WORKERS:
                _ORPHAN_WORKERS.remove((thread, worker))
    return waited

_RUNTIME_DEFAULTS = (
    ('reg_downscale_width', None),
    ('tile_enabled', None),
    ('tile_block_size', None),
    ('tile_overlap', None),
    ('tile_threshold', None),
    ('thread_count', 0),
    ('resource_preference', RESOURCE_PREFERENCE_DEFAULT),
    ('ai_batch_size', 2),
    ('use_gpu', True),
)


class BatchManager:
    """Coordinates batch processing workflows and background worker lifetime."""

    _LOCKED_CONTROLS = (
        "fusion_parameter_panel",
        "registration_parameter_panel",
        "combo_fusion",
        "combo_align",
        "btn_reset",
    )

    def __init__(self, window):
        self.window = window
        self._thread: Optional[QThread] = None
        self._worker: Optional[Any] = None
        self._progress_dialog: Optional[_PixelProgress] = None
        self._finishing_batch = False
        self._batch_options = None
        self._pending_retry = None
        self._batch_eta: Optional[BatchEtaEstimator] = None
        self._eta_timer: Optional[QTimer] = None
        self._batch_progress_message = ""
        application = QCoreApplication.instance()
        if application is not None:
            try:
                application.aboutToQuit.connect(wait_orphan_workers, Qt.ConnectionType.UniqueConnection)
            except TypeError:
                pass

    def add_folder(self, folder_path: str) -> None:
        from dialogs import BatchProcessingDialog
        dialog = self.window.findChild(BatchProcessingDialog)
        if dialog is not None and hasattr(dialog, 'folder_paths') and folder_path not in dialog.folder_paths:
            dialog.add_folders_to_list([folder_path])

    def start_batch_processing(
        self,
        folder_paths: Iterable[str],
        output_type: str,
        output_path: str,
        processing_settings: dict,
        import_mode: str = "multiple_folders",
        split_method: str = None,
        split_param: float = None,
        single_folder_images_with_times: list = None,
    ) -> None:
        if self._thread is not None or self._finishing_batch:
            self._show_message(
                title=trans.t("batch_running_title"),
                text=trans.t("batch_running_text"),
                info=trans.t("batch_running_info"),
                icon=QMessageBox.Icon.Warning,
            )
            return
        if processing_settings is None:
            return
        folder_paths = list(folder_paths)
        if import_mode in ('multiple_folders', 'ome_tiff') and not folder_paths:
            return
        settings = deepcopy({k: v for k, v in processing_settings.items() if k != 'frozen_stacks'})
        if 'frozen_stacks' in processing_settings:
            settings['frozen_stacks'] = processing_settings['frozen_stacks']
        runtime = settings.get('runtime_settings', {})
        options = {
            key: runtime.get(key, getattr(self.window, key, default))
            for key, default in _RUNTIME_DEFAULTS
        }
        options.update(
            folder_paths=folder_paths,
            output_type=output_type,
            output_path=output_path,
            processing_settings=settings,
            import_mode=import_mode,
            split_method=split_method,
            split_param=split_param,
            single_folder_images_with_times=list(single_folder_images_with_times or ()),
            exposure_match=bool(runtime.get('exposure_match', True)),
            runtime_settings=runtime,
            registration_parameters=settings.get('registration_parameters', {}),
        )
        self._start_worker(options)

    def _set_controls_enabled(self, enabled: bool) -> None:
        for name in self._LOCKED_CONTROLS:
            widget = getattr(self.window, name, None)
            if widget is None:
                continue
            if enabled:
                try:
                    widget.setEnabled(True)
                except Exception:
                    _logger.debug("batch control re-enable failed: %s", name, exc_info=True)
            else:
                widget.setEnabled(False)

    def _record_telemetry(self, outcome: str, error_code=None) -> None:
        from utils.feature_telemetry import record_feature_event
        started = getattr(self, "_batch_started_at", None)
        dur_ms = int(round((time.monotonic() - started) * 1000)) if started is not None else None
        self._batch_started_at = None
        record_feature_event(
            feature="batch",
            outcome=outcome,
            source="batch",
            fusion_method=getattr(self, "_batch_fusion_method", None),
            align_method=getattr(self, "_batch_align_method", None),
            duration_ms=dur_ms,
            error_code=error_code,
        )

    def _start_worker(self, options: dict) -> None:
        processing_settings = options['processing_settings']
        mode = options['import_mode']
        retry_tasks = options.get('retry_tasks')
        total_items = (
            len(retry_tasks) if retry_tasks is not None
            else len(options['folder_paths']) if mode == 'multiple_folders'
            else 0 if mode == 'ome_tiff' else 1
        )
        self._worker = _get_batch_worker()(**options)
        processing_settings.pop('frozen_stacks', None)
        options.update(folder_paths=(), single_folder_images_with_times=None)
        options.pop('retry_tasks', None)
        self._batch_options = options
        self._thread = QThread()
        configure_native_worker_stack(self._thread)
        self._batch_eta = BatchEtaEstimator(total_items)
        self._batch_progress_message = ""
        self._initialise_progress_dialog(total_items)
        self._start_eta_timer()
        self._set_controls_enabled(False)
        self._batch_started_at = time.monotonic()
        self._batch_fusion_method = processing_settings.get('fusion_method')
        self._batch_align_method = processing_settings.get('alignment') or processing_settings.get('alignment_method')
        self._batch_total_items = total_items
        self.last_error = None
        self._worker.moveToThread(self._thread)

        self._worker.progress_updated.connect(self._handle_progress_update)
        self._worker.finished.connect(self._handle_finished)
        self._worker.finished.connect(self._thread.quit, Qt.ConnectionType.DirectConnection)
        self._worker.error.connect(self._thread.quit, Qt.ConnectionType.DirectConnection)
        self._thread.finished.connect(self._thread_finished)
        self._worker.error.connect(self._handle_error)
        self._thread.started.connect(self._worker.run)
        self._thread.start()

    def _initialise_progress_dialog(self, total: int) -> None:
        dialog = _PixelProgress(self.window, trans.t("batch_title"), cancellable=True)
        if total > 0:
            dialog.setRange(0, total)
        else:
            from ui.progress import show_waiting
            show_waiting(dialog)
        dialog.setWindowModality(Qt.WindowModality.WindowModal)
        dialog.canceled.connect(self._cancel_running_batch)
        dialog.show()
        self._progress_dialog = dialog

    def _window_unavailable(self) -> bool:
        return window_unavailable(self.window)

    def _format_progress_message(self, message: str) -> str:
        if self._batch_eta is None:
            return message
        eta_line = self._batch_eta.format_status_line(trans.t)
        return f"{message}\n{eta_line}" if message else f"{trans.t('batch_title')}\n{eta_line}"

    def _start_eta_timer(self) -> None:
        self._stop_eta_timer()
        dialog = self._progress_dialog
        if not is_qobject_alive(dialog):
            return
        timer = QTimer(dialog)
        timer.setInterval(1000)
        timer.timeout.connect(self._refresh_eta_display)
        timer.start()
        self._eta_timer = timer

    def _stop_eta_timer(self) -> None:
        timer, self._eta_timer = self._eta_timer, None
        if is_qobject_alive(timer):
            timer.stop()
            timer.deleteLater()

    def _refresh_eta_display(self) -> None:
        if self._window_unavailable():
            self._close_progress_dialog()
            return
        dialog = self._progress_dialog
        if not is_qobject_alive(dialog) or getattr(dialog, "_cancelling", False) or self._batch_eta is None:
            return
        dialog.setLabelText(self._format_progress_message(self._batch_progress_message))

    def _handle_progress_update(self, current: int, total: int, message: str) -> None:
        if self._window_unavailable():
            self._close_progress_dialog()
            return
        if self._batch_eta is not None:
            self._batch_eta.update(current, total)
        self._batch_progress_message = message
        if self._progress_dialog:
            self._progress_dialog.set_progress(current, total, self._format_progress_message(message))

    def _handle_finished(self, results: dict) -> None:
        if self._window_unavailable():
            self._close_progress_dialog()
            return
        from utils.logging_setup import log_action
        counts = results.get("counts") or {}
        log_action("batch_finished", **{k: results.get(k) for k in ("success", "total", "cancelled")},
                   failed_count=counts.get("failed", 0), partial_count=counts.get("partial", 0))
        self._finishing_batch = True
        self._close_progress_dialog()
        try:
            success_count = results.get("success", 0)
            total_count = results.get("total", 0)
            failed_folders = results.get("failed", [])
            was_cancelled = results.get("cancelled", False)
            self.last_results = {k: v for k, v in results.items() if k != 'retry_tasks'}
            if was_cancelled:
                self._record_telemetry("cancelled")
            elif success_count > 0 or (total_count == 0 and not failed_folders):
                self._record_telemetry("success")
            else:
                self._record_telemetry("failed", failed_folders[0] if failed_folders else "other")

            outputs = results.get("outputs") or []
            stacks = results.get('aligned_stacks') or []
            first_output = next((p for p in outputs if os.path.isfile(p)), '')
            output_mgr = getattr(self.window, "output_manager", None)
            if outputs and output_mgr is not None:
                shown = output_mgr.add_batch_outputs(
                    outputs, watermark_baked=bool(results.get("watermark_outputs", False)))
                if self._window_unavailable():
                    return
                if shown:
                    from ui.output_share import show_status_path_message
                    show_status_path_message(
                        self.window, trans.t("batch_added_to_outputs").format(n=shown), first_output, 8000)
            elif not outputs and stacks and output_mgr is not None:
                output_mgr.add_batch_aligned_stacks(stacks)

            counts = results.get("counts") or {
                "success": success_count,
                "partial": 0,
                "failed": len(failed_folders),
                "cancelled": 1 if was_cancelled else 0,
                "not_started": max(0, total_count - success_count - len(failed_folders)),
            }
            info_lines = [trans.t("batch_counts").format(**counts)]
            if (skipped_motion := int(counts.get("skipped_motion", 0) or 0)) > 0:
                info_lines.append(trans.t("batch_motion_skipped_summary").format(n=skipped_motion))
                skipped_names = [
                    f"{t['name']} ({t['motion_score']:.1f})" if isinstance(t.get("motion_score"), (int, float)) else str(t["name"])
                    for t in results.get("tasks", ())
                    if t.get("status") == "skipped_motion"
                ]
                if skipped_names:
                    preview = ", ".join(skipped_names[:8]) + ("…" if len(skipped_names) > 8 else "")
                    info_lines.append(preview)
            if failed_folders:
                info_lines.extend(["", *failed_folders])
            problems = counts.get("partial", 0) + counts.get("failed", 0)
            reveal_path = first_output or next(
                (s['path'] for s in stacks if os.path.isdir(s.get('path') or '')), '')
            if not was_cancelled and success_count > 0:
                from utils.sound_notify import play_completion_sound
                play_completion_sound(bool(getattr(self.window, "render_complete_sound", True)))
            retry_tasks = [] if was_cancelled or self._batch_options is None else [
                t for t in results.get('retry_tasks', ()) if t.is_available()
            ]
            title_key = 'compare_cancelled' if was_cancelled else ('batch_partial_title' if problems else 'batch_done_title')
            title = trans.t(title_key)
            retry = self._show_message(
                title=title,
                text=title,
                info="\n".join(info_lines),
                icon=QMessageBox.Icon.Warning if problems else QMessageBox.Icon.Information,
                reveal_path=reveal_path,
                offer_retry=bool(retry_tasks),
            )
            if retry and retry_tasks and self._batch_options is not None:
                artifacts = tuple(p for t in results.get('tasks', ()) for p in t['artifacts'])
                self._pending_retry = dict(
                    self._batch_options,
                    retry_tasks=retry_tasks,
                    previous_artifacts=self._batch_options.get('previous_artifacts', ()) + artifacts,
                )
        finally:
            self._batch_options = None
            self._finishing_batch = False
            if self._thread is None:
                self._start_pending_retry()

    def _start_pending_retry(self) -> None:
        options, self._pending_retry = self._pending_retry, None
        if self._window_unavailable():
            return
        if options is not None:
            options['retry_tasks'] = [t for t in options['retry_tasks'] if t.is_available()]
            if options['retry_tasks']:
                self._start_worker(options)
                return
        self._restore_controls()

    def _render_owns_controls(self) -> bool:
        if self._window_unavailable():
            return False
        rm = getattr(self.window, "render_manager", None)
        if rm is None:
            return False
        return bool((getattr(rm, "worker", None) is not None and rm.worker.isRunning())
                    or getattr(rm, "_compare_mode", False))

    def _restore_controls(self) -> None:
        if self._window_unavailable() or self._render_owns_controls():
            return
        self._set_controls_enabled(True)
        hook = getattr(self.window, "refresh_method_availability", None)
        if callable(hook):
            hook()

    def _handle_error(self, error_msg: str) -> None:
        self._batch_options = None
        self.last_error = str(error_msg)
        is_cancelled = self.last_error.startswith("CANCELLED")
        self._record_telemetry("cancelled" if is_cancelled else "failed",
                               None if is_cancelled else error_msg)
        self._close_progress_dialog()
        if self._window_unavailable():
            return
        self._finishing_batch = True
        try:
            if not is_cancelled:
                title = trans.t("batch_error_title")
                self._show_message(
                    title=title,
                    text=title,
                    info=trans.t("batch_error_info").format(error=error_msg),
                    icon=QMessageBox.Icon.Critical,
                )
        finally:
            self._finishing_batch = False
            if self._thread is None:
                self._restore_controls()

    def _show_message(
        self,
        *,
        title: str,
        text: str,
        info: str,
        icon: QMessageBox.Icon,
        reveal_path: str = "",
        offer_retry: bool = False,
    ) -> bool:
        msg_box = QMessageBox(self.window)
        msg_box.setWindowTitle(title)
        msg_box.setText(text)
        msg_box.setInformativeText(info)
        msg_box.setIcon(icon)
        msg_box.setStyleSheet(ui_styles.MESSAGE_BOX_STYLE)
        open_btn = None
        if reveal_path and os.path.exists(reveal_path):
            msg_box.setStandardButtons(QMessageBox.StandardButton.Ok)
            open_btn = msg_box.addButton(trans.t("action_open_folder"), QMessageBox.ButtonRole.ActionRole)
        retry_btn = None
        if offer_retry:
            msg_box.setStandardButtons(QMessageBox.StandardButton.Ok)
            retry_btn = msg_box.addButton(trans.t('batch_retry_failed'), QMessageBox.ButtonRole.ActionRole)
        msg_box.exec()
        clicked = msg_box.clickedButton()
        if open_btn is not None and not self._window_unavailable() and clicked is open_btn:
            from ui.file_manager import select_in_file_manager
            select_in_file_manager(reveal_path, parent=self.window, on_finished=lambda _ok: None)
        return retry_btn is not None and clicked is retry_btn

    def _cancel_running_batch(self) -> None:
        self._stop_eta_timer()
        if self._worker:
            self._worker.cancel()
        if self._progress_dialog:
            self._progress_dialog.mark_cancelling()

    def _close_progress_dialog(self) -> None:
        self._stop_eta_timer()
        self._batch_eta = None
        self._batch_progress_message = ""
        dialog, self._progress_dialog = self._progress_dialog, None
        if is_qobject_alive(dialog):
            dialog.finish()
            dialog.deleteLater()

    def _thread_finished(self) -> None:
        thread, worker = self._thread, self._worker
        pair = (thread, worker)
        if pair in _ORPHAN_WORKERS:
            _ORPHAN_WORKERS.remove(pair)
        self._thread = None
        self._worker = None
        if worker is not None:
            worker.deleteLater()
        if thread is not None:
            thread.deleteLater()
        if not self._finishing_batch:
            self._start_pending_retry()

    def _teardown_worker(self) -> None:
        self._pending_retry = None
        self._batch_options = None
        self._close_progress_dialog()
        if self._worker:
            self._worker.cancel()
        if self._thread:
            self._thread.quit()
            if self._thread.isRunning():
                pair = (self._thread, self._worker)
                if pair not in _ORPHAN_WORKERS:
                    _ORPHAN_WORKERS.append(pair)
