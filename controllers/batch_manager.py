from __future__ import annotations

import os
from copy import deepcopy
from typing import Any, Iterable, Optional

from PyQt6.QtCore import QThread, Qt
from PyQt6.QtWidgets import QMessageBox

from ui import styles as ui_styles
from locales import trans
from utils.frame_pixels import _PixelProgress, is_qobject_alive, window_unavailable
from utils.platform_utils import configure_native_worker_stack


def _get_batch_worker():
    worker_cls = globals().get('BatchWorker')
    if worker_cls is None:
        from core.workers import BatchWorker as worker_cls
        globals()['BatchWorker'] = worker_cls
    return worker_cls


def __getattr__(name: str):
    if name == 'BatchWorker':
        return _get_batch_worker()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

# Threads still running when the manager is torn down. Never terminate() a
# worker that may be inside OpenCV/NumPy native code; park the pair instead
# (the process is exiting or the window is closing).
_ORPHAN_WORKERS: list = []



class BatchManager:
    """Coordinates batch processing workflows and lifetime of background workers."""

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

    def add_folder(self, folder_path: str) -> None:
        """Add a folder to the batch processing dialog when it opens."""
        from dialogs import BatchProcessingDialog
        dialog = self.window.findChild(BatchProcessingDialog)
        if dialog is not None and hasattr(dialog, 'folder_paths'):
            if folder_path not in dialog.folder_paths:
                # The dialog registers the row synchronously and decodes the
                # thumbnail on its import worker; loading here would freeze
                # the GUI thread (and wait behind a running render's lease).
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
        settings = deepcopy({key: value for key, value in processing_settings.items()
                             if key != 'frozen_stacks'})
        if 'frozen_stacks' in processing_settings:
            settings['frozen_stacks'] = processing_settings['frozen_stacks']
        runtime = settings.get('runtime_settings', {})
        self._start_worker(dict(
            folder_paths=folder_paths,
            output_type=output_type,
            output_path=output_path,
            processing_settings=settings,
            reg_downscale_width=runtime.get('reg_downscale_width', getattr(self.window, 'reg_downscale_width', None)),
            tile_enabled=runtime.get('tile_enabled', getattr(self.window, 'tile_enabled', None)),
            tile_block_size=runtime.get('tile_block_size', getattr(self.window, 'tile_block_size', None)),
            tile_overlap=runtime.get('tile_overlap', getattr(self.window, 'tile_overlap', None)),
            tile_threshold=runtime.get('tile_threshold', getattr(self.window, 'tile_threshold', None)),
            thread_count=runtime.get('thread_count', getattr(self.window, 'thread_count', 4)),
            resource_preference=runtime.get('resource_preference', getattr(self.window, 'resource_preference', 'balanced')),
            ai_batch_size=runtime.get('ai_batch_size', getattr(self.window, 'ai_batch_size', 2)),
            import_mode=import_mode,
            split_method=split_method,
            split_param=split_param,
            single_folder_images_with_times=list(single_folder_images_with_times or ()),
            use_gpu=runtime.get('use_gpu', getattr(self.window, 'use_gpu', True)),
            exposure_match=bool(runtime.get('exposure_match', False)),
            runtime_settings=runtime,
            registration_parameters=settings.get('registration_parameters', {}),
        ))

    def _start_worker(self, options: dict) -> None:
        processing_settings = options['processing_settings']
        mode = options['import_mode']
        retry_tasks = options.get('retry_tasks')
        total_items = (len(retry_tasks) if retry_tasks is not None else
                       len(options['folder_paths']) if mode == 'multiple_folders' else
                       0 if mode == 'ome_tiff' else 1)
        self._worker = _get_batch_worker()(**options)
        # The worker owns the input plan. Keep just the options needed for the next attempt.
        processing_settings.pop('frozen_stacks', None)
        options.update(folder_paths=(), single_folder_images_with_times=None)
        options.pop('retry_tasks', None)
        self._batch_options = options
        self._thread = QThread()
        configure_native_worker_stack(self._thread)
        self._initialise_progress_dialog(total_items)
        for name in self._LOCKED_CONTROLS:
            widget = getattr(self.window, name, None)
            if widget is not None:
                widget.setEnabled(False)
        import time as _time
        self._batch_started_at = _time.monotonic()
        self._batch_fusion_method = processing_settings.get('fusion_method')
        self._batch_align_method = (
            processing_settings.get('alignment')
            or processing_settings.get('alignment_method')
        )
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

    def _handle_progress_update(self, current: int, total: int, message: str) -> None:
        if self._window_unavailable():
            self._close_progress_dialog()
            return
        if not self._progress_dialog:
            return

        self._progress_dialog.set_progress(current, total, message)


    def _handle_finished(self, results: dict) -> None:
        if self._window_unavailable():
            self._close_progress_dialog()
            return
        from utils.logging_setup import log_action
        log_action("batch_finished", **{k: results.get(k) for k in
                   ("success", "total", "cancelled")})
        self._finishing_batch = True
        self._close_progress_dialog()
        try:
            success_count = results.get("success", 0)
            total_count = results.get("total", 0)
            failed_folders = results.get("failed", [])
            was_cancelled = results.get("cancelled", False)
            self.last_results = {key: value for key, value in results.items() if key != 'retry_tasks'}
            import time as _time
            from utils.feature_telemetry import record_feature_event
            started = getattr(self, "_batch_started_at", None)
            dur_ms = int(round((_time.monotonic() - started) * 1000)) if started is not None else None
            self._batch_started_at = None
            if was_cancelled:
                batch_outcome = "cancelled"
                batch_error = None
            elif success_count > 0 or (total_count == 0 and not failed_folders):
                batch_outcome = "success"
                batch_error = None
            else:
                batch_outcome = "failed"
                batch_error = failed_folders[0] if failed_folders else "other"
            record_feature_event(
                feature="batch",
                outcome=batch_outcome,
                source="batch",
                fusion_method=getattr(self, "_batch_fusion_method", None),
                align_method=getattr(self, "_batch_align_method", None),
                duration_ms=dur_ms,
                error_code=batch_error,
            )

            outputs = results.get("outputs") or []
            stacks = results.get('aligned_stacks') or []
            first_output = next((path for path in outputs if os.path.isfile(path)), '')
            if outputs and getattr(self.window, "output_manager", None) is not None:
                # Only fused files enter pixel history; aligned stacks remain directories.
                shown = self.window.output_manager.add_batch_outputs(
                    outputs, watermark_baked=bool(results.get("watermark_outputs", False)))
                if self._window_unavailable():
                    return
                if shown:
                    from utils.output_share import show_status_path_message
                    show_status_path_message(
                        self.window,
                        trans.t("batch_added_to_outputs").format(n=shown),
                        first_output, 8000)
            # The output panel answers "what can I inspect and export from this
            # run". A fused stack already has its result there, so listing its
            # aligned frames too only buried it under per-stack folders. The
            # folder still exists on disk and stays reachable from the batch
            # summary; align-only runs list the folders because that is the
            # only artifact they produce.
            if not outputs and stacks and getattr(self.window, 'output_manager', None) is not None:
                self.window.output_manager.add_batch_aligned_stacks(stacks)

            # Cancelled runs still report what was written and what was not
            # started; the old code suppressed the summary entirely.
            counts = results.get("counts") or {
                "success": success_count,
                "partial": 0,
                "failed": len(failed_folders),
                "cancelled": 1 if was_cancelled else 0,
                "not_started": max(0, total_count - success_count
                                   - len(failed_folders)),
            }
            info_lines = [trans.t("batch_counts").format(**counts)]
            if failed_folders:
                info_lines.append("")
                info_lines.extend(failed_folders)
            problems = (counts.get("partial", 0) + counts.get("failed", 0))
            reveal_path = first_output or next((stack['path'] for stack in stacks
                                                if os.path.isdir(stack.get('path') or '')), '')
            if not was_cancelled and success_count > 0:
                from utils.sound_notify import play_completion_sound
                play_completion_sound(bool(getattr(self.window, "render_complete_sound", True)))
            retry_tasks = [] if was_cancelled or self._batch_options is None else [
                task for task in results.get('retry_tasks', ()) if task.is_available()
            ]
            retry = self._show_message(
                title=(trans.t('compare_cancelled') if was_cancelled else
                       trans.t('batch_partial_title') if problems else trans.t('batch_done_title')),
                text=(trans.t('compare_cancelled') if was_cancelled else
                      trans.t('batch_partial_title') if problems else trans.t('batch_done_title')),
                info="\n".join(info_lines),
                icon=(QMessageBox.Icon.Warning if problems
                      else QMessageBox.Icon.Information),
                reveal_path=reveal_path,
                offer_retry=bool(retry_tasks),
            )
            if retry and retry_tasks and self._batch_options is not None:
                options = self._batch_options
                # In-place output can put this attempt's exports inside a retry source.
                artifacts = tuple(path for task in results.get('tasks', ()) for path in task['artifacts'])
                self._pending_retry = dict(
                    options, retry_tasks=retry_tasks,
                    previous_artifacts=options.get('previous_artifacts', ()) + artifacts,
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
            options['retry_tasks'] = [task for task in options['retry_tasks'] if task.is_available()]
            if options['retry_tasks']:
                self._start_worker(options)
                return
        self._restore_controls()

    def _render_owns_controls(self) -> bool:
        """True while a render/compare run owns the fusion controls."""
        if self._window_unavailable():
            return False
        _rm = getattr(self.window, "render_manager", None)
        if _rm is None:
            return False
        return bool((getattr(_rm, "worker", None) is not None and _rm.worker.isRunning())
                    or getattr(_rm, "_compare_mode", False))

    def _restore_controls(self) -> None:
        """Re-enable the controls a batch job disabled (unless a render owns them)."""
        if self._window_unavailable() or self._render_owns_controls():
            return
        for name in self._LOCKED_CONTROLS:
            widget = getattr(self.window, name, None)
            if widget is None:
                continue
            try:
                widget.setEnabled(True)
            except Exception:
                pass
        # StackMFF-V3 stays disabled when torch is missing.
        hook = getattr(self.window, "refresh_method_availability", None)
        if callable(hook):
            hook()

    def _handle_error(self, error_msg: str) -> None:
        self._batch_options = None
        self.last_error = str(error_msg)
        import time as _time
        from utils.feature_telemetry import record_feature_event
        started = getattr(self, "_batch_started_at", None)
        dur_ms = int(round((_time.monotonic() - started) * 1000)) if started is not None else None
        self._batch_started_at = None
        is_cancelled = str(error_msg).startswith("CANCELLED")
        record_feature_event(
            feature="batch",
            outcome="cancelled" if is_cancelled else "failed",
            source="batch",
            fusion_method=getattr(self, "_batch_fusion_method", None),
            align_method=getattr(self, "_batch_align_method", None),
            duration_ms=dur_ms,
            error_code=None if is_cancelled else error_msg,
        )
        self._close_progress_dialog()
        if self._window_unavailable():
            return
        self._finishing_batch = True
        try:
            self._show_message(
                title=trans.t("batch_error_title"),
                text=trans.t("batch_error_title"),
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
            open_btn = msg_box.addButton(
                trans.t("action_open_folder"),
                QMessageBox.ButtonRole.ActionRole,
            )
        retry_btn = None
        if offer_retry:
            msg_box.setStandardButtons(QMessageBox.StandardButton.Ok)
            retry_btn = msg_box.addButton(trans.t('batch_retry_failed'), QMessageBox.ButtonRole.ActionRole)
        msg_box.exec()
        if open_btn is not None and not self._window_unavailable() and msg_box.clickedButton() is open_btn:
            from utils.file_manager import select_in_file_manager
            select_in_file_manager(
                reveal_path, parent=self.window, on_finished=lambda _ok: None)
        return retry_btn is not None and msg_box.clickedButton() is retry_btn

    def _cancel_running_batch(self) -> None:
        if self._worker:
            self._worker.cancel()
        if self._progress_dialog:
            self._progress_dialog.mark_cancelling()

    def _close_progress_dialog(self) -> None:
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
        """Request shutdown without blocking the GUI on native processing."""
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
