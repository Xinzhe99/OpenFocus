"""Graceful shutdown, close confirmation, and worker-draining mixin for OpenFocus."""
import atexit
import gc
import sys
import time
import weakref

from PyQt6 import sip
from PyQt6.QtCore import QEvent, QTimer
from PyQt6.QtWidgets import QApplication, QMessageBox, QWidget

from ui.app import OpenFocusApplication
from locales import trans
from ui._main_hooks import (
    ask_choice_box,
    log_suppressed,
    orphan_threads,
    peek_lazy_attr,
    save_window_layout,
)
from utils.logging_setup import get_logger

_CLOSED_WINDOWS: weakref.WeakSet = weakref.WeakSet()
_CLOSED_WINDOW_ATEXIT_REGISTERED = False


def _delete_closed_windows_before_exit() -> None:
    """Destroy closed main windows while QApplication is still alive."""
    if QApplication.instance() is None:
        return
    try:
        from ui.account_job import _ACTIVE_JOBS
        jobs = list(_ACTIVE_JOBS)
        windows = [w for w in list(_CLOSED_WINDOWS) if not sip.isdeleted(w)]
        _CLOSED_WINDOWS.clear()
        if not jobs and not windows:
            return
        for job in jobs:
            if hasattr(job, "stop"):
                job.stop(timeout=2.0)
        for window in windows:
            if not sip.isdeleted(window):
                window.deleteLater()
        QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        gc.collect()
        QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    except RuntimeError:
        pass


def _register_closed_window(window) -> None:
    global _CLOSED_WINDOW_ATEXIT_REGISTERED
    _CLOSED_WINDOWS.add(window)
    if not _CLOSED_WINDOW_ATEXIT_REGISTERED:
        _CLOSED_WINDOW_ATEXIT_REGISTERED = True
        atexit.register(_delete_closed_windows_before_exit)


_ACTIVE_DIALOG_SPECS = (
    ("account", "AccountDialog", ("_cancel",)),
    ("depthmap", "DepthMapDialog", ("_worker", "_export_worker", "_measurement_worker", "_visual_worker")),
    ("compare", "CompareDialog", ("_worker", "_reference_worker", "_source_preview_workers", "_display_workers")),
    ("watermark", "WatermarkDialog", ("_pixel_worker", "_region_worker")),
    ("scalebar", "ScaleBarDialog", ("_pixel_worker", "_region_worker")),
    ("mosaic", "MosaicDialog", ("worker",)),
    ("batch", "BatchProcessingDialog", ("_import_worker", "_adaptive_worker", "_ome_preview_worker")),
    ("raw_develop", "RawDevelopDialog", ("_preview_worker",)),
    ("batch_converter", "BatchConverterDialog", ("worker",)),
    ("retouch", "RetouchDialog", ("_edit_dialog", "_checkpoint_dialog", "_sharpness_worker")),
)
_SHUTDOWN_DIALOG_SPECS = (
    ("scalebar", "ScaleBarDialog", "pix_reg"), ("watermark", "WatermarkDialog", "pix_reg"),
    ("compare", "CompareDialog", "shutdown"), ("watch_folder", "WatchFolderDialog", "shutdown"),
    ("live_preview", "LivePreviewDialog", "shutdown"), ("batch_converter", "BatchConverterDialog", "close"),
    ("mosaic", "MosaicDialog", "mosaic"), ("batch", "BatchProcessingDialog", "reject_visible"),
    ("raw_develop", "RawDevelopDialog", "reject_visible"), ("depthmap", "DepthMapDialog", "reject"),
    ("roi", "ROIRenderOptionsDialog", "cancel_previews"),
)
_ORPHAN_POOL_SPECS = (
    ("dialogs.depthmap", "_ORPHAN_WORKERS", "cancel", True),
    ("dialogs.retouch", "_SHARPNESS_WORKERS", "requestInterruption", True),
    ("dialogs.retouch", "_DEPTH_MAP_WORKERS", "requestInterruption", True),
    ("dialogs.retouch", "_SOURCE_WORKERS", "requestInterruption", True),
    ("dialogs.retouch", "_DETAIL_WORKERS", "requestInterruption", True),
    ("dialogs.roi", "_ROI_PREVIEW_WORKERS", "request_cancel", False),
    ("dialogs._batch_range_worker", "_ORPHAN_RANGE_WORKERS", "stop", False),
)
_WORKER_DICT_ATTRS = ("_source_decode_workers", "_source_preview_workers", "_roi_preview_workers")


def shutdown_worker(worker, timeout_ms: int = 1500) -> None:
    """Ask a QThread to stop, then wait; park at module scope rather than terminate()."""
    if worker is None:
        return
    if callable(interrupt := getattr(worker, "requestInterruption", None)):
        interrupt()
    if callable(cancel := getattr(worker, "cancel", None)):
        try:
            cancel()
        except Exception:
            log_suppressed("worker cancel callback")
    elif hasattr(worker, "is_cancelled"):
        worker.is_cancelled = True
    if worker.isRunning():
        worker.quit()
        if not worker.wait(timeout_ms):
            orphan_threads().append(worker)


class WindowShutdownMixin:
    """Close-confirmation, worker-draining, and shutdown teardown methods for OpenFocus."""

    def _opened_dialogs(self, module_name, class_name):
        dialog_type = getattr(sys.modules.get(f"dialogs.{module_name}"), class_name, None)
        return self.findChildren(dialog_type) if dialog_type is not None else ()

    @staticmethod
    def _retiring_dialog_workers():
        for module_name, field in (("batch", "_TRACKED_IMPORT_WORKERS"),
                                   ("raw_develop", "_ORPHAN_PREVIEW_WORKERS"),
                                   ("live_preview", "_ORPHAN_PREVIEW_WORKERS")):
            yield from getattr(sys.modules.get(f"dialogs.{module_name}"), field, ())

    def _has_work_in_flight(self) -> bool:
        """Whether anything is running, including decoding that only feeds the screen."""
        return self._has_unfinished_job() or self._has_display_work()

    def _has_display_work(self) -> bool:
        """Previews and thumbnails. The decoder of the shown photo stays alive
        while idle, so this is usually true when a stack is open."""
        workers = [w for name in _WORKER_DICT_ATTRS for w in getattr(self, name, {}).values()]
        om = peek_lazy_attr(self, "output_manager", "_output_manager_instance")
        workers += [getattr(owner, attr, None) for owner, attr in (
            (self, "_aligned_preview_worker"), (om, "_stack_thumbnail_worker"), (om, "_registration_preview_worker"))]
        return any(w is not None and w.isRunning() for w in workers)

    def _has_unfinished_job(self) -> bool:
        """Check for work whose result the user would lose by quitting."""
        running = [getattr(self, "_standalone_retouch_load_dialog", None) is not None]
        if (rm := peek_lazy_attr(self, "render_manager", "_render_manager_instance")) is not None:
            running.append(bool(
                any(getattr(rm, a, None) for a in (
                    "_pending_storage", "_render_pending", "_render_after_load", "_compare_queue",
                    "_compare_chain_timer", "context_worker", "_retiring_context_workers"))
                or (getattr(rm, "worker", None) and rm.worker.isRunning())))
        if (rq := peek_lazy_attr(self, "render_queue", "_render_queue_instance")) is not None:
            running.append(bool(rq.is_running() or rq.pending_count() > 0))
        if (bm := peek_lazy_attr(self, "batch_manager", "_batch_manager_instance")) is not None and getattr(bm, "_thread", None):
            running.append(bm._thread.isRunning())
        if (em := peek_lazy_attr(self, "export_manager", "_export_manager_instance")) is not None:
            running.extend(w.isRunning() for w in em.active_workers())
        om, sm = peek_lazy_attr(self, "output_manager", "_output_manager_instance"), getattr(self, "source_manager", None)
        if sm is not None:
            running.extend(w.isRunning() for w in getattr(sm, "_retiring_review_workers", ()))
        if (gallery := peek_lazy_attr(self, "gallery_controller", "_gallery_controller")) is not None:
            running.append(gallery.publication_in_progress)
        running.extend(w.isRunning() for w in getattr(sys.modules.get("ui.sensor_cleanup"), "_INSPECTIONS", ()))
        for owner, attr in ((self, "roi_alignment_worker"), (om, "linear_dng_worker"),
                            (sm, "_load_worker"), (sm, "_review_worker")):
            if (w := getattr(owner, attr, None)) is not None:
                running.append(w.isRunning())
        for module, name, fields in _ACTIVE_DIALOG_SPECS:
            for dialog in self._opened_dialogs(module, name):
                running.append(dialog.isVisible() and any(getattr(dialog, f, None) for f in fields))
        running.extend(d.engine.has_running_workers for d in self._opened_dialogs("watch_folder", "WatchFolderDialog"))
        running.extend(w.isRunning() for w in self._retiring_dialog_workers())
        running.extend(d.loading_overlay.isVisible() for d in self._opened_dialogs("live_preview", "LivePreviewDialog"))
        running.extend(w.isRunning() for w in getattr(sys.modules.get("dialogs.depthmap"), "_ORPHAN_WORKERS", ()))
        return any(running)

    def _close_protection_state(self):
        return (getattr(self, "source_revision", 0), getattr(self, "_project_edit_revision", 0),
                getattr(self, "_project_dirty", False),
                frozenset(record.output_id for record in self.output_manager.protected_records()))

    def _confirm_workspace_close(self, *, confirm_running):
        self._close_confirmation_active = True
        try:
            while True:
                initial = self._close_protection_state()
                if not self.output_manager.confirm_unexported_on_exit():
                    return None
                if self._close_protection_state() != initial:
                    continue
                if not self._confirm_discard_project_changes("msg_discard_unsaved_project_quit"):
                    return None
                if self._close_protection_state() != initial:
                    continue
                if confirm_running and self._has_unfinished_job():
                    clicked, (quit_btn, _keep_btn) = ask_choice_box(
                        self, trans.t("quit_title"), trans.t("msg_quit_during_render"),
                        ((trans.t("btn_quit_anyway"), QMessageBox.ButtonRole.AcceptRole),
                         (trans.t("btn_dont_quit"), QMessageBox.ButtonRole.RejectRole)),
                        default_idx=1,
                    )
                    if clicked is not quit_btn:
                        return None
                    confirm_running = False
                if self._close_protection_state() == initial:
                    return initial
        finally:
            self._close_confirmation_active = False

    def _freeze_for_shutdown(self, approved_state):
        windows = [w for w in self.findChildren(QWidget) if w.isWindow() and w.isVisible() and w.isEnabled()]
        self._close_frozen_windows = (self, *windows)
        self._close_approved_state = approved_state
        for widget in self._close_frozen_windows:
            widget.setEnabled(False)
        self._show_status_message(trans.t("msg_quit_stopping"), 0)

    @staticmethod
    def _flush_pending_feature_telemetry() -> None:
        from utils.feature_telemetry import get_feature_telemetry, is_feature_telemetry_enabled
        if is_feature_telemetry_enabled() and (telemetry := get_feature_telemetry()).has_pending():
            telemetry.flush_async()

    def _cancel_shutdown_activities(self, *, frozen_windows) -> bool:
        """Ask active dialogs, controllers, and background workers to stop; return True if still draining."""
        opened_dialogs = self._opened_dialogs
        account_dialog = sys.modules.get("dialogs.account")
        busy = account_dialog is not None and account_dialog.cancel_account_jobs(self)
        if (gallery := peek_lazy_attr(self, "gallery_controller", "_gallery_controller")) is not None:
            busy = gallery.publication_in_progress or busy
        if (sc := sys.modules.get("ui.sensor_cleanup")) is not None:
            busy = sc.cancel_sensor_inspections(self) or busy
        for mod, cls, mode in _SHUTDOWN_DIALOG_SPECS:
            for dialog in opened_dialogs(mod, cls):
                if mode == "pix_reg":
                    if dialog._pixel_worker is not None or dialog._region_worker is not None:
                        busy = dialog.shutdown_running() or busy
                elif mode == "shutdown":
                    busy = dialog.shutdown_running() or busy
                elif mode == "close":
                    if not dialog.close():
                        busy = True
                elif mode == "mosaic":
                    if dialog.worker is not None:
                        dialog.reject()
                        busy = True
                elif mode == "reject_visible":
                    if dialog.isVisible():
                        dialog.reject()
                elif mode == "reject":
                    dialog.reject()
                elif mode == "cancel_previews":
                    dialog._cancel_previews()
        busy = busy or any(w.isRunning() for w in self._retiring_dialog_workers())
        for dialog in opened_dialogs("retouch", "RetouchDialog"):
            dialog_busy = dialog._applying
            for name in ("_edit_dialog", "_checkpoint_dialog"):
                if (op := getattr(dialog, name, None)) is not None:
                    op.reject()
                    dialog_busy = True
            for name in ("_sharpness_worker", "_depth_map_worker", "_source_worker", "_sharp_worker",
                         "_detail_worker", "_gain_worker"):
                if (w := getattr(dialog, name, None)) is not None and w.isRunning():
                    w.requestInterruption()
                    dialog_busy = True
            busy = busy or dialog_busy
        for mod_name, field, method, only_running in _ORPHAN_POOL_SPECS:
            for worker in tuple(getattr(sys.modules.get(mod_name), field, ())):
                if only_running:
                    if worker.isRunning():
                        getattr(worker, method)()
                        busy = True
                else:
                    getattr(worker, method)()
                    busy = worker.isRunning() or busy
        if (loader := getattr(self, "_standalone_retouch_load_dialog", None)) is not None:
            loader.reject()
            busy = True
        render_manager = peek_lazy_attr(self, "render_manager", "_render_manager_instance")
        if (rw := getattr(render_manager, "worker", None)) is not None and rw.isRunning():
            rw.cancel()
            busy = True
        batch_manager = peek_lazy_attr(self, "batch_manager", "_batch_manager_instance")
        if (bt := getattr(batch_manager, "_thread", None)) is not None and bt.isRunning():
            batch_manager._teardown_worker()
            busy = True
        if (cw := getattr(render_manager, "context_worker", None)) is not None:
            if cw.isRunning():
                cw.cancel()
                busy = True
            else:
                render_manager.context_worker = None
        for worker in tuple(getattr(render_manager, "_retiring_context_workers", ())):
            if worker.isRunning():
                worker.cancel()
                busy = True
        self._source_display_key = None
        for name in _WORKER_DICT_ATTRS:
            for worker in tuple(getattr(self, name, {}).values()):
                if name == "_roi_preview_workers":
                    worker.next_request = None
                worker.request_cancel()
                busy = worker.isRunning() or busy
        output_manager = peek_lazy_attr(self, "output_manager", "_output_manager_instance")
        for cancel_attr in ("cancel_stack_thumbnails", "cancel_registration_preview"):
            if callable(fn := getattr(output_manager, cancel_attr, None)):
                busy = fn() or busy
        if (wipe := getattr(self, "wipe_widget", None)) is not None:
            busy = wipe.cancel_regions() or busy
        if not frozen_windows:
            self._cancel_aligned_preview_worker()
        source_manager = getattr(self, "source_manager", None)
        if (load_worker := getattr(source_manager, "_load_worker", None)) is not None:
            load_worker.request_cancel()
            busy = load_worker.isRunning() or busy
        for worker in (getattr(self, "roi_alignment_worker", None), getattr(self, "_aligned_preview_worker", None),
                       getattr(output_manager, "linear_dng_worker", None), getattr(self, "_update_download_worker", None),
                       getattr(source_manager, "_review_worker", None),
                       *getattr(source_manager, "_retiring_review_workers", ())):
            if worker is not None and worker.isRunning():
                worker.cancel()
                busy = True
        export_manager = peek_lazy_attr(self, "export_manager", "_export_manager_instance")
        if export_manager is not None and any(w.isRunning() for w in export_manager.active_workers()):
            export_manager.cancel_active_exports()
            busy = True
        if (queue_store := getattr(self, "_render_queue_store", None)) is not None:
            busy = queue_store.flush() or busy
        return busy

    def closeEvent(self, event):
        """Drain workers before committing session shutdown."""
        if getattr(self, "_shutdown_complete", False):
            super().closeEvent(event)
            return
        if getattr(self, "_close_confirmation_active", False):
            event.ignore()
            return
        frozen_windows = getattr(self, "_close_frozen_windows", ())
        force_quit = bool(getattr(self, "_force_quit", False) or getattr(self, "_restart_for_update", False))
        approved_state = getattr(self, "_close_approved_state", None)
        if not frozen_windows and not force_quit:
            if (approved_state := self._confirm_workspace_close(confirm_running=True)) is None:
                self._shutdown_deadline = None
                event.ignore()
                return
        self._shutting_down = True

        opened_dialogs = self._opened_dialogs
        render_queue = peek_lazy_attr(self, "render_queue", "_render_queue_instance")
        queue_store = getattr(self, "_render_queue_store", None)
        render_manager = peek_lazy_attr(self, "render_manager", "_render_manager_instance")
        if not frozen_windows:
            self._close_resume_queue = render_queue is not None and not render_queue.is_paused()
            if render_queue is not None:
                render_queue.pause()
            if queue_store is not None:
                queue_store.retry_save()
            if render_manager is not None:
                render_manager.cancel_pending_start()

        timer = getattr(self, "_shutdown_timer", None)
        if self._cancel_shutdown_activities(frozen_windows=frozen_windows):
            now = time.monotonic()
            deadline = getattr(self, "_shutdown_deadline", None)
            if deadline is None:
                deadline = self._shutdown_deadline = now + 10.0
            if now < deadline:
                if not frozen_windows:
                    self._freeze_for_shutdown(approved_state)
                if timer is None:
                    timer = self._shutdown_timer = QTimer(self)
                    timer.setSingleShot(True)
                    timer.timeout.connect(self.close)
                timer.start(50)
                event.ignore()
                return
            get_logger(__name__).warning(
                "Shutdown worker drain exceeded %.1fs; continuing teardown", now - (deadline - 10.0))
        self._shutdown_deadline = None
        if timer is not None:
            timer.stop()
        if frozen_windows:
            self._close_frozen_windows, self._close_approved_state = (), None
            for widget in frozen_windows:
                if not sip.isdeleted(widget):
                    widget.setEnabled(True)
            self.statusBar().clearMessage()
            if not force_quit and self._close_protection_state() != approved_state:
                self._shutting_down = False
                if (approved_state := self._confirm_workspace_close(confirm_running=False)) is None:
                    if self._close_resume_queue:
                        render_queue.resume()
                    self._shutdown_deadline = None
                    event.ignore()
                    return
                self._shutting_down = True
                self._shutdown_deadline = None
                self._freeze_for_shutdown(approved_state)
                timer.start(0)
                event.ignore()
                return

        if queue_store is not None and queue_store.has_unsaved_changes:
            self._close_confirmation_active = True
            try:
                clicked, (quit_btn, _keep_btn) = ask_choice_box(
                    self, trans.t("render_queue_title"), trans.t("render_queue_save_error"),
                    ((trans.t("btn_quit_anyway"), QMessageBox.ButtonRole.DestructiveRole),
                     (trans.t("btn_dont_quit"), QMessageBox.ButtonRole.RejectRole)),
                    icon=QMessageBox.Icon.Warning, default_idx=1,
                )
            finally:
                self._close_confirmation_active = False
            if clicked is not quit_btn:
                self._shutting_down = False
                self._shutdown_deadline = None
                if self._close_resume_queue:
                    render_queue.resume()
                event.ignore()
                return
        if queue_store is not None:
            queue_store.closed = True
        if render_manager is not None:
            render_manager._closing = True
        self.hide()  # Vanish from screen at once; teardown below runs hidden.
        for dialog in opened_dialogs("retouch", "RetouchDialog"):
            dialog._allow_close = True
            dialog.close()
        for mod, cls in (("scalebar", "ScaleBarDialog"), ("watermark", "WatermarkDialog")):
            for dialog in opened_dialogs(mod, cls):
                dialog.reject()
        if (render_process := sys.modules.get("core.render_process")) is not None:
            render_process.shutdown_persistent_worker(background=True)
        queue_dialog = getattr(self, "_render_queue_dialog", None)
        if queue_dialog is not None and not sip.isdeleted(queue_dialog):
            queue_dialog.close()
        if (tour := getattr(self, "_onboarding_tour", None)) is not None:
            tour.stop()
        for dialog in opened_dialogs("welcome", "WelcomeDialog"):
            if dialog.isVisible():
                dialog.reject()
        if (activity := getattr(self, "_activity_logger", None)) is not None:
            activity.stop()
            self._activity_logger = None

        from time import perf_counter
        from utils.logging_setup import log_action
        shutdown_started = perf_counter()
        log_action("shutdown.started", restart=bool(getattr(self, "_restart_for_update", False)))
        for timer_attr in ("_gallery_start_timer", "_feature_telemetry_timer"):
            if (t := getattr(self, timer_attr, None)) is not None:
                t.stop()
        if (gallery := peek_lazy_attr(self, "gallery_controller", "_gallery_controller")) is not None:
            gallery.shutdown()
        self.usage_analytics.shutdown(telemetry_timeout=0.0)

        try:
            save_window_layout(self)
            self.persist_settings()
        except Exception:
            get_logger(__name__).exception("Unable to persist settings during shutdown")

        from utils import recovery
        if getattr(self, "raw_images", None) and getattr(self, "restore_last_stack", False):
            recovery.write_snapshot(self)
        for attr in ("roi_alignment_worker", "_aligned_preview_worker"):
            if getattr(self, attr, None) is not None:
                shutdown_worker(getattr(self, attr))
                setattr(self, attr, None)
        if hasattr(self, "source_manager"):
            shutdown_worker(getattr(self.source_manager, "_load_worker", None))
            shutdown_worker(getattr(self.source_manager, "_review_worker", None))
            for worker in tuple(getattr(self.source_manager, "_retiring_review_workers", ())):
                shutdown_worker(worker)
            self.source_manager._load_worker = None
        if (account_job := getattr(self, "_account_load_job", None)) is not None:
            if hasattr(account_job, "stop"):
                account_job.stop(timeout=2.0)
            self._account_load_job = None
        if (manager := peek_lazy_attr(self, "update_manager", "_update_manager_instance")) is not None:
            manager.shutdown()
        if (rm := peek_lazy_attr(self, "render_manager", "_render_manager_instance")) is not None:
            getattr(rm, "dismiss_live_preview", lambda: None)()
            rm.worker = None
        batch_manager = peek_lazy_attr(self, "batch_manager", "_batch_manager_instance")
        if batch_manager is not None and batch_manager._thread is not None:
            batch_manager._teardown_worker()
        if hasattr(self, "status_timer") and self.status_timer.isActive():
            self.status_timer.stop()
        if hasattr(self, "output_list") and hasattr(self.output_list, "cleanup_temp_files"):
            self.output_list.cleanup_temp_files()
        recovery.mark_clean_exit()
        self._shutdown_deadline = None
        self._shutdown_complete = True
        app = QApplication.instance()
        had_tray = isinstance(app, OpenFocusApplication) and app.close_tray_icon()
        log_action("shutdown.completed", elapsed_ms=round((perf_counter() - shutdown_started) * 1000, 3))
        from utils.app_paths import user_data_dir
        if (user_data_dir() / "reports" / "reports.json").exists():
            try:
                from ui.shutdown_reports import start_shutdown_reports
                start_shutdown_reports(self)
            except Exception:
                get_logger(__name__).exception("Could not start error reporting")
        for dialog in opened_dialogs("account", "AccountDialog"):
            dialog.reject()
        if getattr(self, "_context_help_manager", None) is not None:
            self._context_help_manager.uninstall()
        super().closeEvent(event)
        _register_closed_window(self)
        if had_tray and not self.isVisible() and app.quitOnLastWindowClosed():
            QTimer.singleShot(0, app.quit)
