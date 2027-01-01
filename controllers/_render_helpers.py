"""Pure helpers, constants, and lightweight Qt signals for RenderManager."""
import sys
from time import monotonic

from PyQt6.QtCore import QObject, QThread, Qt, pyqtSignal, pyqtSlot
from PyQt6.QtWidgets import QApplication, QMessageBox, QWidget

from controllers._manager_common import record_feature
from core.algorithms import ALIGN_CROP_ALIGNMENT, default_base_frame
from locales import trans
from ui.ui_utils import show_message_box
from utils.logging_setup import get_logger
from utils.sound_notify import play_completion_sound

logger = get_logger(__name__)

_STORAGE_UNSET = object()
_ECC_SCALE_RECOVERY = "ecc-scale-recovery"
_RENDER_STAGE_KEYS = {
    "waiting": "render_stage_waiting", "prepare": "render_stage_prepare", "align": "render_stage_align",
    "fuse": "render_stage_fuse", "mask": "fusion_mask_applying",
    "finalize": "render_stage_finalize", "publish": "render_stage_publish",
}
_ALIGNMENT_REASON_KEYS = {
    "low detector quality": "alignment_reason_low_quality",
    "motion outside limits": "alignment_reason_outside_limits",
    "horizontal shift outside limits": "alignment_reason_shift_x_limit",
    "vertical shift outside limits": "alignment_reason_shift_y_limit",
    "rotation outside limits": "alignment_reason_rotation_limit",
    "scale change outside limits": "alignment_reason_scale_limit",
    "reference alignment fell back": "alignment_reason_reference_fallback",
    "insufficient features": "alignment_reason_insufficient_features",
    "insufficient matches": "alignment_reason_insufficient_matches",
    "homography estimation failed": "alignment_reason_homography_failed",
    "ECC failed to converge": "alignment_reason_ecc_failed",
}


def _rm_attr(name: str, default=None):
    """Resolve monkeypatchable symbols through controllers.render_manager when loaded."""
    mod = sys.modules.get("controllers.render_manager")
    return getattr(mod, name, default) if mod is not None else default


def _lazy(module, name):
    """Resolve a deferred render dependency at call time; keeps GUI startup light."""
    return getattr(__import__(module, fromlist=[name]), name)


def _base_frame(method, enabled):
    return default_base_frame(method, enabled)


def _brightness_option(window, option: str, method: str) -> bool:
    getter = getattr(window, "brightness_option_for", None)
    return bool(getter(option, method)) if callable(getter) else bool(getattr(window, option, False))


def _alignment_detail(entries, names, indices, *, status="failed"):
    for entry in entries:
        index = entry.get("frame_index")
        if entry.get("status") != status or not isinstance(index, int) or not 0 <= index < len(names):
            continue
        number = indices[index] + 1 if index < len(indices) else index + 1
        desc = trans.t("alignment_report_frame").format(
            number=number, name=names[index], method=entry.get("method", ""), status=trans.t(f"alignment_report_{status}"),
        )
        reason = entry.get("reason")
        if reason:
            desc += f"\n{trans.t('alignment_detail_reason')}: {trans.t(_ALIGNMENT_REASON_KEYS[reason]) if reason in _ALIGNMENT_REASON_KEYS else reason}"
        return desc
    return ""


def _raw_develop_key(frames, develop=None):
    """What identifies the development of a stack's RAW photos: the given settings, else the saved ones."""
    if develop is None:
        def developed(frame):
            while isinstance(frame, _lazy("core.source_frames", "ProcessedFrame")):
                frame = frame.source
            return bool(getattr(frame, "_raw_kind", ""))

        if not any(map(developed, frames)):
            return None
        develop = _lazy("core.raw_develop", "load_raw_develop_settings")().to_dict()
    # Only the way to open a file that LibRaw cannot read; choosing another converter keeps the alignment.
    return tuple(sorted((name, value) for name, value in develop.items() if name != "external_dng_converter_path"))


def _with_queued_develop(frame, develop):
    from dataclasses import replace

    if isinstance(frame, _lazy("core.source_frames", "SourceFrame")) and frame._raw_kind:
        return replace(frame, _raw_develop_override=develop)
    if isinstance(frame, _lazy("core.source_frames", "ProcessedFrame")):
        source = _with_queued_develop(frame.source, develop)
        if source is not frame.source:
            return replace(frame, source=source)
    return frame


def _set_window_registration_state(window, images, included=(), frame_ids=(), filenames=()) -> None:
    window.registration_results = images
    window.registered_source_indices = list(included)
    window.registration_frame_ids = list(frame_ids)
    window.registration_filenames = list(filenames)


def _clear_output_selection(window) -> None:
    try:
        window.output_list.clearSelection()
        window.output_list.setCurrentRow(-1)
    except Exception:
        logger.debug("output list selection clear failed", exc_info=True)


class _StorageProbe(QObject):
    completed = pyqtSignal(object)

    def __init__(self, parent, on_complete):
        super().__init__(parent)
        self._on_complete = on_complete
        self.completed.connect(self._deliver, Qt.ConnectionType.QueuedConnection)

    @pyqtSlot(object)
    def _deliver(self, result):
        # Qt drops queued delivery to this slot if the window destroys the probe.
        self.deleteLater()
        self._on_complete(result)

    def start(self, estimate):
        import threading

        def run():
            from core.frame_storage import assess_scratch, scratch_directory

            try:
                with scratch_directory(separate=True, explicit_directory=None):
                    result = assess_scratch(*estimate)
            except Exception as exc:
                logger.info("storage preflight unavailable", exc_info=True)
                result = {"status": "unknown", "directory": None, "explicit": False, "reason": str(exc)}
            try:
                self.completed.emit(result)
            except RuntimeError:
                pass

        threading.Thread(target=run, name="openfocus-storage-preflight", daemon=True).start()


class _StorageCancellation:
    def __init__(self, manager, request):
        self.manager, self.request = manager, request

    def cancel(self):
        self.manager.cancel_storage_preflight(self.request)


class RenderSignals(QObject):
    """Lightweight render lifecycle notifications for UI observers."""

    render_started = pyqtSignal()
    render_finished = pyqtSignal(bool)


class _AlignCropWorker(QThread):
    progress_signal = pyqtSignal(int, int)
    finished_signal = pyqtSignal(list, float)
    error_signal = pyqtSignal(str)

    def __init__(self, frames, parent=None, *, exposure_match=False, exposure_match_rgb=False,
                 exposure_reference_index=None):
        super().__init__(parent)
        self._frames = list(frames)
        self._exposure_match = bool(exposure_match)
        self._exposure_match_rgb = bool(exposure_match_rgb)
        self._exposure_reference_index = exposure_reference_index
        self.is_cancelled = False

    def cancel(self) -> None:
        self.is_cancelled = True

    def run(self) -> None:
        from core import frame_storage, resource_policy
        from core.registration import RegistrationCancelled
        from core.stack_align_crop import align_and_crop_stack

        started = monotonic()
        try:
            with resource_policy.heavy_job(lambda: self.is_cancelled), frame_storage.scratch_directory():
                aligned = align_and_crop_stack(
                    self._frames,
                    defer_warps=True,
                    should_cancel=lambda: self.is_cancelled,
                    progress_callback=self.progress_signal.emit,
                )
                if self._exposure_match:
                    from core.source_frames import match_align_only_exposure

                    aligned = match_align_only_exposure(
                        aligned, lambda: self.is_cancelled, exposure_match=True,
                        exposure_match_rgb=self._exposure_match_rgb,
                        exposure_reference_index=self._exposure_reference_index)
            if self.is_cancelled:
                self.error_signal.emit("CANCELLED: render cancelled")
                return
            self.finished_signal.emit(aligned, monotonic() - started)
        except (RegistrationCancelled, InterruptedError):
            self.error_signal.emit("CANCELLED: render cancelled")
        except Exception as exc:
            self.error_signal.emit(str(exc))


def run_crop_only_render(manager, stack_images, stack_filenames, included_idx, restored, queue_item, interactive) -> None:
    """Center-crop a stack to the smallest shared dimensions synchronously."""
    window = manager.window
    if not stack_images:
        manager._abort_start(
            "no_frames", warn_title=trans.t("action_center_crop_stack"),
            warn_text=trans.t("center_crop_stack_empty"), interactive=interactive,
        )
        return
    manager.dismiss_live_preview()
    from utils.feature_telemetry import is_feature_telemetry_enabled, profile_stack_inputs

    crop_started = monotonic() if is_feature_telemetry_enabled() else None
    stack = (stack_images, stack_filenames, included_idx)
    try:
        record = window.output_manager.center_crop_stack(stack, restored=restored) if restored is not None else window.output_manager.center_crop_stack(stack)
        if record is None:
            record_feature("crop_only", "failed")
            manager._start_status = "error"
            return
    except InterruptedError:
        record_feature("crop_only", "cancelled")
        manager.last_state = manager._start_status = "cancelled"
        return
    except Exception as exc:
        record_feature("crop_only", "failed", error_code=exc)
        raise
    if crop_started is not None and is_feature_telemetry_enabled():
        crop_paths = restored.paths if restored is not None else tuple(
            window.image_source_paths[i] for i in included_idx if 0 <= i < len(getattr(window, "image_source_paths", ()) or ())
        )
        record_feature("crop_only", "success", started_at=crop_started, **profile_stack_inputs(frames=stack_images, paths=crop_paths))
    manager.last_state, manager.last_error = "done", None
    manager.last_result = {"method": "none", "device": "CPU", "preview": False, "registration_performed": False, "frame_count": len(stack_images), "shape": list(record.aligned_shape)}
    manager.last_storage_assessment = manager.performance_report = manager._control_progress = None
    if queue_item is not None:
        manager._notify_queue("notify_job_completed", queue_item.job_id, result_name=record.label, result_output_id=record.output_id)


def run_align_crop_render(manager, stack_images, stack_filenames, included_idx, restored, queue_item, interactive) -> None:
    """Align (including mixed sizes) and crop a stack into a uniform-size output stack."""
    window = manager.window
    if not stack_images:
        manager._abort_start(
            "no_frames", warn_title=trans.t("action_align_crop_stack"),
            warn_text=trans.t("center_crop_stack_empty"), interactive=interactive,
        )
        return
    manager.dismiss_live_preview()
    from utils.feature_telemetry import is_feature_telemetry_enabled, profile_stack_inputs

    started_at = monotonic() if is_feature_telemetry_enabled() else None
    stack = (stack_images, stack_filenames, included_idx)
    options = dict(queue_item.options or {}) if queue_item is not None else {}
    if queue_item is not None:
        exposure_match = bool(options.get("exposure_match", True))
        exposure_match_rgb = bool(options.get("exposure_match_rgb", False))
        reference_row = options.get("exposure_reference_index")
    else:
        method = window.current_fusion_method() if callable(getattr(window, "current_fusion_method", None)) else "none"
        exposure_match = _brightness_option(window, "exposure_match", method)
        exposure_match_rgb = bool(getattr(window, "exposure_match_rgb", False))
        reference_row = getattr(window, "exposure_reference_index", None)
    reference_index = included_idx.index(reference_row) if reference_row in included_idx else None
    crop_paths = (
        restored.paths if restored is not None
        else tuple(window.image_source_paths[i] for i in included_idx if 0 <= i < len(getattr(window, "image_source_paths", ()) or ()))
    )

    def _emit_telemetry(outcome: str, error_code=None) -> None:
        if started_at is not None and is_feature_telemetry_enabled():
            extra = profile_stack_inputs(frames=stack_images, paths=crop_paths) if outcome == "success" else {}
            record_feature(
                "align", outcome, align_method="openfocus",
                started_at=started_at if outcome == "success" else None,
                error_code=error_code, **extra,
            )

    def _publish(aligned_frames) -> bool:
        record = window.output_manager.center_crop_stack(
            stack, restored=restored, aligned_frames=aligned_frames, alignment_code=ALIGN_CROP_ALIGNMENT,
        )
        if record is None:
            _emit_telemetry("failed")
            manager.last_state, manager._start_status = "error", "error"
            return False
        _emit_telemetry("success")
        manager.last_state, manager.last_error = "done", None
        manager.last_result = {
            "method": "none", "device": "CPU", "preview": False,
            "registration_performed": True, "frame_count": len(aligned_frames),
            "shape": list(record.aligned_shape),
        }
        manager.last_storage_assessment = manager.performance_report = manager._control_progress = None
        if queue_item is not None:
            manager._notify_queue("notify_job_completed", queue_item.job_id, result_name=record.label, result_output_id=record.output_id)
        return True

    if len(stack_images) == 1:
        from core.stack_align_crop import align_and_crop_stack

        try:
            aligned = align_and_crop_stack(stack_images, defer_warps=True)
        except Exception as exc:
            _emit_telemetry("failed", error_code=exc)
            manager.last_state, manager.last_error, manager.last_result = "error", str(exc), None
            if queue_item is not None:
                manager._notify_queue("notify_job_failed", queue_item.job_id, str(exc))
            elif interactive:
                show_message_box(window, trans.t("msg_error"), trans.t("msg_proc_error"), str(exc), QMessageBox.Icon.Critical)
            return
        _publish(aligned)
        return

    source_ref = window.raw_images
    source_revision = getattr(window, "source_revision", 0)
    independent = restored is not None
    manager._active_queue_job = queue_item
    manager._render_interactive = interactive
    manager._render_context = None
    manager.last_storage_assessment = manager.performance_report = manager._control_progress = None
    if getattr(window, "btn_render", None) is not None:
        window.btn_render.setEnabled(True)
        window.btn_render.setText(trans.t("btn_cancel_render"))
    manager._set_compare_button("disabled")
    if queue_item is None:
        for name in ("fusion_parameter_panel", "registration_parameter_panel", "combo_fusion", "combo_align", "btn_reset"):
            if (widget := getattr(window, name, None)) is not None:
                widget.setEnabled(False)
        manager._set_render_settings_enabled(False)

    worker = _AlignCropWorker(
        stack_images, window if isinstance(window, QObject) else None,
        exposure_match=exposure_match, exposure_match_rgb=exposure_match_rgb,
        exposure_reference_index=reference_index)
    manager.worker = worker

    def _on_error(error_message: str) -> None:
        if worker is not manager.worker:
            return
        cancelled = worker.is_cancelled or error_message.startswith("CANCELLED")
        active_job, manager._active_queue_job = manager._active_queue_job, None
        manager._dispose_worker()
        manager._restore_ui_controls()
        manager._control_progress = None
        manager._hide_progress_bar(produced_output=False)
        if cancelled:
            _emit_telemetry("cancelled")
            manager.last_state, manager.last_result, manager.last_error = "cancelled", None, None
            window.statusBar().showMessage(trans.t("msg_render_cancelled"), 4000)
            if active_job is not None:
                manager._notify_queue("notify_job_cancelled", active_job.job_id)
            else:
                manager._notify_queue_idle()
            return
        _emit_telemetry("failed", error_code=error_message)
        manager.last_state, manager.last_error, manager.last_result = "error", str(error_message), None
        if active_job is not None:
            window.statusBar().showMessage(f"{trans.t('msg_error')}: {error_message}", 8000)
            manager._notify_queue("notify_job_failed", active_job.job_id, str(error_message))
            return
        if interactive:
            show_message_box(window, trans.t("msg_error"), trans.t("msg_proc_error"), str(error_message), QMessageBox.Icon.Critical)
        manager._notify_queue_idle()

    def _on_finished(aligned_frames: list, elapsed: float) -> None:
        if worker is not manager.worker:
            return
        if worker.is_cancelled:
            _on_error("CANCELLED: render cancelled")
            return
        if not independent and (window.raw_images is not source_ref or getattr(window, "source_revision", 0) != source_revision):
            active_job, manager._active_queue_job = manager._active_queue_job, None
            manager._dispose_worker()
            manager._restore_ui_controls()
            manager._control_progress = None
            manager._hide_progress_bar(produced_output=False)
            manager.last_state, manager.last_error, manager.last_result = "discarded", trans.t("msg_render_stack_changed"), None
            window.statusBar().showMessage(manager.last_error, 8000)
            if active_job is not None:
                manager._notify_queue("notify_job_cancelled", active_job.job_id)
            else:
                manager._notify_queue_idle()
            return
        active_job, manager._active_queue_job = manager._active_queue_job, None
        manager._dispose_worker()
        ok = _publish(aligned_frames)
        manager._restore_ui_controls()
        manager._hide_progress_bar(produced_output=ok)
        if ok:
            window.statusBar().showMessage(trans.t("info_total_time").format(elapsed), 8000)
            if interactive:
                if isinstance(window, QWidget):
                    QApplication.alert(window)
                play_completion_sound(bool(getattr(window, "render_complete_sound", True)))
        if active_job is None:
            manager._notify_queue_idle()

    worker.progress_signal.connect(manager.on_render_progress)
    worker.finished_signal.connect(_on_finished)
    worker.error_signal.connect(_on_error)
    manager.on_render_stage("align")
    worker.start()
