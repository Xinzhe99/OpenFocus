from collections import deque
from copy import deepcopy
import logging
from math import ceil
import os
from time import monotonic
from typing import Any, List, Optional

from PyQt6 import sip
from PyQt6.QtCore import QObject, QRectF, QTimer
from PyQt6.QtWidgets import QApplication, QDialog, QLabel, QMessageBox, QProgressBar, QWidget

from constants import RESOURCE_PREFERENCE_DEFAULT
from controllers._manager_common import exec_message_box, record_feature, refresh_wipe, retire_qthread
from controllers._render_helpers import (
    RenderSignals as RenderSignals,
    _ALIGNMENT_REASON_KEYS as _ALIGNMENT_REASON_KEYS,
    _ECC_SCALE_RECOVERY as _ECC_SCALE_RECOVERY,
    _RENDER_STAGE_KEYS as _RENDER_STAGE_KEYS,
    _STORAGE_UNSET as _STORAGE_UNSET,
    _StorageCancellation as _StorageCancellation,
    _StorageProbe as _StorageProbe,
    _alignment_detail as _alignment_detail,
    _base_frame as _base_frame,
    _brightness_option as _brightness_option,
    _clear_output_selection as _clear_output_selection,
    _lazy as _lazy,
    _set_window_registration_state as _set_window_registration_state,
    _with_queued_develop as _with_queued_develop,
)
from core.algorithms import CROP_ONLY_ALIGNMENT, alignment_steps, fusion_algorithms, get_fusion, get_registration
from core.display_profiles import display_profile_for
from core.experimental import alignment_is_locked
from locales import trans
from utils import recovery, show_message_box, show_warning_box
from utils.image_utils import cv2_to_pixmap, srgb_icc_profile
from utils.logging_setup import get_logger, log_action
from utils.output_sharpen import DEFAULT_SHARPEN_STRENGTH
from utils.sound_notify import play_completion_sound

logger = get_logger(__name__)


def __getattr__(name):
    """Keep render dependencies importable without loading them at GUI startup."""
    if name == "RenderProcessWorker":
        from core.render_process import RenderProcessWorker as dependency
    elif name == "ROIRenderOptionsDialog":
        from dialogs import ROIRenderOptionsDialog as dependency
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = dependency
    return dependency


def is_ai_fusion_available():
    """AI-fusion availability gate resolved at call time so module import stays light."""
    return _lazy("core.multi_focus_fusion", "is_ai_fusion_available")()


class RenderManager:
    """Encapsulates render pipeline orchestration for the main window."""

    _RENDER_SETTING_NAMES = (
        "chk_exposure_match", "chk_base_correct", "chk_exposure_match_rgb",
        "chk_auto_defect_repair", "chk_reverse_order", "chk_sharpen_output", "btn_render_settings",
    )

    @classmethod
    def algo_display_name(cls, code: str) -> str:
        return trans.t("radio_no_fusion" if code == "none" else get_fusion(code).label_key)

    def __init__(self, window: Any):
        self.window = window
        self.signals = RenderSignals()
        self._render_active = self._compare_mode = self._compare_cancelling = False
        self._substack_mode = self._substack_cancelling = self._preview_mode = False
        self._render_gpu_fallback = self._queue_idle_scheduled = False
        self._render_interactive = self._substack_interactive = True
        self._substack_auto_restack = self._substack_confirmed = False
        self.worker = self.context_worker = self._context_candidate = None
        self._retiring_context_workers = set()
        self._prepared_cache = self._prepared_cache_key = self._prepared_cache_source = None
        self._compare_queue, self._compare_total, self._compare_current, self._compare_failures = [], 0, None, []
        self._compare_token, self._compare_context = object(), None
        self._substack_queue, self._substack_results, self._substack_token = deque(), [], object()
        self._substack_context = self._substack_chain_timer = self._substack_source = self._substack_alignment = None
        self._live_preview_timer = self._render_context = None
        self.last_error = self.last_result = self.last_state = None
        self._control_progress = self.alignment_diagnostics = self.last_storage_assessment = self.performance_report = None
        self._render_after_load = self._pending_storage = self._active_queue_job = None
        self._compare_started_at = self._compare_profile = self._compare_align_method = None
        app = QApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self.clear_prepared_cache)
        destroyed = getattr(window, "destroyed", None)
        if destroyed is not None:
            destroyed.connect(self.clear_prepared_cache)

    def clear_prepared_cache(self):
        self._prepared_cache = self._prepared_cache_key = self._prepared_cache_source = None

    def _notify_queue(self, method: str, *args, **kwargs) -> None:
        queue = getattr(self.window, "render_queue", None)
        if queue is not None:
            getattr(queue, method)(*args, **kwargs)

    def _notify_gallery(self, method: str, *args, **kwargs) -> None:
        gallery = getattr(self.window, "gallery_controller", None)
        if gallery is not None and hasattr(gallery, method):
            getattr(gallery, method)(*args, **kwargs)

    def _finish_prelaunch(self, state: Optional[str], *, error: Optional[str] = None) -> None:
        self.last_state = state
        if error is not None:
            self.last_error = error
        self._hide_progress_bar()
        self.refresh_action_labels()

    def _stop_chain_timer(self, timer_attr: str) -> None:
        timer = getattr(self, timer_attr, None)
        if timer is not None:
            timer.stop()
            timer.deleteLater()
            setattr(self, timer_attr, None)

    def _queue_chain_step(self, timer_attr: str, token_attr: str, delay_ms: int, callback) -> None:
        self._stop_chain_timer(timer_attr)
        token = getattr(self, token_attr)
        timer = QTimer(self.window if isinstance(self.window, QObject) else None)
        setattr(self, timer_attr, timer)
        timer.setSingleShot(True)
        timer.timeout.connect(lambda: callback() if token is getattr(self, token_attr) else None)
        timer.start(delay_ms)

    def _clear_compare_state(self) -> None:
        self._stop_compare_timer()
        self._compare_token = object()
        self._compare_context = self._compare_current = None
        self._compare_mode, self._compare_queue = False, []

    def _abort_start(
        self, status: str, *, state: Optional[str] = None, error: Optional[str] = None,
        restore: bool = False, abort_compare: bool = False, abort_substack: bool = False,
        status_msg: Optional[str] = None, warn_title: Optional[str] = None, warn_text: Optional[str] = None,
        interactive: bool = True,
    ) -> None:
        self._start_status = status
        if state is not None:
            self.last_state = state
        if error is not None:
            self.last_error, self.last_result = error, None
        if restore:
            self._restore_ui_controls()
        if abort_compare:
            self._abort_compare_run()
        if abort_substack:
            self._abort_substack_run()
        if status_msg:
            self.window.statusBar().showMessage(status_msg, 8000)
        if interactive and warn_title and warn_text:
            show_warning_box(self.window, warn_title, warn_text)

    def _storage_request_identity(self):
        window = self.window
        frames, names, included = window.effective_stack()
        method = window.current_fusion_method()
        from core import frame_storage

        return (
            id(window.raw_images), getattr(window, "source_revision", 0),
            tuple(id(f) for f in frames), tuple(names), tuple(included),
            tuple(getattr(window, "image_source_paths", ()) or ()), method, window.current_alignment_method(),
            getattr(window, "is_crop_only_selected", lambda: False)(), deepcopy(self._processing_parameters(method)),
            tuple(getattr(window, n, None) for n in (
                "thread_count", "resource_preference", "current_scale_factor", "align_cache_enabled",
                "collect_alignment_report", "roi_mode_active", "alignment_roi", "current_folder_path",
                "tile_enabled", "profile_performance",
            )),
            frame_storage._storage_directory, self._compare_token,
        )

    def _begin_storage_preflight(self, frames, force_algorithm, interactive, confirmed, roi_choice, cpu_confirmed):
        request = {
            "identity": self._storage_request_identity(), "completion": None,
            "force_algorithm": force_algorithm, "interactive": interactive, "confirmed": confirmed,
            "cpu_confirmed": cpu_confirmed, "roi_choice": deepcopy(roi_choice),
            "previous_state": self.last_state, "previous_error": self.last_error,
        }
        estimate = self._storage_estimate(frames)
        probe = _StorageProbe(self.window, lambda result: self._finish_storage_preflight(request, result))
        self._pending_storage = request
        self.last_storage_assessment = None
        self.last_state = "running"
        self.last_error = None
        self.refresh_action_labels()
        try:
            probe.start(estimate)
        except Exception:
            self._pending_storage = None
            probe.deleteLater()
            self._hide_progress_bar()
            self.refresh_action_labels()
            raise

    def set_storage_completion(self, completion):
        request = self._pending_storage
        if request is None:
            raise RuntimeError("Storage preflight is no longer pending")
        request["completion"] = completion
        return _StorageCancellation(self, request)

    def cancel_storage_preflight(self, request=None):
        pending = self._pending_storage
        if pending is None or (request is not None and request is not pending):
            return False
        self._pending_storage = None
        self._finish_prelaunch("cancelled")
        if pending["completion"] is not None:
            pending["completion"]("cancelled")
        self._notify_queue_idle()
        return True

    def cancel_pending_start(self):
        queued = self._render_after_load is not None
        self._clear_compare_state()
        if getattr(self, "_substack_mode", False):
            self.cancel_substack_render()
        self._render_after_load = None
        self.cancel_storage_preflight()
        if queued:
            self._finish_prelaunch("cancelled")
        self._notify_queue_idle()

    def _finish_storage_preflight(self, request, assessment):
        if self._pending_storage is not request:
            return
        self._pending_storage = None
        try:
            stale = (
                getattr(self.window, "_shutting_down", False)
                or self._storage_request_identity() != request["identity"]
                or getattr(getattr(self.window, "source_manager", None), "_load_worker", None) is not None
            )
            if stale:
                self._finish_prelaunch("discarded")
                self.window.statusBar().showMessage(trans.t("msg_render_stack_changed"), 8000)
                status = "stack_changed"
            else:
                status = self.start_render(
                    request["force_algorithm"], interactive=request["interactive"], confirmed=request["confirmed"],
                    roi_choice=request["roi_choice"], _storage_assessment=assessment, _cpu_confirmed=request["cpu_confirmed"],
                )
                if status != "started":
                    if status in ("confirm_storage", "insufficient_storage"):
                        self.last_state, self.last_error = request["previous_state"], request["previous_error"]
                        self._hide_progress_bar()
                        self.refresh_action_labels()
                    else:
                        self._finish_prelaunch("cancelled" if status == "cancelled" else None)
        except Exception as exc:
            self._finish_prelaunch("error", error=str(exc))
            status = "error"
        if request["completion"] is not None:
            request["completion"](status)
        if status != "started":
            self._notify_queue_idle()

    def _capture_performance_report(self) -> None:
        report = getattr(self.worker, "performance_report", None)
        if report:
            self.performance_report = report

    def _alignment_key(self, included, method=None, *, queue_item=None, include_raw_develop=True):
        window, opts = self.window, {}
        if queue_item is not None:
            method, opts = queue_item.method, queue_item.options or {}
            brightness = bool(opts.get("exposure_match", True))
            auto_defect_repair = bool(opts.get("auto_defect_repair", False))
            alignment, parameters = queue_item.align_method, deepcopy(queue_item.align_params or {})
            reverse_order = bool(opts.get("reverse_order", False))
        else:
            method = method or window.current_fusion_method()
            brightness = _brightness_option(window, "exposure_match", method)
            auto_defect_repair = bool(getattr(window, "auto_defect_repair", False))
            alignment = window.current_alignment_method()
            parameters = window.registration_parameters_for(alignment)
            reverse_order = bool(getattr(window, "stack_reverse_order", False))
        from core.workers import _ordered_openfocus_registration

        reverse_registration = _ordered_openfocus_registration(alignment, method, "desc" if reverse_order else "asc")
        return (
            getattr(window, "source_content_revision", 0), tuple(included),
            tuple(id(window.raw_images[i]) for i in included), alignment_steps(alignment), tuple(sorted(parameters.items())),
            opts.get("alignment_roi", getattr(window, "alignment_roi", None)),
            opts.get("reg_downscale_width", getattr(window, "reg_downscale_width", None)),
            brightness, reverse_order,
            bool(opts.get("defect_mask_path", getattr(window, "defect_mask_path", ""))),
            tuple(opts["raw_develop"].items()) if include_raw_develop and "raw_develop" in opts else None,
            auto_defect_repair, "reverse-registration-v1" if reverse_registration else None,
        )

    def capture_queued_roi(self, item):
        from core.render_queue import QueuedROISnapshot

        window, frames = self.window, getattr(self.window, "roi_aligned_images", ())
        if (
            not getattr(window, "roi_mode_active", False) or not frames
            or getattr(window, "roi_source_revision", None) != getattr(window, "source_revision", 0)
            or tuple(getattr(window, "roi_included_indices", None) or ()) != item.frame_indices
            or getattr(window, "roi_alignment_key", None) != self._alignment_key(item.frame_indices, queue_item=item, include_raw_develop=False)
        ):
            return None
        details = getattr(window, "roi_registration_details", None)
        return QueuedROISnapshot(tuple(frames), getattr(window, "roi_defect_repair", None), getattr(details, "dispatch", ()))

    def _source_exif_snapshot(self, included) -> tuple:
        window = self.window
        raw, exifs = getattr(window, "raw_images", ()) or (), tuple(getattr(window, "image_source_exifs", ()) or ())
        if len(exifs) != len(raw):
            return ()
        return tuple(bytes(exifs[index]) if 0 <= index < len(exifs) else b"" for index in included)

    def _processing_parameters(self, method, *, queue_item=None, included=()):
        window = self.window
        values = {key: getattr(window, key, None) for key in (
            "tile_enabled", "tile_block_size", "tile_overlap", "tile_threshold",
            "reg_downscale_width", "ai_batch_size", "stack_reverse_order", "use_gpu",
        )}
        opts = {}
        if queue_item is not None:
            opts = queue_item.options or {}
            for key in values.keys() & opts.keys():
                values[key] = opts[key]
            values.update(deepcopy(queue_item.method_params or {}))
            values["registration_parameters"] = deepcopy(queue_item.align_params or {})
            values["exposure_match"] = bool(opts.get("exposure_match", True))
            values["base_correct"] = bool(opts.get("base_correct", False))
            values["stack_reverse_order"] = bool(opts.get("reverse_order", False))
            reference_row = opts.get("exposure_reference_index")
        else:
            values.update(window.fusion_parameters_for(method))
            values["registration_parameters"] = window.registration_parameters_for(window.current_alignment_method())
            values["exposure_match"] = window.brightness_option_for("exposure_match", method)
            values["base_correct"] = window.brightness_option_for("base_correct", method)
            reference_row = getattr(window, "exposure_reference_index", None)
        for key, default in (("exposure_match_rgb", False), ("auto_defect_repair", False), ("sharpen_output", False), ("sharpen_strength", DEFAULT_SHARPEN_STRENGTH)):
            raw_val = opts.get(key, getattr(window, key, default))
            values[key] = raw_val if key == "sharpen_strength" else bool(raw_val)
        fusion_spec = None if not method or method == "none" else get_fusion(method)
        if fusion_spec is not None and not fusion_spec.manual_tiling_supported:
            values["tile_enabled"] = False
        elif fusion_spec is not None:
            from core.multi_focus_fusion import _DEFAULT_TILE_THRESHOLD
            values["tile_enabled"] = bool(values["tile_enabled"] and (fusion_spec.external_tiling_default or values["tile_threshold"] != _DEFAULT_TILE_THRESHOLD))
        values["defect_mask_path"] = opts.get("defect_mask_path", getattr(window, "defect_mask_path", ""))
        values["sensor_denoise"] = bool(opts.get("sensor_denoise", getattr(window, "sensor_denoise", False)))
        values["base_frame"] = _base_frame(method, values["base_correct"])
        values["sort_mode"] = "desc" if values["stack_reverse_order"] else "asc"
        values["exposure_reference_index"] = included.index(reference_row) if reference_row in included else None
        if method != "none":
            masks = self._fusion_masks_for(included, queue_item)
            if masks:
                values["fusion_masks"] = masks
        return values

    def _fusion_masks_for(self, included, queue_item):
        source_masks = (queue_item.options or {}).get("fusion_masks", {}) if queue_item is not None else getattr(self.window, "fusion_masks", {})
        return {index: source_masks[row] for index, row in enumerate(included) if row in source_masks} if source_masks else {}

    def _disk_cache_eligible(self) -> bool:
        window = self.window
        if getattr(window, "source_transforms", None) or getattr(window, "unrecoverable_source_changes", None):
            return False
        paths, names, folder = getattr(window, "image_source_paths", []), getattr(window, "image_filenames", []), getattr(window, "current_folder_path", "")
        return bool(paths) and len(paths) == len(names) and all(
            os.path.normcase(os.path.abspath(p)) == os.path.normcase(os.path.abspath(os.path.join(folder, n)))
            for p, n in zip(paths, names)
        )

    def _ai_confirmation_needed(self, force_algorithm: str | None = None) -> bool:
        if force_algorithm is not None:
            return False
        window = self.window
        try:
            algorithm = window.current_fusion_method()
        except Exception:
            logger.debug("fusion method unavailable for AI confirmation", exc_info=True)
            return False
        if algorithm == "none" or not get_fusion(algorithm).neural or not getattr(window, "use_gpu", True):
            return False
        from core.multi_focus_fusion import neural_device_kind
        from utils.settings_store import AI_CPU_WARNING_DISMISSED_KEY, get_settings

        return not get_settings().value(AI_CPU_WARNING_DISMISSED_KEY, False, type=bool) and is_ai_fusion_available() and neural_device_kind() in (None, "N/A")

    def _confirm_cpu_ai_render(self, force_algorithm: str | None = None) -> bool:
        if not self._ai_confirmation_needed(force_algorithm):
            return True
        from utils.settings_store import AI_CPU_WARNING_DISMISSED_KEY, get_settings

        choice, checked = exec_message_box(
            self.window, QMessageBox.Icon.Information, trans.t("ai_cpu_warning_title"),
            trans.t("ai_cpu_warning_text").format(method=get_fusion(self.window.current_fusion_method()).display_name),
            (("start", trans.t("btn_render"), QMessageBox.ButtonRole.AcceptRole, None),
             ("cancel", trans.t("btn_cancel_generic"), QMessageBox.ButtonRole.RejectRole, None)),
            default_key="start", checkbox_text=trans.t("ai_cpu_warning_dont_show"),
        )
        if checked:
            settings = get_settings()
            settings.setValue(AI_CPU_WARNING_DISMISSED_KEY, True)
            settings.sync()
        return choice == "start"

    def _storage_preflight(self, force_algorithm: str | None, frames) -> Optional[dict]:
        if force_algorithm is not None or getattr(self.window, "roi_mode_active", False):
            return None
        try:
            from core.frame_storage import assess_scratch

            return assess_scratch(*self._storage_estimate(frames))
        except Exception:
            logger.info("storage preflight unavailable", exc_info=True)
            return None

    def _storage_estimate(self, frames):
        from core.storage_preflight import render_storage_estimate

        window, fusion = self.window, self.window.current_fusion_method()
        return render_storage_estimate(
            frames, algorithm=None if fusion == "none" else fusion, alignment=window.current_alignment_method(),
            need_fusion=fusion != "none", exposure_match=_brightness_option(window, "exposure_match", fusion),
            transfer_request=True,
            cleanup=bool(getattr(window, "defect_mask_path", "") or getattr(window, "sensor_denoise", False) or getattr(window, "auto_defect_repair", False)),
        )

    def _storage_message(self, assessment: dict) -> str:
        from core.frame_storage import readable_bytes

        neutral = assessment["directory"] is None
        text = trans.t("storage_low_text").format(
            path=assessment["directory"] or "—",
            free="—" if neutral else readable_bytes(assessment["free_bytes"]),
            available=trans.t("storage_available_upper_bound").format(size=readable_bytes(assessment["available_bytes"])) if neutral else readable_bytes(assessment["available_bytes"]),
            required=readable_bytes(assessment["required_bytes"]),
        )
        if assessment["status"] == "critical":
            text += "\n\n" + trans.t("storage_low_critical").format(minimum=readable_bytes(assessment["minimum_bytes"]))
        return text

    def _confirm_storage(self, assessment: dict, frames) -> Optional[dict]:
        from core.frame_storage import assess_scratch, validate_storage_directory
        from utils.file_dialogs import FileDialog

        window, chosen = self.window, None
        while True:
            buttons = [("choose", trans.t("storage_choose"), QMessageBox.ButtonRole.ActionRole, "btn_storage_choose")]
            if assessment["status"] != "critical":
                buttons.append(("proceed", trans.t("storage_continue"), QMessageBox.ButtonRole.AcceptRole, "btn_storage_continue"))
            buttons.append(("cancel", trans.t("storage_cancel"), QMessageBox.ButtonRole.RejectRole, "btn_storage_cancel"))
            clicked, _ = exec_message_box(
                window, QMessageBox.Icon.Warning, trans.t("storage_low_title"),
                self._storage_message(assessment), tuple(buttons), default_key="choose",
            )
            if clicked == "proceed":
                return {"directory": chosen, "keep": chosen is not None and self._keep_storage(chosen)}
            if clicked != "choose":
                return None
            path = FileDialog.getExistingDirectory(window, trans.t("storage_choose"), assessment["directory"] or "")
            if not path:
                continue
            try:
                path = validate_storage_directory(path)
            except OSError as exc:
                show_warning_box(window, trans.t("storage_low_title"), trans.t("advanced_storage_invalid").format(error=str(exc)))
                continue
            chosen, assessment = path, assess_scratch(*self._storage_estimate(frames), directory=path)
            self.last_storage_assessment = assessment
            if assessment["status"] in ("ok", "unknown"):
                return {"directory": chosen, "keep": self._keep_storage(chosen)}

    def _keep_storage(self, path: str) -> bool:
        clicked, _ = exec_message_box(
            self.window, QMessageBox.Icon.Question, trans.t("storage_keep_title"), trans.t("storage_keep_text").format(path=path),
            (("keep", trans.t("storage_keep_yes"), QMessageBox.ButtonRole.YesRole, "btn_storage_keep"),
             ("once", trans.t("storage_keep_no"), QMessageBox.ButtonRole.NoRole, "btn_storage_once")),
            default_key="once",
        )
        return clicked == "keep"

    def _apply_storage_choice(self, choice: dict) -> Optional[str]:
        directory = choice.get("directory")
        if directory is None or not choice.get("keep"):
            return directory
        from core.frame_storage import configure_storage_directory

        configure_storage_directory(directory)
        self.window.storage_directory = directory
        persist = getattr(self.window, "persist_settings", None)
        if callable(persist):
            persist()
        return None

    def _memory_summary(self, estimate):
        return trans.t("render_memory_summary").format(
            method=self.algo_display_name(estimate.algorithm), frames=estimate.frames, width=estimate.width, height=estimate.height,
        )

    def _memory_details(self, estimate):
        from core.frame_storage import readable_bytes
        from core.resource_policy import ram_ceiling, vram_budget
        from fusion_methods.neural_runtime import display_name

        snap, unknown = estimate.snapshot, trans.t("render_memory_unknown")
        lines = [
            self._memory_summary(estimate),
            trans.t("render_memory_ram").format(
                available=readable_bytes(snap.available_ram) if snap.ram_known else unknown,
                budget=readable_bytes(ram_ceiling(snap)) if snap.ram_known else unknown,
            ),
        ]
        if snap.commit_headroom is not None:
            lines.append(trans.t("render_memory_commit").format(size=readable_bytes(snap.commit_headroom)))
        for key, amount in (("source", estimate.source_ram), ("registration", estimate.registration_ram), ("fusion", estimate.fusion_ram)):
            if amount:
                lines.append(trans.t("render_memory_" + key).format(size=readable_bytes(amount)))
        if estimate.tile:
            lines.append(trans.t("render_memory_tile").format(tile=estimate.tile, whole=readable_bytes(estimate.whole_ram)))
        if estimate.vram_required:
            lines.append(trans.t("render_memory_vram").format(
                device=display_name(estimate.accelerator),
                available=readable_bytes(snap.free_vram) if snap.total_vram else unknown,
                budget=readable_bytes(vram_budget(snap)) if snap.total_vram else unknown,
                required=readable_bytes(estimate.vram_required),
            ))
        if estimate.gpu_fallback:
            lines.append(trans.t("render_memory_fallback_plan").format(device=display_name(estimate.accelerator)))
        elif estimate.device is not None:
            lines.append(trans.t("render_memory_device").format(device=display_name(estimate.device)))
        lines.append(trans.t("render_memory_snapshot"))
        return "\n".join(lines)

    def _memory_guidance(self, estimate):
        text = trans.t("render_memory_guidance")
        if estimate and estimate.tiling_supported:
            text += "\n" + trans.t("render_memory_tiling_guidance")
        if estimate and estimate.gpu_fallback:
            text += "\n" + trans.t("render_memory_gpu_guidance")
        return text

    def _confirm_memory(self, estimate):
        clicked, _ = exec_message_box(
            self.window, QMessageBox.Icon.Warning, trans.t("render_memory_title"),
            trans.t("render_memory_warning" if estimate.ram_short else "render_memory_fallback_warning"),
            (("proceed", trans.t("btn_render"), QMessageBox.ButtonRole.AcceptRole, None),
             ("cancel", trans.t("btn_cancel_generic"), QMessageBox.ButtonRole.RejectRole, None)),
            default_key="cancel", informative_text=self._memory_details(estimate) + "\n\n" + self._memory_guidance(estimate),
        )
        return clicked == "proceed"

    def _estimate_memory(self, frames, method, parameters, roi_rect, register, alignment=None, *, options=None):
        from core.render_preflight import estimate_render_memory

        roi = tuple(int(v) for v in (roi_rect.x(), roi_rect.y(), roi_rect.width(), roi_rect.height())) if roi_rect is not None else None
        window, options = self.window, options or {}
        try:
            return estimate_render_memory(
                frames, method, parameters, preview=self._preview_mode, roi=roi, register=register, alignment=alignment,
                downscale_width=options.get("reg_downscale_width", getattr(window, "reg_downscale_width", None)),
                use_gpu=options.get("use_gpu", getattr(window, "use_gpu", True)),
                tile_enabled=options.get("tile_enabled", getattr(window, "tile_enabled", None)),
                tile_block=options.get("tile_block_size", getattr(window, "tile_block_size", None)),
                tile_threshold=options.get("tile_threshold", getattr(window, "tile_threshold", None)),
            )
        except Exception:
            logger.info("render memory estimate unavailable", exc_info=True)
            return None

    def _compare_button(self):
        return getattr(self.window, "btn_compare_all", None)

    def _set_compare_button(self, mode: str, reason: str = "") -> None:
        button = self._compare_button()
        if button is None:
            return
        presets = {
            "cancel": (True, trans.t("compare_cancel"), trans.t("btn_cancel_render")),
            "cancelling": (False, trans.t("depth_cancelling"), trans.t("depth_cancelling")),
        }
        if mode in presets:
            enabled, text, tip = presets[mode]
        else:
            enabled, text = mode != "disabled", trans.t("btn_compare_all")
            tip = f"{text}\n{reason or trans.t('btn_compare_all_hint')}"
        button.setEnabled(enabled)
        button.setText(text)
        button.setToolTip(tip)
        more_btn = getattr(self.window, "btn_render_more", None)
        if more_btn is not None and hasattr(more_btn, "set_active_indicator"):
            more_btn.set_active_indicator(mode in ("cancel", "cancelling"))

    def _alignment_lock_reason(self):
        method = getattr(self.window, "current_alignment_method", lambda: "none")()
        return _lazy("ui.algorithm_combo", "desktop_alignment_lock_reason")(self.window, method)

    def _render_lock_reason(self, force_algorithm=None):
        method = force_algorithm or getattr(self.window, "current_fusion_method", lambda: "none")()
        return _lazy("ui.algorithm_combo", "desktop_fusion_lock_reason")(self.window, method) or self._alignment_lock_reason()

    def _render_worker_active(self) -> bool:
        return self.worker is not None and (getattr(self, "_render_active", False) or self.worker.isRunning())

    def is_pipeline_busy(self) -> bool:
        return bool(
            getattr(self, "_closing", False) or getattr(self.window, "_shutting_down", False)
            or getattr(self, "_render_pending", False) or self._pending_storage is not None
            or self._compare_mode or getattr(self, "_substack_mode", False) or self._render_after_load is not None
            or getattr(getattr(self.window, "source_manager", None), "_load_worker", None) is not None
            or getattr(self.window, "_roi_align_restore", None) is not None
            or getattr(self.window, "_roi_restore_waiting", None) is not None
            or getattr(self, "context_worker", None) is not None or self._render_worker_active()
        )

    def start_queued_render(self, item) -> str:
        plan = item.options.get("substack_plan")
        if plan is not None:
            if self.is_pipeline_busy():
                return "busy"
            from core.substack_utils import SubstackRange

            window = self.window
            same_source = item.source_content_revision == getattr(window, "source_content_revision", 0) and item.source_frame_ids == tuple(map(id, window.raw_images))
            if item.resolved_source is None and not same_source:
                return trans.t("msg_render_stack_changed")
            spans = plan["ranges"]
            ranges = (SubstackRange(i, len(spans), s, e) for i, (s, e) in enumerate(spans, 1))
            self._substack_source = item.resolved_source
            if same_source and getattr(window, "is_images_aligned", False):
                key = self._alignment_key(item.frame_indices, queue_item=item)
                if key == getattr(window, "alignment_request_key", None):
                    self._substack_alignment = (window.raw_images, key)
            self._active_queue_job = item
            return self._begin_substack_run(ranges, plan["auto_restack"], False, True)
        status = self.start_render(
            force_algorithm=item.method, interactive=False, confirmed=True,
            roi_choice={"mode": "crop"} if item.options.get("roi_rect") is not None else None, queue_item=item,
        )
        return trans.t("msg_render_stack_changed") if status == "stack_changed" else status

    def _begin_worker_cancel(self, *, refresh_labels: bool = True, render_btn=None) -> bool:
        context_worker = getattr(self, "context_worker", None)
        if context_worker is not None:
            if not getattr(context_worker, "is_cancelled", False):
                context_worker.cancel()
        elif self._render_worker_active():
            if not getattr(self.worker, "is_cancelled", False):
                self._cancel_worker()
                self.dismiss_live_preview()
        else:
            return False
        if refresh_labels:
            self.refresh_action_labels()
        elif render_btn is not None:
            render_btn.setEnabled(False)
            render_btn.setText(trans.t("depth_cancelling"))
        self._show_progress_bar(trans.t("depth_cancelling"))
        return True

    def cancel_queued_render(self, item=None) -> None:
        active = self._active_queue_job
        if active is None or (item is not None and active.job_id != item.job_id):
            if item is not None:
                self._notify_queue("notify_job_cancelled", item.job_id)
            return
        if self._substack_mode:
            self.cancel_substack_render()
            return
        if self._begin_worker_cancel():
            return
        self._active_queue_job = None
        self._notify_queue("notify_job_cancelled", active.job_id)

    def _notify_queue_idle(self) -> None:
        queue = getattr(self.window, "render_queue", None)
        if queue is None or self._queue_idle_scheduled or not queue.pending_count():
            return
        self._queue_idle_scheduled = True

        def drain():
            self._queue_idle_scheduled = False
            if not (isinstance(queue, QObject) and sip.isdeleted(queue)) and not self.is_pipeline_busy():
                queue.notify_pipeline_idle()

        QTimer.singleShot(0, drain)

    def _render_is_cancelling(self) -> bool:
        return bool(
            getattr(self, "_compare_cancelling", False) or getattr(self, "_substack_cancelling", False)
            or getattr(self.worker, "is_cancelled", False) or getattr(getattr(self, "context_worker", None), "is_cancelled", False)
        )

    def refresh_action_labels(self) -> None:
        window = self.window
        render = getattr(window, "btn_render", None)
        busy = self._render_worker_active() or getattr(self, "context_worker", None) is not None
        render_tip = None
        if self._render_after_load is not None or self._pending_storage is not None:
            self._show_progress_bar(trans.t("render_stage_loading"))
            render_enabled, render_text = True, trans.t("btn_cancel_render")
            self._set_compare_button("cancel" if self._compare_mode else "disabled")
        elif self._render_is_cancelling():
            render_enabled, render_text = False, trans.t("depth_cancelling")
            self._set_compare_button("cancelling" if getattr(self, "_compare_cancelling", False) else "disabled")
        elif getattr(self, "_compare_mode", False):
            render_enabled, render_text = False, trans.t("btn_render_processing")
            self._set_compare_button("cancel")
        elif getattr(self, "_substack_mode", False) or busy:
            render_enabled, render_text = True, trans.t("btn_cancel_render")
            self._set_compare_button("disabled")
        else:
            crop_only = getattr(window, "is_crop_only_selected", lambda: False)()
            reason = "" if crop_only else self._render_lock_reason()
            render_enabled, render_text = not reason, trans.t("btn_render")
            render_tip = trans.t("action_center_crop_stack_hint") if crop_only else reason
            cmp_reason = trans.t("action_center_crop_stack_hint") if crop_only else self._alignment_lock_reason()
            self._set_compare_button("disabled" if cmp_reason else "idle", cmp_reason)
        if render is not None:
            render.setEnabled(render_enabled)
            render.setText(render_text)
            if render_tip is not None:
                render.setToolTip(render_tip)

    def _stop_compare_timer(self) -> None:
        self._stop_chain_timer("_compare_chain_timer")

    def _queue_next_compare(self) -> None:
        self._queue_chain_step("_compare_chain_timer", "_compare_token", 400, self._start_next_compare)

    def _record_render_telemetry(
        self, *, context: Optional[dict], outcome: str, device_name: Optional[str] = None,
        gpu_fallback: bool = False, duration_ms: Optional[int] = None, error: Any = None,
    ) -> None:
        ctx = context or {}
        if ctx.get("preview"):
            return
        from utils.feature_telemetry import is_feature_telemetry_enabled, profile_stack_inputs, record_feature_event

        if not is_feature_telemetry_enabled():
            return
        method = ctx.get("algorithm")
        feature, fusion_method = ("align", None) if method == "none" else ("fusion", method)
        profile = profile_stack_inputs(frames=ctx.get("comparison_source") or ctx.get("source"), paths=ctx.get("source_paths"))
        if duration_ms is None and ctx.get("started_at") is not None:
            duration_ms = int(round((monotonic() - ctx["started_at"]) * 1000))
        err_code = error if outcome == "failed" else None
        record_feature_event(
            feature=feature, outcome=outcome, source="gui", fusion_method=fusion_method, align_method=ctx.get("alignment_method"),
            compute_backend=device_name, gpu_fallback=gpu_fallback, duration_ms=duration_ms, error_code=err_code, **profile,
        )
        if ctx.get("roi"):
            record_feature_event(feature="roi", outcome=outcome, source="gui", duration_ms=duration_ms, error_code=err_code, **profile)
        if outcome == "success" and (ctx.get("parameters") or {}).get("exposure_match"):
            record_feature_event(feature="exposure_match", outcome="success", source="gui", duration_ms=duration_ms, **profile)

    def _record_compare_telemetry(self, *, outcome: str, error: Any = None) -> None:
        started = getattr(self, "_compare_started_at", None)
        if started is None:
            return
        self._compare_started_at = None
        profile, align_method = getattr(self, "_compare_profile", None) or {}, getattr(self, "_compare_align_method", None)
        self._compare_profile = self._compare_align_method = None
        record_feature("compare_all", outcome, started_at=started, align_method=align_method, error_code=error if outcome == "failed" else None, **profile)

    def _abort_compare_run(self) -> None:
        was_active = bool(getattr(self, "_compare_mode", False))
        self._clear_compare_state()
        if was_active:
            self._record_compare_telemetry(outcome="cancelled")
            self._restore_ui_controls()
            self._notify_queue_idle()

    def _render_setting_widgets(self):
        window, components = self.window, getattr(self.window, "right_panel_components", None)
        for name in self._RENDER_SETTING_NAMES:
            widget = getattr(window, name, None) or (getattr(components, name, None) if components is not None else None)
            if widget is not None:
                yield widget

    def _set_render_settings_enabled(self, enabled: bool) -> None:
        for widget in self._render_setting_widgets():
            try:
                widget.setEnabled(bool(enabled))
            except Exception:
                logger.debug("render settings enable toggle failed", exc_info=True)

    def _stop_substack_timer(self) -> None:
        self._stop_chain_timer("_substack_chain_timer")

    def _queue_next_substack(self) -> None:
        self._queue_chain_step("_substack_chain_timer", "_substack_token", 50, self._start_next_substack)

    def _clear_substack_run(self) -> None:
        self._stop_substack_timer()
        self._substack_token = object()
        self._substack_context = self._substack_source = self._substack_alignment = None
        self._substack_mode = self._substack_cancelling = self._substack_auto_restack = False
        self._substack_queue, self._substack_results = deque(), []

    @staticmethod
    def _record_substack_telemetry(outcome: str) -> None:
        record_feature("render_substacks", outcome)

    def _abort_substack_run(self, outcome: str = "failed") -> None:
        was_active = getattr(self, "_substack_mode", False)
        self._clear_substack_run()
        if was_active:
            self._record_substack_telemetry(outcome)
            self._restore_ui_controls()
            self._notify_queue_idle()

    def cancel_substack_render(self) -> None:
        if not getattr(self, "_substack_mode", False):
            return
        self._substack_queue.clear()
        self._substack_auto_restack = False
        self._stop_substack_timer()
        self._substack_token = object()
        if getattr(self, "context_worker", None) is not None or self._render_worker_active():
            self._substack_cancelling = True
            self._begin_worker_cancel()
            return
        job, self._active_queue_job = self._active_queue_job, None
        self._abort_substack_run("cancelled")
        self.last_state = "cancelled"
        self._hide_progress_bar()
        self.window.statusBar().showMessage(trans.t("msg_render_cancelled"), 4000)
        if job is not None:
            self._notify_queue("notify_job_cancelled", job.job_id)

    def start_substack_render(self, ranges, *, auto_restack: bool = False, interactive: bool = True, confirmed: bool = False) -> str:
        window = self.window
        if self.is_pipeline_busy():
            if interactive:
                window.statusBar().showMessage(trans.t("substack_busy"), 3000)
            return "busy"
        if not ranges:
            return "no_frames"
        if len(window.effective_stack()[0]) < 2:
            if interactive:
                show_warning_box(window, trans.t("substack_dialog_title"), trans.t("substack_need_frames"))
            return "no_frames"
        if getattr(window, "is_crop_only_selected", lambda: False)() or window.current_fusion_method() == "none":
            if interactive:
                show_warning_box(window, trans.t("substack_dialog_title"), trans.t("substack_need_fusion_method"))
            return "no_fusion_method"
        reason = self._render_lock_reason()
        if reason:
            if interactive:
                show_warning_box(window, trans.t("msg_error"), reason)
            return "unavailable"
        return self._begin_substack_run(ranges, auto_restack, interactive, confirmed)

    def _begin_substack_run(self, ranges, auto_restack, interactive, confirmed) -> str:
        self._substack_queue, self._substack_results = deque(ranges), []
        self._substack_auto_restack, self._substack_interactive, self._substack_confirmed = bool(auto_restack), bool(interactive), bool(confirmed)
        self._stop_substack_timer()
        self._substack_token, self._substack_context, self._substack_cancelling, self._substack_mode = object(), None, False, True
        self.refresh_action_labels()
        return self._start_next_substack(initial=True)

    def _start_next_substack(self, *, initial=False) -> str:
        if not self._substack_mode or not self._substack_queue:
            return "idle"
        if self._stack_changed_since(self._substack_context):
            self.on_render_error(trans.t("msg_render_stack_changed"))
            return "stack_changed"
        sr = self._substack_queue.popleft()
        self.window.statusBar().showMessage(trans.t("substack_progress").format(i=sr.index, n=sr.total, start=sr.display_start, end=sr.display_end), 5000)
        job = self._active_queue_job
        return self._launch_substack_stage(
            job, initial, self.start_render, force_algorithm=job.method if job is not None else None,
            interactive=self._substack_interactive, confirmed=self._substack_confirmed, _substack_range=sr, queue_item=job,
        )

    def _launch_substack_stage(self, job, initial, start, **kwargs) -> str:
        restacking = "_from_substack_count" in kwargs
        try:
            status = start(**kwargs)
        except Exception as exc:
            if restacking:
                self._record_substack_telemetry("failed")
            if initial:
                raise
            self._active_queue_job = job
            self.on_render_error(str(exc))
            return "error"
        if status != "started":
            outcome = "cancelled" if status == "cancelled" else "failed"
            if restacking:
                self._record_substack_telemetry(outcome)
            if initial:
                self._active_queue_job = None
                self._abort_substack_run(outcome)
                return trans.t("msg_render_stack_changed") if status == "stack_changed" and job else status
            self._active_queue_job = job
            self.on_render_error(
                "CANCELLED" if status == "cancelled" else trans.t("msg_render_stack_changed") if status == "stack_changed"
                else self.last_error or trans.t("msg_proc_error")
            )
        return status

    def _finish_substack_run(self) -> None:
        window, job = self.window, self._active_queue_job
        results, auto_restack, interactive = self._substack_results, self._substack_auto_restack, self._substack_interactive
        self._clear_substack_run()
        self._restore_ui_controls()
        if auto_restack and len(results) >= 2:
            method_name = self.algo_display_name(job.method if job is not None else window.current_fusion_method())
            self._launch_substack_stage(
                job, False, self.start_stack_outputs, records=results,
                composite_label=trans.t("substack_composite_label").format(count=len(results), method=method_name),
                interactive=interactive, confirmed=True, _from_substack_count=len(results), _queue_item=job,
            )
            return
        self._record_substack_telemetry("success")
        window.statusBar().showMessage(trans.t("substack_done").format(count=len(results)), 10000)
        if isinstance(window, QWidget):
            QApplication.alert(window)
        if job is not None:
            self._active_queue_job = None
            record = results[-1]
            self._notify_queue("notify_job_completed", job.job_id, result_name=record.label, result_output_id=record.output_id)
        self._notify_queue_idle()

    def start_stack_outputs(
        self, records, *, composite_label: str | None = None, interactive: bool = True,
        confirmed: bool = False, _from_substack_count: int | None = None, _queue_item=None,
    ) -> str:
        window = self.window
        if (
            getattr(self, "_render_pending", False) or self._render_after_load is not None or self._pending_storage is not None
            or getattr(self, "context_worker", None) is not None or self._render_worker_active()
            or getattr(self, "_compare_mode", False) or getattr(self, "_substack_mode", False)
        ):
            if interactive:
                window.statusBar().showMessage(trans.t("btn_render_processing"), 3000)
            return "busy"
        valid_records = [
            rec for rec in (records or ())
            if rec is not None and getattr(rec, "kind", "fusion") != "aligned" and getattr(rec, "image", None) is not None
        ]
        if len(valid_records) < 2:
            if interactive:
                show_warning_box(window, trans.t("action_stack_selected_outputs"), trans.t("stack_outputs_need_two"))
            return "no_frames"
        method = _queue_item.method if _queue_item is not None else window.current_fusion_method()
        if method == "none":
            if interactive:
                show_warning_box(window, trans.t("action_stack_selected_outputs"), trans.t("stack_outputs_need_fusion_method"))
            return "no_fusion_method"
        reason = _lazy("ui.algorithm_combo", "desktop_fusion_lock_reason")(window, method)
        if reason:
            if interactive:
                show_warning_box(window, trans.t("msg_error"), reason)
            return "unavailable"

        linear_metas = [getattr(rec, "linear_dng_metadata", None) for rec in valid_records]
        if all(meta is not None for meta in linear_metas):
            shared_linear_metadata, raw_images = deepcopy(linear_metas[0]), [rec.image for rec in valid_records]
        else:
            shared_linear_metadata = None
            from utils.linear_dng import develop_linear
            raw_images = _lazy("utils.frame_pixels", "run_pixel_worker")(self.window, "OpenFocus", lambda: [develop_linear(_lazy("core.source_frames", "resolve_frame")(rec.image), meta) if meta is not None else rec.image for rec, meta in zip(valid_records, linear_metas)])

        from core.substack_utils import prepare_output_images_for_stacking
        from constants import ALIGN_DEFAULT

        prepared_images, needs_alignment = _lazy("utils.frame_pixels", "run_pixel_worker")(self.window, "OpenFocus", lambda: prepare_output_images_for_stacking(raw_images))
        frame_profiles = tuple(
            srgb_icc_profile() if meta is not None and shared_linear_metadata is None else getattr(rec, "icc_profile", b"") or b""
            for rec, meta in zip(valid_records, linear_metas)
        )
        ws_align = _queue_item.align_method if _queue_item is not None else window.current_alignment_method()
        effective_alignment = (ws_align if ws_align != "none" and not alignment_is_locked(window, ws_align) else ALIGN_DEFAULT) if needs_alignment else "none"
        source_names = tuple(rec.label or f"output_{idx + 1}" for idx, rec in enumerate(valid_records))
        source_ids = tuple(str(getattr(rec, "output_id", "") or "") for rec in valid_records if getattr(rec, "output_id", ""))
        spec = {
            "images": prepared_images, "filenames": list(source_names),
            "source_output_names": source_names, "source_output_ids": source_ids, "alignment": effective_alignment,
            "composite_label": composite_label or trans.t("stack_outputs_label").format(count=len(valid_records), method=self.algo_display_name(method)),
            "linear_dng_metadata": shared_linear_metadata, "icc_profile": _lazy("core.image_loader", "common_profile_values")(frame_profiles),
            "frame_icc_profiles": frame_profiles, "from_substack_count": _from_substack_count,
        }
        window.statusBar().showMessage(trans.t("stack_outputs_progress").format(count=len(valid_records)), 5000)
        return self.start_render(interactive=interactive, confirmed=confirmed, _stack_outputs=spec, queue_item=_queue_item)

    def _restore_ui_controls(self) -> None:
        window = self.window
        self._compare_cancelling = self._substack_cancelling = False
        if getattr(self, "_compare_mode", False):
            self._set_render_settings_enabled(False)
            window.btn_render.setEnabled(False)
            done = self._compare_total - len(self._compare_queue)
            window.btn_render.setText(trans.t("msg_compare_progress").format(i=done + 1, n=self._compare_total, method=trans.t("btn_render_processing")))
            self._set_compare_button("cancel")
            return
        if getattr(self, "_substack_mode", False):
            self._set_render_settings_enabled(False)
            self.refresh_action_labels()
            return
        for name in ("fusion_parameter_panel", "registration_parameter_panel", "combo_fusion"):
            widget = getattr(window, name, None)
            if widget is not None:
                widget.setEnabled(True)
        hook = getattr(window, "refresh_method_availability", None)
        if callable(hook):
            hook()
        for name in ("combo_align", "btn_reset"):
            widget = getattr(window, name, None)
            if widget is not None:
                try:
                    widget.setEnabled(True)
                except Exception:
                    logger.debug("align control re-enable failed", exc_info=True)
        self._set_render_settings_enabled(True)
        self.refresh_action_labels()

    def start_compare_all(self) -> None:
        window = self.window
        if self._compare_mode:
            self._clear_compare_state()
            queued = self._render_after_load
            if queued is not None and queued.get("compare", False):
                self._render_after_load = None
                self.last_state = "cancelled"
                self._hide_progress_bar()
            if getattr(self, "context_worker", None) is not None or self._render_worker_active():
                self._compare_cancelling = True
                self._begin_worker_cancel()
            else:
                self._record_compare_telemetry(outcome="cancelled")
                self._restore_ui_controls()
                window.statusBar().showMessage(trans.t("msg_render_cancelled"), 4000)
                self._notify_queue_idle()
            return
        if getattr(self, "_render_pending", False) or self._render_after_load is not None or self._pending_storage is not None:
            window.statusBar().showMessage(trans.t("msg_render_queued_after_load" if self._render_after_load is not None else "btn_render_processing"), 3000)
            return
        if getattr(self, "context_worker", None) is not None or self._render_worker_active() or getattr(self, "_substack_mode", False):
            window.statusBar().showMessage(trans.t("btn_render_processing"), 3000)
            return
        if getattr(window, "is_crop_only_selected", lambda: False)():
            return
        if len(window.effective_stack()[0]) < 2:
            show_warning_box(window, trans.t("msg_no_images_title"), trans.t("msg_render_need_images_text"))
            return
        reason = self._alignment_lock_reason()
        if reason:
            show_warning_box(window, trans.t("experimental_label"), reason)
            return

        ai_available = is_ai_fusion_available()
        methods = [spec.id for spec in fusion_algorithms() if not _lazy("ui.algorithm_combo", "fusion_lock_reason")(spec, window, ai_available)]
        from utils.feature_telemetry import is_feature_telemetry_enabled, profile_stack_inputs

        if is_feature_telemetry_enabled():
            compare_frames, _compare_names, compare_idx = window.effective_stack()
            compare_paths = tuple(window.image_source_paths[i] for i in compare_idx if 0 <= i < len(getattr(window, "image_source_paths", ()) or ()))
            self._compare_started_at = monotonic()
            self._compare_profile = profile_stack_inputs(frames=compare_frames, paths=compare_paths)
            self._compare_align_method = window.current_alignment_method()
        else:
            self._compare_started_at = self._compare_profile = self._compare_align_method = None

        self._compare_queue, self._compare_total, self._compare_failures = list(methods), len(methods), []
        self._stop_compare_timer()
        self._compare_token, self._compare_context, self._compare_cancelling, self._compare_mode = object(), None, False, True
        self._set_compare_button("cancel")
        self._start_next_compare()

    def _start_next_compare(self) -> None:
        if not self._compare_mode:
            return
        if not self._compare_queue:
            self._finish_compare_run()
            return
        if self._stack_changed_since(self._compare_context):
            self._abort_compare_run()
            self.window.statusBar().showMessage(trans.t("msg_render_stack_changed"), 8000)
            return
        method = self._compare_queue.pop(0)
        self._compare_current = method
        self.window.statusBar().showMessage(
            trans.t("msg_compare_progress").format(i=self._compare_total - len(self._compare_queue), n=self._compare_total, method=self.algo_display_name(method)),
            5000,
        )
        if self.start_render(force_algorithm=method) not in ("started", "loading", "preflight"):
            self._abort_compare_run()

    def start_render(
        self, force_algorithm: str | None = None, *, interactive: bool = True, confirmed: bool = False,
        preview: bool = False, roi_choice: dict | None = None, _storage_assessment=_STORAGE_UNSET,
        _cpu_confirmed: bool = False, _substack_range=None, _stack_outputs: dict | None = None, queue_item=None,
    ):
        if self._pending_storage is not None:
            if interactive:
                self.cancel_storage_preflight()
                return "cancelled"
            return "busy"
        if getattr(self, "_render_pending", False):
            return "busy"
        if self._compare_mode and self._render_after_load is None and force_algorithm != self._compare_current:
            return "busy"
        if self._substack_mode and _substack_range is None and _stack_outputs is None:
            if interactive:
                self.cancel_substack_render()
                return "cancelled"
            return "busy"
        self._render_pending = True
        try:
            stop_warmup = getattr(self.window, "_cancel_depth_warmup", None)
            if stop_warmup is not None:
                stop_warmup()
            self._start_render_inner(
                force_algorithm, interactive=interactive, confirmed=confirmed, preview=preview, roi_choice=roi_choice,
                storage_assessment=_storage_assessment, cpu_confirmed=_cpu_confirmed,
                substack_range=_substack_range, stack_outputs=_stack_outputs, queue_item=queue_item,
            )
        except Exception as exc:
            self.last_state, self.last_error, self.last_result = "error", str(exc), None
            self._render_context = self._active_queue_job = None
            self._preview_mode = False
            self._abort_compare_run()
            self._abort_substack_run()
            self._restore_ui_controls()
            self._hide_progress_bar()
            raise
        finally:
            self._render_pending = False
            self._notify_queue_idle()
        return self._start_status

    def _handle_active_or_queued_start(self, interactive: bool) -> bool:
        window = self.window
        if getattr(self, "context_worker", None) is not None or self._render_worker_active():
            self._start_status = "busy"
            if interactive:
                self._begin_worker_cancel(refresh_labels=False, render_btn=window.btn_render)
            return True
        if self._render_after_load is not None:
            if not interactive:
                self._start_status = "loading"
                return True
            queued, self._render_after_load = self._render_after_load, None
            self._finish_prelaunch("cancelled")
            if queued.get("compare", False):
                self._abort_compare_run()
            load_active = getattr(getattr(window, "source_manager", None), "_load_worker", None) is not None
            self._start_status = "loading" if load_active else "cancelled"
            window.statusBar().showMessage(trans.t("msg_render_queue_cancelled"), 5000)
            return True
        return False

    def _run_crop_only_render(self, stack_images, stack_filenames, included_idx, restored, queue_item, interactive) -> None:
        window = self.window
        if not stack_images:
            self._abort_start("no_frames", warn_title=trans.t("action_center_crop_stack"), warn_text=trans.t("center_crop_stack_empty"), interactive=interactive)
            return
        self.dismiss_live_preview()
        from utils.feature_telemetry import is_feature_telemetry_enabled, profile_stack_inputs

        crop_started = monotonic() if is_feature_telemetry_enabled() else None
        stack = (stack_images, stack_filenames, included_idx)
        try:
            record = window.output_manager.center_crop_stack(stack, restored=restored) if restored is not None else window.output_manager.center_crop_stack(stack)
            if record is None:
                record_feature("crop_only", "failed")
                self._start_status = "error"
                return
        except InterruptedError:
            record_feature("crop_only", "cancelled")
            self.last_state = self._start_status = "cancelled"
            return
        except Exception as exc:
            record_feature("crop_only", "failed", error_code=exc)
            raise
        if crop_started is not None and is_feature_telemetry_enabled():
            crop_paths = restored.paths if restored is not None else tuple(
                window.image_source_paths[i] for i in included_idx if 0 <= i < len(getattr(window, "image_source_paths", ()) or ())
            )
            record_feature("crop_only", "success", started_at=crop_started, **profile_stack_inputs(frames=stack_images, paths=crop_paths))
        self.last_state, self.last_error = "done", None
        self.last_result = {"method": "none", "device": "CPU", "preview": False, "registration_performed": False, "frame_count": len(stack_images), "shape": list(record.aligned_shape)}
        self.last_storage_assessment = self.performance_report = self._control_progress = None
        if queue_item is not None:
            self._notify_queue("notify_job_completed", queue_item.job_id, result_name=record.label, result_output_id=record.output_id)

    def _resolve_render_frames(self, window, source_ref, queue_item, restored, is_substack, is_stack_outputs, stack_outputs, substack_range):
        span = slice(substack_range.start, substack_range.end) if is_substack else slice(None)
        if restored is not None:
            return restored.frames[span], restored.names[span], list(queue_item.frame_indices[span]), None
        if is_stack_outputs:
            images = list(stack_outputs["images"])
            return images, list(stack_outputs["filenames"]), list(range(len(images))), None
        if queue_item is not None and queue_item.frame_indices is not None:
            all_names, included_idx = window.image_filenames or (), list(queue_item.frame_indices[span])
            if any(i < 0 or i >= len(source_ref) for i in included_idx):
                return None, None, None, None
            return [source_ref[i] for i in included_idx], [all_names[i] if i < len(all_names) else f"frame_{i + 1}" for i in included_idx], included_idx, None
        if is_substack:
            full_images, full_filenames, full_included_idx = window.effective_stack()
            return full_images[span], full_filenames[span], full_included_idx[span], full_included_idx
        return (*window.effective_stack(), None)

    def _resolve_alignment_reuse(
        self, window, method, requested_steps, need_fusion, collect_report, preview_requested,
        manual_cleanup, auto_defect_repair, cleanup, fusion_masks, stack_images, included_idx,
        full_included_idx, queue_item, is_substack, is_stack_outputs, independent_stack, frozen_roi, substack_range,
    ):
        full_alignment_key = cached_defect_repair = None
        reusable_aligned_slice, cached_scale_recovery = [], ()
        span = slice(substack_range.start, substack_range.end) if is_substack else slice(None)
        if is_substack and queue_item is not None:
            alignment_key, reusable, shared = None, False, self._substack_alignment
            if (
                shared is not None and window.raw_images is shared[0] and window.alignment_request_key == shared[1]
                and window.is_images_aligned and not cleanup and not collect_report and len(window.aligned_images) == len(queue_item.frame_indices)
            ):
                alignment_key = full_alignment_key = shared[1]
                reusable, reusable_aligned_slice = True, window.aligned_images[span]
        elif independent_stack:
            alignment_key, reusable = None, False
        elif is_substack:
            alignment_key, full_alignment_key = self._alignment_key(included_idx, method), self._alignment_key(full_included_idx, method)
            reusable = bool(
                window.is_images_aligned and getattr(window, "aligned_images", None) and len(window.aligned_images) == len(full_included_idx)
                and getattr(window, "alignment_request_key", None) == full_alignment_key and not cleanup
            )
            if reusable:
                reusable_aligned_slice = list(window.aligned_images[substack_range.start : substack_range.end])
        else:
            alignment_key = self._alignment_key(included_idx, method, queue_item=queue_item)
            cached_key = getattr(window, "alignment_request_key", None)
            if need_fusion and "ecc" in requested_steps and not collect_report and not preview_requested and not getattr(window, "roi_mode_active", False) and cached_key == (*alignment_key, _ECC_SCALE_RECOVERY):
                cached_scale_recovery = getattr(window, "alignment_scale_recovery", ())
            reusable = bool(
                window.is_images_aligned and getattr(window, "aligned_images", None) and len(window.aligned_images) == len(stack_images)
                and (cached_key == alignment_key or cached_scale_recovery) and not manual_cleanup
            )
            if reusable and auto_defect_repair:
                cached_defect_repair = getattr(window, "alignment_defect_repair", None)
                reusable = cached_defect_repair is not None
        if reusable and requested_steps and fusion_masks:
            from core.fusion_masks import has_alignment_geometry

            aligned = reusable_aligned_slice if is_substack else window.aligned_images
            reusable = all(has_alignment_geometry(aligned[index]) for index in fusion_masks)
        publish_cached_alignment = (
            not need_fusion and bool(requested_steps) and reusable and not collect_report and not is_substack
            and not is_stack_outputs and frozen_roi is None and not getattr(window, "roi_mode_active", False) and not preview_requested
        )
        return alignment_key, full_alignment_key, reusable, reusable_aligned_slice, cached_scale_recovery, cached_defect_repair, publish_cached_alignment

    def _resolve_roi_for_render(
        self, window, queue_item, frozen_roi, stack_images, stack_filenames, included_idx,
        source_revision, downscale_width, alignment_key, roi_choice, interactive,
    ):
        if queue_item is not None:
            roi_snapshot = queue_item.roi_snapshot
            roi_frames = roi_snapshot.frames if roi_snapshot is not None else ()
            valid_roi = len(roi_frames) == len(stack_images)
        else:
            roi_snapshot, roi_frames = None, window.roi_aligned_images
            valid_roi = (
                len(roi_frames) == len(stack_images) and getattr(window, "roi_source_revision", None) == source_revision
                and list(getattr(window, "roi_included_indices", None) or ()) == list(included_idx)
                and getattr(window, "roi_reg_downscale_width", None) == downscale_width and getattr(window, "roi_alignment_key", None) == alignment_key
            )
        if not valid_roi:
            if queue_item is None and hasattr(window, "transform_manager"):
                window.transform_manager.reset_roi_selection()
            self._abort_start("stack_changed", restore=True, abort_compare=True, status_msg=trans.t("msg_render_stack_changed"))
            return None
        roi_rect = (
            (QRectF(*(float(v) for v in frozen_roi)) if isinstance(frozen_roi, (tuple, list)) and len(frozen_roi) == 4 else frozen_roi)
            if frozen_roi is not None else (window.lbl_result_img.get_roi_rect() if hasattr(window.lbl_result_img, "get_roi_rect") else None)
        )
        if roi_rect is None:
            return False, None, "crop", 0, None, ()
        output_size = (roi_frames[0].shape[1], roi_frames[0].shape[0])
        region = _lazy("utils.validators", "intersect_roi")(int(roi_rect.x()), int(roi_rect.y()), int(roi_rect.width()), int(roi_rect.height()), *output_size)
        if region is None:
            msg = trans.t("roi_outside_image")
            self._abort_start("roi_outside_image", state="error", error=msg, restore=True, abort_compare=True, status_msg=msg)
            return None
        roi_mode, roi_base_index = "crop", 0
        if roi_choice is not None:
            roi_mode = str(roi_choice.get("mode", "crop"))
            if roi_mode not in ("crop", "paste"):
                raise ValueError(f"ROI mode must be crop or paste: {roi_mode}")
            roi_base_index = int(roi_choice.get("base_index", 0))
            if not 0 <= roi_base_index < len(roi_frames):
                raise ValueError("ROI base_index is outside the included stack")
        elif not interactive:
            self._abort_start("confirm_roi", restore=True, abort_compare=True)
            return None
        else:
            dialog_cls = globals().get("ROIRenderOptionsDialog") or __getattr__("ROIRenderOptionsDialog")
            dialog = dialog_cls(len(roi_frames), window, frame_names=list(stack_filenames), roi_size=region[2:], output_size=output_size, frames=roi_frames, frame_indices=included_idx)
            if dialog.exec() != QDialog.DialogCode.Accepted:
                self._abort_start("cancelled", restore=True, abort_compare=True)
                return None
            roi_mode, roi_base_index = dialog.mode, dialog.base_frame_index
        return True, roi_rect, roi_mode, roi_base_index, roi_snapshot, roi_frames

    def _start_render_inner(
        self, force_algorithm: str | None = None, *, interactive: bool = True, confirmed: bool = False,
        preview: bool = False, roi_choice: dict | None = None, storage_assessment=_STORAGE_UNSET,
        cpu_confirmed: bool = False, substack_range=None, stack_outputs: dict | None = None, queue_item=None,
    ) -> None:
        window = self.window
        is_substack, is_stack_outputs = substack_range is not None, stack_outputs is not None
        restored = self._substack_source if is_substack else (queue_item.resolved_source if queue_item is not None and not is_stack_outputs else None)
        detached_source, independent_stack = restored is not None or (is_stack_outputs and queue_item is not None), is_stack_outputs or restored is not None
        queue_options = (queue_item.options or {}) if queue_item is not None else {}
        frozen_roi = queue_options.get("roi_rect")
        roi_requested = frozen_roi is not None if queue_item is not None else bool(getattr(window, "roi_mode_active", False) and getattr(window, "roi_aligned_images", None))

        def setting(key, default=None):
            return queue_options.get(key, getattr(window, key, default))

        alignment_roi, downscale_width = setting("alignment_roi"), setting("reg_downscale_width")
        self._start_status = "started"
        if self._handle_active_or_queued_start(interactive):
            return

        crop_only = (
            queue_item.align_method == CROP_ONLY_ALIGNMENT if queue_item is not None
            else force_algorithm is None and not is_substack and not is_stack_outputs and getattr(window, "is_crop_only_selected", lambda: False)()
        )
        if crop_only:
            reason = ""
        elif queue_item is not None:
            reason = (_lazy("ui.algorithm_combo", "desktop_fusion_lock_reason")(window, queue_item.method)
                      or _lazy("ui.algorithm_combo", "desktop_alignment_lock_reason")(window, queue_item.align_method))
        elif is_stack_outputs and stack_outputs.get("alignment") == "none":
            reason = _lazy("ui.algorithm_combo", "desktop_fusion_lock_reason")(window, force_algorithm or window.current_fusion_method())
        else:
            reason = self._render_lock_reason(force_algorithm)
        if reason:
            self._abort_start("unavailable", abort_compare=True, warn_title=trans.t("msg_error"), warn_text=reason, interactive=interactive)
            if not interactive:
                raise ValueError(reason)
            return

        source = getattr(window, "source_manager", None)
        if getattr(source, "_load_worker", None) is not None:
            self._start_status = "loading"
            if interactive:
                self._render_after_load = {
                    "force_algorithm": force_algorithm, "preview": preview, "compare": bool(self._compare_mode),
                    "compare_token": self._compare_token, "load_worker": source._load_worker, "load_generation": getattr(source, "_load_generation", 0),
                }
                self.last_state = "queued"
                self.refresh_action_labels()
            return

        self._preview_mode = False
        self._stop_compare_timer()
        source_ref, source_revision, source_content_revision = window.raw_images, getattr(window, "source_revision", 0), getattr(window, "source_content_revision", 0)
        if queue_item is not None and restored is None and not is_stack_outputs and (
            (queue_item.source_content_revision is not None and queue_item.source_content_revision != source_content_revision)
            or (queue_item.source_frame_ids and queue_item.source_frame_ids != tuple(map(id, source_ref)))
        ):
            self._start_status = "stack_changed"
            return

        compare_token, substack_token = self._compare_token, self._substack_token
        span = slice(substack_range.start, substack_range.end) if is_substack else slice(None)
        stack_images, stack_filenames, included_idx, full_included_idx = self._resolve_render_frames(
            window, source_ref, queue_item, restored, is_substack, is_stack_outputs, stack_outputs, substack_range
        )
        if stack_images is None:
            self._start_status = "no_frames"
            return
        develop = _lazy("core.raw_develop", "RawDevelopSettings")(**queue_options["raw_develop"]) if queue_options.get("raw_develop") and not is_stack_outputs else None
        if develop is not None and frozen_roi is None:
            stack_images = [_with_queued_develop(frame, develop) for frame in stack_images]
        if crop_only:
            self._run_crop_only_render(stack_images, stack_filenames, included_idx, restored, queue_item, interactive)
            return
        if len(stack_images) < 2:
            self._abort_start("no_frames", abort_compare=True, abort_substack=True, warn_title=trans.t("msg_no_images_title"), warn_text=trans.t("msg_render_need_images_text"), interactive=interactive)
            return

        mask_path = "" if is_stack_outputs else setting("defect_mask_path", "")
        sensor_denoise = not is_stack_outputs and bool(setting("sensor_denoise", False))
        manual_cleanup = bool(mask_path)
        auto_defect_repair = not is_stack_outputs and bool(setting("auto_defect_repair", False))
        cleanup = manual_cleanup or auto_defect_repair
        if manual_cleanup:
            transformed = any(f.transforms for f in restored.frames) if restored is not None else getattr(window, "source_transforms", None) or getattr(window, "unrecoverable_source_changes", None)
            msg = trans.t("sensor_history_unsupported") if transformed else (trans.t("sensor_roi_unsupported") if restored is None and roi_requested else None)
            if msg:
                self._abort_start("sensor_history_unsupported" if transformed else "sensor_roi_unsupported", state="error", error=msg, abort_compare=True, restore=True, warn_title=trans.t("msg_error"), warn_text=msg, interactive=interactive)
                return

        if self._ai_confirmation_needed(force_algorithm) and not (confirmed or cpu_confirmed):
            if not interactive:
                self._abort_start("confirm_ai", abort_compare=True)
                return
            if not self._confirm_cpu_ai_render(force_algorithm):
                self._abort_start("cancelled", abort_compare=True)
                return
            cpu_confirmed = True
        if compare_token is not self._compare_token:
            self._abort_start("cancelled", state="cancelled", restore=True)
            return

        if queue_item is not None:
            fusion_method = method = queue_item.method
            alignment_method = stack_outputs["alignment"] if is_stack_outputs else queue_item.align_method
            if alignment_method == queue_item.align_method:
                registration_parameters = deepcopy(queue_item.align_params or {})
            else:
                from core.algorithms import desktop_registration_parameters

                registration_parameters = desktop_registration_parameters(alignment_method, {})
            need_fusion = method != "none"
        else:
            fusion_method = window.current_fusion_method()
            method = force_algorithm or fusion_method
            alignment_method = stack_outputs["alignment"] if is_stack_outputs else window.current_alignment_method()
            registration_parameters = window.registration_parameters_for(alignment_method)
            need_fusion = force_algorithm is not None or method != "none"
        requested_steps = alignment_steps(alignment_method)
        fusion_masks = self._fusion_masks_for(included_idx, queue_item) if need_fusion and not is_stack_outputs else {}
        collect_report = bool(setting("collect_alignment_report", False) and requested_steps and not is_stack_outputs)
        preview_requested = bool((queue_item.options or {}).get("preview", False)) if queue_item is not None else preview
        alignment_key, full_alignment_key, reusable, reusable_aligned_slice, cached_scale_recovery, cached_defect_repair, publish_cached_alignment = self._resolve_alignment_reuse(
            window, method, requested_steps, need_fusion, collect_report, preview_requested, manual_cleanup, auto_defect_repair, cleanup,
            fusion_masks, stack_images, included_idx, full_included_idx, queue_item, is_substack, is_stack_outputs, independent_stack, frozen_roi, substack_range,
        )

        storage_override, assessment = None, None
        from core.frame_storage import automatic_preflight_may_block

        if not (publish_cached_alignment or is_substack or is_stack_outputs or preview_requested):
            if storage_assessment is _STORAGE_UNSET and force_algorithm is None and queue_item is None and not getattr(window, "roi_mode_active", False) and automatic_preflight_may_block():
                self._begin_storage_preflight(stack_images, force_algorithm, interactive, confirmed, roi_choice, cpu_confirmed)
                self._start_status = "preflight"
                return
            assessment = self._storage_preflight(force_algorithm, stack_images) if storage_assessment is _STORAGE_UNSET else storage_assessment
        self.last_storage_assessment = assessment
        status = assessment["status"] if assessment else "ok"
        if status == "critical" or (status == "advisory" and not confirmed):
            if not interactive:
                self._abort_start("insufficient_storage" if status == "critical" else "confirm_storage", abort_compare=True)
                return
            choice = self._confirm_storage(assessment, stack_images)
            if choice is None:
                self._abort_start("cancelled", abort_compare=True)
                return
            try:
                storage_override = self._apply_storage_choice(choice)
            except OSError as exc:
                self._abort_start("cancelled", abort_compare=True, warn_title=trans.t("storage_low_title"), warn_text=trans.t("advanced_storage_invalid").format(error=str(exc)), interactive=interactive)
                return

        if queue_item is not None:
            if getattr(window, "btn_render", None) is not None:
                window.btn_render.setEnabled(True)
                window.btn_render.setText(trans.t("btn_cancel_render"))
            self._set_compare_button("disabled")
        elif force_algorithm:
            window.btn_render.setEnabled(False)
            window.btn_render.setText(trans.t("btn_render_processing"))
        else:
            window.btn_render.setEnabled(True)
            window.btn_render.setText(trans.t("btn_cancel_render"))
        if queue_item is None:
            for name in ("fusion_parameter_panel", "registration_parameter_panel", "combo_fusion", "combo_align", "btn_reset"):
                widget = getattr(window, name, None)
                if widget is not None:
                    widget.setEnabled(False)
            if not getattr(self, "_compare_mode", False):
                self._set_compare_button("disabled")
            self._set_render_settings_enabled(False)

        if (queue_item is not None or force_algorithm is None) and method != "none" and get_fusion(method).neural and not is_ai_fusion_available():
            self._abort_start("unavailable", restore=True, warn_title=trans.t("msg_stackmff_unavailable_title"), warn_text=trans.t("msg_stackmff_unavailable_text"), interactive=interactive)
            return
        if not is_substack and not is_stack_outputs and (getattr(window, "_roi_align_restore", None) or getattr(window, "_roi_restore_waiting", None)):
            self._abort_start("loading", restore=True, abort_compare=True)
            window.statusBar().showMessage(trans.t("roi_aligning"), 5000)
            return

        use_roi_aligned_images, roi_rect, roi_snapshot, roi_mode, roi_base_index, roi_frames = False, None, None, "crop", 0, ()
        if not is_substack and not independent_stack and roi_requested:
            roi_info = self._resolve_roi_for_render(
                window, queue_item, frozen_roi, stack_images, stack_filenames, included_idx,
                source_revision, downscale_width, alignment_key, roi_choice, interactive,
            )
            if roi_info is None:
                return
            use_roi_aligned_images, roi_rect, roi_mode, roi_base_index, roi_snapshot, roi_frames = roi_info

        compare = bool(getattr(self, "_compare_mode", False))
        self._preview_mode = bool(preview_requested and not use_roi_aligned_images and not compare and not is_substack and not is_stack_outputs)
        if restored is None and not use_roi_aligned_images and not self._preview_mode and not getattr(window, "roi_mode_active", False) and getattr(window, "roi_aligned_images", None):
            stale_roi, window.roi_aligned_images, window.roi_defect_repair = window.roi_aligned_images, [], None
            reviewed = getattr(window, "registration_results", None) or []
            if reviewed and any(a is b for a, b in zip(reviewed, stale_roi)):
                window.registration_results = []
            del stale_roi, reviewed

        disk_cache_request = None
        if use_roi_aligned_images:
            source_images = [_with_queued_develop(f, develop) for f in roi_frames] if develop is not None else roi_frames
            effective_alignment, effective_aligned_images, effective_is_aligned = "none", source_images, bool(requested_steps)
            effective_last_alignment_options = (requested_steps, registration_parameters) if requested_steps else None
        elif self._preview_mode and reusable and not collect_report and not fusion_masks:
            effective_alignment, effective_is_aligned = "none", True
            effective_aligned_images = source_images = window.aligned_images
            effective_last_alignment_options = (requested_steps, registration_parameters)
        elif (
            not self._preview_mode and requested_steps and not reusable and not independent_stack
            and not auto_defect_repair and not (is_substack and queue_item is not None)
            and self._disk_cache_eligible() and getattr(window, "align_cache_enabled", True)
        ):
            source_images, effective_alignment, effective_aligned_images, effective_is_aligned, effective_last_alignment_options = stack_images, alignment_method, [], False, None
            disk_cache_request = self._build_disk_cache_request(
                method, queue_item, stack_images, stack_filenames, included_idx, requested_steps,
                registration_parameters, downscale_width, alignment_key, alignment_roi, need_fusion,
                source_ref, source_revision,
            )
        else:
            source_images, effective_alignment = stack_images, alignment_method
            effective_aligned_images = (reusable_aligned_slice if is_substack else window.aligned_images) if reusable else []
            effective_is_aligned = reusable and not self._preview_mode
            effective_last_alignment_options = window.last_alignment_options if effective_is_aligned else None

        if queue_item is not None:
            from core.algorithms import resolve_fusion_parameters

            fusion_parameters = resolve_fusion_parameters(method, queue_item.method_params or {}) if method != "none" else {}
        else:
            fusion_parameters = window.fusion_parameters_for(method)

        estimate_frames = effective_aligned_images if effective_is_aligned else source_images
        memory_estimate = None if publish_cached_alignment else self._estimate_memory(
            estimate_frames, method, fusion_parameters, roi_rect,
            register=bool(requested_steps and effective_alignment != "none" and (not effective_is_aligned or collect_report)),
            alignment=effective_alignment, options=queue_options,
        )
        if memory_estimate and (memory_estimate.ram_short or memory_estimate.gpu_fallback) and interactive and not confirmed and force_algorithm is None and not self._confirm_memory(memory_estimate):
            self._preview_mode = False
            self._abort_start("cancelled", restore=True)
            return
        if compare_token is not self._compare_token or substack_token is not self._substack_token:
            self._abort_start("cancelled", state="cancelled", restore=True)
            return

        expected_included = full_included_idx if is_substack else included_idx
        if not independent_stack and (
            window.raw_images is not source_ref
            or (queue_item is None and (getattr(window, "source_revision", 0) != source_revision or window.included_indices() != expected_included))
            or (queue_item is not None and getattr(window, "source_content_revision", 0) != source_content_revision)
            or getattr(getattr(window, "source_manager", None), "_load_worker", None) is not None
        ):
            self._abort_start("stack_changed", restore=True, abort_compare=True, abort_substack=True)
            return

        fusion_color = self._init_render_context(
            source_images=source_images, stack_images=stack_images, stack_filenames=stack_filenames,
            included_idx=included_idx, full_included_idx=full_included_idx, alignment_method=alignment_method,
            requested_steps=requested_steps, registration_parameters=registration_parameters,
            method=method, need_fusion=need_fusion, queue_item=queue_item, queue_options=queue_options,
            restored=restored, span=span, detached_source=detached_source, independent_stack=independent_stack,
            is_substack=is_substack, substack_range=substack_range, is_stack_outputs=is_stack_outputs,
            stack_outputs=stack_outputs, roi_rect=roi_rect, roi_mode=roi_mode, roi_base_index=roi_base_index,
            roi_snapshot=roi_snapshot, use_roi_aligned_images=use_roi_aligned_images, reusable=reusable,
            effective_is_aligned=effective_is_aligned, collect_report=collect_report,
            cached_scale_recovery=cached_scale_recovery, cached_defect_repair=cached_defect_repair,
            alignment_key=alignment_key, full_alignment_key=full_alignment_key,
            source_content_revision=source_content_revision, memory_estimate=memory_estimate,
            auto_defect_repair=auto_defect_repair, compare=compare,
        )
        processing = self._render_context["parameters"]
        log_action(
            "render_start", method=force_algorithm or fusion_method, align=alignment_method, preview=self._preview_mode,
            frames=len(stack_images), loaded_frames=len(window.raw_images or []),
            sharpen_output=processing["sharpen_output"], sharpen_strength=processing["sharpen_strength"],
        )
        self.last_error = self.last_result = self._control_progress = None
        self.last_state, self._active_queue_job, self._render_interactive = "running", queue_item, interactive
        self._render_context["started_at"] = monotonic()
        if publish_cached_alignment:
            self._render_context["registration_reuse"] = "session"
            self.on_render_stage("waiting")
            self.on_render_finished(effective_aligned_images, None, True, 0.0, 0.0, "CPU")
            return

        self._launch_render_worker(
            source_ref=source_ref, source_images=source_images, stack_images=stack_images,
            effective_aligned_images=effective_aligned_images, effective_is_aligned=effective_is_aligned,
            effective_last_alignment_options=effective_last_alignment_options, effective_alignment=effective_alignment,
            method=method, need_fusion=need_fusion, fusion_parameters=fusion_parameters,
            registration_parameters=registration_parameters, requested_steps=requested_steps,
            processing=processing, included_idx=included_idx, setting=setting, queue_item=queue_item,
            independent_stack=independent_stack, is_substack=is_substack, is_stack_outputs=is_stack_outputs,
            reusable=reusable, alignment_key=alignment_key, storage_override=storage_override,
            roi_rect=roi_rect, roi_mode=roi_mode, roi_base_index=roi_base_index, roi_snapshot=roi_snapshot,
            use_roi_aligned_images=use_roi_aligned_images, collect_report=collect_report, cleanup=cleanup,
            mask_path=mask_path, sensor_denoise=sensor_denoise, auto_defect_repair=auto_defect_repair,
            downscale_width=downscale_width, alignment_roi=alignment_roi, fusion_masks=fusion_masks,
            fusion_color=fusion_color, disk_cache_request=disk_cache_request, memory_estimate=memory_estimate,
            interactive=interactive, compare=compare,
        )

    def _build_disk_cache_request(
        self, method, queue_item, stack_images, stack_filenames, included_idx, requested_steps,
        registration_parameters, downscale_width, alignment_key, alignment_roi, need_fusion,
        source_ref, source_revision,
    ):
        window = self.window
        parameters = self._processing_parameters(method, queue_item=queue_item)
        interp = registration_parameters.get("interpolation", "lanczos")
        req = {
            "mode": "load", "save": bool(need_fusion), "folder": getattr(window, "current_folder_path", ""),
            "filenames": list(stack_filenames), "align_options": requested_steps, "downscale_width": downscale_width,
            "scale_factor": getattr(window, "current_scale_factor", 1.0),
            "frame_shape": tuple(stack_images[0].shape[:2]) if stack_images else None,
            "identity": {
                "source_revision": alignment_key[0], "included": list(included_idx),
                "frames": [{"name": n, "shape": list(im.shape), "dtype": im.dtype.str} for n, im in zip(stack_filenames, stack_images)],
                "brightness_reference": "last" if parameters["exposure_match"] else "first",
                "exposure_match": parameters["exposure_match"],
                "registration_backend": "opencv", "interpolation": "lanczos4" if interp == "lanczos" else interp,
                "registration_steps": list(requested_steps), "registration_parameters": registration_parameters,
            },
            "is_current": lambda: window.raw_images is source_ref and (queue_item is not None or getattr(window, "source_revision", 0) == source_revision),
        }
        if alignment_roi is not None:
            req["identity"]["alignment_roi"] = list(alignment_roi)
        return req

    def _init_render_context(
        self, *, source_images, stack_images, stack_filenames, included_idx, full_included_idx,
        alignment_method, requested_steps, registration_parameters, method, need_fusion, queue_item,
        queue_options, restored, span, detached_source, independent_stack, is_substack, substack_range,
        is_stack_outputs, stack_outputs, roi_rect, roi_mode, roi_base_index, roi_snapshot,
        use_roi_aligned_images, reusable, effective_is_aligned, collect_report, cached_scale_recovery,
        cached_defect_repair, alignment_key, full_alignment_key, source_content_revision,
        memory_estimate, auto_defect_repair, compare,
    ):
        from core.workers import _ordered_openfocus_registration

        window = self.window
        profiles = getattr(window, "image_icc_profiles", ()) or ()
        frame_profiles = stack_outputs.get("frame_icc_profiles", ()) if is_stack_outputs else tuple(profiles[i] if i < len(profiles) else b"" for i in included_idx)
        linear_metadata = stack_outputs["linear_dng_metadata"] if is_stack_outputs else getattr(window, "linear_dng_metadata", None)
        if restored is not None:
            frame_profiles, linear_metadata = restored.profiles[span], restored.linear_metadata
            if queue_options.get("raw_develop") and linear_metadata is None:
                raw_profile = _lazy("core.image_loader", "_raw_output_icc_profile")(queue_options["raw_develop"]["output_color"])
                frame_profiles = tuple(raw_profile if f._raw_kind else p for f, p in zip(stack_images, frame_profiles))
        fusion_color = _lazy("core.fusion_color", "plan_fusion_colors")(stack_images, frame_profiles) if need_fusion and linear_metadata is None else None
        reverse_order = queue_options.get("reverse_order", False) if queue_item is not None else getattr(window, "stack_reverse_order", False)
        reverse_registration = not is_stack_outputs and _ordered_openfocus_registration(alignment_method, method, "desc" if reverse_order else "asc")
        source_recipe = queue_item.source_reference if detached_source else None
        self._render_gpu_fallback = False
        self._render_context = {
            "started_at": monotonic(), "source": source_images, "comparison_source": tuple(stack_images),
            "source_ref": window.raw_images, "restored_queue_source": detached_source,
            "alignment_method": alignment_method, "alignment_options": requested_steps,
            "alignment_identity": (requested_steps, registration_parameters, reverse_registration) if "openfocus" in requested_steps else (requested_steps, registration_parameters),
            "preview": self._preview_mode, "roi": roi_rect is not None,
            "roi_rect": (float(roi_rect.x()), float(roi_rect.y()), float(roi_rect.width()), float(roi_rect.height())) if roi_rect is not None else None,
            "roi_mode": roi_mode, "roi_base_index": roi_base_index, "algorithm": method,
            "queue_job_id": queue_item.job_id if queue_item is not None else None,
            "memory_estimate": memory_estimate, "aligned": bool(effective_is_aligned),
            "registration_reuse": "roi" if use_roi_aligned_images and effective_is_aligned else ("session" if (self._preview_mode or is_substack) and effective_is_aligned else None),
            "cached_registration_dispatch": (
                (roi_snapshot.registration_dispatch if roi_snapshot is not None else getattr(getattr(window, "roi_registration_details", None), "dispatch", ()))
                if use_roi_aligned_images else getattr(window, "alignment_registration_dispatch", ()) if reusable else ()
            ),
            "cached_scale_recovery": cached_scale_recovery if reusable else (),
            "cached_defect_repair": cached_defect_repair if reusable and not collect_report else None,
            "filenames": list(stack_filenames), "included": list(included_idx),
            "source_revision": -1 if detached_source else getattr(window, "source_revision", 0),
            "source_content_revision": None if detached_source else source_content_revision,
            "disk_alignment_options": requested_steps, "alignment_key": alignment_key,
            "full_filenames": () if independent_stack else list(window.image_filenames),
            "icc_profile": (
                fusion_color.output_profile if fusion_color is not None else stack_outputs["icc_profile"] if is_stack_outputs
                else _lazy("core.image_loader", "common_profile_values")(frame_profiles) if restored is not None else _lazy("core.image_loader", "stack_icc_profile")(window, included_idx)
            ),
            "linear_dng_metadata": deepcopy(linear_metadata),
            "source_paths": restored.paths[span] if restored is not None else () if is_stack_outputs else tuple(
                window.image_source_paths[i] for i in included_idx if 0 <= i < len(getattr(window, "image_source_paths", ()) or ())
            ),
            "frame_exif": restored.exifs[span] if restored is not None else () if is_stack_outputs else self._source_exif_snapshot(included_idx),
            "frame_icc_profiles": frame_profiles, "fusion_color": fusion_color,
            "parameters": self._processing_parameters(method, queue_item=queue_item, included=() if is_stack_outputs else included_idx),
            "substack": is_substack, "substack_range": substack_range, "full_included": full_included_idx,
            "full_alignment_key": full_alignment_key if is_substack else None, "stack_outputs": is_stack_outputs,
            "output_label": (
                stack_outputs["composite_label"] if is_stack_outputs
                else trans.t("substack_output_label").format(index=substack_range.index, total=substack_range.total, start=substack_range.display_start, end=substack_range.display_end)
                if is_substack else None
            ),
            "source_output_names": stack_outputs["source_output_names"] if is_stack_outputs else (),
            "source_output_ids": stack_outputs["source_output_ids"] if is_stack_outputs else (),
            "from_substack_count": stack_outputs["from_substack_count"] if is_stack_outputs else None,
            "pixel_size_um": source_recipe.pixel_size_um if source_recipe else _lazy("utils.scalebar", "effective_px_um")(window),
            "source_px_um": source_recipe.source_px_um if source_recipe else getattr(window, "source_px_um", None),
            "source_scale_factor": source_recipe.scale if source_recipe else getattr(window, "current_scale_factor", 1.0),
        }
        if compare:
            self._compare_context = self._render_context
        if is_substack:
            self._substack_context = self._render_context
        frame_ids = getattr(getattr(window, "label_manager", None), "frame_ids", None)
        if callable(frame_ids) and not independent_stack:
            identities = frame_ids("input")
            self._render_context["frame_ids"] = [identities[i] for i in included_idx]
        processing = self._render_context["parameters"]
        processing["auto_defect_repair"] = auto_defect_repair
        if is_stack_outputs:
            processing.update(stack_reverse_order=False, sort_mode="asc", registration_parameters=registration_parameters, sensor_denoise=False, defect_mask_path="")
        return fusion_color

    def _launch_render_worker(
        self, *, source_ref, source_images, stack_images, effective_aligned_images, effective_is_aligned,
        effective_last_alignment_options, effective_alignment, method, need_fusion, fusion_parameters,
        registration_parameters, requested_steps, processing, included_idx, setting, queue_item,
        independent_stack, is_substack, is_stack_outputs, reusable, alignment_key, storage_override,
        roi_rect, roi_mode, roi_base_index, roi_snapshot, use_roi_aligned_images, collect_report, cleanup,
        mask_path, sensor_denoise, auto_defect_repair, downscale_width, alignment_roi, fusion_masks,
        fusion_color, disk_cache_request, memory_estimate, interactive, compare,
    ) -> None:
        window = self.window
        source_paths = () if (not independent_stack and len(getattr(window, "image_source_paths", ()) or ()) != len(source_ref)) else self._render_context["source_paths"]
        descriptor = get_fusion(method) if need_fusion else None
        native_preparation = bool(descriptor is not None and descriptor.retains_native_preparation)
        preparation_key = (alignment_key,) + ((processing["exposure_reference_index"], processing["exposure_match_rgb"]) if processing["exposure_match"] else ())
        if native_preparation:
            from core.frame_storage import storage_directory

            preparation_key += (method, storage_override or storage_directory())
        retain_preparation = bool(
            not is_substack and not independent_stack and descriptor and descriptor.streaming_sources
            and (native_preparation or (descriptor.neural and setting("tile_enabled") is not False and not (descriptor.sort_frames and processing["stack_reverse_order"])))
            and not self._preview_mode and roi_rect is None and not use_roi_aligned_images and not collect_report and not cleanup
            and all(isinstance(f, _lazy("core.source_frames", "SourceFrame")) and not (f.ndim == 3 and f.shape[2] == 4) for f in stack_images)
        )
        replaces_alignment = not is_substack and not independent_stack and requested_steps and not self._preview_mode and roi_rect is None and not use_roi_aligned_images and (not reusable or collect_report)
        if not is_substack and not independent_stack and self._prepared_cache is not None and (
            self._prepared_cache_source is not source_ref or self._prepared_cache_key[0] != alignment_key
            or replaces_alignment or (retain_preparation and self._prepared_cache_key != preparation_key)
        ):
            self.clear_prepared_cache()
        prepared_cache = self._prepared_cache if retain_preparation else None
        self._render_context["preparation_key"] = preparation_key if retain_preparation else None
        live_preview = (
            interactive and not compare and not is_substack and not is_stack_outputs and queue_item is None
            and need_fusion and descriptor is not None and descriptor.supports_live_preview
            and not self._preview_mode and roi_rect is None and not use_roi_aligned_images and not fusion_masks
            and getattr(window, "live_preview_page", None) is not None and not window.wipe_active and not getattr(window, "roi_mode_active", False)
        )
        if live_preview:
            self._render_context["live_source_rows"] = tuple(reversed(included_idx) if processing["stack_reverse_order"] else included_idx)

        worker_kwargs = {k: processing[k] for k in ("base_frame", "exposure_match", "exposure_reference_index", "exposure_match_rgb", "sharpen_output", "sharpen_strength")}
        for key, default in (("tile_block_size", None), ("tile_overlap", None), ("tile_threshold", None), ("thread_count", 0), ("resource_preference", RESOURCE_PREFERENCE_DEFAULT), ("ai_batch_size", 2), ("use_gpu", True)):
            worker_kwargs[key] = setting(key, default)
        worker_cls = globals().get("RenderProcessWorker") or __getattr__("RenderProcessWorker")
        self.worker = worker_cls(
            source_images, effective_aligned_images, effective_is_aligned, effective_last_alignment_options,
            algorithm=method if need_fusion else None, alignment=effective_alignment, fusion_parameters=fusion_parameters,
            registration_parameters=registration_parameters if effective_alignment != "none" else {}, need_fusion=need_fusion,
            tile_enabled=False if (descriptor is not None and not descriptor.manual_tiling_supported) else setting("tile_enabled"),
            reg_downscale_width=downscale_width, roi_rect=roi_rect, roi_mode=roi_mode, roi_base_index=roi_base_index,
            sort_mode="asc" if is_stack_outputs else processing["sort_mode"],
            defect_mask_path=mask_path, sensor_denoise=sensor_denoise, auto_defect_repair=auto_defect_repair,
            roi_preprocessed=use_roi_aligned_images,
            roi_defect_repair=(roi_snapshot.defect_repair if roi_snapshot is not None else getattr(window, "roi_defect_repair", None)) if use_roi_aligned_images else None,
            aligned_defect_repair=self._render_context["cached_defect_repair"], source_paths=source_paths,
            load_scale_factor=self._render_context["source_scale_factor"], disk_cache=disk_cache_request,
            collect_alignment_report=collect_report and not use_roi_aligned_images, prepared_cache=prepared_cache,
            retain_aligned_pixels=self._prepared_cache is None or retain_preparation, retain_preparation=retain_preparation,
            preview=self._preview_mode, profile_performance=bool(setting("profile_performance", False)),
            alignment_roi=alignment_roi, fusion_masks=fusion_masks, fusion_color=fusion_color, **worker_kwargs,
        )
        self.worker.storage_directory, self.worker.live_preview_requested = storage_override, live_preview
        for sig, slot in (
            (self.worker.finished_signal, self.on_render_finished), (self.worker.error_signal, self.on_render_error),
            (self.worker.progress_signal, self.on_render_progress), (self.worker.stage_signal, self.on_render_stage),
            (self.worker.cpu_fallback_signal, self.on_render_cpu_fallback),
        ):
            sig.connect(slot)
        window.statusBar().clearMessage()
        self._notify_gallery("on_render_started", show_fusion=interactive and need_fusion and not compare and not self._preview_mode)
        self.on_render_stage("waiting")
        if memory_estimate:
            summary = self._memory_summary(memory_estimate)
            if memory_estimate.gpu_fallback:
                from fusion_methods.neural_runtime import display_name

                summary += " · " + trans.t("render_memory_fallback_plan").format(device=display_name(memory_estimate.accelerator))
            window.statusBar().showMessage(summary, 8000)
        self.worker.start()
        if live_preview:
            self._start_live_preview()

    def _start_live_preview(self):
        self._live_preview_row, self._live_preview_user_selected = self.window.file_list.currentRow(), False
        if self._live_preview_timer is None:
            timer = self._live_preview_timer = QTimer(self.window.live_preview_page)
            timer.setInterval(80)
            timer.timeout.connect(self._poll_live_preview)
        self._live_preview_timer.start()

    def _poll_live_preview(self):
        if not (self._live_preview_timer and self._live_preview_timer.isActive()):
            return
        worker, context, window = self.worker, self._render_context, self.window
        take_preview = getattr(worker, "take_live_preview", None)
        if (
            worker is None or not callable(take_preview) or getattr(worker, "is_cancelled", False)
            or context is None or getattr(self, "_closing", False) or getattr(window, "_shutdown_complete", False)
            or window.raw_images is not context["source_ref"] or getattr(window, "source_revision", 0) != context["source_revision"]
            or window.wipe_active or getattr(window, "roi_mode_active", False)
        ):
            self.dismiss_live_preview()
            return
        source_list = window.file_list
        current_row = source_list.currentRow()
        if current_row != self._live_preview_row:
            self._live_preview_user_selected = True
        frame = take_preview()
        if frame is not None:
            page = window.live_preview_page
            page.show_frame(*frame)
            window.view_stack.setCurrentWidget(page)
            if frame[5] != _lazy("core.fusion_live_preview", "PREVIEW_MODE_TILES"):
                rows, index = context["live_source_rows"], frame[3] - 1
                if not self._live_preview_user_selected and 0 <= index < len(rows) and not QApplication.mouseButtons():
                    row = rows[index]
                    item = source_list.item(row)
                    if item is not None and row != current_row:
                        self._live_preview_row = row
                        source_list.setCurrentRow(row)
                        source_list.scrollToItem(item)

    def inspect_previous_output(self, *_args):
        if self.window.view_stack.currentWidget() is self.window.live_preview_page:
            self.dismiss_live_preview()

    def dismiss_live_preview(self):
        self._live_preview_row, self._live_preview_user_selected = None, False
        timer = self._live_preview_timer
        if timer is None or not timer.isActive():
            return
        timer.stop()
        page, stack = self.window.live_preview_page, self.window.view_stack
        if stack.currentWidget() is page:
            stack.setCurrentIndex(0)
        page.clear()

    def _stack_changed_since(self, context) -> bool:
        if context is None or context.get("stack_outputs") or context.get("restored_queue_source"):
            return False
        window = self.window
        if context.get("queue_job_id"):
            return bool(
                window.raw_images is not context.get("source_ref")
                or getattr(window, "source_content_revision", 0) != context.get("source_content_revision", 0)
                or list(window.image_filenames or []) != context.get("full_filenames", context["filenames"])
            )
        if (
            window.raw_images is not context.get("source_ref")
            or getattr(window, "source_revision", 0) != context.get("source_revision", 0)
            or list(window.image_filenames or []) != context.get("full_filenames", context["filenames"])
        ):
            return True
        if context.get("substack"):
            full_included = context.get("full_included")
            if full_included is not None and window.included_indices() != full_included:
                return True
            key_changed = context.get("full_alignment_key") is not None and full_included is not None and self._alignment_key(full_included, context["algorithm"]) != context["full_alignment_key"]
        else:
            if window.included_indices() != context.get("included"):
                return True
            key_changed = "alignment_key" in context and context["alignment_key"] is not None and self._alignment_key(context["included"], context["algorithm"]) != context["alignment_key"]
        return bool(
            key_changed
            or ("parameters" in context and self._processing_parameters(context["algorithm"], included=context.get("included", ())) != context["parameters"])
        )

    def _discard_stale_render(self, context) -> None:
        message = trans.t("msg_render_stack_changed")
        logging.getLogger("openfocus").warning("render result discarded: stack changed while rendering")
        self.last_state, self.last_error, self.last_result, self._control_progress = "discarded", message, None, None
        self.window.statusBar().showMessage(message, 8000)
        self._abort_compare_run()
        self._abort_substack_run()
        if (context or {}).get("from_substack_count"):
            self._record_substack_telemetry("failed")
        self._record_render_telemetry(context=context, outcome="failed")
        self._render_context = None
        discarded_queue_job, self._active_queue_job = self._active_queue_job, None
        self._hide_progress_bar()
        self._dispose_worker()
        self._restore_ui_controls()
        self._notify_gallery("on_render_ended")
        if discarded_queue_job is not None:
            self._notify_queue("notify_job_failed", discarded_queue_job.job_id, message)
        else:
            self._notify_queue_idle()

    def _commit_fusion_result(
        self, window, processed_images, fusion_result, ctx, preview, compare,
        effective_registration, registration_details, candidate, device_name, alignment_time, fusion_time,
    ):
        if preview and not ctx.get("roi"):
            try:
                from controllers.output_manager import OutputRecord

                kwargs = self._render_context_kwargs(ctx, False, effective_registration)
                kwargs["algorithm"] = ctx.get("algorithm", "unknown")
                for k in ("roi_rect", "roi_mode", "pixel_size_um", "source_px_um", "source_scale_factor", "rendered_depth"):
                    kwargs.pop(k, None)
                preview_context = _lazy("core.render_context", "build_render_context")(processed_images, fusion_result, **kwargs)
                if preview_context is not None:
                    window._wipe_preview_record = OutputRecord.create(fusion_result, "", context=preview_context)
            except Exception:
                logging.getLogger("openfocus").exception("could not record preview provenance")
        previous_fusion, window.fusion_result = getattr(window, "fusion_result", None), fusion_result
        result_info = {
            "shape": list(fusion_result.shape), "dtype": str(fusion_result.dtype), "device": device_name,
            "alignment_seconds": round(float(alignment_time), 3), "fusion_seconds": round(float(fusion_time), 3),
            "registration_performed": effective_registration, "preview": bool(preview), "method": ctx.get("algorithm"),
        }
        if not preview and not ctx.get("restored_queue_source"):
            _set_window_registration_state(window, processed_images, ctx.get("included", []), ctx.get("frame_ids", []), ctx.get("filenames", []))
        try:
            if not window.output_manager.display_specific_fusion_result(fusion_result):
                raise RuntimeError("Could not display render result")
        except Exception:
            window.fusion_result = previous_fusion
            raise
        if not ctx.get("restored_queue_source") and getattr(window, "roi_mode_active", False):
            window.roi_mode_active = False
            mark_changed = getattr(window, "_mark_project_setting_changed", None)
            if callable(mark_changed):
                mark_changed()
            if hasattr(window, "lbl_result_img"):
                window.lbl_result_img.roi_mode = False
                window.lbl_result_img.set_roi_rect(None)
            if hasattr(window, "btn_preview_roi"):
                window.btn_preview_roi.blockSignals(True)
                window.btn_preview_roi.setChecked(False)
                window.btn_preview_roi.blockSignals(False)
        output_record = None
        if preview:
            window.preview_result = {"kind": "fusion", "image": fusion_result, "icc_profile": ctx.get("icc_profile", b""), "linear_dng_metadata": ctx.get("linear_dng_metadata")}
            _clear_output_selection(window)
        else:
            window.preview_result = new_context = None
            try:
                if candidate is not None:
                    new_context = candidate["context"]
                    if candidate["error"]:
                        raise RuntimeError(candidate["error"])
                else:
                    new_context = _lazy("core.render_context", "build_render_context")(processed_images, fusion_result, **self._render_context_kwargs(ctx or None, compare, effective_registration))
                window.last_render_context = new_context
            except Exception:
                window.last_render_context = None
                logging.getLogger("openfocus").exception("could not record render provenance; the output will not be retouchable")
            filename_options = {"alignment_method": ctx["alignment_method"]} if ctx.get("restored_queue_source") else {}
            label = ctx.get("output_label") or window.export_manager.generate_default_filename(fusion_method=ctx.get("algorithm"), **filename_options)
            output_record = window.output_manager.update_output_list_for_fusion(
                label, context=new_context, fusion_details=getattr(self.worker, "fusion_details", None),
                registration_details=registration_details, linear_dng_metadata=ctx.get("linear_dng_metadata"),
                source_paths=ctx.get("source_paths", ()), source_output_names=ctx.get("source_output_names", ()),
                source_output_ids=ctx.get("source_output_ids", ()), **({"detached_source": True} if ctx.get("restored_queue_source") else {}),
            )
        refresh_wipe(window)
        window.result_slider.setEnabled(False)
        window.current_result_index = -1
        window.add_label_action.setEnabled(True)
        window.statusBar().clearMessage()
        QApplication.alert(window)
        if not preview and not compare:
            play_completion_sound(bool(getattr(window, "render_complete_sound", True)))
        recovery.write_snapshot(window)
        logging.getLogger("openfocus").info("render finished (preview=%s, method fusion, align %.1fs, fuse %.1fs)", preview, alignment_time, fusion_time)
        return result_info, output_record

    def _commit_registration_result(self, window, processed_images, ctx, preview, device_name, alignment_time, fusion_time):
        result_info = {
            "device": device_name, "alignment_seconds": round(float(alignment_time), 3), "fusion_seconds": round(float(fusion_time), 3),
            "registration_performed": True, "preview": bool(preview), "method": ctx.get("algorithm"), "frame_count": len(processed_images),
        }
        if preview:
            first = processed_images[0] if processed_images else None
            if first is None:
                raise ValueError("Registration preview contains no frames")
            display, metadata = first, ctx.get("linear_dng_metadata")
            if metadata is not None:
                from utils.linear_dng import develop_linear

                display = develop_linear(display, metadata)
            managed, profiles = getattr(window, "enable_ui_icc_preview", True), ctx.get("frame_icc_profiles") or (b"",)
            pixmap = cv2_to_pixmap(display, icc_profile=profiles[0] if metadata is None else b"", apply_icc=managed, display_profile=display_profile_for(window) if managed else b"")
            window.lbl_result_img.set_display_pixmap(pixmap)
            window.preview_result, window.fusion_result = {"kind": "registration", "image": first}, None
            _set_window_registration_state(window, [])
            window.current_result_index, window.aligned_stack_dir = -1, None
            _clear_output_selection(window)
            window.lbl_result_info.setText("")
            window.result_control_bar.setVisible(False)
            logger.info("Preview registration completed (not added to output history)")
            return result_info, None, True
        if ctx.get("restored_queue_source"):
            return result_info, self._publish_aligned_stack(window, processed_images), False
        window.fusion_result = None
        _set_window_registration_state(window, processed_images, ctx.get("included", []), ctx.get("frame_ids", []), ctx.get("filenames", []))
        window.result_slider.setEnabled(True)
        window.result_slider.setRange(0, len(window.registration_results) - 1)
        window.result_control_bar.setVisible(True)
        window.current_result_index = 0
        window.update_result_view(0)
        window.preview_result = None
        window.add_label_action.setEnabled(True)
        refresh_wipe(window)
        output_record = self._publish_aligned_stack(window, processed_images)
        logger.info("Registration completed successfully")
        return result_info, output_record, False

    def _build_completion_info_lines(
        self, window, ctx, fusion_result, effective_registration, reuse, registration_details,
        alignment_time, fusion_time, total_time, preparation_time, finalization_time, dispatch_time,
        timings, device_name, preview, compare,
    ):
        info_lines, completion_notice = [trans.t("info_total_time").format(total_time)], ""
        if fusion_result is not None:
            info_lines.append(trans.t("status_res_fmt").format(fusion_result.shape[1], fusion_result.shape[0]))
        if preview:
            info_lines.append(trans.t("info_preview_quality"))
        if effective_registration and reuse:
            info_lines.append(trans.t("info_align_time").format(alignment_time))
        elif effective_registration:
            align_method = ctx.get("alignment_method") or window.current_alignment_method()
            info_lines.extend((trans.t("info_align_method").format(trans.t(get_registration(align_method).label_key)), trans.t("info_align_time").format(alignment_time)))
        else:
            info_lines.extend((trans.t("info_align_none"), trans.t("info_align_time").format(0.0)))
        if timings and effective_registration:
            info_lines.append(trans.t("info_registration_stage_time").format(timings["registration_stage_seconds"]))
            if timings["deferred_warp_seconds"] > 0:
                info_lines.append(trans.t("info_deferred_warp_time").format(timings["deferred_warp_seconds"]))
        from controllers.output_manager import fusion_device_lines, registration_tooltip_lines

        info_lines.extend(registration_tooltip_lines(registration_details))
        fusion_method = ctx.get("algorithm") or window.current_fusion_method()
        if fusion_method == "none" and not compare:
            info_lines.append(trans.t("info_fusion_none"))
        else:
            method_name = self.algo_display_name(getattr(self, "_compare_current", None) or fusion_method)
            info_lines.extend((trans.t("info_fusion_method").format(method_name), trans.t("info_fusion_time").format(fusion_time)))
            details = getattr(self.worker, "fusion_details", None)
            info_lines.extend(fusion_device_lines(details) or [trans.t("info_fusion_device").format(device_name)])
            if details is not None and details.cpu_fallback:
                completion_notice = trans.t("render_gpu_cpu_fallback") + " "
        if timings:
            info_lines.extend((
                trans.t("info_preparation_time").format(preparation_time),
                trans.t("info_finalization_time").format(finalization_time),
                trans.t("info_dispatch_display_time").format(dispatch_time),
            ))
        if self.alignment_diagnostics[0]:
            fallback_count = len({e["frame_index"] for e in self.alignment_diagnostics[0] if e.get("status") == "fallback" and "frame_index" in e})
            if fallback_count:
                info_lines.append(f"{trans.t('alignment_report_fallback')}: {fallback_count}")
                detail = _alignment_detail(*self.alignment_diagnostics, status="fallback")
                if detail:
                    info_lines.insert(0, detail.replace("\n", " · "))
        return info_lines, completion_notice

    def on_render_finished(
        self, processed_images: List[Any], fusion_result: Optional[Any],
        registration_performed: bool, alignment_time: float, fusion_time: float, device_name: str,
    ) -> None:
        self.dismiss_live_preview()
        window = self.window
        if self.worker is not None and getattr(self.worker, "is_cancelled", False):
            self.on_render_error("CANCELLED: render cancelled")
            return
        context = self._render_context
        preview = context["preview"] if context else getattr(self, "_preview_mode", False)
        compare, substack = getattr(self, "_compare_mode", False), bool(getattr(self, "_substack_mode", False) and (context or {}).get("substack"))
        stack_changed = self._stack_changed_since(context)
        if stack_changed:
            self._discard_stale_render(context)
            return
        if getattr(self, "_render_progress_stage", None) != "publish":
            self.on_render_stage("publish")

        ctx = context or {}
        registration_details = getattr(self.worker, "registration_details", None)
        reuse = ctx.get("registration_reuse") or getattr(registration_details, "reuse", None) or ("session" if getattr(self.worker, "alignment_reused", False) else None)
        if reuse in ("session", "roi"):
            registration_details = _lazy("core.render_context", "RegistrationDetails")(ctx.get("cached_registration_dispatch", ()), reuse, getattr(registration_details, "applied_warp", None))
        elif registration_details is None and registration_performed:
            registration_details = _lazy("core.render_context", "RegistrationDetails")()
        effective_registration = bool(registration_details is not None)
        if context is not None:
            context["registration_details"] = registration_details

        candidate = getattr(self, "_context_candidate", None)
        if candidate is None and fusion_result is not None and not preview:
            import numpy as np

            if any(isinstance(im, np.ndarray) and (ctx.get("roi_rect") is not None or im.shape[:2] != fusion_result.shape[:2]) for im in processed_images if im is not None):
                from core.workers import RenderContextWorker

                worker = RenderContextWorker(processed_images, fusion_result, **self._render_context_kwargs(context, compare, effective_registration))
                self._retiring_context_workers.add(worker)
                self.context_worker = worker
                self._context_candidate = (processed_images, fusion_result, registration_performed, alignment_time, fusion_time, device_name)
                worker.ready.connect(lambda result: self._context_ready(worker, result, None))
                worker.failed.connect(lambda error: self._context_ready(worker, None, error))
                worker.finished.connect(lambda: self._context_worker_finished(worker))
                worker.start()
                return

        self._preview_mode = False
        if context and context.get("preparation_key") is not None:
            self._prepared_cache = getattr(self.worker, "prepared_cache", None)
            self._prepared_cache_key = context["preparation_key"] if self._prepared_cache is not None else None
            self._prepared_cache_source = context["source_ref"] if self._prepared_cache is not None else None

        self.alignment_diagnostics = (
            list(getattr(self.worker, "alignment_report", None) or (ctx.get("cached_scale_recovery") if reuse == "session" else ()) or ()),
            list(ctx.get("filenames", [])), list(ctx.get("included", [])),
        )
        self._capture_performance_report()
        previous_preview_record, display_committed, result_info, output_record = getattr(window, "_wipe_preview_record", None), False, None, None
        try:
            window._wipe_preview_record = None
            if fusion_result is not None:
                result_info, output_record = self._commit_fusion_result(
                    window, processed_images, fusion_result, ctx, preview, compare,
                    effective_registration, registration_details, candidate, device_name, alignment_time, fusion_time,
                )
                display_committed = True
            elif effective_registration:
                result_info, output_record, display_committed = self._commit_registration_result(
                    window, processed_images, ctx, preview, device_name, alignment_time, fusion_time
                )
            else:
                logger.debug("No operation selected. Please select registration options or fusion method.")

            report = self.alignment_diagnostics[0]
            fallback = any(entry.get("status") == "fallback" for entry in report)
            scale_recovery = tuple(entry for entry in report if entry.get("scale_limit_relaxed"))
            if (
                registration_performed and context is not None and not context["preview"] and not context["roi"]
                and not context.get("substack") and not context.get("stack_outputs") and not context.get("restored_queue_source")
                and window.raw_images is context.get("source_ref") and not stack_changed and not fallback
                and (not scale_recovery or fusion_result is not None) and len(processed_images) == len(context["included"])
            ):
                window.aligned_images = _lazy("core.frame_resolution_cache", "publish_retained_frames")(processed_images, window.aligned_images if reuse == "session" else None)
                window.is_images_aligned, window.last_alignment_options = True, context["alignment_identity"]
                cache_key = context["alignment_key"]
                window.alignment_request_key = (*cache_key, _ECC_SCALE_RECOVERY) if scale_recovery else cache_key
                window.alignment_scale_recovery = scale_recovery
                window.alignment_registration_dispatch = getattr(registration_details, "dispatch", ())
                window.alignment_defect_repair = getattr(self.worker, "defect_repair", ctx.get("cached_defect_repair"))
                refresh_aligned = getattr(window, "_on_cached_alignment_updated", None)
                if callable(refresh_aligned):
                    refresh_aligned()

            timings = getattr(self.worker, "render_timings", None) or {}
            preparation_time, finalization_time = timings.get("preparation_seconds", 0.0), timings.get("finalization_seconds", 0.0)
            processing_time = preparation_time + alignment_time + fusion_time + finalization_time
            started_at = ctx.get("started_at")
            total_time = monotonic() - started_at if started_at is not None else processing_time
            dispatch_time = max(0.0, total_time - processing_time)
            if result_info is not None:
                result_info.update({name: round(s, 3) for name, s in timings.items()})
                result_info.update(elapsed_seconds=round(total_time, 3), dispatch_display_seconds=round(dispatch_time, 3), alignment_reuse=reuse)
            if output_record is not None:
                output_record.elapsed_seconds = total_time
                window.output_manager.refresh_result_info()

            info_lines, completion_notice = self._build_completion_info_lines(
                window, ctx, fusion_result, effective_registration, reuse, registration_details,
                alignment_time, fusion_time, total_time, preparation_time, finalization_time, dispatch_time,
                timings, device_name, preview, compare,
            )
            if not compare and not substack:
                if ctx.get("stack_outputs"):
                    from_substack_count = ctx.get("from_substack_count")
                    summary_prefix = (
                        trans.t("substack_done_with_restack").format(count=from_substack_count) if from_substack_count
                        else trans.t("stack_outputs_done").format(count=len(ctx.get("source_output_names") or ()))
                    )
                else:
                    summary_prefix = trans.t("dialog_completed_title")
                window.statusBar().showMessage(completion_notice + summary_prefix + " · " + " · ".join(info_lines), 15000)
            if fusion_result is not None and not preview and window.output_list.count() > 0:
                newest = window.output_list.item(0)
                if newest is not None:
                    record_for_row = getattr(window.output_manager, "record_for_row", None)
                    record = record_for_row(0) if callable(record_for_row) else None
                    refresh = getattr(window.output_manager, "_refresh_output_tooltip", None)
                    if record is not None and callable(refresh):
                        record.tooltip_details = tuple(info_lines)
                        refresh(0)
                    else:
                        newest.setToolTip("\n".join([newest.text(), ""] + info_lines))

            self.last_result = result_info
            self.last_state = "done" if self.last_result is not None else "error"
            details_obj = getattr(self.worker, "fusion_details", None)
            gpu_fb = bool(getattr(details_obj, "cpu_fallback", False) or getattr(self, "_render_gpu_fallback", False))
            if self.last_state == "error":
                self.last_error = "Render completed without producing a result"
                self._record_render_telemetry(context=context, outcome="failed", device_name=device_name, gpu_fallback=gpu_fb, duration_ms=int(round(total_time * 1000)), error=self.last_error)
            else:
                self._record_render_telemetry(context=context, outcome="success", device_name=getattr(details_obj, "device", None) or device_name, gpu_fallback=gpu_fb, duration_ms=int(round(total_time * 1000)))
                log_action(
                    "render_finished", preview=bool(preview), seconds=round(total_time, 3), alignment_seconds=round(alignment_time, 3),
                    fusion_seconds=round(fusion_time, 3), alignment_reuse=reuse, dispatch_display_seconds=round(dispatch_time, 3),
                    **{name: round(s, 3) for name, s in timings.items()},
                )
        except Exception as exc:
            if not display_committed:
                window._wipe_preview_record = previous_preview_record
            logging.getLogger("openfocus").exception("render failed with exception")
            self.last_state, self.last_error, self.last_result = "error", str(exc), None
            self._record_render_telemetry(context=context, outcome="failed", device_name=device_name, gpu_fallback=bool(getattr(self, "_render_gpu_fallback", False)), error=exc)
            if getattr(self, "_render_interactive", True):
                show_message_box(window, trans.t("msg_error"), trans.t("msg_proc_error"), str(exc), QMessageBox.Icon.Critical)
        finally:
            finished_queue_job = self._active_queue_job
            if not substack:
                self._active_queue_job = None
            self._dispose_worker()
            if not compare and not substack:
                self._restore_ui_controls()
            self._hide_progress_bar(produced_output=self.last_state == "done" and (fusion_result is not None or (effective_registration and not preview)))
            if self.last_state == "done" and fusion_result is not None:
                self._notify_gallery("on_fusion_completed", fusion_result, interactive=getattr(self, "_render_interactive", True), is_preview=bool(preview), is_compare=bool(compare or substack))
            else:
                self._notify_gallery("on_render_ended")
            if ctx.get("from_substack_count"):
                self._record_substack_telemetry("success" if self.last_state == "done" else "failed")
            if substack:
                if self.last_state != "done" or output_record is None:
                    self._active_queue_job = None
                    self._abort_substack_run()
                    if finished_queue_job is not None:
                        self._notify_queue("notify_job_failed", finished_queue_job.job_id, self.last_error or trans.t("msg_proc_error"))
                else:
                    self._substack_results.append(output_record)
                    if finished_queue_job is not None:
                        finished_queue_job.result_output_ids.append(output_record.output_id)
                    if self._substack_queue:
                        self._queue_next_substack()
                    else:
                        self._finish_substack_run()
            elif finished_queue_job is not None:
                if self.last_state == "done":
                    self._notify_queue("notify_job_completed", finished_queue_job.job_id, result_name=output_record.label if output_record is not None else "", result_output_id=output_record.output_id if output_record is not None else "")
                else:
                    self._notify_queue("notify_job_failed", finished_queue_job.job_id, self.last_error or trans.t("msg_proc_error"))
            elif compare:
                if self._compare_queue:
                    self._queue_next_compare()
                else:
                    self._finish_compare_run()
            else:
                self._notify_queue_idle()

    def _render_context_kwargs(self, context, compare, registration_performed):
        ctx = context or {}
        return dict(
            filenames=ctx.get("filenames") or list(self.window.image_filenames or []),
            algorithm=(self._compare_current if compare else None) or ctx.get("algorithm") or self.window.current_fusion_method(),
            alignment_options=ctx.get("alignment_options"),
            aligned=bool(registration_performed or (ctx.get("roi") and ctx.get("aligned"))),
            roi_rect=ctx.get("roi_rect"), frame_ids=ctx.get("frame_ids"), roi_mode=ctx.get("roi_mode"),
            source_indices=ctx.get("included"), source_revision=ctx.get("source_revision", 0),
            source_content_revision=ctx.get("source_content_revision"), parameters=ctx.get("parameters"),
            pixel_size_um=ctx.get("pixel_size_um"), source_px_um=ctx.get("source_px_um"),
            source_scale_factor=ctx.get("source_scale_factor", 1.0), icc_profile=ctx.get("icc_profile", b""),
            fusion_color=ctx.get("fusion_color"), source_exif=(ctx.get("frame_exif") or (b"",))[0],
            frame_exif=ctx.get("frame_exif"), frame_icc_profiles=ctx.get("frame_icc_profiles"),
            rendered_depth=getattr(self.worker, "rendered_depth", None), fusion_details=getattr(self.worker, "fusion_details", None),
            registration_details=ctx.get("registration_details"), linear_dng_metadata=ctx.get("linear_dng_metadata"), source_paths=ctx.get("source_paths"),
        )

    def _context_ready(self, worker, result, error):
        if worker is not self.context_worker or not isinstance(self._context_candidate, tuple):
            return
        if getattr(self, "_closing", False):
            self._context_candidate = self.context_worker = None
            return
        args = self._context_candidate
        if self._stack_changed_since(self._render_context):
            self._context_candidate, self.context_worker = {"context": None, "error": None}, None
            try:
                self.on_render_finished(*args)
            finally:
                self._context_candidate = None
            return
        if getattr(worker, "is_cancelled", False) or (error and error.startswith("CANCELLED")):
            self._context_candidate = self.context_worker = None
            self.on_render_error("CANCELLED: render cancelled")
            return
        self._context_candidate, self.context_worker = {"context": result, "error": error}, None
        try:
            self.on_render_finished(*args)
        finally:
            self._context_candidate = None

    def _context_worker_finished(self, worker):
        self._retiring_context_workers.discard(worker)
        worker.deleteLater()

    def _publish_aligned_stack(self, window, frames):
        try:
            from controllers.output_manager import publish_aligned_stack

            ctx = self._render_context or {}
            frame_exif = tuple(ctx.get("frame_exif") or ())
            record = publish_aligned_stack(
                window, frames, filenames=ctx.get("filenames"), icc_profile=ctx.get("icc_profile", b""),
                linear_dng_metadata=ctx.get("linear_dng_metadata"), source_exif=frame_exif[0] if frame_exif else b"",
                frame_exif=frame_exif, frame_icc_profiles=ctx.get("frame_icc_profiles"),
                registration_details=ctx.get("registration_details"), source_frames=ctx.get("comparison_source"),
                source_indices=ctx.get("included"), alignment_options=ctx.get("alignment_options"),
                source_revision=ctx.get("source_revision", 0), source_paths=ctx.get("source_paths", ()),
                frame_ids=() if ctx.get("restored_queue_source") else None, detached_source=bool(ctx.get("restored_queue_source")),
            )
            refresh_wipe(window)
            return record
        except Exception as exc:
            logging.getLogger("openfocus").warning("could not publish the aligned stack: %s", exc)

    def _dispose_worker(self) -> None:
        worker, self.worker = self.worker, None
        retiring = getattr(self, "_retiring_workers", None)
        if retiring is None:
            retiring = self._retiring_workers = set()
        retire_qthread(worker, retiring)

    def _progress_widgets(self):
        bar = getattr(self, "_status_bar_progress", None)
        if bar is None:
            sb, label, bar = self.window.statusBar(), QLabel(), QProgressBar()
            bar.setFixedWidth(180)
            bar.setFixedHeight(14)
            bar.setTextVisible(False)
            sb.add_activity(label)
            sb.add_activity(bar)
            label.hide()
            bar.hide()
            self._status_bar_progress, self._status_bar_label = bar, label
        return bar, self._status_bar_label

    def _show_progress_bar(self, text: str) -> None:
        if not getattr(self, "_render_active", False):
            self._render_active = True
            signals = getattr(self, "signals", None)
            if signals is not None:
                signals.render_started.emit()
        try:
            bar, label = self._progress_widgets()
            _lazy("ui.progress", "show_waiting")(bar)
            label.setText(text)
            label.show()
            estimate = (self._render_context or {}).get("memory_estimate")
            label.setToolTip(self._memory_details(estimate) if estimate else "")
            bar.show()
            self.window.statusBar().setVisible(True)
        except Exception:
            logger.debug("progress bar show failed", exc_info=True)

    def _hide_progress_bar(self, *, produced_output: bool = False) -> None:
        bar = getattr(self, "_status_bar_progress", None)
        if bar is not None:
            bar.hide()
            self._status_bar_label.hide()
        if getattr(self, "_render_active", False):
            self._render_active = False
            signals = getattr(self, "signals", None)
            if signals is not None:
                signals.render_finished.emit(produced_output)

    def _cancel_worker(self) -> None:
        worker = self.worker
        if worker is None:
            return
        cancel = getattr(worker, "cancel", None)
        if callable(cancel):
            cancel()
        else:
            worker.is_cancelled = True

    def on_render_cpu_fallback(self, reasons: tuple) -> None:
        self._render_gpu_fallback = True
        if not self._render_is_cancelling():
            self.window.statusBar().showMessage(trans.t("render_gpu_cpu_fallback") + (f" {reasons[-1]}" if reasons else ""), 15000)

    def on_render_stage(self, stage: str) -> None:
        self._render_progress_stage = stage
        text = trans.t("depth_cancelling") if self._render_is_cancelling() else trans.t(_RENDER_STAGE_KEYS.get(stage, "render_progress"))
        self._control_progress, self._progress_first_t, self._progress_last_t = None, monotonic(), None
        self._show_progress_bar(text)
        self._notify_gallery("on_render_progress", 0, 0, text)
        if self._active_queue_job is not None:
            self._notify_queue("notify_job_progress", self._active_queue_job.job_id, self._active_queue_job.progress, text)

    def on_render_progress(self, done: int, total: int) -> None:
        if total <= 0:
            return
        if self._render_is_cancelling():
            self.on_render_stage("cancelling")
            return
        self._control_progress, done = (int(done), int(total)), min(max(0, done), total)
        bar = getattr(self, "_status_bar_progress", None)
        if bar is not None:
            if sip.isdeleted(bar):
                return
            bar.setRange(0, int(total))
            bar.setValue(int(done))
        now, last = monotonic(), getattr(self, "_progress_last_t", None)
        if last is None or now - last > 0.25 or done == total:
            self._progress_last_t, pct, eta = now, done * 100 // total, ""
            first = getattr(self, "_progress_first_t", None)
            if first is not None and 2 <= done < total and now - first >= 0.8:
                eta = f" · ~{ceil((now - first) / done * (total - done))}s"
            text = f"{trans.t(_RENDER_STAGE_KEYS.get(getattr(self, '_render_progress_stage', None), 'render_progress'))} {pct}% ({done}/{total}){eta}"
            label = getattr(self, "_status_bar_label", None)
            if label is not None:
                label.setText(text)
            self._notify_gallery("on_render_progress", done, total, text)
            if self._active_queue_job is not None:
                job = self._active_queue_job
                plan = job.options.get("substack_plan")
                if plan is not None:
                    count = len(plan["ranges"])
                    pct = max(job.progress, min(99, (100 * len(job.result_output_ids) + pct) // (count + (plan["auto_restack"] and count > 1))))
                self._notify_queue("notify_job_progress", job.job_id, pct, text)

    def _finish_compare_run(self) -> None:
        window = self.window
        self._clear_compare_state()
        self._restore_ui_controls()
        failures = list(getattr(self, "_compare_failures", []))
        done = self._compare_total - len(failures)
        self._record_compare_telemetry(outcome="success" if done > 0 else "failed", error=failures[0][1] if failures and done == 0 else None)
        window.statusBar().showMessage(trans.t("msg_compare_done").format(count=done), 10000)
        if isinstance(window, QWidget):
            QApplication.alert(window)
        play_completion_sound(bool(getattr(window, "render_complete_sound", True)))
        if failures and getattr(self, "_render_interactive", True):
            details = "\n".join(f"{self.algo_display_name(m)}: {r}" for m, r in failures)
            show_message_box(window, trans.t("msg_warning"), trans.t("msg_compare_skipped").format(done=done, total=self._compare_total), details, QMessageBox.Icon.Warning)
        self._notify_queue_idle()

    def on_render_error(self, error_message: str) -> None:
        self.dismiss_live_preview()
        window = self.window
        self._notify_gallery("on_render_ended")
        if getattr(self, "_compare_cancelling", False) or getattr(self, "_substack_cancelling", False) or bool(getattr(self.worker, "is_cancelled", False)):
            error_message = "CANCELLED: render cancelled"
        try:
            stack_changed = self._stack_changed_since(self._render_context)
        except Exception:
            stack_changed = False
        context, is_cancelled_error = self._render_context or {}, error_message.startswith("CANCELLED")
        self.alignment_diagnostics = (
            list(getattr(self.worker, "alignment_report", None) or []) if not is_cancelled_error else [],
            list(context.get("filenames", [])), list(context.get("included", [])),
        )
        self._capture_performance_report()
        if not is_cancelled_error and getattr(self.worker, "failure_category", None) in ("resource_limit", "memory"):
            estimate = context.get("memory_estimate")
            if estimate:
                error_message += "\n\n" + self._memory_details(estimate)
            error_message += "\n\n" + self._memory_guidance(estimate)
        self._preview_mode, self._render_context = False, None
        failed_queue_job, self._active_queue_job = self._active_queue_job, None
        self._record_render_telemetry(
            context=context, outcome="cancelled" if is_cancelled_error else "failed",
            gpu_fallback=bool(getattr(self, "_render_gpu_fallback", False)), error=None if is_cancelled_error else error_message,
        )
        self._dispose_worker()

        if getattr(self, "_compare_mode", False) and not is_cancelled_error:
            if stack_changed:
                self._abort_compare_run()
                self.last_state, self.last_error = "discarded", trans.t("msg_render_stack_changed")
                self.last_result = self._control_progress = None
                self._restore_ui_controls()
                self._hide_progress_bar()
                window.statusBar().showMessage(self.last_error, 8000)
                return
            method = self._compare_current or "?"
            logging.getLogger("openfocus").warning("compare run: %s failed, continuing: %s", method, error_message)
            self._compare_failures.append((method, str(error_message)))
            self.last_error, self._control_progress = str(error_message), None
            self._hide_progress_bar()
            if self._compare_queue:
                self._queue_next_compare()
            else:
                self.last_state, self.last_result = "error", None
                self._finish_compare_run()
            return
        if getattr(self, "_compare_mode", False):
            self._clear_compare_state()
            self._record_compare_telemetry(outcome="cancelled")
        if getattr(self, "_substack_mode", False) or context.get("from_substack_count"):
            self._record_substack_telemetry("cancelled" if is_cancelled_error else "failed")
            self._clear_substack_run()

        self._restore_ui_controls()
        self._control_progress = None
        if is_cancelled_error:
            self.last_state, self.last_result, self.last_error = "cancelled", None, None
            self._hide_progress_bar()
            window.statusBar().showMessage(trans.t("msg_render_cancelled"), 4000)
            if failed_queue_job is not None:
                self._notify_queue("notify_job_cancelled", failed_queue_job.job_id)
            else:
                self._notify_queue_idle()
            return

        self.last_error, self.last_state, self.last_result = str(error_message), "error", None
        self._hide_progress_bar()
        logging.getLogger("openfocus").warning("render failed: %s", error_message)
        if failed_queue_job is not None:
            detail = _alignment_detail(*self.alignment_diagnostics) or str(error_message)
            window.statusBar().showMessage(f"{trans.t('msg_error')}: {detail}", 8000)
            self._notify_queue("notify_job_failed", failed_queue_job.job_id, detail)
            return
        if getattr(self, "_render_interactive", True):
            show_message_box(window, trans.t("msg_error"), trans.t("msg_proc_error"), _alignment_detail(*self.alignment_diagnostics) or error_message, QMessageBox.Icon.Critical)
        self._notify_queue_idle()
