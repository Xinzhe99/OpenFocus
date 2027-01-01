from collections import deque
from copy import deepcopy
import os
from time import monotonic as monotonic
from typing import Any, Optional

from PyQt6 import sip
from PyQt6.QtCore import QObject, QRectF, QTimer
from PyQt6.QtWidgets import QApplication as QApplication, QDialog

from constants import RESOURCE_PREFERENCE_DEFAULT
from controllers._manager_common import exec_message_box as exec_message_box
from controllers._render_batch_runs import _RenderBatchRunsMixin
from controllers._render_completion import _RenderCompletionMixin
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
    _raw_develop_key as _raw_develop_key,
    _with_queued_develop as _with_queued_develop,
    run_align_crop_render as _run_align_crop_render_impl,
    run_crop_only_render as _run_crop_only_render_impl,
)
from controllers._render_preflight import _RenderPreflightMixin
from controllers._render_progress import _RenderProgressMixin
from core.algorithms import (
    ALIGN_CROP_ALIGNMENT,
    CROP_ONLY_ALIGNMENT,
    alignment_steps,
    fusion_algorithms as fusion_algorithms,
    get_fusion,
)
from locales import trans
from ui.display_profiles import display_profile_for as display_profile_for
from ui.ui_utils import show_message_box as show_message_box, show_warning_box as show_warning_box
from utils import recovery as recovery
from utils.logging_setup import get_logger, log_action as log_action
from utils.output_sharpen import DEFAULT_SHARPEN_STRENGTH
from utils.sound_notify import play_completion_sound as play_completion_sound

logger = get_logger(__name__)


def __getattr__(name):
    """Keep render dependencies importable without loading them at GUI startup."""
    if name == "cv2_to_pixmap":
        from ui.qt_image_utils import cv2_to_pixmap as dependency
    elif name == "RenderProcessWorker":
        from ui.workers.render_process import RenderProcessWorker as dependency
    elif name == "ROIRenderOptionsDialog":
        from dialogs import ROIRenderOptionsDialog as dependency
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = dependency
    return dependency


def is_ai_fusion_available():
    """AI-fusion availability gate resolved at call time so module import stays light."""
    return _lazy("core.multi_focus_fusion", "is_ai_fusion_available")()


class RenderManager(
    _RenderPreflightMixin,
    _RenderBatchRunsMixin,
    _RenderProgressMixin,
    _RenderCompletionMixin,
):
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
        from ui._main_hooks import peek_lazy_attr
        queue = peek_lazy_attr(self.window, "render_queue", "_render_queue_instance")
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

    def _alignment_key(self, included, method=None, *, queue_item=None):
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
            _raw_develop_key((window.raw_images[i] for i in included), opts.get("raw_develop")),
            auto_defect_repair, "reverse-registration-v1" if reverse_registration else None,
        )

    def capture_queued_roi(self, item):
        from core.render_queue import QueuedROISnapshot

        window, frames = self.window, getattr(self.window, "roi_aligned_images", ())
        if (
            not getattr(window, "roi_mode_active", False) or not frames
            or getattr(window, "roi_source_revision", None) != getattr(window, "source_revision", 0)
            or tuple(getattr(window, "roi_included_indices", None) or ()) != item.frame_indices
            or getattr(window, "roi_alignment_key", None) != self._alignment_key(item.frame_indices, queue_item=item)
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

    def _notify_queue_idle(self, *, defer: bool = True) -> None:
        from ui._main_hooks import peek_lazy_attr
        queue = peek_lazy_attr(self.window, "render_queue", "_render_queue_instance")
        if queue is None or self._queue_idle_scheduled or not queue.pending_count():
            return
        self._queue_idle_scheduled = True

        def drain():
            self._queue_idle_scheduled = False
            if not (isinstance(queue, QObject) and sip.isdeleted(queue)) and not self.is_pipeline_busy():
                queue.notify_pipeline_idle()

        if defer:
            QTimer.singleShot(0, drain)
        else:
            drain()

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

    def start_align_crop_stack(self) -> str:
        if self.is_pipeline_busy():
            self._start_status = "busy"
            return "busy"
        self._render_pending = True
        try:
            frames, names, included = self.window.effective_stack()
            self._start_status = "started"
            _run_align_crop_render_impl(self, frames, names, included, None, None, True)
            return self._start_status
        finally:
            self._render_pending = False
            self._notify_queue_idle()

    def _run_crop_only_render(self, stack_images, stack_filenames, included_idx, restored, queue_item, interactive) -> None:
        _run_crop_only_render_impl(self, stack_images, stack_filenames, included_idx, restored, queue_item, interactive)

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
        exposure_match = bool((queue_item.options or {}).get("exposure_match", True)) if queue_item is not None else (
            False if need_fusion else _brightness_option(window, "exposure_match", method))
        publish_cached_alignment = (
            not need_fusion and not exposure_match and bool(requested_steps) and reusable and not collect_report
            and not is_substack and not is_stack_outputs and frozen_roi is None
            and not getattr(window, "roi_mode_active", False) and not preview_requested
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
        align_crop = (
            queue_item.align_method == ALIGN_CROP_ALIGNMENT if queue_item is not None
            else force_algorithm is None and not is_substack and not is_stack_outputs and getattr(window, "is_align_crop_selected", lambda: False)()
        )
        if crop_only or align_crop:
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
        if align_crop:
            _run_align_crop_render_impl(self, stack_images, stack_filenames, included_idx, restored, queue_item, interactive)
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
        queued_develop = queue_options.get("raw_develop")
        develop = _lazy("core.raw_develop", "RawDevelopSettings").from_dict(queued_develop) if queued_develop else _lazy("core.raw_develop", "load_saved_raw_develop_settings")()
        if not is_stack_outputs and linear_metadata is None:
            frame_profiles = _lazy("core.raw_develop", "developed_profiles")(stack_images, frame_profiles, develop)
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
                else _lazy("core.image_loader", "common_profile_values")(frame_profiles) if restored is not None or len(profiles) == len(window.raw_images or ()) else b""
            ),
            "linear_dng_metadata": deepcopy(linear_metadata),
            "source_paths": restored.paths[span] if restored is not None else () if is_stack_outputs else tuple(
                window.image_source_paths[i] for i in included_idx if 0 <= i < len(getattr(window, "image_source_paths", ()) or ())
            ),
            "frame_exif": restored.exifs[span] if restored is not None else () if is_stack_outputs else self._source_exif_snapshot(included_idx),
            "frame_icc_profiles": frame_profiles, "fusion_color": fusion_color, "raw_develop": develop,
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
            alignment_roi=alignment_roi, fusion_masks=fusion_masks, fusion_color=fusion_color,
            linear_metadata=self._render_context["linear_dng_metadata"], **worker_kwargs,
        )
        self.worker.storage_directory, self.worker.live_preview_requested = storage_override, live_preview
        self.worker.raw_develop = self._render_context["raw_develop"]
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
