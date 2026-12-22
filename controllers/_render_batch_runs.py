"""Compare-all, substack, and stack-selected-outputs orchestration mixin for RenderManager."""
from __future__ import annotations

from collections import deque
from copy import deepcopy
from time import monotonic
from typing import Any

from PyQt6.QtWidgets import QApplication, QMessageBox, QWidget

from controllers._manager_common import record_feature
from controllers._render_helpers import _lazy, _rm_attr
from core.algorithms import fusion_algorithms
from core.experimental import alignment_is_locked
from locales import trans
from ui.ui_utils import show_message_box, show_warning_box
from utils.image_utils import srgb_icc_profile
from utils.sound_notify import play_completion_sound


class _RenderBatchRunsMixin:
    """Multi-pass render orchestration: compare-all, substacks, and stacking selected outputs."""

    def _stop_compare_timer(self) -> None:
        self._stop_chain_timer("_compare_chain_timer")

    def _queue_next_compare(self) -> None:
        self._queue_chain_step("_compare_chain_timer", "_compare_token", 400, self._start_next_compare)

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
                _rm_attr("show_warning_box", show_warning_box)(window, trans.t("substack_dialog_title"), trans.t("substack_need_frames"))
            return "no_frames"
        if (getattr(window, "is_stack_crop_selected", None) or getattr(window, "is_crop_only_selected", lambda: False))() or window.current_fusion_method() == "none":
            if interactive:
                _rm_attr("show_warning_box", show_warning_box)(window, trans.t("substack_dialog_title"), trans.t("substack_need_fusion_method"))
            return "no_fusion_method"
        reason = self._render_lock_reason()
        if reason:
            if interactive:
                _rm_attr("show_warning_box", show_warning_box)(window, trans.t("msg_error"), reason)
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
            _rm_attr("QApplication", QApplication).alert(window)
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
                _rm_attr("show_warning_box", show_warning_box)(window, trans.t("action_stack_selected_outputs"), trans.t("stack_outputs_need_two"))
            return "no_frames"
        method = _queue_item.method if _queue_item is not None else window.current_fusion_method()
        if method == "none":
            if interactive:
                _rm_attr("show_warning_box", show_warning_box)(window, trans.t("action_stack_selected_outputs"), trans.t("stack_outputs_need_fusion_method"))
            return "no_fusion_method"
        reason = _lazy("ui.algorithm_combo", "desktop_fusion_lock_reason")(window, method)
        if reason:
            if interactive:
                _rm_attr("show_warning_box", show_warning_box)(window, trans.t("msg_error"), reason)
            return "unavailable"

        linear_metas = [getattr(rec, "linear_dng_metadata", None) for rec in valid_records]
        if all(meta is not None for meta in linear_metas):
            shared_linear_metadata, raw_images = deepcopy(linear_metas[0]), [rec.image for rec in valid_records]
        else:
            shared_linear_metadata = None
            from utils.linear_dng import develop_linear
            raw_images = _lazy("ui.frame_pixels", "run_pixel_worker")(self.window, "OpenFocus", lambda: [develop_linear(_lazy("core.source_frames", "resolve_frame")(rec.image), meta) if meta is not None else rec.image for rec, meta in zip(valid_records, linear_metas)])

        from core.substack_utils import prepare_output_images_for_stacking
        from constants import ALIGN_DEFAULT

        prepared_images, needs_alignment = _lazy("ui.frame_pixels", "run_pixel_worker")(self.window, "OpenFocus", lambda: prepare_output_images_for_stacking(raw_images))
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
        if (getattr(window, "is_stack_crop_selected", None) or getattr(window, "is_crop_only_selected", lambda: False))():
            return
        if len(window.effective_stack()[0]) < 2:
            _rm_attr("show_warning_box", show_warning_box)(window, trans.t("msg_no_images_title"), trans.t("msg_render_need_images_text"))
            return
        reason = self._alignment_lock_reason()
        if reason:
            _rm_attr("show_warning_box", show_warning_box)(window, trans.t("experimental_label"), reason)
            return

        ai_available = _rm_attr("is_ai_fusion_available")()
        methods = [spec.id for spec in _rm_attr("fusion_algorithms", fusion_algorithms)() if not _lazy("ui.algorithm_combo", "fusion_lock_reason")(spec, window, ai_available)]
        from utils.feature_telemetry import is_feature_telemetry_enabled, profile_stack_inputs

        if is_feature_telemetry_enabled():
            compare_frames, _compare_names, compare_idx = window.effective_stack()
            compare_paths = tuple(window.image_source_paths[i] for i in compare_idx if 0 <= i < len(getattr(window, "image_source_paths", ()) or ()))
            self._compare_started_at = _rm_attr("monotonic", monotonic)()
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

    def _finish_compare_run(self) -> None:
        window = self.window
        self._clear_compare_state()
        self._restore_ui_controls()
        failures = list(getattr(self, "_compare_failures", []))
        done = self._compare_total - len(failures)
        self._record_compare_telemetry(outcome="success" if done > 0 else "failed", error=failures[0][1] if failures and done == 0 else None)
        window.statusBar().showMessage(trans.t("msg_compare_done").format(count=done), 10000)
        if isinstance(window, QWidget):
            _rm_attr("QApplication", QApplication).alert(window)
        _rm_attr("play_completion_sound", play_completion_sound)(bool(getattr(window, "render_complete_sound", True)))
        if failures and getattr(self, "_render_interactive", True):
            details = "\n".join(f"{self.algo_display_name(m)}: {r}" for m, r in failures)
            _rm_attr("show_message_box", show_message_box)(
                window, trans.t("msg_warning"), trans.t("msg_compare_skipped").format(done=done, total=self._compare_total),
                details, QMessageBox.Icon.Warning,
            )
        self._notify_queue_idle()
