"""Result commit, alignment publication, telemetry, and error handling mixin for RenderManager."""
from __future__ import annotations

import logging
from time import monotonic
from typing import Any, List, Optional

from PyQt6.QtWidgets import QApplication, QMessageBox

from controllers._manager_common import refresh_wipe
from controllers._render_helpers import (
    _ECC_SCALE_RECOVERY,
    _alignment_detail,
    _clear_output_selection,
    _lazy,
    _rm_attr,
    _set_window_registration_state,
)
from core.algorithms import get_registration
from locales import trans
from ui.display_profiles import display_profile_for
from ui.ui_utils import show_message_box
from utils import recovery
from utils.logging_setup import get_logger, log_action
from utils.sound_notify import play_completion_sound

logger = get_logger(__name__)


class _RenderCompletionMixin:
    """Render completion commit, provenance worker lifecycle, stale discard, and error reporting."""

    def _capture_performance_report(self) -> None:
        report = getattr(self.worker, "performance_report", None)
        if report:
            self.performance_report = report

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
            duration_ms = int(round((_rm_attr("monotonic", monotonic)() - ctx["started_at"]) * 1000))
        err_code = error if outcome == "failed" else None
        record_feature_event(
            feature=feature, outcome=outcome, source="gui", fusion_method=fusion_method, align_method=ctx.get("alignment_method"),
            compute_backend=device_name, gpu_fallback=gpu_fallback, duration_ms=duration_ms, error_code=err_code, **profile,
        )
        if ctx.get("roi"):
            record_feature_event(feature="roi", outcome=outcome, source="gui", duration_ms=duration_ms, error_code=err_code, **profile)
        if outcome == "success" and (ctx.get("parameters") or {}).get("exposure_match"):
            record_feature_event(feature="exposure_match", outcome="success", source="gui", duration_ms=duration_ms, **profile)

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
                for k in ("roi_rect", "roi_mode", "pixel_size_um", "source_px_um", "source_scale_factor", "rendered_depth", "source_exclusions"):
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
        _rm_attr("QApplication", QApplication).alert(window)
        if not preview and not compare:
            _rm_attr("play_completion_sound", play_completion_sound)(bool(getattr(window, "render_complete_sound", True)))
        _rm_attr("recovery", recovery).write_snapshot(window)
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
            from ui.qt_image_utils import cv2_to_pixmap
            profile_for = _rm_attr("display_profile_for", display_profile_for)
            pixmap = _rm_attr("cv2_to_pixmap", cv2_to_pixmap)(
                display, icc_profile=profiles[0] if metadata is None else b"", apply_icc=managed,
                display_profile=profile_for(window) if managed else b"",
            )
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
                from ui.workers import RenderContextWorker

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
                cached_frames = getattr(self.worker, "cache_aligned_images", None)
                window.aligned_images = _lazy("core.frame_resolution_cache", "publish_retained_frames")(
                    processed_images if cached_frames is None else cached_frames,
                    window.aligned_images if reuse == "session" else None)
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
            total_time = _rm_attr("monotonic", monotonic)() - started_at if started_at is not None else processing_time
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
                _rm_attr("log_action", log_action)(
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
                _rm_attr("show_message_box", show_message_box)(window, trans.t("msg_error"), trans.t("msg_proc_error"), str(exc), QMessageBox.Icon.Critical)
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
            source_exclusions=getattr(self.worker, "source_exclusions", None),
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
            _rm_attr("show_message_box", show_message_box)(window, trans.t("msg_error"), trans.t("msg_proc_error"), _alignment_detail(*self.alignment_diagnostics) or error_message, QMessageBox.Icon.Critical)
        self._notify_queue_idle()
