"""Progress bar, live preview polling, worker cancellation, and UI state mixin for RenderManager."""
from __future__ import annotations

from math import ceil
from time import monotonic

from PyQt6 import sip
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QApplication, QLabel, QProgressBar

from controllers._manager_common import retire_qthread
from controllers._render_helpers import _RENDER_STAGE_KEYS, _lazy, _rm_attr
from locales import trans
from utils.logging_setup import get_logger

logger = get_logger(__name__)


class _RenderProgressMixin:
    """Status progress bar, live fusion preview polling, cancellation, and control enablement."""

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
            align_crop = getattr(window, "is_align_crop_selected", lambda: False)()
            stack_crop = align_crop or getattr(window, "is_crop_only_selected", lambda: False)()
            reason = "" if stack_crop else self._render_lock_reason()
            render_enabled, render_text = not reason, trans.t("btn_render")
            hint_key = "action_align_crop_stack_hint" if align_crop else "action_center_crop_stack_hint"
            render_tip = trans.t(hint_key) if stack_crop else reason
            cmp_reason = trans.t(hint_key) if stack_crop else self._alignment_lock_reason()
            self._set_compare_button("disabled" if cmp_reason else "idle", cmp_reason)
        if render is not None:
            render.setEnabled(render_enabled)
            render.setText(render_text)
            if render_tip is not None:
                render.setToolTip(render_tip)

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
        self._control_progress, self._progress_first_t, self._progress_last_t = None, _rm_attr("monotonic", monotonic)(), None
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
        now, last = _rm_attr("monotonic", monotonic)(), getattr(self, "_progress_last_t", None)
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
            if frame[5] == _lazy("core.fusion_live_preview", "PREVIEW_MODE_RGB"):
                pixels = _lazy("core.raw_look", "finish_bgr8")(frame[0], frame[1], frame[2], context.get("icc_profile", b""))
                frame = (pixels, *frame[1:])
            page.show_frame(*frame)
            window.view_stack.setCurrentWidget(page)
            if frame[5] != _lazy("core.fusion_live_preview", "PREVIEW_MODE_TILES"):
                rows, index = context["live_source_rows"], frame[3] - 1
                if not self._live_preview_user_selected and 0 <= index < len(rows) and not _rm_attr("QApplication", QApplication).mouseButtons():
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
