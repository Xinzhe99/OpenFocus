"""Render queue, batch processing, and watch-folder bridge mixin for OpenFocus."""
import os

from PyQt6 import sip
from PyQt6.QtWidgets import QDialog

from core.algorithms import (
    ALIGN_CROP_ALIGNMENT,
    CROP_ONLY_ALIGNMENT,
    STACK_CROP_ALIGNMENTS,
    desktop_registration_parameters,
    resolve_fusion_parameters,
)
from locales import trans
from ui._main_hooks import peek_lazy_attr, raise_and_focus, show_warning_box
from ui.algorithm_combo import desktop_alignment_lock_reason, desktop_fusion_lock_reason
from utils.output_sharpen import DEFAULT_SHARPEN_STRENGTH


class QueueBatchBridgeMixin:
    """Render queue enqueue/dialog wiring, batch dialog handoff, and watch-folder launcher."""

    def show_contact_info(self):
        from dialogs.about import ContactInfoDialog
        from dialogs._community_layout import show_community_dialog
        show_community_dialog(self, ContactInfoDialog)

    def show_watch_folder_dialog(self) -> None:
        from dialogs.watch_folder import WatchFolderDialog
        if (dialog := getattr(self, "_watch_folder_dialog", None)) is not None:
            try:
                dialog.apply_theme(getattr(self, "ui_theme", "light"))
                raise_and_focus(dialog)
                return
            except RuntimeError:
                self._watch_folder_dialog = None
        dialog = self._watch_folder_dialog = WatchFolderDialog(self, theme=getattr(self, "ui_theme", "light"))
        raise_and_focus(dialog)

    def enqueue_render_job(
        self, *, method: str | None = None, align_method: str | None = None,
        method_params: dict | None = None, align_params: dict | None = None,
        frame_indices=None, options: dict | None = None, label: str | None = None,
        interactive: bool = True,
    ) -> str | None:
        """Capture a render snapshot and enqueue it onto the background queue."""
        from copy import deepcopy
        from core.render_queue import RenderQueueItem, format_queue_job_label
        from controllers.render_queue_store import capture_source

        def _fail(title_key: str, message: str):
            if interactive:
                show_warning_box(self, trans.t(title_key), message)
                return None
            raise ValueError(message)

        queue = self.render_queue
        if self._render_queue_store.blocked_storage:
            return _fail("render_queue_title", trans.t("render_queue_storage_blocked"))
        resolved_align = align_method
        if resolved_align is None:
            if method is None and getattr(self, "is_align_crop_selected", lambda: False)():
                resolved_align = ALIGN_CROP_ALIGNMENT
            elif method is None and self.is_crop_only_selected():
                resolved_align = CROP_ONLY_ALIGNMENT
            else:
                resolved_align = self.current_alignment_method()
        stack_crop = resolved_align in STACK_CROP_ALIGNMENTS
        resolved_method = "none" if stack_crop else (method if method is not None else self.current_fusion_method())
        if options and "substack_plan" in options and resolved_method == "none":
            return _fail("substack_dialog_title", trans.t("substack_need_fusion_method"))
        lock_reason = desktop_fusion_lock_reason(self, resolved_method) or desktop_alignment_lock_reason(self, resolved_align)
        if lock_reason:
            return _fail("msg_error", lock_reason)

        resolved_indices = tuple(int(i) for i in frame_indices) if frame_indices is not None else tuple(self.included_indices())
        raw_count = len(self.raw_images or ())
        if len(resolved_indices) < (1 if stack_crop else 2) or any(i < 0 or i >= raw_count for i in resolved_indices):
            if interactive:
                show_warning_box(self, trans.t("msg_no_images_title"),
                                 trans.t("center_crop_stack_empty" if stack_crop else "msg_render_need_images_text"))
            return None

        if stack_crop:
            method_for_exposure = self.current_fusion_method() if callable(getattr(self, "current_fusion_method", None)) else "none"
            getter = getattr(self, "brightness_option_for", None)
            resolved_method_params, resolved_align_params = {}, {}
            resolved_options = {
                "exposure_match": bool(getter("exposure_match", method_for_exposure)) if callable(getter)
                else bool(getattr(self, "exposure_match", True)),
                "exposure_reference_index": getattr(self, "exposure_reference_index", None),
                "exposure_match_rgb": bool(getattr(self, "exposure_match_rgb", False)),
            }
        else:
            resolved_method_params = (
                resolve_fusion_parameters(resolved_method, method_params)
                if method_params is not None and resolved_method != "none"
                else self.fusion_parameters_for(resolved_method)
            )
            resolved_align_params = (
                desktop_registration_parameters(resolved_align, align_params) if align_params is not None
                else self.registration_parameters_for(resolved_align)
            )
            resolved_options = {
                "exposure_match": bool(self.brightness_option_for("exposure_match", resolved_method)),
                "exposure_reference_index": getattr(self, "exposure_reference_index", None),
                "exposure_match_rgb": bool(getattr(self, "exposure_match_rgb", False)),
                "auto_defect_repair": bool(getattr(self, "auto_defect_repair", False)),
                "base_correct": bool(self.brightness_option_for("base_correct", resolved_method)),
                "reverse_order": bool(getattr(self, "stack_reverse_order", False)),
                "sharpen_output": bool(getattr(self, "sharpen_output", False)),
                "sharpen_strength": getattr(self, "sharpen_strength", DEFAULT_SHARPEN_STRENGTH),
                "preview": False,
                **{k: getattr(self, k, None) for k in (
                    "alignment_roi", "reg_downscale_width", "tile_enabled", "tile_block_size",
                    "tile_overlap", "tile_threshold", "sensor_denoise", "defect_mask_path",
                    "collect_alignment_report", "thread_count", "resource_preference",
                    "ai_batch_size", "use_gpu", "profile_performance")},
            }
            if options:
                resolved_options.update(deepcopy(options))
            if "substack_plan" in resolved_options:
                from core.substack_utils import read_substack_plan
                resolved_options["substack_plan"] = read_substack_plan(
                    resolved_options["substack_plan"], len(resolved_indices))
            if resolved_options.get("defect_mask_path"):
                resolved_options["defect_mask_path"] = os.path.abspath(resolved_options["defect_mask_path"])
            if self.fusion_masks:
                resolved_options["fusion_masks"] = {
                    row: self.fusion_masks[row] for row in resolved_indices if row in self.fusion_masks}

        from dataclasses import asdict
        from core.raw_develop import load_saved_raw_develop_settings
        from core.source_frames import SourceFrame
        if any(isinstance(self.raw_images[i], SourceFrame) and self.raw_images[i]._raw_kind for i in resolved_indices):
            resolved_options["raw_develop"] = asdict(load_saved_raw_develop_settings())

        job_label = label or format_queue_job_label(
            resolved_method, resolved_method_params, align_method=resolved_align,
            frame_count=len(resolved_indices), options=resolved_options,
        )
        source_reference = capture_source(self, resolved_indices, resolved_options)
        item = RenderQueueItem(
            label=job_label, method=resolved_method, align_method=resolved_align,
            method_params=resolved_method_params, align_params=resolved_align_params,
            frame_indices=resolved_indices, options=resolved_options, frame_count=len(resolved_indices),
            source_content_revision=getattr(self, "source_content_revision", 0),
            source_frame_ids=tuple(map(id, self.raw_images)),
            source_reference=source_reference, session_only=source_reference is None,
        )
        if resolved_options.get("roi_rect") is not None:
            item.roi_snapshot = self.render_manager.capture_queued_roi(item)
        job_id = queue.enqueue(item)
        if hasattr(self, "statusBar") and self.statusBar() is not None:
            self.statusBar().showMessage(
                trans.t("render_queue_enqueued").format(label=job_label)
                if source_reference is not None else trans.t("render_queue_session_only"), 4000)
        return job_id

    def show_render_queue_dialog(self):
        from dialogs.render_queue import RenderQueueDialog
        dialog = getattr(self, "_render_queue_dialog", None)
        if dialog is None or sip.isdeleted(dialog):
            dialog = self._render_queue_dialog = RenderQueueDialog(
                self.render_queue, self, theme=getattr(self, "ui_theme", None), store=self._render_queue_store)
            dialog.view_result_requested.connect(self._view_queue_result)
        else:
            dialog.apply_theme(getattr(self, "ui_theme", None))
            dialog.refresh()
        raise_and_focus(dialog)
        return dialog

    def _view_queue_result(self, job_id: str) -> bool:
        item = self.render_queue.get_job(job_id)
        output_list, output_manager = getattr(self, "output_list", None), getattr(self, "output_manager", None)
        if item is None or output_list is None or output_manager is None:
            return False
        target_row = None
        if item.result_output_id and hasattr(output_manager, "record_for_row"):
            for row in range(output_list.count()):
                rec = output_manager.record_for_row(row)
                if rec is not None and getattr(rec, "output_id", None) == item.result_output_id:
                    target_row = row
                    break
        if target_row is None:
            if hasattr(self, "statusBar") and self.statusBar() is not None:
                self.statusBar().showMessage(trans.t("render_queue_result_missing"), 4000)
            return False
        output_list.clearSelection()
        output_list.setCurrentRow(target_row)
        if callable(display_row := getattr(output_manager, "display_current_output_row", None)):
            display_row(target_row)
        self.raise_()
        self.activateWindow()
        return True

    def _refresh_render_queue_badge(self) -> None:
        button = getattr(self, "btn_render_queue", None)
        queue = peek_lazy_attr(self, "render_queue", "_render_queue_instance")
        active_count = queue.active_and_pending_count() if queue is not None else 0
        more_btn = getattr(self, "btn_render_more", None)
        if more_btn is not None and not sip.isdeleted(more_btn) and hasattr(more_btn, "set_badge_count"):
            more_btn.set_badge_count(active_count)
        if button is None or sip.isdeleted(button):
            return
        button.setText(trans.t("btn_render_queue_count").format(count=active_count)
                       if active_count > 0 else trans.t("btn_render_queue"))
        button.setToolTip(f"{trans.t('btn_render_queue')}\n{trans.t('btn_render_queue_hint')}")

    def _on_render_queue_all_finished(self) -> None:
        from core.render_queue import STATUS_COMPLETED
        completed = sum(1 for item in self.render_queue.items() if item.status == STATUS_COMPLETED)
        if completed and hasattr(self, "statusBar") and self.statusBar() is not None:
            self.statusBar().showMessage(trans.t("render_queue_all_finished").format(count=completed), 8000)

    def show_batch_processing_dialog(self, preload_folder_paths: list[str] | None = None, scale_factor: float = 1.0):
        from core.video_import import expand_batch_video_folders
        from dialogs import BatchProcessingDialog
        dialog = BatchProcessingDialog(self)
        try:
            if preload_folder_paths:
                expanded = expand_batch_video_folders(preload_folder_paths)
                if len(expanded) == 1 and os.path.isdir(expanded[0]):
                    dialog.preload_single_folder(expanded[0], scale_factor)
                else:
                    dialog.preload_multiple_folders(expanded, scale_factor)
            if dialog.exec() == QDialog.DialogCode.Accepted:
                self._start_batch_from_dialog(dialog)
        finally:
            dialog.deleteLater()

    def _start_batch_from_dialog(self, dialog) -> None:
        output_type, output_path = dialog.get_output_settings()
        import_mode = dialog.get_import_mode()
        kwargs = {
            "output_type": output_type, "output_path": output_path,
            "processing_settings": dialog.get_processing_settings(), "import_mode": import_mode,
        }
        if import_mode == "single_folder":
            split_method, split_param = dialog.get_split_settings()
            kwargs.update(folder_paths=[], split_method=split_method, split_param=split_param,
                          single_folder_images_with_times=dialog.single_folder_images_with_times)
        else:
            kwargs["folder_paths"] = dialog.folder_paths
        self.batch_manager.start_batch_processing(**kwargs)
