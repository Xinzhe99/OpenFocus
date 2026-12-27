"""Interactive tool dialogs, annotations, live preview, flat-field, and onboarding mixin."""
import os

from PyQt6 import sip
from PyQt6.QtWidgets import QApplication, QDialog, QMessageBox

from core.algorithms import FUSION_DEFAULT, live_preview_fusion_ids
from ui.app import OpenFocusApplication
from locales import trans
from ui._main_hooks import (
    ask_choice_box,
    configure_storage_directory,
    log_suppressed,
    open_modal_dialog,
    peek_lazy_attr,
    raise_and_focus,
    record_feature_event,
    reject_if_rgba,
    show_message_box,
    show_warning_box,
)
from ui.algorithm_combo import desktop_alignment_lock_reason
from utils.logging_setup import get_logger
from utils.settings_store import get_last_dialog_dir, set_last_dialog_dir


class ToolDialogsMixin:
    """Annotation actions, interactive tool dialog launchers, flat-field, and onboarding."""

    def remove_scale_bar(self, where: str) -> None:
        """Remove the bar from the requested canvas or everywhere."""
        from utils import scalebar
        previous = self._capture_scalebar_state()
        candidate = dict(previous)
        scalebar.remove_live_target(candidate, "registered,output" if where == "output" else where)
        self.scale_bar_enabled, self.scale_bar_target = candidate["enabled"], candidate["target"]
        if where in ("all", "output"):
            for row in range(self.output_list.count()):
                record = self.output_manager.record_for_row(row)
                if record is not None and not record.annotations_baked:
                    record.scale_bar_config = None
                    record.scale_bar_initialized = True
        if self._capture_scalebar_state() == previous:
            self.statusBar().showMessage(trans.t("scalebar_none_msg"), 6000)
            return
        self.push_scalebar_undo(previous)
        self.persist_settings()
        self.refresh_annotation_views()
        msg_key = {"source": "scalebar_removed_source", "output": "scalebar_removed_output",
                   "all": "scalebar_removed_all"}.get(where, "scalebar_none_msg")
        self.statusBar().showMessage(trans.t(msg_key), 6000)

    def remove_watermark(self, where: str) -> None:
        """Clear one watermark scope, leaving the other scopes intact."""
        from utils import recovery, watermark
        previous = self._capture_watermark_state()
        item = getattr(self, "output_list", None)
        selected = (self.output_manager.record_for_item(item.currentItem())
                    if item is not None and item.currentItem() is not None else None)
        watermark.remove_target(self, where, selected)
        baked = any(getattr(record, "watermark_baked", False) for record in watermark._iter_records(self))
        if self._capture_watermark_state() == previous:
            self.statusBar().showMessage(
                trans.t("watermark_baked_notice" if baked and where in ("output", "all") else "watermark_none_msg"),
                6000)
            return
        self.push_watermark_undo(previous)
        self.persist_settings()
        try:
            recovery.write_snapshot(self)
        except Exception:
            log_suppressed("recovery write_snapshot")
        self.refresh_annotation_views()
        if where == "all" and baked:
            msg_key = "watermark_removed_all_baked"
        else:
            msg_key = {"source": "watermark_removed_source", "registered": "watermark_removed_registered",
                       "output": "watermark_removed_output", "all": "watermark_removed_all"}.get(
                           where, "watermark_none_msg")
        self.statusBar().showMessage(trans.t(msg_key), 6000)

    def _sync_watermark_actions(self) -> None:
        if (action := getattr(self, "ui_objs", {}).get("action_watermark_add")) is not None:
            action.setEnabled(bool(
                getattr(self, "raw_images", ()) or getattr(self, "registration_results", ())
                or getattr(self, "fusion_result", None) is not None or getattr(self, "fusion_results", ())))
        self._sync_substack_actions()

    def _sync_substack_actions(self) -> None:
        if (action := getattr(self, "ui_objs", {}).get("action_render_substacks")) is None:
            return
        if self._stack_crop_active():
            action.setEnabled(False)
            return
        try:
            active_count = len(self.included_indices())
        except Exception:
            active_count = len(getattr(self, "raw_images", ()) or ())
        action.setEnabled(active_count >= 4)

    def _stack_crop_active(self) -> bool:
        fn = getattr(self, "is_stack_crop_selected", None) or getattr(self, "is_crop_only_selected", None)
        return bool(fn()) if callable(fn) else False

    def _sync_crop_only_actions(self) -> None:
        crop_only = self._stack_crop_active()
        ui = getattr(self, "ui_objs", {})
        for key in ("action_method_compare", "menu_depth_map"):
            if (action := ui.get(key)) is not None:
                action.setEnabled(not crop_only)
        self._sync_substack_actions()

    def show_render_substacks_dialog(self) -> None:
        if self._stack_crop_active() or self.current_fusion_method() == "none":
            show_warning_box(self, trans.t("substack_dialog_title"), trans.t("substack_need_fusion_method"))
            return
        included = self.included_indices()
        if len(included) < 4:
            show_warning_box(self, trans.t("substack_dialog_title"), trans.t("substack_need_frames"))
            return
        from dialogs.render_substacks import RenderSubstacksDialog
        from utils.watermark import stack_lineage
        source = self.raw_images
        revision = getattr(self, "source_revision", 0)
        lineage = stack_lineage(self)
        saved_lineage, settings = getattr(self, "_substack_dialog_settings", (None, None))
        dialog = RenderSubstacksDialog(
            self, frame_count=len(included), included_indices=included,
            fusion_method=self.current_fusion_method(), alignment_method=self.current_alignment_method(),
            theme=getattr(self, "ui_theme", "light"), settings=settings if lineage == saved_lineage else None,
            pipeline_busy=lambda: self.render_queue.is_running() or self.render_manager.is_pipeline_busy(),
        )
        try:
            action = dialog.exec()
            if action not in (QDialog.DialogCode.Accepted, dialog.Enqueue):
                return
            if (self.raw_images is not source or getattr(self, "source_revision", 0) != revision
                    or stack_lineage(self) != lineage or self.included_indices() != included):
                self.statusBar().showMessage(trans.t("msg_render_stack_changed"), 8000)
                return
            ranges, auto_restack = dialog.substack_ranges(), dialog.auto_restack()
            if action == dialog.Enqueue:
                job_id = self.enqueue_render_job(
                    method=self.current_fusion_method(), align_method=self.current_alignment_method(),
                    frame_indices=included,
                    options={"substack_plan": {
                        "ranges": tuple((span.start, span.end) for span in ranges),
                        "auto_restack": auto_restack,
                    }},
                    label=trans.t("substack_preview_summary").format(
                        substacks=len(ranges), frames=len(included), overlap=dialog.overlap()),
                )
                if job_id is None:
                    return
            else:
                self.render_manager.start_substack_render(ranges, auto_restack=auto_restack)
            self._substack_dialog_settings = lineage, dialog.plan_settings()
        finally:
            dialog.deleteLater()

    def refresh_annotation_views(self) -> None:
        """Redraw both canvases after label or scale-bar state changes."""
        self.invalidate_annotation_caches()
        self.output_manager.refresh_annotation_export_state()
        self._sync_watermark_actions()
        try:
            if self.current_display_index is not None and self.stack_images:
                self.update_source_view(self.current_display_index)
        except Exception:
            log_suppressed("refresh source annotation view")
        try:
            if (item := self.output_list.currentItem()) is not None:
                self.output_manager.display_output_image_in_result_view(item)
            elif self.fusion_result is not None:
                self.output_manager.show_fusion_result()
            elif self.registration_results:
                self.output_manager.show_registration_result(getattr(self, "current_result_index", 0))
        except Exception:
            log_suppressed("refresh output annotation view")
        if getattr(self, "wipe_active", False):
            self._update_wipe_images()

    def show_scale_bar_dialog(self) -> None:
        open_modal_dialog(self, "dialogs.scalebar", "ScaleBarDialog")

    def show_watermark_dialog(self) -> None:
        open_modal_dialog(self, "dialogs.watermark", "WatermarkDialog")

    def show_depth_map_dialog(self) -> None:
        if self._stack_crop_active() or reject_if_rgba(self, self.raw_images):
            return
        from dialogs.depthmap import DepthMapDialog
        DepthMapDialog(self).exec()

    def show_standalone_retouch(self) -> None:
        if (getattr(self, "_shutting_down", False)
                or getattr(self, "_standalone_retouch_load_dialog", None) is not None):
            return
        from controllers.output_manager import OutputRecord
        from dialogs.retouch import RetouchDialog, StandaloneRetouchLoadDialog

        show_message_box(self, trans.t("standalone_retouch_action"),
                         trans.t("standalone_retouch_intro"), "", QMessageBox.Icon.Information)
        from ui.file_dialogs import FileDialog
        image_filter = "PNG / TIFF / JPEG / BMP (*.png *.tif *.tiff *.jpg *.jpeg *.bmp)"
        result_path, _ = FileDialog.getOpenFileName(
            self, trans.t("standalone_retouch_result"), get_last_dialog_dir(), image_filter)
        if not result_path:
            return
        source_paths, _ = FileDialog.getOpenFileNames(
            self, trans.t("standalone_retouch_sources"), os.path.dirname(result_path), image_filter)
        if not source_paths:
            return
        set_last_dialog_dir(os.path.dirname(result_path))
        try:
            loader = StandaloneRetouchLoadDialog(result_path, source_paths, self)
            self._standalone_retouch_load_dialog = loader
            try:
                loader.start()
                if loader.worker.error is not None:
                    raise loader.worker.error
                loaded = loader.worker.result
            finally:
                self._standalone_retouch_load_dialog = None
                loader.deleteLater()
            if getattr(self, "_shutting_down", False) or loader.worker.cancelled or loaded is None:
                return
            image, context = loaded
            record = OutputRecord.create(image, os.path.basename(result_path), context=context)

            def apply_selected(base, edited):
                success, message = self._apply_retouch_output(base, edited)
                if success:
                    protected = getattr(self, "_standalone_retouch_paths", set())
                    protected.update([result_path, *source_paths])
                    self._standalone_retouch_paths = protected
                return success, message

            RetouchDialog(self, record=record, apply_callback=apply_selected,
                          input_paths=[result_path, *source_paths]).exec()
        except Exception as exc:
            show_message_box(self, trans.t("msg_error"), trans.t("msg_proc_error"), str(exc), QMessageBox.Icon.Critical)

    def show_retouch_dialog(self, item=None) -> None:
        from dialogs.retouch import RetouchDialog
        if item is not None and not hasattr(item, "data"):
            item = None
        if self.output_list.count() == 0:
            show_warning_box(self, trans.t("msg_no_result_title"), trans.t("retouch_need_result"))
            return
        if item is None:
            selected = self.output_list.selectedItems()
            if len(selected) > 1:
                show_warning_box(self, trans.t("msg_warning"), trans.t("retouch_multi_selection"))
                return
            item = selected[0] if len(selected) == 1 else None
        if item is None:
            show_warning_box(self, trans.t("msg_warning"), trans.t("retouch_select_result"))
            return
        self.output_list.clearSelection()
        item.setSelected(True)
        self.output_list.setCurrentItem(item)
        record = self.output_manager.record_for_item(item)
        if record is not None and record.image is not None and reject_if_rgba(self, (record.image,)):
            return
        if record is None or not record.retouchable:
            show_warning_box(self, trans.t("msg_warning"), trans.t("retouch_no_source"))
            return
        try:
            RetouchDialog(self, record=record, apply_callback=self._apply_retouch_output).exec()
        except Exception as exc:
            show_message_box(self, trans.t("msg_error"), trans.t("msg_proc_error"), str(exc), QMessageBox.Icon.Critical)

    def _apply_retouch_output(self, base_record, image):
        from utils.feature_telemetry import is_feature_telemetry_enabled, profile_stack_inputs
        profile = (profile_stack_inputs(frames=[image] if image is not None else ())
                   if is_feature_telemetry_enabled() else {})
        from utils import recovery
        try:
            self.output_manager.add_retouched_output(base_record, image)
            self.statusBar().showMessage(f"{trans.t('retouch_applied')} · {trans.t('retouch_unexported')}", 8000)
            try:
                recovery.write_snapshot(self)
            except Exception:
                log_suppressed("retouch recovery write_snapshot")
            record_feature_event(feature="retouch", outcome="success", source="gui", **profile)
            return True, ""
        except Exception as exc:
            log_suppressed("retouch output publish")
            record_feature_event(feature="retouch", outcome="failed", source="gui", error_code=exc, **profile)
            return False, str(exc)

    def show_advanced_settings_dialog(self) -> None:
        open_modal_dialog(self, "dialogs.advanced_settings", "AdvancedSettingsDialog")

    def show_raw_develop_dialog(self) -> None:
        open_modal_dialog(self, "dialogs.raw_develop", "RawDevelopDialog", theme=getattr(self, "ui_theme", None))

    def _settings_reset_busy(self) -> bool:
        render = self.render_manager
        update_mgr = peek_lazy_attr(self, "update_manager", "_update_manager_instance")
        return (self._has_work_in_flight() or self.source_manager._reset_busy()
                or self.source_manager._review_worker is not None
                or bool(getattr(render, "_render_pending", False))
                or render._render_after_load is not None or render._compare_mode
                or getattr(render, "_substack_mode", False)
                or (update_mgr is not None and update_mgr.is_busy())
                or QApplication.activeModalWidget() is not None
                or any(dialog.isVisible() for dialog in self.findChildren(QDialog)))

    def restore_default_settings(self) -> None:
        if self._settings_reset_busy():
            show_warning_box(self, trans.t("action_restore_defaults"), trans.t("restore_defaults_busy"))
            return
        clicked, (restore, _cancel) = ask_choice_box(
            self, trans.t("action_restore_defaults"), trans.t("restore_defaults_confirm"),
            ((trans.t("restore_defaults_button"), QMessageBox.ButtonRole.DestructiveRole),
             (trans.t("btn_cancel"), QMessageBox.ButtonRole.RejectRole)),
            default_idx=1, escape_idx=1,
        )
        if clicked is not restore:
            return
        if self._settings_reset_busy():
            show_warning_box(self, trans.t("action_restore_defaults"), trans.t("restore_defaults_busy"))
            return
        from utils.settings_store import restore_default_settings
        try:
            with self._restore_scope():
                restore_default_settings(self)
                self.lbl_source_img.reset_magnifier_settings()
                self.lbl_result_img.reset_magnifier_settings()
                if hasattr(self, "file_list") and hasattr(self.file_list, "set_thumbnail_size"):
                    self.file_list.set_thumbnail_size()
                self.wipe_widget.set_divider_ratio()
                configure_storage_directory(self.storage_directory)
                self.drag_export_format = ".jpg"
                self.reset_to_default()
                self.apply_theme(self.theme_mode)
                self.set_use_gpu(self.use_gpu)
                self.set_ui_icc_preview(self.enable_ui_icc_preview)
            self.persist_settings()
        except Exception as exc:
            show_message_box(self, trans.t("msg_error"), trans.t("msg_save_failed_text"), str(exc), QMessageBox.Icon.Critical)
            return
        self.update_ui_text()
        self.statusBar().showMessage(trans.t("restore_defaults_done"), 5000)

    def show_compare_dialog(self) -> None:
        if self._stack_crop_active():
            return
        if not self.raw_images or len(self.raw_images) < 2:
            show_warning_box(self, trans.t("msg_no_images_title"), trans.t("msg_render_need_images_text"))
            return
        if not reject_if_rgba(self, self.raw_images):
            from dialogs.compare import CompareDialog
            CompareDialog(self).exec()

    def _cached_live_preview_transforms(self, included):
        n = len(included)
        if n < 2:
            return None
        manager = getattr(self, "render_manager", None)
        diagnostic = getattr(manager, "alignment_diagnostics", None) if manager is not None else None
        if not diagnostic:
            return None
        try:
            entries, _names, indices = diagnostic
        except (TypeError, ValueError):
            return None
        if not entries or list(indices) != included:
            return None
        transforms, found_any = [None] * n, False
        for entry in entries:
            idx = entry.get("frame_index")
            if isinstance(idx, int) and 0 <= idx < n and (mat := entry.get("transform")) is not None:
                transforms[idx] = mat
                found_any = True
        return transforms if found_any else None

    def open_live_preview(self):
        if self._stack_crop_active():
            return None
        if reason := desktop_alignment_lock_reason(self, self.current_alignment_method()):
            self._show_status_message(reason, 6000)
            return None
        images, filenames, included = self.effective_stack()
        if len(images) < 2:
            show_warning_box(self, trans.t("msg_no_images_title"), trans.t("live_preview_need_two_frames"))
            return None
        if reject_if_rgba(self, images):
            return None
        existing = getattr(self, "_live_preview_dialog", None)
        current_rev = int(getattr(self, "source_revision", 0))
        if existing is not None:
            try:
                if existing.isVisible() and existing.matches_stack(images, current_rev):
                    raise_and_focus(existing)
                    return existing
                existing.close()
            except RuntimeError:
                pass
            self._live_preview_dialog = None

        from dialogs.live_preview import LivePreviewDialog
        preview_methods = live_preview_fusion_ids()
        method = self.current_fusion_method()
        if method not in preview_methods:
            method = FUSION_DEFAULT if FUSION_DEFAULT in preview_methods else preview_methods[0]
        alignment = self.current_alignment_method()
        cached_transforms = aligned_frames = None
        if self._has_matching_cached_alignment(included):
            cached_transforms, aligned_frames = self._cached_live_preview_transforms(included), self.aligned_images

        dialog = self._live_preview_dialog = LivePreviewDialog(
            self, images=images, filenames=filenames, source_indices=included,
            initial_method=method, method_params={m: self.fusion_parameters_for(m) for m in preview_methods},
            alignment_method=alignment, registration_params=self.registration_parameters_for(alignment),
            cached_transforms=cached_transforms, aligned_frames=aligned_frames,
            source_revision=current_rev, theme=getattr(self, "ui_theme", "light"),
        )

        def _clear_ref(*_args):
            if getattr(self, "_live_preview_dialog", None) is dialog:
                self._live_preview_dialog = None

        dialog.finished.connect(_clear_ref)
        dialog.destroyed.connect(_clear_ref)
        raise_and_focus(dialog)
        return dialog

    def apply_flat_field_to_stack(self, gain, remove_index=None, prepared=None, reference=None) -> bool:
        if reject_if_rgba(self, self.raw_images):
            return False
        import time as _time
        from utils.dust_map import apply_flat_field_stack
        from utils.feature_telemetry import is_feature_telemetry_enabled, profile_stack_inputs
        from core.resource_policy import ResourceLimitError
        t0 = _time.time()
        ff_profile = (profile_stack_inputs(frames=self.raw_images, paths=getattr(self, "image_source_paths", ()))
                      if is_feature_telemetry_enabled() else {})

        def _emit_ff(outcome: str, err=None) -> None:
            record_feature_event(
                feature="flat_field", outcome=outcome, source="gui",
                duration_ms=int(round((_time.time() - t0) * 1000)),
                **({"error_code": err} if err is not None else {}), **ff_profile,
            )

        try:
            if prepared is None:
                from ui.frame_pixels import run_pixel_worker
                raw, base = tuple(self.raw_images), tuple(getattr(self, "base_images", ()) or ())
                corrected_raw, corrected_base = run_pixel_worker(
                    self, trans.t("dust_title"),
                    lambda: (apply_flat_field_stack(raw, gain), apply_flat_field_stack(base, gain) if base else None))
            else:
                corrected_raw, corrected_base = prepared
            if (len(corrected_raw) != len(self.raw_images)
                    or (corrected_base is not None and len(corrected_base) != len(self.base_images))
                    or (remove_index is not None and not 0 <= remove_index < len(corrected_raw))):
                return False
            corrected_raw = [image for i, image in enumerate(corrected_raw) if i != remove_index]
            if corrected_base is not None:
                corrected_base = [image for i, image in enumerate(corrected_base) if i != remove_index]
        except ResourceLimitError as exc:
            _emit_ff("failed", exc)
            show_warning_box(self, trans.t("msg_error"), str(exc))
            return False
        except (ValueError, MemoryError) as exc:
            get_logger("openfocus").warning("flat-field apply failed: %s", exc)
            _emit_ff("failed", exc)
            show_warning_box(self, trans.t("msg_error"), trans.t("dust_err_not_white"))
            return False
        try:
            self.push_undo()
        except Exception as exc:
            if is_feature_telemetry_enabled():
                _emit_ff("failed", exc)
            raise
        self.raw_images = corrected_raw
        if corrected_base is not None:
            self.base_images = corrected_base
        if remove_index is not None:
            for attr in ("image_filenames", "image_source_paths", "image_source_exifs", "image_icc_profiles"):
                setattr(self, attr, [v for i, v in enumerate(getattr(self, attr)) if i != remove_index])
            self.source_manager.remap_source_rows_after_delete((remove_index,))
        cur_scale = float(getattr(self, "current_scale_factor", 1.0) or 1.0)
        base_scale = float(getattr(self, "base_scale_factor", 1.0) or 1.0)
        if reference and remove_index is None and abs(cur_scale - base_scale) < 1e-9:
            self.source_transforms = [*getattr(self, "source_transforms", []),
                                      {"operation": "flat_field", **reference, "scale": cur_scale}]
        else:
            self.unrecoverable_source_changes = [*(getattr(self, "unrecoverable_source_changes", []) or []),
                                                 trans.t("dust_title")]
        if hasattr(self.get_or_create_source_pixmap, "cache_clear"):
            self.get_or_create_source_pixmap.cache_clear()
        self.transform_manager._invalidate_processing_results(clear_output_view=True, preserve_outputs=True)
        index = getattr(self, "current_display_index", 0)
        if remove_index is not None and remove_index < index:
            index -= 1
        self.transform_manager.reload_image_stack(initial_index=index)
        self.statusBar().showMessage(trans.t("dust_applied").format(n=len(self.raw_images), t=_time.time() - t0), 5000)
        if is_feature_telemetry_enabled():
            _emit_ff("success")
        return True

    def show_quick_start(self) -> None:
        if getattr(self, "_shutting_down", False) or getattr(self, "_close_confirmation_active", False):
            return
        from dialogs.welcome import WelcomeDialog
        if any(dialog.isVisible() for dialog in self.findChildren(WelcomeDialog)):
            return
        dialog = WelcomeDialog(self, main_window=self)
        try:
            dialog.exec()
        finally:
            if not sip.isdeleted(dialog):
                dialog.deleteLater()

    def start_guided_tour(self, *, load_demo_if_empty: bool = True) -> None:
        if getattr(self, "_shutting_down", False) or getattr(self, "_close_confirmation_active", False):
            return
        from ui.onboarding_tour import OnboardingTour
        if (tour := getattr(self, "_onboarding_tour", None)) is None:
            tour = self._onboarding_tour = OnboardingTour(self)
        tour.start()
        if not load_demo_if_empty or self.raw_images:
            return
        app = QApplication.instance()
        if (isinstance(app, OpenFocusApplication) and app.main_window is self
                and (app._pending or app._import_queue or app._import_processing)):
            return
        source = self.source_manager
        if (getattr(source, "_load_worker", None) is None
                and not self._has_work_in_flight() and not source._render_blocks_load()
                and QApplication.activeModalWidget() is None):
            self.load_demo_stack()
