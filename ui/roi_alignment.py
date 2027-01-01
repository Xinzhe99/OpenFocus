"""ROI preview, fusion mask editing, alignment area, and aligned source preview mixin."""
from PyQt6.QtCore import QRectF, QSignalBlocker, QTimer
from PyQt6.QtWidgets import QDialog, QMenu, QMessageBox

from ui.display_profiles import display_profile_for
from core.experimental import alignment_is_locked
from locales import trans
from ui._main_hooks import (
    cv2_to_pixmap,
    get_roi_alignment_worker,
    push_undo_entry,
    set_checked_quiet,
    show_error_box,
    show_message_box,
    show_warning_box,
    wire_region_worker,
)
from ui._qt_builders import add_actions
from ui.algorithm_combo import desktop_alignment_lock_reason
from ui.source_preview import match_raw_preview


def reset_show_aligned_label(host) -> None:
    if (btn := getattr(host, "btn_show_aligned", None)) is not None:
        btn.setText(trans.t("btn_show_aligned"))


def _is_stack_crop(host) -> bool:
    fn = getattr(host, "is_stack_crop_selected", None) or getattr(host, "is_crop_only_selected", None)
    return bool(fn()) if callable(fn) else False


def reset_roi_button(host, *, checked: bool | None = None) -> None:
    available = not _is_stack_crop(host) and not alignment_is_locked(host, host.current_alignment_method())
    host.btn_preview_roi.setEnabled(available)
    host.btn_preview_roi.setText(trans.t("btn_roi"))
    if checked is not None:
        set_checked_quiet(host.btn_preview_roi, checked)


class RoiAlignmentMixin:
    """ROI selection/alignment, fusion mask sync, alignment area, and aligned source preview."""

    def capture_roi_selection(self):
        if not getattr(self, "roi_mode_active", False):
            return (getattr(self, "_roi_align_restore", None)
                    or getattr(self, "_roi_restore_waiting", None) or {"active": False})
        height, width = self.roi_aligned_images[0].shape[:2]
        rect = self.lbl_result_img.get_roi_rect()
        return {"active": True, "size": [width, height],
                "rect": list(map(int, rect.getRect())) if rect is not None else None}

    def restore_roi_selection(self, selection):
        if _is_stack_crop(self) or len(self.included_indices()) < 2:
            return
        if self.roi_alignment_worker is not None or alignment_is_locked(self, self.current_alignment_method()):
            self._roi_restore_waiting = selection
            return
        set_checked_quiet(self.btn_preview_roi, True)
        self.toggle_roi_mode(True, restored_roi=selection)

    def _on_roi_rectangle_changed(self, *_args):
        if self.lbl_result_img.roi_mode:
            self._mark_project_setting_changed()

    def _activate_roi_selection(self, selection=None):
        self.roi_mode_active = True
        self.lbl_result_img.roi_mode = True
        with QSignalBlocker(self.result_slider):
            self.result_slider.setRange(0, len(self.roi_aligned_images) - 1)
            self.result_slider.setValue(0)
        self.result_slider.setEnabled(True)
        self._display_roi_aligned_image(0)
        if selection and selection["rect"] is not None:
            self.lbl_result_img.set_roi_rect(QRectF(*selection["rect"]))
        if selection is None:
            self._mark_project_setting_changed()

    def build_roi_context_menu(self):
        lbl_result = getattr(self, "lbl_result_img", None)
        if (lbl_result is None or not getattr(self, "roi_mode_active", False)
                or not getattr(lbl_result, "roi_mode", False)
                or not getattr(self, "roi_aligned_images", None)):
            return None
        menu = QMenu(lbl_result)
        menu.setObjectName("roi_canvas_context_menu")
        menu.setProperty("controlId", "roi_canvas_context_menu")
        edit_action = add_actions(menu, lbl_result, [(
            trans.t("action_edit_roi_coordinates"), self.show_roi_coordinates_dialog,
            {"enabled": not self.render_manager.is_pipeline_busy()},
        )])[0]
        edit_action.setObjectName("action_edit_roi_coordinates")
        return menu

    def _show_result_canvas_context_menu(self, position):
        if (lbl_result := getattr(self, "lbl_result_img", None)) is None:
            return None
        if getattr(lbl_result, "roi_mode", False):
            if (menu := self.build_roi_context_menu()) is None:
                return None
            try:
                menu.exec(lbl_result.mapToGlobal(position))
            finally:
                menu.deleteLater()
            return menu
        return self.output_manager.show_result_canvas_context_menu(position)

    def show_roi_coordinates_dialog(self) -> bool:
        lbl_result = getattr(self, "lbl_result_img", None)
        roi_frames = getattr(self, "roi_aligned_images", None)
        if (lbl_result is None or not getattr(self, "roi_mode_active", False)
                or not getattr(lbl_result, "roi_mode", False)
                or not roi_frames or self.render_manager.is_pipeline_busy()):
            return False
        from ui.image_panels import ROICoordinatesDialog
        height, width = roi_frames[0].shape[:2]
        dialog = ROICoordinatesDialog(width, height, lbl_result.get_roi_rect(), parent=self)
        try:
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return False
            if (not getattr(self, "roi_mode_active", False) or not getattr(lbl_result, "roi_mode", False)
                    or self.roi_aligned_images is not roi_frames or self.render_manager.is_pipeline_busy()):
                return False
            rect = dialog.roi_rect()
        finally:
            dialog.deleteLater()
        lbl_result.set_roi_rect(rect, edited=True)
        return True

    def toggle_roi_mode(self, enabled: bool, *, restored_roi=None):
        if enabled:
            alignment_method = self.current_alignment_method()
            if reason := desktop_alignment_lock_reason(self, alignment_method):
                set_checked_quiet(self.btn_preview_roi, False)
                self._show_status_message(reason, 6000)
                return
            if getattr(self, "roi_alignment_worker", None) is not None:
                return
            images, names, indices = self.effective_stack()
            if len(images) < 2:
                show_warning_box(self, trans.t("msg_warning"), trans.t("roi_need_images"))
                set_checked_quiet(self.btn_preview_roi, False)
                return
            self.btn_fusion_mask.setChecked(False)
            alignment_key = self.render_manager._alignment_key(indices)
            self.render_manager.dismiss_live_preview()
            if getattr(self, "wipe_active", False):
                self.btn_wipe.setChecked(False)
            if (bool(self.roi_aligned_images) and getattr(self, "roi_included_indices", ()) == tuple(indices)
                    and getattr(self, "roi_source_revision", -1) == getattr(self, "source_revision", 0)
                    and getattr(self, "roi_alignment_key", None) == alignment_key):
                self._activate_roi_selection(restored_roi)
                return
            self.btn_preview_roi.setEnabled(False)
            self.btn_preview_roi.setText(trans.t("roi_aligning"))
            self._roi_align_snapshot = list(images)
            self._roi_align_restore = restored_roi
            self._roi_align_context = (getattr(self, "source_revision", 0),
                                       tuple(indices), tuple(names), alignment_key)
            self._roi_frame_ids = tuple(self.label_manager.frame_ids("input")[i] for i in indices)
            if alignment_method == "none" and not self.auto_defect_repair:
                self.roi_alignment_worker = None
                self._on_roi_alignment_finished(list(images), 0.0)
                return
            worker = self.roi_alignment_worker = get_roi_alignment_worker()(
                self._roi_align_snapshot, reg_downscale_width=self.reg_downscale_width,
                thread_count=self.thread_count, resource_preference=self.resource_preference,
                alignment=alignment_method,
                registration_parameters=self.registration_parameters_for(alignment_method),
                exposure_match=self.brightness_option_for("exposure_match"),
                auto_defect_repair=self.auto_defect_repair, use_gpu=self.use_gpu,
                reverse_registration=alignment_key[-1] == "reverse-registration-v1",
                alignment_roi=getattr(self, "alignment_roi", None),
            )
            worker.finished_signal.connect(self._on_roi_alignment_finished)
            worker.error_signal.connect(self._on_roi_alignment_error)
            worker.finished.connect(lambda w=worker: self._release_roi_worker(w))
            worker.start()
        else:
            self._roi_restore_waiting = self._roi_align_restore = None
            if self.roi_mode_active:
                self._mark_project_setting_changed()
            if (worker := getattr(self, "roi_alignment_worker", None)) is not None and worker.isRunning():
                worker.cancel()
            if (key := getattr(self, "_roi_display_key", None)) is not None:
                self._release_roi_regions(key)
            self.roi_mode_active = False
            if hasattr(self, "lbl_result_img"):
                self.lbl_result_img.roi_mode = False
            if self.fusion_result is not None:
                self.output_manager.show_fusion_result()
            elif self.registration_results:
                self.output_manager.show_registration_result(self.current_result_index)
            else:
                self.lbl_result_img.clear()
                self.lbl_result_img.setText(trans.t("result_hint"))
                self.lbl_result_info.setText("")
                self.result_control_bar.setVisible(False)
            self.roi_aligned_images = []
            self.roi_defect_repair = None

    def _on_roi_alignment_finished(self, aligned_images, alignment_time):
        snapshot_count = len(getattr(self, "_roi_align_snapshot", None) or ())
        self._roi_align_snapshot = []
        selection, self._roi_align_restore = getattr(self, "_roi_align_restore", None), None
        _images, names, indices = self.effective_stack()
        context_now = (getattr(self, "source_revision", 0), tuple(indices), tuple(names),
                       self.render_manager._alignment_key(indices))
        invalid_restore = (selection is not None and (
            not aligned_images or list(aligned_images[0].shape[:2][::-1]) != selection["size"]))
        if (context_now != getattr(self, "_roi_align_context", None)
                or getattr(self.roi_alignment_worker, "_cancelled", False) or invalid_restore):
            reset_roi_button(self, checked=False)
            if not invalid_restore and selection is None:
                self._show_status_message(trans.t("msg_render_cancelled"), 4000)
            return

        self.roi_aligned_images = aligned_images
        self.roi_registration_details = getattr(self.roi_alignment_worker, "registration_details", None)
        self.roi_defect_repair = getattr(self.roi_alignment_worker, "defect_repair", None)
        self.roi_aligned_raw_count = snapshot_count
        self.roi_source_revision, self.roi_reg_downscale_width = context_now[0], self.reg_downscale_width
        self.roi_alignment_key, self.roi_included_indices = context_now[3], tuple(indices)
        self.roi_frame_ids, self.roi_filenames = self._roi_frame_ids, list(names)
        reset_roi_button(self)
        if aligned_images:
            self._activate_roi_selection(selection)
            if selection is None and self.current_alignment_method() != "none":
                show_message_box(self, trans.t("roi_ready_title"), trans.t("roi_ready_msg"),
                                 trans.t("roi_ready_detail").format(alignment_time), QMessageBox.Icon.Information)

    def _on_roi_alignment_error(self, error_message):
        self._roi_align_snapshot = []
        selection, self._roi_align_restore = self._roi_align_restore, None
        reset_roi_button(self, checked=False)
        if self._roi_align_context is None:
            return
        if selection is not None:
            self._show_status_message(trans.t("roi_align_failed"), 5000)
        elif error_message.startswith("CANCELLED"):
            self._show_status_message(trans.t("msg_render_cancelled"), 4000)
        else:
            show_error_box(self, trans.t("msg_error"), trans.t("roi_align_failed"), error_message)

    def _release_roi_worker(self, worker):
        if self.roi_alignment_worker is worker:
            self.roi_alignment_worker = None
        worker.deleteLater()
        selection, self._roi_restore_waiting = self._roi_restore_waiting, None
        if selection is not None and not getattr(self, "_shutting_down", False):
            self.restore_roi_selection(selection)
        self.render_manager._notify_queue_idle()

    def _release_roi_regions(self, key):
        for worker in tuple(getattr(self, "_roi_preview_workers", {}).values()):
            if worker.next_request is not None and worker.next_request[0] == key:
                worker.next_request = None
            if worker.key == key:
                worker.request_cancel()
        if key == getattr(self, "_roi_display_key", None):
            self._roi_display_key = None

    def _request_roi_region(self, key, request):
        if (key != getattr(self, "_roi_display_key", None) or not self.roi_mode_active
                or getattr(self, "_shutting_down", False)):
            return
        workers = self.__dict__.setdefault("_roi_preview_workers", {})
        slot = request[0]
        if slot in workers:
            worker = workers[slot]
            worker.next_request = (key, request)
            if worker.key != key:
                worker.request_cancel()
            return
        from ui.workers import ROIFramePreviewWorker
        frame = self.roi_aligned_images[key[3]]
        from core.raw_look import pixel_look
        profiles = getattr(self, "image_icc_profiles", ()) or ()
        worker = workers[slot] = ROIFramePreviewWorker(
            frame, key, request, metadata=getattr(frame, "linear_metadata", None) or self.linear_dng_metadata,
            icc_profile=pixel_look(frame, profiles[key[3]] if key[3] < len(profiles) else b""))

        def accept(decoded_key, completed_request, image, rect):
            if (decoded_key != getattr(self, "_roi_display_key", None) or image is None
                    or worker.next_request is not None or not self.roi_mode_active
                    or getattr(self, "_shutting_down", False)):
                return
            if completed_request[0] == "preview":
                self.lbl_result_img.set_display_pixmap(
                    cv2_to_pixmap(image), source_size=(frame.shape[1], frame.shape[0]), source_key=key)
            else:
                self.lbl_result_img.set_source_region(
                    cv2_to_pixmap(image), rect, source_key=key, request=completed_request)

        def failed(decoded_key, message):
            if decoded_key == getattr(self, "_roi_display_key", None):
                show_error_box(self, trans.t("msg_error"), trans.t("roi_display_failed"), message)

        def finished():
            pending = worker.next_request
            if workers.get(slot) is worker:
                workers.pop(slot, None)
            worker.deleteLater()
            if pending is not None:
                self._request_roi_region(*pending)

        wire_region_worker(worker, accept, failed, finished)
        worker.start()

    def _display_roi_aligned_image(self, index: int):
        if not self.roi_aligned_images or not 0 <= index < len(self.roi_aligned_images):
            return
        frame = self.roi_aligned_images[index]
        if not getattr(self, "_roi_regions_connected", False):
            self.lbl_result_img.sourceRegionRequested.connect(self._request_roi_region)
            self.lbl_result_img.sourceRegionsReleased.connect(self._release_roi_regions)
            self._roi_regions_connected = True
        if (previous_key := getattr(self, "_roi_display_key", None)) is not None:
            self._release_roi_regions(previous_key)
        self.lbl_result_img.clear()
        serial = self._roi_display_serial = getattr(self, "_roi_display_serial", 0) + 1
        key = self._roi_display_key = ("roi", getattr(self, "source_revision", 0),
                                       id(self.roi_aligned_images), index, id(frame), serial)
        self._request_roi_region(key, ("preview", 0, (0, 0, frame.shape[1], frame.shape[0]), (766, 766)))
        self.lbl_result_info.setText(f"{index + 1} / {len(self.roi_aligned_images)}")
        self.result_slider.setVisible(True)
        self.result_control_bar.setVisible(True)

    def _on_roi_mode_exit_requested(self):
        if self.roi_mode_active:
            self.btn_preview_roi.setChecked(False)

    def _sync_fusion_mask_frame(self, index):
        if (editor := getattr(self, "fusion_mask_editor", None)) is None:
            return
        available = len(self.raw_images) > 1 and 0 <= index < len(self.raw_images)
        self.btn_fusion_mask.setEnabled(available and not _is_stack_crop(self))
        if not self.btn_fusion_mask.isEnabled():
            self.btn_fusion_mask.setChecked(False)
        if available:
            editor.set_frame(index, self.raw_images[index].shape[:2], self.fusion_masks.get(index, ()))
            self._refresh_undo_actions()
        else:
            editor.set_frame(None, None, ())

    def _toggle_fusion_mask(self, enabled):
        if enabled:
            self.toggle_alignment_area_mode(False)
            self.btn_show_aligned.setChecked(False)
            self._sync_fusion_mask_frame(self.current_display_index)
        self.fusion_mask_editor.set_active(enabled and self.btn_fusion_mask.isEnabled())

    def _set_fusion_mask(self, row, strokes):
        self.fusion_masks[row] = strokes if strokes else self.fusion_masks.pop(row, None)
        if not strokes:
            self.fusion_masks.pop(row, None)
        self._sync_fusion_mask_frame(self.current_display_index)
        self._mark_project_dirty()

    def _commit_fusion_mask(self, row, strokes):
        if row != self.current_display_index or not 0 <= row < len(self.raw_images):
            return
        previous = self.fusion_masks.get(row, ())
        if previous == strokes:
            return
        push_undo_entry(self, {"fusion_mask_edit": (row, previous)}, mark_dirty=False)
        self._set_fusion_mask(row, strokes)
        self._refresh_undo_actions()

    def _sync_alignment_preview_controls(self) -> None:
        has_multi = len(getattr(self, "raw_images", ()) or ()) >= 2
        has_roi = getattr(self, "alignment_roi", None) is not None
        crop_only = _is_stack_crop(self)
        alignment_locked = alignment_is_locked(self, self.current_alignment_method())
        for btn_name in ("btn_align_area", "btn_reg_align_area", "btn_show_aligned"):
            if (btn := getattr(self, btn_name, None)) is not None:
                btn.setEnabled(has_multi and not crop_only and not alignment_locked)
        if crop_only or alignment_locked:
            self.toggle_alignment_area_mode(False)
            if getattr(self, "_show_aligned_active", False):
                self.btn_show_aligned.setChecked(False)
        if not has_multi:
            if getattr(self, "_show_aligned_active", False):
                self._show_aligned_active = False
                set_checked_quiet(getattr(self, "btn_show_aligned", None), False)
                reset_show_aligned_label(self)
                self._cancel_aligned_preview_worker()
            self._aligned_preview_cache, self._aligned_preview_pixmaps = None, {}
            if getattr(self, "alignment_roi", None) is not None or (
                hasattr(self, "lbl_source_img") and getattr(self.lbl_source_img, "align_roi_mode", False)
            ):
                self.toggle_alignment_area_mode(False)
                self.clear_alignment_roi(refresh=False)
        if (clear_bar := getattr(self, "btn_clear_align_area", None)) is not None:
            clear_bar.setVisible(has_roi and not crop_only)
        if (clear_panel := getattr(self, "btn_reg_clear_align_area", None)) is not None:
            clear_panel.setEnabled(has_roi and not crop_only)
        self._update_source_title_text()

    def _update_source_title_text(self) -> None:
        if (lbl := getattr(self, "lbl_source_title", None)) is not None:
            base = trans.t("panel_source_stack")
            lbl.setText(f"{base} · {trans.t('source_aligned_badge')}"
                        if getattr(self, "_show_aligned_active", False) else base)

    def toggle_alignment_area_mode(self, enabled: bool) -> None:
        enabled = bool(enabled) and len(getattr(self, "raw_images", ()) or ()) >= 2
        if enabled and hasattr(self, "btn_fusion_mask"):
            self.btn_fusion_mask.setChecked(False)
        for btn_name in ("btn_align_area", "btn_reg_align_area"):
            if (btn := getattr(self, btn_name, None)) is not None and btn.isChecked() != enabled:
                set_checked_quiet(btn, enabled)
        if hasattr(self, "lbl_source_img"):
            self.lbl_source_img.align_roi_mode = enabled

    def _on_alignment_area_mode_exit_requested(self) -> None:
        self.toggle_alignment_area_mode(False)

    def set_alignment_roi(self, roi) -> None:
        if roi is None:
            self.clear_alignment_roi(refresh=True)
            return
        rx, ry, rw, rh = (int(round(v)) for v in roi)
        if self.raw_images:
            from utils.validators import intersect_roi
            h, w = self.raw_images[0].shape[:2]
            area = intersect_roi(rx, ry, rw, rh, w, h)
            rx, ry, rw, rh = area if area is not None else (0, 0, 0, 0)
        if rw < 8 or rh < 8:
            self.clear_alignment_roi(refresh=True)
            return
        normalized = (rx, ry, rw, rh)
        if normalized == getattr(self, "alignment_roi", None):
            return
        self.alignment_roi = normalized
        if hasattr(self, "lbl_source_img"):
            self.lbl_source_img.set_align_roi_rect(QRectF(rx, ry, rw, rh))
        self._sync_alignment_preview_controls()
        self._invalidate_aligned_preview(refresh=True)

    def _on_alignment_roi_changed(self, rect) -> None:
        self.set_alignment_roi((rect.x(), rect.y(), rect.width(), rect.height()))

    def clear_alignment_roi(self, refresh: bool = True) -> None:
        had_roi = getattr(self, "alignment_roi", None) is not None
        self.alignment_roi = None
        if hasattr(self, "lbl_source_img"):
            with QSignalBlocker(self.lbl_source_img):
                self.lbl_source_img.set_align_roi_rect(None)
        self._sync_alignment_preview_controls()
        if had_roi and refresh:
            self._invalidate_aligned_preview(refresh=True)

    def _aligned_preview_key(self):
        _, _, included = self.effective_stack()
        method = self.current_alignment_method()
        return (getattr(self, "source_revision", 0), tuple(included), method,
                tuple(sorted(self.registration_parameters_for(method).items())), getattr(self, "alignment_roi", None))

    def _cancel_aligned_preview_worker(self) -> None:
        if (timer := getattr(self, "_aligned_preview_timer", None)) is not None:
            timer.stop()
        if (worker := getattr(self, "_aligned_preview_worker", None)) is not None:
            worker.cancel()

    def _on_cached_alignment_updated(self) -> None:
        self._aligned_preview_pixmaps = {}
        if getattr(self, "_show_aligned_active", False) and self.stack_images:
            self._cancel_aligned_preview_worker()
            reset_show_aligned_label(self)
            self.update_source_view(self.current_display_index)

    def _invalidate_aligned_preview(self, *, refresh: bool = False) -> None:
        self._cancel_aligned_preview_worker()
        self._aligned_preview_cache, self._aligned_preview_pixmaps = None, {}
        if not getattr(self, "_show_aligned_active", False) or not refresh or len(getattr(self, "raw_images", ()) or ()) < 2:
            return
        if (timer := getattr(self, "_aligned_preview_timer", None)) is None:
            timer = self._aligned_preview_timer = QTimer(self)
            timer.setSingleShot(True)
            timer.setInterval(120)
            timer.timeout.connect(self._ensure_aligned_preview)
        timer.start()

    def toggle_show_aligned(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if enabled and (len(getattr(self, "raw_images", ()) or ()) < 2 or _is_stack_crop(self)
                        or alignment_is_locked(self, self.current_alignment_method())):
            set_checked_quiet(getattr(self, "btn_show_aligned", None), False)
            self._show_aligned_active = False
            self._update_source_title_text()
            return
        if enabled and hasattr(self, "btn_fusion_mask"):
            self.btn_fusion_mask.setChecked(False)
        self._show_aligned_active = enabled
        self._update_source_title_text()
        if not enabled:
            self._cancel_aligned_preview_worker()
            reset_show_aligned_label(self)
            if self.stack_images:
                self.update_source_view(self.current_display_index)
            return
        self._ensure_aligned_preview()

    def _has_matching_cached_alignment(self, included):
        if not (getattr(self, "is_images_aligned", False) and getattr(self, "aligned_images", None)):
            return False
        if len(self.aligned_images) != len(included) or (manager := getattr(self, "render_manager", None)) is None:
            return False
        return getattr(self, "alignment_request_key", None) == manager._alignment_key(included)

    def _ensure_aligned_preview(self) -> None:
        if (not getattr(self, "_show_aligned_active", False)
                or alignment_is_locked(self, self.current_alignment_method())):
            return
        images, _, included = self.effective_stack()
        if len(images) < 2:
            return
        key, cache = self._aligned_preview_key(), getattr(self, "_aligned_preview_cache", None)
        if self._has_matching_cached_alignment(included) or (cache is not None and cache[0] == key):
            reset_show_aligned_label(self)
            self.update_source_view(self.current_display_index)
            return
        self._start_aligned_preview_worker(images, included, key)

    def _start_aligned_preview_worker(self, images, included, key) -> None:
        from ui.workers import AlignedPreviewWorker
        self._cancel_aligned_preview_worker()
        method = self.current_alignment_method()
        index_map = {orig_idx: pos for pos, orig_idx in enumerate(included)}
        if (btn := getattr(self, "btn_show_aligned", None)) is not None:
            btn.setText(trans.t("btn_show_aligned_computing"))
        worker = self._aligned_preview_worker = AlignedPreviewWorker(
            list(images), alignment=method, registration_parameters=self.registration_parameters_for(method),
            alignment_roi=getattr(self, "alignment_roi", None), max_edge=640,
            thread_count=getattr(self, "thread_count", 4), cache_key=(key, index_map),
        )
        worker.finished_signal.connect(self._on_aligned_preview_finished)
        worker.error_signal.connect(self._on_aligned_preview_error)
        worker.finished.connect(lambda w=worker: self._release_aligned_preview_worker(w))
        worker.start()

    def _on_aligned_preview_finished(self, payload_key, aligned_frames) -> None:
        key, index_map = payload_key
        if (getattr(self, "_shutting_down", False) or not getattr(self, "_show_aligned_active", False)
                or key != self._aligned_preview_key()):
            return
        self._aligned_preview_cache = (key, aligned_frames, index_map)
        self._aligned_preview_pixmaps = {}
        reset_show_aligned_label(self)
        if self.stack_images:
            self.update_source_view(self.current_display_index)

    def _on_aligned_preview_error(self, payload_key, message: str) -> None:
        if getattr(self, "_shutting_down", False) or payload_key[0] != self._aligned_preview_key():
            return
        reset_show_aligned_label(self)
        if hasattr(self, "_show_status_message"):
            self._show_status_message(trans.t("show_aligned_failed").format(reason=message), 6000)

    def _release_aligned_preview_worker(self, worker) -> None:
        if getattr(self, "_aligned_preview_worker", None) is worker:
            self._aligned_preview_worker = None
        worker.deleteLater()

    def _get_aligned_source_pixmap(self, index: int):
        _, _, included = self.effective_stack()
        if len(included) < 2:
            return None
        pixmaps = self.__dict__.setdefault("_aligned_preview_pixmaps", {})
        apply_icc = getattr(self, "enable_ui_icc_preview", True)
        profiles = getattr(self, "image_icc_profiles", ())
        profile = profiles[index] if getattr(self, "linear_dng_metadata", None) is None and 0 <= index < len(profiles) else b""
        from core.raw_look import preview_profile
        icc_kw = dict(icc_profile=preview_profile(self.raw_images[index], profile), apply_icc=apply_icc,
                      display_profile=display_profile_for(self) if apply_icc else b"")

        if self._has_matching_cached_alignment(included) and index in included:
            pkey = ("full", self.render_manager._alignment_key(included), index)
            if (cached_pix := pixmaps.get(pkey)) is not None:
                return cached_pix
            frame = self.aligned_images[included.index(index)]
            from core.aligned_previews import can_preview, registered_preview
            from core.source_frames import PREVIEW_EDGE, _small, display_image
            preview_img = None
            if can_preview(frame):
                if (res := registered_preview(frame, captured_only=False)) is not None:
                    img, is_display = res
                    preview_img = img if is_display else display_image(img)
            else:
                import numpy as np
                if isinstance(frame, np.ndarray):
                    preview_img = display_image(_small(frame, PREVIEW_EDGE))
            if preview_img is not None:
                pix = pixmaps[pkey] = cv2_to_pixmap(match_raw_preview(self, frame, preview_img), **icc_kw)
                return pix

        key, cache = self._aligned_preview_key(), getattr(self, "_aligned_preview_cache", None)
        if cache is not None and cache[0] == key:
            _ckey, frames, index_map = cache
            if (pos := index_map.get(index)) is not None and 0 <= pos < len(frames):
                pkey = ("proxy", key, index)
                if (cached_pix := pixmaps.get(pkey)) is not None:
                    return cached_pix
                pix = pixmaps[pkey] = cv2_to_pixmap(match_raw_preview(self, self.raw_images[index], frames[pos]), **icc_kw)
                return pix
        return None
