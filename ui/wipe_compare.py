"""A/B wipe comparison helpers and mixin for OpenFocus."""
from PyQt6.QtCore import QSignalBlocker, Qt
from PyQt6.QtGui import QPixmap

from ui.display_profiles import display_profile_for
from locales import trans
from ui._main_hooks import (
    cv2_to_pixmap,
    record_feature_event,
    set_checked_quiet,
    show_warning_box,
)


def wipe_fit_pixels(frame):
    from core.source_frames import PREVIEW_EDGE, ProcessedFrame, SourceFrame, display_image
    if isinstance(frame, ProcessedFrame) or (isinstance(frame, SourceFrame) and frame.preview is None):
        return None
    image = display_image(frame)
    height, width = image.shape[:2]
    if max(width, height) <= PREVIEW_EDGE:
        return image
    scale = PREVIEW_EDGE / max(width, height)
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    import numpy as np
    cols = ((np.arange(w) + .5) * (width / w)).astype(np.intp)
    rows = ((np.arange(h) + .5) * (height / h)).astype(np.intp)
    return image[rows[:, None], cols]


_WIPE_ARRAY_PYRAMID_MAX_BYTES = 256 * 1024 * 1024


def _wipe_array_pyramid(frame, metadata, *, labels=None, scale_cfg=None, watermark_cfg=None,
                        icc_profile=b"", display_profile=b""):
    """Build a bounded C++17 DisplayPyramid for a plain in-memory high-res NumPy image."""
    if metadata is not None or icc_profile or display_profile or labels is not None or scale_cfg or watermark_cfg:
        return None
    import numpy as np
    if not isinstance(frame, np.ndarray) or frame.dtype not in (np.uint8, np.uint16):
        return None
    if frame.ndim not in (2, 3) or (frame.ndim == 3 and frame.shape[2] not in (1, 3)):
        return None
    from core.canvas_engine import DisplayPyramid, native_canvas_available
    from core.source_frames import PREVIEW_EDGE
    if not native_canvas_available():
        return None
    h, w = frame.shape[:2]
    if max(w, h) <= PREVIEW_EDGE or (w * h * 4 * 4) // 3 > _WIPE_ARRAY_PYRAMID_MAX_BYTES:
        return None
    fmt = "gray" if frame.ndim == 2 or frame.shape[2] == 1 else "bgr"
    return DisplayPyramid(frame, pixel_format=fmt, min_dim=256)


def wipe_fit_pixmap(host, frame, metadata, *, labels=None, target="input", index=0,
                    scale_cfg=None, watermark_cfg=None, output_id=None, annotations_baked=False,
                    icc_profile=b""):
    image = wipe_fit_pixels(frame)
    display_profile = display_profile_for(host) if getattr(host, "enable_ui_icc_preview", True) else b""
    if not getattr(host, "enable_ui_icc_preview", True):
        icc_profile = b""
    if image is None:
        pixmap = QPixmap(1, 1)
        pixmap.fill(Qt.GlobalColor.transparent)
    else:
        if metadata is not None and not getattr(frame, "preview_is_display", False):
            from utils.linear_dng import develop_linear
            image = develop_linear(image, metadata)
        if labels is not None or scale_cfg or watermark_cfg:
            manager = labels if labels is not None else host.label_manager
            image = manager.display_bgr_image(
                target, image, index, output_id=output_id, source_shape=frame.shape,
                scale_cfg=scale_cfg, watermark_cfg=watermark_cfg, annotations_baked=annotations_baked)
        pixmap = (cv2_to_pixmap(image, icc_profile=icc_profile, display_profile=display_profile)
                  if (icc_profile or display_profile) else host._bgr_to_pixmap(image))
    native = (None if (image is not None and image.shape[:2] == frame.shape[:2]) else (
        frame, dict(metadata=metadata, labels=labels, target=target, index=index,
                    scale_cfg=scale_cfg, watermark_cfg=watermark_cfg,
                    icc_profile=icc_profile, display_profile=display_profile)))
    return pixmap, native


def resolve_wipe_right_record(host, image, target):
    record = host.output_manager.record_for_image(image)
    if record is None and target == "registered":
        if (record_for_row := getattr(host.output_manager, "record_for_row", None)) is not None:
            for row in range(host.output_list.count()):
                cand = record_for_row(row)
                if cand is not None and cand.kind == "aligned" and any(f is image for f in (cand.aligned_frames or ())):
                    return cand
        selected = host.output_manager.record_for_item(host.output_list.currentItem())
        if selected is not None and selected.kind == "aligned":
            record = selected
    return record


class WipeCompareMixin:
    """A/B wipe comparison page controls, frame selection, and cached pixmap wiring."""

    def _wipe_right_record(self, image, target):
        return resolve_wipe_right_record(self, image, target)

    def _wipe_pixmap(self, kind: str, index: int, image):
        """Pixmap for one side of the wipe, cached by image identity and annotation state."""
        if image is None:
            return None
        cache = getattr(self, "_wipe_pix_cache", None)
        if cache is None:
            cache = self._wipe_pix_cache = {}
        record = None
        target = "input" if kind == "left" else ("registered" if self._wipe_right_shows_registration() else "output")
        if kind == "right":
            record = resolve_wipe_right_record(self, image, target)
            if target == "registered" and record is not None and record.kind == "aligned":
                index = next((i for i, item in enumerate(record.aligned_frames) if item is image), index)
        if target == "output":
            index = 0
        baked = record is not None and record.annotations_baked
        labeled = not baked and self.label_manager.is_enabled_for_target(target)
        label_revision = int(getattr(self.label_manager, "revision", 0))
        from utils import scalebar, watermark
        wm_target = "source" if target == "input" else target
        scale_cfg = None if baked else scalebar.export_cfg(self, target=wm_target, record=record)
        watermark_cfg = watermark.export_cfg(self, target=wm_target, record=record)
        scale_key = None if scale_cfg is None else tuple(sorted(scale_cfg.items()))
        watermark_key = None if watermark_cfg is None else tuple(sorted(watermark_cfg.items()))
        if target == "registered":
            metadata = (record.linear_dng_metadata if record is not None and record.kind == "aligned"
                        else getattr(self, "linear_dng_metadata", None))
        elif target == "output":
            metadata = getattr(record, "linear_dng_metadata", None)
            if record is None and (preview_rec := getattr(self, "_wipe_preview_record", None)) is not None and preview_rec.image is image:
                metadata = preview_rec.linear_dng_metadata
        else:
            metadata = getattr(self, "linear_dng_metadata", None)
        metadata = metadata or getattr(image, "linear_metadata", None)
        profile = b""
        if metadata is None:
            if target == "input":
                profiles = getattr(self, "image_icc_profiles", ())
                profile = profiles[index] if index < len(profiles) else b""
            elif target == "registered":
                profiles = getattr(record, "frame_icc_profiles", ())
                profile = profiles[index] if index < len(profiles) else b""
            elif (color_record := record or getattr(self, "_wipe_preview_record", None)) is not None and color_record.image is image:
                profile = color_record.icc_profile
        output_id = getattr(record, "output_id", None)
        key = (target, index, baked, labeled, scale_key, label_revision, watermark_key, output_id, metadata)
        entry = cache.get(kind)
        if entry is not None and entry[0] is image and entry[1] == key:
            return entry[2]
        labels = None
        if labeled:
            overrides = ({"registered": getattr(record, "aligned_frame_ids", ())}
                         if target == "registered" and record is not None and record.kind == "aligned" else None)
            labels = self.label_manager.snapshot(frame_ids_override=overrides)
            if output_id is not None:
                labels._snapshot_output_id = output_id
        pixmap, native = wipe_fit_pixmap(
            self, image, metadata, labels=labels, target=target, index=index,
            scale_cfg=scale_cfg, watermark_cfg=watermark_cfg, output_id=output_id,
            annotations_baked=baked, icc_profile=profile,
        )
        disp_prof = display_profile_for(self) if getattr(self, "enable_ui_icc_preview", True) else b""
        eff_icc = profile if getattr(self, "enable_ui_icc_preview", True) else b""
        pyramid = _wipe_array_pyramid(
            image, metadata, labels=labels, scale_cfg=scale_cfg, watermark_cfg=watermark_cfg,
            icc_profile=eff_icc, display_profile=disp_prof,
        )
        cache[kind] = (image, key, pixmap, native, pyramid)
        return pixmap

    def set_wipe_mode(self, enabled: bool) -> None:
        """Toggle the A/B wipe compare page of the result panel."""
        if enabled:
            if getattr(self, "roi_mode_active", False):
                enabled = False
            elif self.fusion_result is None and not self.fusion_results and not self.registration_results:
                show_warning_box(self, trans.t("msg_warning"), trans.t("wipe_need_result"))
                enabled = False
        set_checked_quiet(self.btn_wipe, enabled)
        if not enabled:
            if not self.wipe_active:
                return
            self.wipe_active = False
            self.wipe_bar.setVisible(False)
            self.wipe_widget.clear()
            self._wipe_source_cache = None
            self._wipe_pix_cache = {}
            if (sizes := self._wipe_normal_sizes) is not None:
                # QSplitter scales the saved sizes to the current view width.
                self._wipe_normal_sizes = None
                self.view_splitter.setSizes(sizes)
            self.view_stack.setCurrentIndex(0)
            return
        was_active = self.wipe_active
        sizes = None if was_active else self.view_splitter.sizes()
        self.render_manager.dismiss_live_preview()
        self.wipe_active = True
        self._setup_wipe_sliders()
        self.wipe_bar.setVisible(True)
        self.view_stack.setCurrentIndex(1)
        if sizes is not None:
            self._wipe_normal_sizes = sizes
            splitter = self.view_splitter
            source = splitter.widget(0)
            total = sum(sizes)
            source_width = max(source.minimumWidth(), source.minimumSizeHint().width(), total // 3)
            if source_width < sizes[0]:
                splitter.setSizes([source_width, total - source_width])
        self._update_wipe_images()
        if not was_active:
            record_feature_event(feature="wipe_compare", outcome="success", source="gui")

    def _setup_wipe_sliders(self) -> None:
        self._setup_wipe_left_slider()
        with QSignalBlocker(self.slider_wipe_right):
            self._wipe_right_count = len(self.fusion_results) or len(self.registration_results)
            self.slider_wipe_right.setRange(0, max(0, self._wipe_right_count - 1))
            self.slider_wipe_right.setEnabled(not self.chk_wipe_follow_right.isChecked() and self._wipe_right_count > 0)

    def _setup_wipe_left_slider(self) -> None:
        record = self._wipe_record()
        context = record.context if record is not None else None
        frames = (record.aligned_source_frames if record is not None and record.kind == "aligned"
                  else context.frames if context is not None else ())
        with QSignalBlocker(self.slider_wipe_left):
            self.slider_wipe_left.setRange(0, max(0, len(frames) - 1))
            self.slider_wipe_left.setEnabled(bool(frames) and not self.chk_wipe_follow_left.isChecked())

    def refresh_wipe_controls(self) -> None:
        self._setup_wipe_sliders()
        self._update_wipe_images()

    def _on_wipe_follow_left_toggled(self, checked: bool) -> None:
        self._setup_wipe_left_slider()
        if checked and 0 <= self.current_display_index:
            self.slider_wipe_left.setValue(self.current_display_index)
        if self.wipe_active:
            self._update_wipe_images()

    def _on_wipe_left_slider_changed(self, value: int) -> None:
        if self.wipe_active:
            self.lbl_wipe_left_index.setText(trans.t("wipe_frame_fmt").format(value + 1))
            self._update_wipe_images()

    def _on_wipe_follow_right_toggled(self, checked: bool) -> None:
        self.slider_wipe_right.setEnabled(not checked and getattr(self, "_wipe_right_count", 0) > 0)
        if self.wipe_active:
            self._update_wipe_images()

    def _on_wipe_right_slider_changed(self, value: int) -> None:
        if self.wipe_active:
            self.lbl_wipe_right_index.setText(trans.t("wipe_result_fmt").format(value + 1))
            self._update_wipe_images()

    def _wipe_record(self):
        if (image := self._wipe_right_image()) is None:
            return None
        preview = getattr(self, "_wipe_preview_record", None)
        if preview is not None and preview.image is image:
            return preview
        row = self.output_list.currentRow() if self.chk_wipe_follow_right.isChecked() else self.slider_wipe_right.value()
        record = self.output_manager.record_for_row(row)
        if record is not None and record.kind == "aligned" and any(frame is image for frame in record.aligned_frames):
            return record
        return self.output_manager.record_for_image(image)

    def _wipe_left_index(self) -> int:
        record = self._wipe_record()
        context = record.context if record is not None else None
        frames = (record.aligned_source_frames if record is not None and record.kind == "aligned"
                  else context.frames if context is not None else ())
        if not frames:
            return -1
        if self.chk_wipe_follow_left.isChecked():
            indices = record.aligned_source_indices if record.kind == "aligned" else context.source_indices
            return indices.index(self.current_display_index) if self.current_display_index in indices else 0
        return min(self.slider_wipe_left.value(), len(frames) - 1)

    def _wipe_left_frame(self):
        record = self._wipe_record()
        context = record.context if record is not None else None
        if (index := self._wipe_left_index()) < 0:
            return None
        if record.kind == "aligned":
            from core.render_context import SourceFrame
            return SourceFrame(str(index), "", record.aligned_source_frames[index])
        frame = context.frames[index]
        image = self._wipe_right_image()
        if (image is None or image.shape[:2] != (context.height, context.width)
                or frame.offset_x < 0 or frame.offset_y < 0
                or frame.offset_x + frame.width > context.width or frame.offset_y + frame.height > context.height):
            return None
        return frame

    def _wipe_right_index(self) -> int:
        if self.chk_wipe_follow_right.isChecked():
            if self.fusion_result is not None:
                return max(0, self.output_list.currentRow())
            if self.registration_results:
                return max(0, min(self.current_result_index, len(self.registration_results) - 1))
            return 0
        return self.slider_wipe_right.value()

    def _wipe_right_image(self):
        if self.chk_wipe_follow_right.isChecked():
            if self.fusion_result is not None:
                return self.fusion_result
            return self.registration_results[self._wipe_right_index()] if self.registration_results else None
        index = self.slider_wipe_right.value()
        if self.fusion_results:
            record = self.output_manager.record_for_row(index)
            if record is not None and record.kind == "aligned":
                frames = record.aligned_frames
                return frames[max(0, min(self.current_result_index, len(frames) - 1))] if frames else None
            return self.fusion_results[index] if 0 <= index < len(self.fusion_results) else None
        return self.registration_results[index] if 0 <= index < len(self.registration_results) else None

    def _wipe_right_shows_registration(self) -> bool:
        if self.chk_wipe_follow_right.isChecked():
            return self.fusion_result is None and bool(self.registration_results)
        record = self.output_manager.record_for_row(self.slider_wipe_right.value())
        return bool(record is not None and record.kind == "aligned") or (
            not self.fusion_results and bool(self.registration_results))

    def _update_wipe_images(self) -> None:
        if not self.wipe_active or getattr(self, "_shutting_down", False):
            return
        self._setup_wipe_left_slider()
        record = self._wipe_record()
        context = record.context if record is not None else None
        revision = (record.aligned_source_revision if record is not None and record.kind == "aligned"
                    else context.source_revision if context is not None else None)
        stale = revision is not None and revision != getattr(self, "source_revision", 0)
        if stale and self.chk_wipe_follow_left.isChecked():
            set_checked_quiet(self.chk_wipe_follow_left, False)
            self.slider_wipe_left.setValue(0)
            self._setup_wipe_left_slider()
        right_image = self._wipe_right_image()
        frame = self._wipe_left_frame()
        left_idx = self._wipe_left_index()
        source_index = (context.source_indices[left_idx]
                        if context is not None and 0 <= left_idx < len(context.source_indices) else -1)
        annotate_source = (frame is not None and not stale and record.kind != "aligned"
                           and frame.offset_x == 0 and frame.offset_y == 0
                           and 0 <= source_index < len(self.raw_images)
                           and self.raw_images[source_index] is frame.image)
        if not annotate_source:
            getattr(self, "_wipe_pix_cache", {}).pop("left", None)
        cached = getattr(self, "_wipe_source_cache", None)
        left_native = left_pyramid = None
        metadata = (getattr(record, "linear_dng_metadata", None)
                    or (getattr(frame.image, "linear_metadata", None) if frame is not None else None))
        if frame is None:
            self._wipe_source_cache = None
            left_pix = None
        elif annotate_source:
            self._wipe_source_cache = None
            left_pix = self._wipe_pixmap("left", source_index, frame.image)
            entry = getattr(self, "_wipe_pix_cache", {}).get("left")
            left_native = entry[3] if entry is not None else None
            left_pyramid = entry[4] if entry is not None and len(entry) > 4 else None
        elif cached is not None and cached[0] is frame.image and cached[1] is metadata:
            left_pix, left_native = cached[2], cached[3]
            left_pyramid = cached[4] if len(cached) > 4 else None
        else:
            profiles = getattr(context, "frame_icc_profiles", ())
            profile = profiles[left_idx] if metadata is None and left_idx < len(profiles) else b""
            left_pix, left_native = wipe_fit_pixmap(self, frame.image, metadata, icc_profile=profile)
            disp_prof = display_profile_for(self) if getattr(self, "enable_ui_icc_preview", True) else b""
            eff_icc = profile if getattr(self, "enable_ui_icc_preview", True) else b""
            left_pyramid = _wipe_array_pyramid(frame.image, metadata, icc_profile=eff_icc, display_profile=disp_prof)
            self._wipe_source_cache = (frame.image, metadata, left_pix, left_native, left_pyramid)
        right_pix = self._wipe_pixmap("right", self._wipe_right_index(), right_image)
        entry = getattr(self, "_wipe_pix_cache", {}).get("right")
        right_native = entry[3] if right_pix is not None and entry is not None else None
        right_pyramid = entry[4] if right_pix is not None and entry is not None and len(entry) > 4 else None
        left_title = trans.t("wipe_output_source").format(n=left_idx + 1) if frame is not None else "-"
        if self.chk_wipe_follow_right.isChecked():
            right_title = trans.t("wipe_opt_registered" if self._wipe_right_shows_registration() else "wipe_opt_result")
        else:
            right_title = trans.t("wipe_result_fmt").format(self.slider_wipe_right.value() + 1)
        record = self._wipe_record()
        independent = bool(frame is not None and record is not None and record.kind == "aligned")
        notices = ([trans.t("wipe_source_unavailable")] if frame is None else
                   ([trans.t("wipe_source_historical")] if stale else [])
                   + ([trans.t("wipe_alignment_independent")] if independent else []))
        self.wipe_widget.set_images(
            left_pix, right_pix, f"A: {left_title}", f"B: {right_title}",
            left_offset=(frame.offset_x, frame.offset_y) if frame is not None else (0, 0),
            left_size=(frame.width, frame.height) if frame is not None else None,
            right_size=(right_image.shape[1], right_image.shape[0]) if right_image is not None else None,
            independent=independent, notice="\n".join(notices),
            left_native=left_native, right_native=right_native,
            left_pyramid=left_pyramid, right_pyramid=right_pyramid,
        )
        self.lbl_wipe_left_index.setText(left_title)
        self.lbl_wipe_right_index.setText(right_title)
