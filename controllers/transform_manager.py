import cv2
from typing import Any
from weakref import WeakKeyDictionary
from core.source_frames import PREVIEW_EDGE, PreviewPixels, SourceFrame, display_image, preview_ready, transform_frame

from PyQt6.QtGui import QFont, QPixmap

from utils import show_error_box, show_success_box, show_warning_box, get_default_font
from utils.frame_pixels import block_signals
from utils.logging_setup import get_logger
from locales import trans

logger = get_logger(__name__)


def _get_downsample_dialog():
    dialog_cls = globals().get('DownsampleDialog')
    if dialog_cls is None:
        from dialogs import DownsampleDialog as dialog_cls
        globals()['DownsampleDialog'] = dialog_cls
    return dialog_cls


def __getattr__(name: str):
    if name == 'DownsampleDialog':
        return _get_downsample_dialog()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class TransformManager:
    """Handles transformations applied to the currently loaded image stack."""

    def __init__(self, window: Any) -> None:
        self.window = window

    @staticmethod
    def _is_heavy_non_source(frame: Any) -> bool:
        return (not isinstance(frame, SourceFrame)
                and hasattr(frame, "shape")
                and max(frame.shape[:2]) > PREVIEW_EDGE)

    def rotate_stack(self, rotation_code: int) -> None:
        """Rotate every image in the current stack."""
        window = self.window
        if not window.raw_images:
            show_warning_box(window, trans.t("msg_no_images_title"), trans.t("msg_no_images_rotate"))
            return

        self._transform_stack('rotate', rotation_code)

    def flip_stack(self, flip_code: int) -> None:
        """Flip every image in the current stack."""
        window = self.window
        if not window.raw_images:
            show_warning_box(window, trans.t("msg_no_images_title"), trans.t("msg_no_images_flip"))
            return

        self._transform_stack('flip', flip_code)

    def _transform_stack(self, operation: str, code: int) -> None:
        window = self.window
        index = getattr(window, "current_display_index", 0)
        try:
            raw = [transform_frame(img, operation, code=code) for img in window.raw_images]
            base = getattr(window, "base_images", None)
            transformed_base = ([transform_frame(img, operation, code=code) for img in base]
                                if base else base)
            transforms = list(getattr(window, "source_transforms", [])) + [
                {"operation": operation, "code": int(code)}]
        except Exception as exc:
            show_error_box(window, trans.t("msg_resize_error_title"),
                           trans.t("msg_resize_error_text"), str(exc))
            return
        window.push_undo()
        window.raw_images = raw
        window.base_images = transformed_base
        window.source_transforms = transforms
        masks = getattr(window, 'fusion_masks', {})
        if masks:
            if operation == 'rotate':
                transform = {
                    cv2.ROTATE_90_CLOCKWISE: lambda x, y: (1 - y, x),
                    cv2.ROTATE_180: lambda x, y: (1 - x, 1 - y),
                    cv2.ROTATE_90_COUNTERCLOCKWISE: lambda x, y: (y, 1 - x),
                }[code]
                swap_axes = code != cv2.ROTATE_180
            else:
                def transform(x, y):
                    return (1 - x if code != 0 else x, 1 - y if code <= 0 else y)

                swap_axes = False
            window.fusion_masks = {
                row: tuple((erase, ry if swap_axes else rx, rx if swap_axes else ry,
                            tuple(transform(x, y) for x, y in points))
                           for erase, rx, ry, points in strokes)
                for row, strokes in masks.items()
            }
        self._invalidate_processing_results(clear_output_view=True, preserve_outputs=True)
        self.reload_image_stack(initial_index=index, transform_committed=True)

    def resize_all_images(self) -> None:
        """Resize working images according to the down-sample dialog."""
        window = self.window
        if not window.raw_images:
            show_warning_box(window, trans.t("msg_no_images_title"), trans.t("msg_no_images_resize"))
            return
        if any(img.ndim == 3 and img.shape[2] == 4 for img in window.raw_images):
            show_warning_box(window, trans.t('msg_warning'),
                             trans.t('transparent_desktop_unsupported').format(path=''))
            return

        # base_images are the sharpest frames the session holds, decoded at
        # base_scale relative to the files on disk. Rescaling must start from
        # them: resizing raw_images again compounds the previous downsample,
        # and a target above base_scale only upscales blur.
        base_scale = float(getattr(window, "base_scale_factor", 1.0) or 1.0)
        base_scale = min(1.0, max(0.01, base_scale))
        current_scale = min(base_scale, float(getattr(window, "current_scale_factor", 1.0) or 1.0))
        base_height, base_width = window.base_images[0].shape[:2]
        dialog = _get_downsample_dialog()(window, initial_scale=current_scale, max_scale=base_scale,
                                  base_dimensions=(base_width, base_height))
        if not dialog.exec():
            return

        new_scale = dialog.get_scale_factor()
        if new_scale == current_scale:
            return

        index = getattr(window, "current_display_index", 0)
        old_height, old_width = window.raw_images[0].shape[:2]
        try:
            if new_scale >= base_scale:
                raw = list(window.base_images)
            else:
                factor = new_scale / base_scale
                new_width = max(1, int(window.base_images[0].shape[1] * factor))
                new_height = max(1, int(window.base_images[0].shape[0] * factor))
                raw = [transform_frame(img, 'resize', width=new_width, height=new_height)
                       for img in window.base_images]
            actual_height, actual_width = raw[0].shape[:2]
            x_ratio, y_ratio = actual_width / old_width, actual_height / old_height
            manager = getattr(window, "label_manager", None)
            labels = []
            if manager is not None:
                for label in manager._labels:
                    if label.target != "output":
                        config = label.config
                        labels.append((config, int(round(config.x_location * x_ratio)),
                                       int(round(config.y_location * y_ratio)),
                                       max(1, int(round(config.font_size * min(x_ratio, y_ratio))))))
            metadata_scale = getattr(window, "source_px_um", None)
            new_metadata_scale = (metadata_scale * old_width / actual_width
                                  if metadata_scale else metadata_scale)
        except Exception as exc:
            show_error_box(window, trans.t("msg_resize_error_title"),
                           trans.t("msg_resize_error_text"), f"Error: {exc}")
            return
        window.push_undo()
        window.raw_images = raw
        window.current_scale_factor = new_scale
        for config, x, y, font_size in labels:
            config.x_location, config.y_location, config.font_size = x, y, font_size
        if labels:
            manager._bump_revision()
        if metadata_scale:
            window.source_px_um = new_metadata_scale
        self._invalidate_processing_results(clear_output_view=True, preserve_outputs=True)
        if self.reload_image_stack(initial_index=index, transform_committed=True):
            show_success_box(
                window, trans.t("msg_success"),
                trans.t("msg_resize_success_text").format(
                    percent=f'{new_scale * 100:.6f}'.rstrip('0').rstrip('.')),
            )

    def reload_image_stack(self, initial_index: int | None = 0, *, transform_committed: bool = False) -> bool:
        """Refresh pixmaps and list widgets after a stack mutation."""
        window = self.window
        try:
            if not window.raw_images:
                window.source_revision = getattr(window, "source_revision", 0) + 1
                window.current_display_index = -1
                self._update_sharpness_curve(window)
                window.stack_images = []
                window._source_pixmap_lru = []
                bounded_cache = getattr(window, "_bounded_source_previews", None)
                if bounded_cache:
                    bounded_cache.clear()
                window._bounded_source_preview_bytes = 0
                bounded_scores = getattr(window, "_bounded_source_scores", None)
                if bounded_scores:
                    bounded_scores.clear()
                window._source_preview_pending = None
                for w_dict_name in ("_source_preview_workers", "_source_decode_workers"):
                    for worker in tuple(getattr(window, w_dict_name, {}).values()):
                        worker.request_cancel()
                window._source_region_pending = None
                window._source_display_key = None
                window.source_manager.update_file_list([], [])
                window.source_manager.update_slider_range()
                with block_signals(window.stack_slider):
                    window.stack_slider.setValue(0)
                window.source_control_bar.setVisible(False)
                window.lbl_stack_info.setText("-- / --")
                window.add_label_action.setEnabled(False)
                window.resize_action.setEnabled(False)
                window.lbl_source_img.clear()
                window.lbl_source_img.setText(trans.t('drag_hint'))
                from utils import watermark
                watermark.reset_for_new_stack(window)
                persist = getattr(window, "persist_settings", None)
                if callable(persist):
                    try:
                        persist()
                    except Exception:
                        pass
                sync = getattr(window, "_sync_watermark_actions", None)
                if callable(sync):
                    sync()
                window.lbl_source_img.setFont(QFont(get_default_font(), 16))
                
                if hasattr(window, "update_loaded_status"):
                    window.update_loaded_status()
                return True

            # Display pixmaps are generated lazily per frame (see
            # main.get_or_create_source_pixmap): pre-rendering full-resolution
            # pixmaps for every frame costs seconds and hundreds of MB on
            # large stacks, while only one frame is visible at a time.
            window.stack_images = [None] * len(window.raw_images)
            window._source_pixmap_lru = []
            # Invalidate mutable NumPy preview/sharpness caches and advance revision
            # so in-place edited arrays never reuse stale pixels or scores.
            window.source_revision = getattr(window, "source_revision", 0) + 1
            bounded_cache = getattr(window, "_bounded_source_previews", None)
            if bounded_cache:
                bounded_cache.clear()
            window._bounded_source_preview_bytes = 0
            bounded_scores = getattr(window, "_bounded_source_scores", None)
            if bounded_scores:
                bounded_scores.clear()
            metadata = getattr(window, "linear_dng_metadata", None)
            if metadata is None:
                thumbnails = []
                for image in window.raw_images:
                    if self._is_heavy_non_source(image):
                        thumbnails.append(QPixmap())
                    else:
                        thumbnails.append(window.image_loader.create_thumbnails([image], thumb_size=40)[0])
            else:
                from utils.linear_dng import develop_linear
                thumbnails = []
                for image in window.raw_images:
                    if not preview_ready(image):
                        thumbnails.append(QPixmap())
                        continue
                    if getattr(image, 'preview_is_display', False):
                        thumbnails.extend(window.image_loader.create_thumbnails([image], thumb_size=40))
                        continue
                    image = display_image(image)
                    h, w = image.shape[:2]
                    scale = 40 / max(h, w)
                    small = cv2.resize(image, (max(1, int(w * scale)), max(1, int(h * scale))),
                                       interpolation=cv2.INTER_AREA)
                    thumbnails.extend(window.image_loader.create_thumbnails(
                        [develop_linear(small, metadata)], thumb_size=40))

            # Per-frame sharpness for the curve above the navigation slider
            self._update_sharpness_curve(window)
            window.source_manager.update_file_list(window.image_filenames, thumbnails)

            if window.stack_images:
                window.source_control_bar.setVisible(True)
                window.add_label_action.setEnabled(True)
                window.resize_action.setEnabled(True)
                sync = getattr(window, "_sync_watermark_actions", None)
                if callable(sync):
                    sync()

                target_index = 0 if initial_index is None else int(initial_index)
                window.source_manager.sync_preview_navigation(target_index)
            if hasattr(window, '_start_source_previews'):
                window._skip_redundant_sharpness_sync = True
                try:
                    window._start_source_previews()
                finally:
                    window._skip_redundant_sharpness_sync = False
                
            if hasattr(window, "update_loaded_status"):
                window.update_loaded_status()
            return True

        except Exception as exc:  # pylint: disable=broad-except
            show_error_box(
                window,
                trans.t("msg_reload_error_title"),
                (trans.t("msg_transform_committed_refresh_failed") if transform_committed
                 else trans.t("msg_reload_error_text")),
                f"Error: {str(exc)}",
            )
            return False
        finally:
            # Any stack mutation (load, rotate, flip, resize, delete) can
            # invalidate the wipe view's frame ranges — resync it here so no
            # caller has to remember.
            if getattr(window, "wipe_active", False) and hasattr(window, "refresh_wipe_controls"):
                window.refresh_wipe_controls()

    @staticmethod
    def _update_sharpness_curve(window) -> None:
        """Compute per-frame Laplacian variance (on small copies) and feed the
        curve widget above the source slider."""
        curve = getattr(window, "sharpness_curve", None)
        if curve is None:
            return
        rows = window.included_indices()
        frames = [window.raw_images[row] for row in rows]
        if not frames or any(not preview_ready(frame) for frame in frames):
            curve.clear()
            return
        if any(img.ndim == 3 and img.shape[2] == 4 for img in frames):
            curve.clear()
            return
        bounded_scores = getattr(window, "_bounded_source_scores", None)
        bounded_cache = getattr(window, "_bounded_source_previews", None)
        for frame in frames:
            if TransformManager._is_heavy_non_source(frame):
                s_entry = bounded_scores.get(id(frame)) if bounded_scores else None
                if s_entry is not None and s_entry[0] is frame and s_entry[1] is not None:
                    continue
                entry = bounded_cache.get(id(frame)) if bounded_cache else None
                if entry is None or entry[0] is not frame or entry[2] is None:
                    curve.clear()
                    return
        try:
            scores = getattr(window, "_source_preview_sharpness", None)
            if scores is None:
                scores = window._source_preview_sharpness = WeakKeyDictionary()
            values = []
            for frame in frames:
                if TransformManager._is_heavy_non_source(frame):
                    s_entry = bounded_scores.get(id(frame)) if bounded_scores else None
                    if s_entry is not None and s_entry[0] is frame and s_entry[1] is not None:
                        values.append(s_entry[1])
                    else:
                        values.append(bounded_cache[id(frame)][2])
                    continue
                # Disk-backed previews have stable pixels. Weak keys let the
                # scores follow their lifetime, including previews held by undo.
                preview = frame.preview if isinstance(frame, SourceFrame) else None
                cacheable = isinstance(preview, PreviewPixels)
                if cacheable:
                    score = getattr(preview, 'sharpness', None)
                    if score is None:
                        score = scores.get(preview)
                    if score is not None:
                        values.append(score)
                        continue
                img = preview.get() if cacheable else display_image(frame)
                h, w = img.shape[:2]
                scale = 320.0 / max(h, w)
                small = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))),
                                   interpolation=cv2.INTER_AREA) if scale < 1.0 else img
                gray = small if small.ndim == 2 else cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                if cacheable:
                    scores[preview] = score
                values.append(score)
            names = getattr(window, "image_filenames", ()) or ()
            labels = getattr(window, "label_manager", None)
            get_frame_ids = getattr(labels, "frame_ids", None)
            frame_ids = get_frame_ids("input") if get_frame_ids is not None else ()
            sources = [(names[row] if row < len(names) else "",
                        frame_ids[row] if row < len(frame_ids) else "") for row in rows]
            curve.set_data(values, rows=rows, sources=sources)
            curve.set_current(window.current_display_index)
        except Exception as exc:
            curve.clear()
            logger.warning("sharpness analysis failed: %s", exc)

    def reset_roi_selection(self) -> None:
        """Drop *all* ROI state: aligned stack, the rect drawn on the result
        view and the tool button.

        Half a reset used to leave the rectangle behind, so the next render
        cropped the new stack with the previous stack's ROI. Idempotent: it is
        called on every stack mutation and on clear."""
        window = self.window
        window._roi_restore_waiting = None
        window._roi_align_restore = None
        window._roi_align_context = None
        worker = getattr(window, 'roi_alignment_worker', None)
        if worker is not None and worker.isRunning():
            worker.cancel()

        key = getattr(window, "_roi_display_key", None)
        if key is not None:
            release = getattr(window, "_release_roi_regions", None)
            if callable(release):
                release(key)
            else:
                window._roi_display_key = None

        window.roi_aligned_images = []
        window.roi_defect_repair = None
        window.roi_aligned_raw_count = 0
        window.roi_mode_active = False
        window.roi_source_revision = None
        window.roi_included_indices = None
        window.roi_alignment_key = None

        result_view = getattr(window, "lbl_result_img", None)
        if result_view is not None:
            # roi_mode = False clears the stored rect too; set_roi_rect(None)
            # keeps both code paths in sync with the render manager.
            result_view.roi_mode = False
            result_view.set_roi_rect(None)

        roi_button = getattr(window, "btn_preview_roi", None)
        if roi_button is not None:
            # Signals blocked: toggling it would re-enter the main window's
            # ROI-mode handler from the middle of a reset.
            with block_signals(roi_button):
                roi_button.setChecked(False)

    def invalidate_processing_results(self, clear_output_view: bool = False, preserve_outputs: bool = False) -> None:
        """Expose processing reset so other controllers can reuse it."""
        self._invalidate_processing_results(clear_output_view, preserve_outputs)

    def _invalidate_processing_results(self, clear_output_view: bool = False, preserve_outputs: bool = False) -> None:
        """Clear cached processing results and reset related UI elements."""
        window = self.window

        window.source_revision = getattr(window, "source_revision", 0) + 1
        window.source_content_revision = getattr(window, "source_content_revision", 0) + 1
        window._source_display_key = None
        for field in ('_source_decode_workers', '_source_preview_workers'):
            for worker in tuple(getattr(window, field, {}).values()):
                worker.request_cancel()
        from core.source_frames import SOURCE_CACHE, PREVIEW_CACHE
        SOURCE_CACHE.clear()
        PREVIEW_CACHE.clear()
        window.alignment_request_key = None
        window._wipe_preview_record = None
        window.last_render_context = None
        render = getattr(window, "render_manager", None)
        context_worker = getattr(render, "context_worker", None)
        if context_worker is not None:
            context_worker.cancel()
        clear_prepared = getattr(render, 'clear_prepared_cache', None)
        if callable(clear_prepared):
            clear_prepared()
        if (render is not None and getattr(render, "worker", None) is None
                and not getattr(render, "_render_pending", False)):
            render._render_context = None

        window.aligned_images = []
        window.is_images_aligned = False
        window.last_alignment_options = None
        window.alignment_defect_repair = None

        # 清空ROI对齐缓存（含结果视图上的选区与按钮状态）
        self.reset_roi_selection()
        clear_align_roi = getattr(window, "clear_alignment_roi", None)
        if callable(clear_align_roi):
            clear_align_roi(refresh=False)
        invalidate_aligned = getattr(window, "_invalidate_aligned_preview", None)
        if callable(invalidate_aligned):
            invalidate_aligned(refresh=True)

        output = getattr(window, 'output_manager', None)
        cancel = getattr(output, 'cancel_registration_preview', None)
        if callable(cancel):
            cancel()
        window.registration_results = []
        window.registration_frame_ids = []
        window.registered_source_indices = []
        window.registration_filenames = []
        window.current_result_index = -1

        window.add_label_action.setEnabled(False)
        window.resize_action.setEnabled(False)

        with block_signals(window.result_slider):
            window.result_slider.setRange(0, 0)
            window.result_slider.setValue(0)
        window.result_slider.setEnabled(False)
        window.result_control_bar.setVisible(False)
        window.lbl_result_info.setText("-- / --")

        if preserve_outputs:
            window.fusion_result = window.fusion_results[0] if window.fusion_results else None
            if hasattr(window, "output_manager"):
                window.output_manager.update_output_count()
        else:
            window.fusion_result = None
            window.fusion_results = []

            clear_previews = getattr(output, 'clear_registration_previews', None)
            if callable(clear_previews):
                clear_previews()

            if hasattr(window, "output_list"):
                window.output_list.clear()
            if hasattr(window, "output_manager"):
                window.output_manager.update_output_count()

        if clear_output_view:
            window.preview_result = None
            window.lbl_result_img.clear()
            window.lbl_result_img.setText(trans.t("result_hint"))
