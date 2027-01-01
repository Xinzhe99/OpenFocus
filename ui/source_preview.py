"""Bounded source-frame preview cache, region decode, and source canvas view mixin."""
from collections import OrderedDict

from PyQt6.QtCore import QPoint, QSignalBlocker, QTimer
from PyQt6.QtGui import QIcon
from PyQt6.QtWidgets import QMessageBox

from ui.display_profiles import display_profile_for
from locales import trans
from ui._main_hooks import cv2_to_pixmap, resolve_lazy, show_message_box, wire_region_worker


def match_raw_preview(host, frame, image):
    """Show a RAW file's embedded preview in the colours its developed pixels will have."""
    match = getattr(host, "_raw_preview_match", None)
    return image if match is None else match.apply(frame, image)


def raw_match_paths(host, index):
    """Paths to learn preview colours for, or None when this frame needs no colour match."""
    from core.image_loader import is_raw_source
    from core.source_frames import SourceFrame
    frame = host.raw_images[index]
    if (not isinstance(frame, SourceFrame) or not is_raw_source(frame.path)
            or (frame.preview is not None and not frame._preview_is_embedded)):
        return None
    match = getattr(host, "_raw_preview_match", None)
    if match is not None and match.covers(frame):
        return None
    return tuple(item.path for item in host.raw_images if isinstance(item, SourceFrame))


class SourcePreviewMixin:
    """Source canvas preview caching, async thumbnail/sharpness generation, and region streaming."""

    _BOUNDED_SOURCE_PREVIEW_MAX_ENTRIES = 16
    _BOUNDED_SOURCE_PREVIEW_MAX_BYTES = 24 * 1024 * 1024

    def _has_bounded_source_score(self, frame) -> bool:
        fid = id(frame)
        if (scores := self.__dict__.get("_bounded_source_scores")) and (e := scores.get(fid)) and e[0] is frame and e[1] is not None:
            return True
        if (cache := self.__dict__.get("_bounded_source_previews")) and (e := cache.get(fid)) and e[0] is frame and e[2] is not None:
            return True
        return False

    def _remember_bounded_source_preview(self, frame, preview_img, score=None) -> None:
        fid = id(frame)
        if score is not None:
            self.__dict__.setdefault("_bounded_source_scores", {})[fid] = (frame, score)
        if preview_img is None:
            return
        cache = self.__dict__.get("_bounded_source_previews")
        if not isinstance(cache, OrderedDict):
            cache = self._bounded_source_previews = OrderedDict()
            self._bounded_source_preview_bytes = 0
        total_bytes = int(self.__dict__.get("_bounded_source_preview_bytes", 0))
        if (existing := cache.pop(fid, None)) is not None and existing[1] is not None:
            total_bytes = max(0, total_bytes - existing[1].nbytes)
        if score is None:
            score_entry = self.__dict__.get("_bounded_source_scores", {}).get(fid)
            if score_entry is not None and score_entry[0] is frame:
                score = score_entry[1]
            elif existing is not None and existing[0] is frame:
                score = existing[2]
        cache[fid] = (frame, preview_img, score)
        total_bytes += preview_img.nbytes
        while len(cache) > self._BOUNDED_SOURCE_PREVIEW_MAX_ENTRIES or total_bytes > self._BOUNDED_SOURCE_PREVIEW_MAX_BYTES:
            _, evicted = cache.popitem(last=False)
            if evicted[1] is not None:
                total_bytes = max(0, total_bytes - evicted[1].nbytes)
        self._bounded_source_preview_bytes = total_bytes

    def get_or_create_source_pixmap(self, index: int):
        if 0 <= index < len(self.stack_images):
            lru = self.__dict__.setdefault("_source_pixmap_lru", [])
            if self.stack_images[index] is None and index < len(self.raw_images):
                from core.source_frames import PREVIEW_EDGE, SourceFrame, display_image
                frame = self.raw_images[index]
                bounded = self.__dict__.get("_bounded_source_previews")
                entry = bounded.get(id(frame)) if bounded else None
                if entry is not None and entry[0] is frame and entry[1] is not None:
                    image = entry[1]
                    if hasattr(bounded, "move_to_end"):
                        bounded.move_to_end(id(frame))
                else:
                    image = display_image(frame)
                    h, w = image.shape[:2]
                    if max(h, w) > 1024:
                        _cv2 = resolve_lazy("cv2")
                        factor = 1024 / max(h, w)
                        image = _cv2.resize(image, (max(1, round(w * factor)), max(1, round(h * factor))),
                                            interpolation=_cv2.INTER_AREA)
                        if not isinstance(frame, SourceFrame):
                            pf = PREVIEW_EDGE / max(image.shape[:2])
                            p768 = (_cv2.resize(image, (max(1, round(image.shape[1] * pf)),
                                                        max(1, round(image.shape[0] * pf))),
                                                interpolation=_cv2.INTER_AREA) if pf < 1.0 else image)
                            self._remember_bounded_source_preview(frame, p768)
                image = match_raw_preview(self, frame, image)
                if self.linear_dng_metadata is not None and not getattr(frame, "preview_is_display", False):
                    from utils.linear_dng import develop_linear
                    image = develop_linear(image, self.linear_dng_metadata)
                from core.color_management import convert_bgr_for_display
                from core.raw_look import preview_profile, shown_profile
                managed, profiles = self.enable_ui_icc_preview, self.image_icc_profiles
                profile = profiles[index] if self.linear_dng_metadata is None and index < len(profiles) else b""
                image = convert_bgr_for_display(image, shown_profile(preview_profile(frame, profile), managed),
                                                display_profile_for(self) if managed else b"")
                from ui.qt_image_utils import create_pixmaps
                self.stack_images[index] = create_pixmaps([image], max_size=(1024, 1024))[0]
            if self.stack_images[index] is not None:
                if index in lru:
                    lru.remove(index)
                lru.append(index)
                while len(lru) > 12:
                    evict = lru.pop(0)
                    if 0 <= evict < len(self.stack_images) and evict != index:
                        self.stack_images[evict] = None
        return self.stack_images[index] if 0 <= index < len(self.stack_images) else None

    def _install_raw_match(self, match):
        from core.raw_preview_match import embedded_raw_source
        self._raw_preview_match = match
        self._aligned_preview_pixmaps, self._wipe_source_cache = {}, None
        for index, frame in enumerate(self.raw_images):
            if index < len(self.stack_images) and embedded_raw_source(frame) is not None:
                self.stack_images[index] = None

    def _hold_source_view(self, frame):
        """Keep the last image, zoom and pan while the next frame is prepared."""
        if not self.lbl_source_img.shows_source_size((frame.shape[1], frame.shape[0])):
            self.lbl_source_img.clear()
            self.lbl_source_img.setText(trans.t("msg_loading_stack"))

    def _start_source_previews(self, selected_index=None):
        from core.source_frames import preview_ready
        from ui.source_preview_workers import SourcePreviewWorker
        revision = getattr(self, "source_revision", 0)
        workers = self.__dict__.setdefault("_source_preview_workers", {})
        if selected_index is not None and selected_index in self.excluded_frames:
            return
        display_key = getattr(self, "_source_display_key", None) if selected_index is not None else None
        request = (revision, id(self.raw_images), selected_index, display_key)
        if workers:
            active_request, active_worker = next(iter(workers.items()))
            if request == active_request and not active_worker.cancelled:
                self._source_preview_pending = None
                return
            pending = getattr(self, "_source_preview_pending", None)
            if selected_index is None and (
                    (active_request[:2] == request[:2] and not active_worker.cancelled)
                    or (pending is not None and pending[:2] == request[:2])):
                return
            self._source_preview_pending = request
            active_worker.request_cancel()
            return
        self._source_preview_pending = None
        if selected_index is not None:
            indices = [selected_index]
        else:
            raw_images = self.raw_images
            file_list = self.file_list
            is_heavy = resolve_lazy("TransformManager")._is_heavy_non_source
            has_score = getattr(self, "_has_bounded_source_score", None)
            indices = [
                i for i in self.included_indices()
                if not preview_ready(raw_images[i])
                or ((item := file_list.item(i)) is not None and item.icon().isNull())
                or (is_heavy(raw_images[i]) and not (has_score is not None and has_score(raw_images[i])))
            ]
        if not indices:
            if not getattr(self, "_skip_redundant_sharpness_sync", False):
                resolve_lazy("TransformManager")._update_sharpness_curve(self)
            return
        match_paths = raw_match_paths(self, selected_index) if selected_index is not None else None
        worker = (SourcePreviewWorker(self.raw_images, request, indices, selected_display=True, match_paths=match_paths)
                  if selected_index is not None else SourcePreviewWorker(self.raw_images, request, indices))
        workers[request] = worker

        def install_match(index=None):
            if match_paths is None or request[:2] != (getattr(self, "source_revision", 0), id(self.raw_images)):
                return
            if (match := getattr(worker, "raw_match", None)) is None and index is not None:
                from core.raw_preview_match import RawPreviewMatch, embedded_raw_source
                if embedded_raw_source(self.raw_images[index]) is not None:
                    # Developing failed; show the camera's own colours instead of trying forever.
                    match = RawPreviewMatch(match_paths)
            if match is not None and match is not self.__dict__.get("_raw_preview_match"):
                self._install_raw_match(match)

        def accept(key, index, identity, thumb):
            if (getattr(self, "_shutting_down", False) or key[0] != getattr(self, "source_revision", 0)
                    or key[1] != id(self.raw_images) or not 0 <= index < len(self.raw_images)
                    or identity != id(self.raw_images[index])):
                return
            install_match(index)
            if (br := getattr(worker, "bounded_results", None)) and index in br:
                res_id, preview_img, score = br[index]
                if res_id == identity:
                    self._remember_bounded_source_preview(self.raw_images[index], preview_img, score)
                    br[index] = (res_id, None, score)
            item = self.file_list.item(index)
            if item is not None and (getattr(self, "linear_dng_metadata", None) is None or item.icon().isNull()):
                target_px_fn = getattr(self, "_source_list_target_thumb_px", None)
                if callable(target_px_fn) and target_px_fn() > 40 and self._upgrade_source_item_icon(index):
                    pass
                else:
                    item.setIcon(QIcon(cv2_to_pixmap(thumb)))
            if (index == getattr(self, "current_display_index", -1) and index not in self.excluded_frames
                    and (selected_index is None or key[3] == getattr(self, "_source_display_key", None))
                    and self.stack_images[index] is None):
                self.update_source_view(index)

        def failed(key, message):
            if (key[0] == getattr(self, "source_revision", 0)
                    and (selected_index is None or key[3] == getattr(self, "_source_display_key", None))):
                if selected_index is not None and self.lbl_source_img.source_key() != key[3]:
                    # A held image must not pass for the frame that failed.
                    self.lbl_source_img.clear()
                    self.lbl_source_img.setText(trans.t("msg_display_source_failed_text"))
                self.statusBar().showMessage(message)

        def finished():
            workers.pop(request, None)
            pending, self._source_preview_pending = getattr(self, "_source_preview_pending", None), None
            shutting_down = getattr(self, "_shutting_down", False)
            current = (getattr(self, "source_revision", 0), id(self.raw_images))
            if not shutting_down and self.raw_images and request[:2] == current:
                install_match()
                if (br := getattr(worker, "bounded_results", None)):
                    for idx, (identity, preview_img, score) in br.items():
                        if 0 <= idx < len(self.raw_images) and id(self.raw_images[idx]) == identity:
                            self._remember_bounded_source_preview(self.raw_images[idx], preview_img, score)
                resolve_lazy("TransformManager")._update_sharpness_curve(self)
            if (br := getattr(worker, "bounded_results", None)):
                br.clear()
            if hasattr(worker, "frames"):
                worker.frames = ()
            worker.deleteLater()
            if shutting_down:
                return
            if pending is not None and pending[:2] == current:
                selected = pending[2]
                if selected is not None and (selected != getattr(self, "current_display_index", -1)
                                             or pending[3] != getattr(self, "_source_display_key", None)):
                    selected = None
                self._start_source_previews(selected_index=selected)
            elif selected_index is not None and request[:2] == current:
                self._start_source_previews()

        wire_region_worker(worker, accept, failed, finished)
        worker.start()

    def _release_source_regions(self, key):
        if (worker := getattr(self, "_source_decode_workers", {}).get(key)) is not None:
            worker.request_cancel()
        if (pending := getattr(self, "_source_region_pending", None)) is not None and pending[0] == key:
            self._source_region_pending = None
        if key == getattr(self, "_source_display_key", None):
            self._source_display_key = None

    def _request_source_region(self, key, request):
        if getattr(self, "_shutting_down", False) or key != getattr(self, "_source_display_key", None):
            return
        workers = self.__dict__.setdefault("_source_decode_workers", {})
        if (existing := workers.get(key)) is not None:
            existing.submit(request)
            return
        slider = getattr(self, "stack_slider", None)
        file_list = getattr(self, "file_list", None)
        scrubbing = bool((slider is not None and slider.isSliderDown()) or getattr(file_list, "_swipe_active", False))
        if workers or (request[0] == "view" and scrubbing):
            pending = getattr(self, "_source_region_pending", None)
            if pending is None or pending[0] != key:
                pending = self._source_region_pending = (key, {})
            pending[1][request[0]] = request
            for w in workers.values():
                w.request_cancel()
            return
        index = key[2]
        if not 0 <= index < len(self.raw_images) or id(self.raw_images[index]) != key[1]:
            return
        from ui.source_preview_workers import SourceRegionWorker
        from utils import scalebar, watermark
        frame = self.raw_images[index]
        lin_meta = getattr(frame, "linear_metadata", None) or self.linear_dng_metadata
        managed = bool(getattr(self, "enable_ui_icc_preview", True))
        iccs = getattr(self, "image_icc_profiles", ()) or ()
        from core.raw_look import shown_profile
        worker_icc = shown_profile(iccs[index] if 0 <= index < len(iccs) else b"", managed) if lin_meta is None else b""
        wm_cfg = watermark.export_cfg(self, target="source")
        wm_meta = watermark.context_exif_meta(self, target="source", frame_index=index) if wm_cfg else None
        lm = self.label_manager
        store = getattr(lm, "_labels", None)
        labels_active = (
            bool(store.any_enabled("input"))
            if store is not None
            else (bool(fn("input")) if callable(fn := getattr(lm, "any_enabled", None)) else True)
        )
        labels_snap = lm.snapshot() if (labels_active or (wm_cfg and wm_meta is None)) else None
        worker = workers[key] = SourceRegionWorker(
            frame, key, labels=labels_snap, index=index,
            scale_cfg=scalebar.export_cfg(self, target="source"), watermark_cfg=wm_cfg,
            watermark_meta=wm_meta, metadata=lin_meta, icc_profile=worker_icc,
            display_profile=display_profile_for(self) if managed else b"",
        )

        def accept(decoded_key, region_request, image, rect):
            if (decoded_key != getattr(self, "_source_display_key", None)
                    or getattr(self, "_shutting_down", False) or image is None):
                return
            self.lbl_source_img.set_source_region(
                cv2_to_pixmap(image, apply_icc=False), rect, source_key=decoded_key, request=region_request)

        def failed(decoded_key, message):
            if decoded_key == getattr(self, "_source_display_key", None) and not getattr(self, "_shutting_down", False):
                self.lbl_source_img.set_source_region_failed(decoded_key)
                self.statusBar().showMessage(message)

        def finished():
            workers.pop(key, None)
            worker.deleteLater()
            self._flush_source_region_requests()

        wire_region_worker(worker, accept, failed, finished)
        worker.submit(request)
        worker.start()

    def _flush_source_region_requests(self):
        pending, self._source_region_pending = getattr(self, "_source_region_pending", None), None
        if pending is not None:
            key, requests = pending
            for request in requests.values():
                self._request_source_region(key, request)

    def _finish_source_slider_drag(self):
        self._flush_source_region_requests()
        index = self.current_display_index
        if 0 <= index < len(self.raw_images) and index not in self.excluded_frames and (
                not self.lbl_source_img._has_pixmap()
                or self.lbl_source_img.source_key() != getattr(self, "_source_display_key", None)
                or raw_match_paths(self, index) is not None):
            self._start_source_previews(selected_index=index)

    def update_source_view(self, index):
        if not self.stack_images:
            return
        if index == -1:
            self.current_display_index = -1
            self._source_display_key = self._source_region_pending = None
            self.lbl_source_img.clear()
            self.lbl_stack_info.setText("-- / --")
            self._sync_fusion_mask_frame(-1)
            self.source_manager.refresh_exposure_reference_badge()
            self.sharpness_curve.set_current(-1)
            return
        if not (0 <= index < len(self.stack_images) and index not in self.excluded_frames):
            return
        self.current_display_index = index
        self._sync_fusion_mask_frame(index)
        self.source_manager.refresh_exposure_reference_badge()
        frame = self.raw_images[index]
        generation = self._source_display_generation = getattr(self, "_source_display_generation", 0) + 1
        key = self._source_display_key = (getattr(self, "source_revision", 0), id(frame), index, generation)
        self._source_region_pending = None
        for pending_key, worker in getattr(self, "_source_decode_workers", {}).items():
            if pending_key != key:
                worker.request_cancel()
        self.source_manager.sync_preview_position(index)
        self.sharpness_curve.set_current(index)
        from core.source_frames import preview_ready
        from core.image_loader import is_raw_source
        scrubbing = bool(self.stack_slider.isSliderDown() or getattr(getattr(self, "file_list", None), "_swipe_active", False))
        if (not preview_ready(frame) or (not getattr(frame, "preview_is_available", True) and is_raw_source(frame.path))
                or (not scrubbing and raw_match_paths(self, index) is not None)):
            self._hold_source_view(frame)
            self._start_source_previews(selected_index=None if scrubbing else index)
            return
        try:
            aligned_pixmap = (self._get_aligned_source_pixmap(index)
                              if getattr(self, "_show_aligned_active", False) else None)
            original_pixmap = aligned_pixmap if aligned_pixmap is not None else self.get_or_create_source_pixmap(index)
            from utils import scalebar, watermark
            display_pixmap = self.label_manager.apply_labels_to_source_pixmap(
                original_pixmap, index,
                scale_cfg=scalebar.export_cfg(self, target="source"),
                watermark_cfg=watermark.export_cfg(self, target="source"))
            if not getattr(self, "_source_regions_connected", False):
                self.lbl_source_img.sourceRegionRequested.connect(self._request_source_region)
                self.lbl_source_img.sourceRegionsReleased.connect(self._release_source_regions)
                self._source_regions_connected = True
            extra = {"source_pixmap": display_pixmap} if aligned_pixmap is not None else {}
            self.lbl_source_img.set_display_pixmap(
                display_pixmap, source_size=(frame.shape[1], frame.shape[0]), source_key=key, **extra)
            from ui import wipe_outputs as _wipe_outputs
            if self.wipe_active and self.chk_wipe_follow_left.isChecked() and not _wipe_outputs.left_is_output(self):
                self.slider_wipe_left.setValue(index)
                self._update_wipe_images()
        except Exception as e:
            show_message_box(self, trans.t("msg_display_error_title"),
                             trans.t("msg_display_source_failed_text"), f"Error: {e}", QMessageBox.Icon.Critical)

    def _source_list_target_thumb_px(self) -> int:
        file_list = getattr(self, "file_list", None)
        if file_list is None:
            return 40
        from core.source_frames import PREVIEW_EDGE
        dpr = min(2.0, max(1.0, float(file_list.devicePixelRatioF()))) if hasattr(file_list, "devicePixelRatioF") else 1.0
        return min(PREVIEW_EDGE, max(40, int(round(file_list.iconSize().width() * dpr))))

    def _on_source_list_icon_size_changed(self, size: int) -> None:
        if not getattr(self, "_restore_depth", 0):
            from utils.settings_store import set_source_list_thumb_size
            set_source_list_thumb_size(size)
        self._schedule_visible_source_thumbnails()

    def _schedule_visible_source_thumbnails(self, *_args) -> None:
        if getattr(self, "_shutting_down", False) or self._source_list_target_thumb_px() <= 40:
            return
        timer = self.__dict__.get("_source_thumb_refresh_timer")
        if timer is None:
            timer = QTimer(self)
            timer.setSingleShot(True)
            timer.setInterval(40)
            timer.timeout.connect(self._refresh_visible_source_thumbnails)
            self._source_thumb_refresh_timer = timer
        timer.start()

    def _upgrade_source_item_icon(self, row: int, *, target_px: int | None = None) -> bool:
        file_list = getattr(self, "file_list", None)
        raw_images = getattr(self, "raw_images", None) or ()
        if file_list is None or not (0 <= row < len(raw_images) and row < file_list.count()):
            return False
        target = self._source_list_target_thumb_px() if target_px is None else target_px
        if target <= 40:
            return False
        frame = raw_images[row]
        from core.source_frames import display_image, preview_ready
        if not preview_ready(frame):
            return False
        rev = getattr(self, "source_revision", 0)
        state = self.__dict__.setdefault("_source_icon_resolutions", {})
        if state.get(row) == (rev, id(frame), target):
            return True
        prev = state.get(row)
        if prev is not None and prev[0] == rev and prev[1] == id(frame) and prev[2] >= target:
            return True
        bounded = self.__dict__.get("_bounded_source_previews")
        entry = bounded.get(id(frame)) if bounded else None
        img = entry[1] if (entry is not None and entry[0] is frame and entry[1] is not None) else display_image(frame)
        if img is None or getattr(img, "size", 0) == 0:
            return False
        from utils.image_utils import thumbnail_bgr, to_display_uint8
        thumb = thumbnail_bgr(img, target)
        lin_meta = getattr(frame, "linear_metadata", None) or getattr(self, "linear_dng_metadata", None)
        if lin_meta is not None and not getattr(frame, "preview_is_display", False):
            from utils.linear_dng import develop_linear
            thumb = develop_linear(thumb, lin_meta)
        from core.raw_look import finish_preview
        thumb = to_display_uint8(finish_preview(frame, thumb))
        if (item := file_list.item(row)) is None:
            return False
        with QSignalBlocker(file_list):
            item.setIcon(QIcon(cv2_to_pixmap(thumb)))
        state[row] = (rev, id(frame), target)
        return True

    def _refresh_visible_source_thumbnails(self) -> None:
        from PyQt6 import sip
        if getattr(self, "_shutting_down", False) or sip.isdeleted(self):
            return
        file_list = getattr(self, "file_list", None)
        raw_images = getattr(self, "raw_images", None) or ()
        if file_list is None or sip.isdeleted(file_list) or not raw_images or file_list.count() == 0:
            return
        target = self._source_list_target_thumb_px()
        if target <= 40:
            return
        vp = file_list.viewport()
        count = min(file_list.count(), len(raw_images))
        if vp is not None and not vp.rect().isEmpty():
            top_idx = file_list.indexAt(QPoint(4, 2))
            bot_idx = file_list.indexAt(QPoint(4, max(2, vp.rect().bottom() - 2)))
            first = top_idx.row() if top_idx.isValid() else 0
            last = bot_idx.row() if bot_idx.isValid() else min(count - 1, first + 24)
        else:
            first, last = 0, min(count - 1, 24)
        lo, hi = max(0, first - 6), min(count - 1, last + 6)
        rev = getattr(self, "source_revision", 0)
        state = self.__dict__.get("_source_icon_resolutions")
        if state and next(iter(state.values()))[0] != rev:
            state.clear()
        for row in range(lo, hi + 1):
            self._upgrade_source_item_icon(row, target_px=target)
