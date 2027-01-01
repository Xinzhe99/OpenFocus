"""Qt QThread workers for incremental bounded previews and viewport/loupe regions."""
from collections import deque
import math
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import nullcontext
import threading

import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal

from core import source_previews as _sp
from core.source_frames import _PREVIEW_WORKING_BYTES
from core.source_previews import (
    _BOUNDED_PREVIEW_MAX_BYTES,
    _BOUNDED_PREVIEW_MAX_ENTRIES,
    _SOURCE_DISPLAY,
)
from utils.image_utils import to_display_uint8
from utils.logging_setup import get_logger, log_operation
from utils.platform_utils import configure_native_worker_stack

logger = get_logger(__name__)


class SourcePreviewWorker(QThread):
    ready = pyqtSignal(object, int, object, object)
    failed = pyqtSignal(object, str)

    def __init__(self, frames, request, indices=None, *, selected_display=False, match_paths=None):
        super().__init__()
        configure_native_worker_stack(self)
        self.frames, self.request = tuple(frames), request
        self.indices = tuple(range(len(self.frames))) if indices is None else tuple(indices)
        self.cancelled, self._cancel_event, self.selected_display = False, threading.Event(), selected_display
        self.match_paths, self.raw_match = match_paths, None
        self.bounded_results, self._bounded_preview_order, self._bounded_preview_bytes = {}, deque(), 0

    def request_cancel(self):
        with _sp._PREVIEW_CONDITION:
            self.cancelled = True
            self._cancel_event.set()
            _sp._PREVIEW_CONDITION.notify_all()
        self.requestInterruption()

    cancel = request_cancel

    def _store_bounded_preview(self, index, identity, preview_img, score):
        if preview_img is not None:
            self.bounded_results[index] = (identity, preview_img, score)
            self._bounded_preview_order.append(index)
            self._bounded_preview_bytes += preview_img.nbytes
            while (len(self._bounded_preview_order) > _BOUNDED_PREVIEW_MAX_ENTRIES
                   or self._bounded_preview_bytes > _BOUNDED_PREVIEW_MAX_BYTES):
                evict_idx = self._bounded_preview_order.popleft()
                old = self.bounded_results.get(evict_idx)
                if old is not None and old[1] is not None:
                    self._bounded_preview_bytes = max(0, self._bounded_preview_bytes - old[1].nbytes)
                    self.bounded_results[evict_idx] = (old[0], None, old[2])
        elif score is not None:
            self.bounded_results[index] = (identity, None, score)

    def _fit_raw_match(self, frame):
        """Learn the stack's developed colours. This runs to the end even when another
        frame is selected meanwhile, so quick navigation cannot keep postponing it."""
        from core.raw_preview_match import develop_raw_preview_match, embedded_raw_source
        if self.match_paths is None or embedded_raw_source(frame) is None:
            return
        try:
            self.raw_match = develop_raw_preview_match(frame, self.match_paths)
        except Exception:
            logger.warning('RAW preview colours could not be matched path=%s', frame.path, exc_info=True)

    def _try_fast_selected(self, position, cancelled, priority, operation):
        if not self.selected_display:
            return position, False
        if not _sp._acquire_preview_turn(cancelled, priority):
            operation.cancel()
            return position, True
        try:
            from core.source_frames import SourceFrame
            from core.resource_policy import ResourceLimitError, require_memory
            index = self.indices[position]
            frame = self.frames[index]
            if isinstance(frame, SourceFrame) and not getattr(frame, '_raw_develop_dirty', False):
                try:
                    require_memory(_PREVIEW_WORKING_BYTES)
                    thumb = _sp._make_thumbnail(frame, cancelled)
                except ResourceLimitError:
                    pass
                else:
                    if cancelled():
                        operation.cancel()
                        return position, True
                    if frame.preview_is_available:
                        self._fit_raw_match(frame)
                        if cancelled():
                            operation.cancel()
                            return position, True
                        self.ready.emit(self.request, index, id(frame), thumb)
                        return position + 1, False
        finally:
            _sp._release_preview_turn()
        return position, False

    def _run_batch(self, position, cancelled, priority, operation, executor, working_bytes):
        from core.resource_policy import heavy_job, heavy_job_waiting
        with _sp._PREVIEW_CONDITION:
            while not cancelled() and ((not priority and _sp._PREVIEW_PRIORITY_WAITERS) or heavy_job_waiting()):
                _sp._PREVIEW_CONDITION.wait(.05)
        with heavy_job(cancelled, preempt_background=False):
            if not priority and heavy_job_waiting():
                return position, executor, False
            if not _sp._acquire_preview_turn(cancelled, priority, yield_to_priority=True):
                if cancelled():
                    operation.cancel()
                    return position, executor, True
                return position, executor, False
            futures, in_flight_ids = {}, set()
            try:
                if cancelled():
                    operation.cancel()
                    return position, executor, True
                if executor is None:
                    executor = ThreadPoolExecutor(
                        max_workers=1 if priority or self.selected_display else _sp._MAX_PREVIEW_WORKERS,
                        thread_name_prefix='source-preview')
                make = _sp._make_display_thumbnail if self.selected_display else _sp._make_thumbnail_with_preview

                def submit_available():
                    nonlocal position
                    count = 1 if priority or self.selected_display else _sp._preview_parallelism(working_bytes)
                    while position < len(self.indices) and len(futures) < count:
                        with _sp._PREVIEW_CONDITION:
                            if cancelled() or (not priority and _sp._PREVIEW_PRIORITY_WAITERS) or heavy_job_waiting():
                                break
                            index = self.indices[position]
                            frame = self.frames[index]
                            identity = id(frame)
                            if identity in in_flight_ids:
                                break
                            fn = _sp._make_display_thumbnail if getattr(frame, '_raw_develop_dirty', False) else make
                            futures[executor.submit(fn, frame, self._cancel_event.is_set)] = index, identity
                            in_flight_ids.add(identity)
                            position += 1

                submit_available()
                while futures and not cancelled():
                    done, _ = wait(futures, timeout=.05, return_when=FIRST_COMPLETED)
                    if cancelled():
                        break
                    for future in done:
                        index, identity = futures.pop(future)
                        in_flight_ids.discard(identity)
                        try:
                            outcome = future.result()
                            if isinstance(outcome, tuple) and len(outcome) == 3:
                                thumb, preview_img, score = outcome
                                self._store_bounded_preview(index, identity, preview_img, score)
                            else:
                                thumb = outcome
                            if not cancelled():
                                self.ready.emit(self.request, index, identity, thumb)
                        except Exception as exc:
                            if not cancelled():
                                operation.fail(exc)
                                self.failed.emit(self.request, str(exc))
                    if done:
                        submit_available()
                if cancelled():
                    operation.cancel()
                    return position, executor, True
            finally:
                for future in futures:
                    future.cancel()
                if futures:
                    wait(futures)
                _sp._release_preview_turn()
        return position, executor, False

    def run(self):
        def cancelled():
            if self.isInterruptionRequested():
                self.cancelled = True
                self._cancel_event.set()
            return self._cancel_event.is_set()

        priority = len(self.indices) == 1
        working_bytes = (_PREVIEW_WORKING_BYTES if priority else
                         _sp._bulk_working_bytes([self.frames[index] for index in self.indices]))
        priority_req = _sp._priority_preview_request() if priority else nullcontext()
        with priority_req, log_operation('source_previews', frames=len(self.indices)) as operation:
            executor, position = None, 0
            try:
                while position < len(self.indices):
                    new_pos, stop = self._try_fast_selected(position, cancelled, priority, operation)
                    if stop:
                        return
                    if new_pos != position:
                        position = new_pos
                        continue
                    position, executor, stop = self._run_batch(position, cancelled, priority, operation, executor, working_bytes)
                    if stop:
                        return
            except Exception as exc:
                if cancelled():
                    operation.cancel()
                else:
                    operation.fail(exc)
                    self.failed.emit(self.request, str(exc))
            finally:
                if executor is not None:
                    executor.shutdown(wait=True, cancel_futures=True)



class SourceRegionWorker(QThread):
    """One selected original, two coalesced requests (viewport and loupe)."""

    ready = pyqtSignal(object, object, object, object)
    failed = pyqtSignal(object, str)

    def __init__(self, frame, key, *, labels=None, index=0, scale_cfg=None,
                 watermark_cfg=None, watermark_meta=None, metadata=None, target='input',
                 develop=True, icc_profile=None, display_profile=b""):
        super().__init__()
        configure_native_worker_stack(self)
        self.frame, self.key, self.target, self.labels, self.index = frame, key, target, labels, index
        self.scale_cfg, self.watermark_cfg, self.watermark_meta = scale_cfg, watermark_cfg, watermark_meta
        self.metadata = (getattr(frame, 'linear_metadata', None) if metadata is None else metadata) if develop else None
        if develop and icc_profile is None and self.metadata is None:
            from core.raw_look import frame_look
            icc_profile = frame_look(frame)
        self.icc_profile, self.display_profile = icc_profile or b"", display_profile
        self._scale_mean, self.cancelled, self._condition, self._pending = None, False, threading.Condition(), {}

    def submit(self, request):
        with self._condition:
            if not self.cancelled:
                self._pending[request[0]] = request
                self._condition.notify()

    def request_cancel(self):
        with self._condition:
            self.cancelled = True
            self._pending.clear()
            self._condition.notify()
        self.requestInterruption()

    cancel = request_cancel

    def _labels_active(self):
        if self.labels is None:
            return False
        if (store := getattr(self.labels, '_labels', None)) is not None:
            return bool(store.any_enabled(self.target))
        any_enabled = getattr(self.labels, 'any_enabled', None)
        return bool(any_enabled(self.target)) if callable(any_enabled) else True

    def _decorate(self, tile, rect, image):
        labels_active = self._labels_active()
        if tile is None or (not labels_active and not self.scale_cfg and not self.watermark_cfg):
            return tile
        tile = _sp._to_bgr_if_needed(tile, self.target)
        alpha_tile = tile if (tile.ndim == 3 and tile.shape[2] == 4 and (labels_active or self.scale_cfg)) else None
        if alpha_tile is not None:
            tile = tile[..., :3].copy()
        if labels_active:
            tile, _ = self.labels._draw_for(tile, self.target, self.index, source_rect=rect)
        if self.scale_cfg:
            from core.raw_look import is_raw_look
            from utils import scalebar

            def region_mean(sample):
                key = tuple(sample)
                if self._scale_mean is not None and self._scale_mean[0] == key:
                    return self._scale_mean[1]
                x, y, width, height = sample
                left, top = max(0, math.floor(x)), max(0, math.floor(y))
                right, bottom = min(image.shape[1], math.ceil(x + width)), min(image.shape[0], math.ceil(y + height))
                total = count = 0
                for row in range(top, bottom, 128):
                    for col in range(left, right, 1024):
                        if self.cancelled:
                            raise InterruptedError('Source display cancelled')
                        subrect = (col, row, min(1024, right - col), min(128, bottom - row))
                        pixels, sampled = _sp.render_source_region(
                            image, subrect, (1024, 128), self.metadata, should_cancel=lambda: self.cancelled,
                            icc_profile=self.icc_profile if is_raw_look(self.icc_profile) else b'')
                        if labels_active:
                            pixels, _ = self.labels._draw_for(
                                _sp._to_bgr_if_needed(pixels, self.target), self.target, self.index, source_rect=sampled)
                        total += float(pixels.sum(dtype=np.float64))
                        count += pixels.size
                mean = total / count if count else 128.0
                self._scale_mean = (key, mean)
                return mean

            cfg = self.scale_cfg
            tile = scalebar.draw_scale_bar(
                tile, cfg['px_um'], cfg['position'], cfg['color'],
                font_family=cfg.get('font_family'), font_size=cfg.get('font_size', 0.0),
                font_bold=cfg.get('font_bold', False), text_align=cfg.get('text_align', 'auto'),
                custom_x=cfg.get('custom_x'), custom_y=cfg.get('custom_y'),
                canvas_size=(image.shape[1], image.shape[0]), origin=(rect[0], rect[1]),
                render_scale=tile.shape[1] / rect[2], region_mean=region_mean)
        if alpha_tile is not None:
            combined = alpha_tile.copy()
            combined[..., :3] = tile
            tile = combined
        if self.watermark_cfg:
            from utils import watermark
            wm_meta = self.watermark_meta
            if wm_meta is None and self.labels is not None:
                wm_meta = self.labels._exif_meta_for(
                    self.target, self.index, getattr(self.labels, '_snapshot_output_id', None))
            tile = watermark.burn(
                tile, self.watermark_cfg, canvas_size=(image.shape[1], image.shape[0]),
                origin=(rect[0], rect[1]), scale=tile.shape[1] / max(1, rect[2]),
                exif_meta=wm_meta, value=self.index + 1)
        return tile

    def _resolve_original(self, *, exclusive):
        from core.frame_storage import (describe_frame, owns_temp_file, scratch_directory,
                                        select_scratch, store_frame)
        from core.resource_policy import probe_memory, ram_budget, require_memory
        from core.source_frames import frame_resolution_bytes, resolve_frame, without_source_cache_growth

        if (working := frame_resolution_bytes(self.frame)):
            resources = probe_memory()
            require_memory(working, snapshot=resources, user_limit=None if exclusive else ram_budget(resources))
        with scratch_directory(), without_source_cache_growth():
            resolved = resolve_frame(self.frame, should_cancel=lambda: self.cancelled)
            if self.cancelled:
                return None
            desc = describe_frame(resolved) if resolved.flags.c_contiguous else None
            if desc is not None and owns_temp_file(desc['path']):
                return resolved
            path = getattr(self.frame, 'path', None)
            select_scratch(resolved.nbytes, (path,) if path else ())
            return store_frame(resolved, prefer_ram=False)

    def run(self):
        from core.resource_policy import ResourceLimitError, heavy_job
        from core.source_frames import (PreparedFrame, RetainedFrame, SourceFrame,
                                        is_direct_rgb_tiff, map_native_rgb_tiffs, validate_frame_source)

        cancelled = lambda: self.cancelled
        source, snapshot, checked_tiff, deferred = self.frame, None, False, False
        try:
            while True:
                with self._condition:
                    while not self._pending and not self.cancelled:
                        self._condition.wait()
                    if self.cancelled:
                        return
                with heavy_job(cancelled) if deferred else nullcontext():
                    while not cancelled():
                        if _SOURCE_DISPLAY.acquire(timeout=.05):
                            break
                    else:
                        return
                    image = tile = None
                    try:
                        with self._condition:
                            if self.cancelled:
                                return
                            kind = 'loupe' if 'loupe' in self._pending else next(iter(self._pending))
                            request = self._pending.pop(kind)
                        validate_frame_source(source)
                        if isinstance(source, SourceFrame) and not checked_tiff:
                            source, = map_native_rgb_tiffs((source,), should_cancel=cancelled)
                            checked_tiff = True
                        if isinstance(source, (np.ndarray, PreparedFrame, RetainedFrame)) or is_direct_rgb_tiff(source):
                            image = source
                        elif snapshot is not None:
                            image = snapshot
                        elif isinstance(source, SourceFrame):
                            image = source.cached_pixels()
                        if image is None:
                            snapshot = image = self._resolve_original(exclusive=deferred)
                            if image is None:
                                return
                        with self._condition:
                            if self.cancelled:
                                return
                            if kind in self._pending:
                                continue
                            if kind != 'loupe' and 'loupe' in self._pending:
                                self._pending[kind] = request
                                continue
                        _, _, rect, size = request
                        decor = bool(self._labels_active() or self.scale_cfg or self.watermark_cfg)
                        icc_after = bool(decor and (self.icc_profile or self.display_profile))
                        keep_alpha = bool(decor and image.ndim == 3 and image.shape[2] == 4)
                        preserve_depth = bool(decor and image.dtype != np.uint8)
                        tile, sampled = _sp.render_source_region(
                            image, rect, size, self.metadata, preserve_alpha=keep_alpha,
                            preserve_depth=preserve_depth,
                            icc_profile=b'' if icc_after else self.icc_profile,
                            display_profile=b'' if icc_after else self.display_profile,
                            should_cancel=cancelled)
                        profile = self.icc_profile
                        if icc_after:
                            # Annotations go on the finished picture, as in the fitted view and in saved files.
                            from core.raw_look import finish
                            tile, profile = finish(tile, profile)
                        tile = self._decorate(tile, sampled, image)
                        if icc_after and tile is not None:
                            from core.color_management import convert_bgr_for_display
                            tile = convert_bgr_for_display(tile, profile, self.display_profile)
                        if tile is not None and tile.dtype != np.uint8:
                            tile = np.array(to_display_uint8(tile), copy=True, order='C')
                        if keep_alpha and tile is not None:
                            tile = _sp._composite_region(tile, sampled)
                        validate_frame_source(source)
                        with self._condition:
                            if not self.cancelled and kind not in self._pending:
                                self.ready.emit(self.key, request, tile, sampled)
                        deferred = False
                    except ResourceLimitError:
                        if deferred:
                            raise
                        with self._condition:
                            if self.cancelled:
                                return
                            self._pending.setdefault(kind, request)
                        deferred = True
                    finally:
                        image = tile = None
                        _SOURCE_DISPLAY.release()
        except Exception as exc:
            with self._condition:
                if not self.cancelled:
                    self.failed.emit(self.key, str(exc))
        finally:
            snapshot = None
            self.frame = None
            with self._condition:
                self._pending.clear()


class RegistrationPreviewWorker(QThread):
    """Resolve a single lazy aligned frame without blocking the GUI."""

    def __init__(self, frame, *, prefetch=False):
        super().__init__()
        configure_native_worker_stack(self)
        self.frame, self.prefetch = frame, prefetch
        self.image = self.error = None
        self.is_display = False

    def run(self):
        from core.aligned_previews import can_preview, registered_preview
        from core.resource_policy import heavy_job
        from core.source_frames import SourceFrame, _small, ensure_preview, resolve_frame

        try:
            result = registered_preview(self.frame, self.isInterruptionRequested) if can_preview(self.frame) else None
            if result is not None:
                self.image, self.is_display = result
            else:
                def full_preview():
                    pixels = (
                        resolve_frame(self.frame, should_cancel=self.isInterruptionRequested)
                        if isinstance(self.frame, SourceFrame) and not self.frame.preview_is_available
                        else ensure_preview(self.frame, should_cancel=self.isInterruptionRequested)
                    )
                    return _small(pixels)

                if self.prefetch:
                    with heavy_job(self.isInterruptionRequested):
                        self.image = full_preview()
                else:
                    self.image = full_preview()
                self.is_display = (
                    bool(getattr(self.frame, "preview_is_display", False))
                    and getattr(self.frame, "preview_is_available", True)
                )
        except Exception as exc:
            self.error = exc


class StackThumbnailWorker(QThread):
    """Read one known frame off Qt, retaining only a tiny display image."""

    def __init__(self, source, metadata):
        super().__init__()
        configure_native_worker_stack(self)
        self.source, self.metadata = source, metadata
        self.thumbnail, self.shape, self._cancelled = None, (), False

    def cancel(self):
        self._cancelled = True
        self.requestInterruption()

    def run(self):
        import os
        import cv2
        from PyQt6.QtGui import QImage
        from core.aligned_previews import can_preview, registered_preview
        from core.resource_policy import heavy_job
        from core.source_frames import ensure_preview, scan_source
        from ui.frame_pixels import preview_pixels as source_display_image
        from utils.image_utils import thumbnail_bgr

        def should_cancel():
            return self._cancelled or self.isInterruptionRequested()

        try:
            with heavy_job(should_cancel):
                if should_cancel():
                    return
                source = scan_source(self.source, page_index=-1, should_cancel=should_cancel)[0] if isinstance(self.source, (str, os.PathLike)) else self.source
                self.shape = tuple(source.shape)
                preview = registered_preview(source, should_cancel) if can_preview(source) else None
                if preview is None:
                    if not getattr(source, "preview_is_available", True):
                        return
                    pixels, is_display = ensure_preview(source, should_cancel=should_cancel), bool(getattr(source, "preview_is_display", False))
                else:
                    pixels, is_display = preview
                if should_cancel():
                    return
                h, w = pixels.shape[:2]
                factor = min(1.0, 40 / max(h, w))
                if factor < 1:
                    pixels = cv2.resize(pixels, (max(1, round(w * factor)), max(1, round(h * factor))), interpolation=cv2.INTER_AREA)
                if self.metadata is not None and not is_display:
                    from utils.linear_dng import develop_linear

                    pixels = develop_linear(pixels, self.metadata)
                if should_cancel():
                    return
                from core.raw_look import finish_preview
                pixels = finish_preview(source, pixels)
                rgb = cv2.cvtColor(thumbnail_bgr(source_display_image(pixels), 40), cv2.COLOR_BGR2RGB)
                self.thumbnail = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format.Format_RGB888).copy()
        except Exception:
            self.thumbnail = None
        finally:
            self.source = self.metadata = None
