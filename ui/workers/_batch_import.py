"""Batch import, adaptive split and per-folder batch render workers."""

import os
from contextlib import ExitStack
from dataclasses import dataclass
from core import _stream_batch_bridge, image_loader, source_frames
from core.registration import RegistrationCancelled
from core.resource_policy import heavy_job, require_memory, PREFERENCE_DEFAULT
from core.transparency import restore_transparent_canvas
from locales import trans
from utils import dust_map, sensor_cleanup
from utils.image_utils import quantize_fuse_output
from utils.logging_setup import get_logger
from utils.path_identity import PathIdentitySet
from utils.sorting import natural_sort_key

from core.workers import (
    _apply_optional_sharpen, _downscale_max_edge, _map_stack_frames, _stack_load_failure_info)

logger = get_logger(__name__)


from ui.workers._base import _BaseWorker, pyqtSignal

def _image_write_failure_text(exc):
    try:
        from utils.image_utils import ImageWriteError
        code = getattr(exc, "code", "") or "" if isinstance(exc, ImageWriteError) else ""
        if code and (text := trans.t("image_write_" + code)) != "image_write_" + code:
            return text
    except Exception:
        logger.debug('Image write failure code lookup failed', exc_info=True)
    return str(exc)


def _finalize_fused_output(result, *, denoise=False, sharpen, strength, thread_count, is_16bit, transparent, should_cancel):
    result = sensor_cleanup.denoise_fused_frame(result, is_16bit=is_16bit, should_cancel=should_cancel) if denoise and result is not None else result
    result = _apply_optional_sharpen(result, sharpen, strength, thread_count, should_cancel)
    return restore_transparent_canvas(quantize_fuse_output(result, is_16bit), transparent)


def _apply_flat_field_stack(images, reference_path, scale, should_cancel, *, lazy=False):
    white, _ = dust_map.load_flat_field_reference(reference_path, scale=scale)
    if should_cancel():
        raise RegistrationCancelled()
    gain = dust_map.compute_flat_field(white)
    return _map_stack_frames(images, should_cancel, lambda _img: lambda px: dust_map.apply_flat_field(px, gain), lazy=lazy)


class BatchImportWorker(_BaseWorker):
    """Decode folders for the batch dialog without touching the GUI thread."""

    folder_loaded = pyqtSignal(str, object)
    folders_loaded = pyqtSignal(object)
    stack_loaded = pyqtSignal(str, object, str)

    def __init__(self, mode: str, folder_paths=None, folder_path=None, scale_factor: float = 1.0,
                 sort_by: str = 'filename', thread_count: int = 0, resource_preference: str = PREFERENCE_DEFAULT,
                 parent=None, exclude_paths=()):
        super().__init__(parent)
        self.mode, self.folder_paths, self.folder_path = mode, list(folder_paths or []), folder_path
        self.scale_factor, self.sort_by = scale_factor, sort_by
        self.thread_count, self.resource_preference = thread_count, resource_preference
        self.exclude_paths = tuple(p for p in exclude_paths if p)
        self._load_failure_details = {}

    def _loader(self):
        loader = image_loader.ImageStackLoader()
        loader.should_cancel = lambda: self.is_cancelled
        return loader

    def run(self):
        self._load_failure_details = {}
        def _exec(operation):
            with heavy_job(lambda: self.is_cancelled):
                ok, error = (self._load_stack(), None) if self.mode == 'stack' else self._load_thumbnails()
            if self.is_cancelled:
                operation.cancel()
            elif ok is False:
                operation.fail(error, **self._load_failure_details)
        self._run_logged_job(
            "batch_import",
            dict(mode=self.mode, folder=self.folder_path, scale_factor=self.scale_factor, sort_by=self.sort_by,
                 folder_count=len(self.folder_paths), thread_count=self.thread_count, resource_preference=self.resource_preference),
            _exec, on_error=lambda exc: self.stack_loaded.emit(
                self.folder_path or "", [], str(exc)) if self.mode == 'stack' else self.folders_loaded.emit([]))

    def _decode_bounded_thumbnail(self, path: str):
        cancelled, first, full_edge, error = (lambda: self.is_cancelled), None, None, None
        try:
            if frames := source_frames.scan_source(path, page_index=0, should_cancel=cancelled):
                full_edge = max(frames[0].shape[:2])
                if getattr(frames[0], 'preview_is_available', True):
                    first = source_frames.ensure_preview(frames[0], should_cancel=cancelled)
        except InterruptedError:
            return None, None
        except Exception as exc:
            error = exc
        if first is None and not self.is_cancelled and (first := _stream_batch_bridge.decode_jpeg_thumbnail(path)) is None:
            from PIL import Image
            try:
                with Image.open(path) as header:
                    require_memory(header.size[0] * header.size[1] * 16 + os.path.getsize(path))
            except (OSError, ValueError):
                pass
            try:
                first = image_loader.decode_image(path)
            except Exception as exc:
                logger.warning('batch thumbnail decode failed: %s', path, exc_info=True)
                return None, exc
        if first is None:
            return None, error
        edge = min(60, max(1, round((full_edge or max(first.shape[:2])) * (self.scale_factor if 0 < self.scale_factor < 1.0 else 1.0))))
        return _downscale_max_edge(first, edge), None

    def _load_thumbnails(self):
        from core.video_import import VideoDecodeSession, extract_video_thumbnail, folder_video_files, is_video_file
        loader, excluded, results, failed_count = self._loader(), PathIdentitySet(self.exclude_paths), [], 0
        failure = video_session = None
        with ExitStack() as stack:
            for folder in self.folder_paths:
                if self.is_cancelled:
                    break
                source, first, error, candidates = 'folder', None, None, None
                try:
                    if os.path.isfile(folder) and is_video_file(folder):
                        video_session = video_session or stack.enter_context(VideoDecodeSession())
                        source, first = 'video', extract_video_thumbnail(folder, self.scale_factor, lambda: self.is_cancelled, session=video_session, max_edge=60)
                    else:
                        listing = sorted(loader.folder_image_files(folder, excluded), key=lambda item: natural_sort_key(item[0]))
                        candidates = len(listing)
                        if not listing and os.path.isdir(folder) and (videos := folder_video_files(folder, excluded)):
                            video_session = video_session or stack.enter_context(VideoDecodeSession())
                            source, candidates = 'video', len(videos)
                            first = extract_video_thumbnail(videos[0][1], self.scale_factor, lambda: self.is_cancelled, session=video_session, max_edge=60)
                        for _, path in listing:
                            if self.is_cancelled: break
                            first, decode_error = self._decode_bounded_thumbnail(path)
                            if first is not None: break
                            error = error or decode_error
                except Exception as exc:
                    logger.warning('batch folder thumbnail failed: %s', folder, exc_info=True)
                    first, error = None, exc
                if first is None:
                    if failed_count == 0 or (failure is None and error is not None):
                        details = {'load_outcome': 'no_supported_files' if candidates == 0 else 'preview_failed', 'source': source, **({'file_count': candidates} if candidates is not None else {})}
                        failure, self._load_failure_details = error, details
                    failed_count += 1
                results.append((folder, first))
                if not self.is_cancelled:
                    self.folder_loaded.emit(folder, first)
        if not self.is_cancelled:
            self.folders_loaded.emit(results)
        if failed_count:
            self._load_failure_details['failed_count'] = failed_count
        return failed_count == 0, failure

    def _load_stack(self):
        loader = self._loader()
        ok, message, entries, _names = loader.load_images_with_timestamps(
            self.folder_path, sort_by=self.sort_by, scale_factor=self.scale_factor,
            thread_count=self.thread_count, resource_preference=self.resource_preference, exclude_paths=self.exclude_paths)
        logger.info("batch import decoded frame_count=%s first_shape=%s first_dtype=%s",
                    len(entries), entries[0][1].shape if entries else None, str(entries[0][1].dtype) if entries else None)
        if self.is_cancelled:
            return
        failed_count = loader.failed_count
        if not ok or failed_count:
            self._load_failure_details = _stack_load_failure_info(
                loader, ok, message, image_load=True, source='folder', warn_label="batch stack import failed",
                failed_count=failed_count)
            self.stack_loaded.emit(self.folder_path or "", [], message or "load failed")
            return False
        self.stack_loaded.emit(self.folder_path or "", entries, "")
        return True


class AdaptiveSplitWorker(_BaseWorker):
    """Analyze a single folder's frames off the GUI thread to detect stack boundaries."""

    progress = pyqtSignal(int, int)
    split_ready = pyqtSignal(object, object)
    failed = pyqtSignal(str)

    def __init__(self, entries, *, descriptors=None, thread_count: int = 0, parent=None):
        super().__init__(parent)
        self.entries, self.descriptors, self.thread_count = list(entries or []), descriptors, thread_count

    def run(self):
        from core.adaptive_split import split_entries_adaptive
        def _exec(operation):
            stacks, descriptors, _ = split_entries_adaptive(
                self.entries, descriptors=self.descriptors, thread_count=self.thread_count,
                should_cancel=lambda: self.is_cancelled,
                progress_callback=lambda d, t: None if self.is_cancelled else self.progress.emit(d, t))
            if self.is_cancelled:
                operation.cancel()
            else:
                self.split_ready.emit(stacks, descriptors)
        self._run_logged_job(
            "batch_adaptive_split", dict(frame_count=len(self.entries), thread_count=self.thread_count),
            _exec, cancel_excs=(InterruptedError, RegistrationCancelled),
            on_error=lambda exc: None if self.is_cancelled else self.failed.emit(str(exc)))


@dataclass(frozen=True)
class _BatchRetryTask:
    name: str
    data: object
    paths: tuple[str, ...]
    directory: bool = False
    split_source: str = ''

    def is_available(self) -> bool:
        exists = os.path.isdir if self.directory else os.path.isfile
        return bool(self.paths) and all(exists(path) for path in self.paths)



class PartialWriteError(Exception):
    """Some, but not all, required artifacts of one task were written."""


def trans_batch_progress(done: int, total: int, name: str) -> str:
    """Localized progress text; the UI never parses this string."""
    return trans.t("batch_progress_task").format(i=done, n=total, name=name) if name else ""


def _count_task_states(tasks, total: int) -> dict:
    """Success/partial/failed/cancelled/skipped-motion/not-started counts for one batch."""
    counts = {"success": 0, "partial": 0, "failed": 0, "cancelled": 0, "skipped_motion": 0, "not_started": 0}
    for task in tasks:
        status = task.get("status", "failed")
        if status in counts:
            counts[status] += 1
    if (accounted := sum(counts.values())) < total:
        counts["not_started"] += total - accounted
    return counts
