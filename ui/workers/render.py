"""Desktop QThread workers for stack loading and rendering."""
import os
import time

from PyQt6.QtCore import pyqtSignal

from constants import RESOURCE_PREFERENCE_DEFAULT
from core import image_loader
from core._render_runner import _RenderPipelineMixin
from core.registration import RegistrationCancelled
from core.workers import (
    _LOADER_STATE_FIELDS,
    _MISSING_LOADER_FIELD,
    _filter_excluded,
    _stack_load_failure_info,
)
from core.resource_policy import heavy_job
from locales import trans
from ui.workers._base import _BaseWorker
from utils.logging_setup import frame_details, get_logger, log_action, log_operation
from utils.sorting import natural_sort_key

logger = get_logger(__name__)


class StackLoadWorker(_BaseWorker):
    finished_load = pyqtSignal(bool, str, object, object)
    progress = pyqtSignal(int, int)
    demo_download_progress = pyqtSignal(int, int)
    preparing = pyqtSignal()

    def __init__(self, loader, folder=None, video=None, filepaths=None, scale=1.0,
                 thread_count: int = 0, resource_preference: str = RESOURCE_PREFERENCE_DEFAULT, exclude_paths=(),
                 linear_raw=False, expected_metadata=None, filter_append_paths=None, *, demo=False, focus_order=False):
        super().__init__()
        self.loader, self.folder, self.video, self.filepaths = loader, folder, video, filepaths
        self.scale, self.thread_count, self.resource_preference = scale, thread_count, resource_preference
        self.exclude_paths = tuple(p for p in exclude_paths if p)
        self.linear_raw, self.expected_metadata, self.filter_append_paths = linear_raw, expected_metadata, filter_append_paths
        self.demo, self.duplicate_sources, self.duplicates_only = demo, 0, False
        self.focus_order, self.focus_sorted = bool(folder) or focus_order, False
        self.linear_dng_metadata = self.prepare_result = self.prepared_options = None
        self.source_icc_profiles = ()
        self._previous_should_cancel = getattr(self.loader, 'should_cancel', None)
        self._previous_loader_state = {n: getattr(self.loader, n, _MISSING_LOADER_FIELD) for n in _LOADER_STATE_FIELDS}
        self.loader.should_cancel = lambda: self.is_cancelled

    def restore_loader_state(self, images):
        if getattr(self.loader, 'images', _MISSING_LOADER_FIELD) is images:
            for name, value in self._previous_loader_state.items():
                if value is not _MISSING_LOADER_FIELD:
                    setattr(self.loader, name, value)
                elif hasattr(self.loader, name):
                    delattr(self.loader, name)
        self._previous_loader_state.clear()

    def _filter_folder_append_paths(self, paths):
        paths, self.duplicate_sources = self.filter_append_paths(paths)
        self.duplicates_only = bool(self.duplicate_sources and not paths)
        return paths

    def _focus_ordered(self, paths):
        if not self.focus_order:
            return paths
        from core.focus_order import order_by_focus
        try:
            ordered, _how = order_by_focus(paths, cancelled=lambda: self.is_cancelled)
        except InterruptedError as exc:
            raise RegistrationCancelled from exc
        self.focus_sorted = ordered != list(paths)
        return ordered

    def _select_folder_paths(self, paths):
        paths = self._focus_ordered(paths)
        return paths if self.filter_append_paths is None else self._filter_folder_append_paths(paths)

    def _load_linear_raw_paths(self, options):
        if self.folder:
            paths = sorted((os.path.join(self.folder, n) for n in os.listdir(self.folder)
                            if (self._raise_if_cancelled(), image_loader.is_raw_source(os.path.join(self.folder, n)))[1]),
                           key=lambda p: natural_sort_key(os.path.basename(p)))
        else:
            paths = list(self.filepaths or ([self.video] if self.video else []))
        paths = self._focus_ordered(_filter_excluded(paths, self.exclude_paths))
        if self.filter_append_paths is not None:
            paths = self._filter_folder_append_paths(paths)
        if self.duplicates_only:
            return False, '', [], []
        ok, msg, imgs, names = self.loader.load_linear_raw_stack(
            paths, scale_factor=self.scale, expected_metadata=self.expected_metadata, **options)
        if ok:
            self.linear_dng_metadata = self.loader.linear_dng_metadata
        return ok, msg, imgs, names

    def run(self):
        source = "folder" if self.folder else "video" if self.video else "files"
        with log_operation("stack_load", source=source, folder=self.folder, video=self.video,
                           scale=self.scale, thread_count=self.thread_count, resource_preference=self.resource_preference,
                           file_count=len(self.filepaths) if self.filepaths is not None else None) as operation:
            last_emit_at = 0.0

            def _emit_progress(done: int, total: int) -> None:
                nonlocal last_emit_at
                if self.is_cancelled:
                    return
                now = time.monotonic()
                if total <= 50 or done <= 1 or done >= total or (now - last_emit_at) >= 0.04:
                    last_emit_at = now
                    self.progress.emit(done, total)

            prev_cb, self.loader.progress_callback, loaded_images = getattr(self.loader, 'progress_callback', None), _emit_progress, None
            try:
                if self.demo:
                    from core.demo_stack import DemoStackUnavailable, prepare_demo_stack
                    from utils.updater import DownloadCancelled
                    try:
                        self.filepaths = prepare_demo_stack(on_progress=self.demo_download_progress.emit, should_cancel=self.loader.should_cancel)
                    except DownloadCancelled as exc:
                        raise RegistrationCancelled from exc
                    except DemoStackUnavailable as exc:
                        logger.warning("Could not prepare the demo stack: %s", exc)
                        raise OSError(trans.t("msg_demo_download_failed")) from exc
                    self.progress.emit(0, 0)
                with heavy_job(lambda: self.is_cancelled):
                    log_action('stack_load.admitted')
                    self._raise_if_cancelled()
                    opts = dict(thread_count=self.thread_count, resource_preference=self.resource_preference)
                    if not self.folder or self.linear_raw:
                        self.loader.skipped_derived_count = 0
                    if self.linear_raw:
                        ok, msg, imgs, names = self._load_linear_raw_paths(opts)
                    elif self.folder:
                        ok, msg, imgs, names = self.loader.load_from_folder(
                            self.folder, scale_factor=self.scale, exclude_paths=self.exclude_paths, filter_paths=self._select_folder_paths, **opts)
                    elif self.video:
                        from core.video_import import load_video
                        ok, msg, imgs = load_video(self.video, self.scale, self.loader.should_cancel, progress_callback=_emit_progress)
                        names = self.loader._set_video_frames(self.video, imgs) if ok else []
                    else:
                        ok, msg, imgs, names = self.loader.load_from_filepaths(self._focus_ordered(_filter_excluded(self.filepaths, self.exclude_paths)), scale_factor=self.scale, **opts)
                    if ok:
                        self.source_icc_profiles = tuple(getattr(self.loader, 'source_icc_profiles', ()))
                    log_action("stack_load.decoded", **frame_details(imgs))
                    image_load = bool(self.folder) or not self.video
                    failed_count = getattr(self.loader, 'failed_count', 0) if image_load and ok else 0
                    if (not ok or failed_count) and not self.duplicates_only:
                        if self.is_cancelled or msg == 'CANCELLED':
                            operation.cancel()
                        else:
                            operation.fail(**_stack_load_failure_info(
                                self.loader, ok, msg, image_load=image_load, source=source,
                                warn_label="stack load failed", failed_count=failed_count))
                    if ok and self.prepare_result is not None and not self.is_cancelled:
                        loaded_images = imgs
                        self.preparing.emit()
                        self.prepared_options = self.prepare_result(imgs, names)
            except RegistrationCancelled:
                operation.cancel()
                ok, msg, imgs, names = False, 'CANCELLED', [], []
            except image_loader.SourceExifTooLarge as exc:
                operation.fail()
                try:
                    msg = trans.t('source_exif_snapshot_too_large').format(path=exc.path)
                except Exception:
                    msg = str(exc)
                ok, imgs, names = False, [], []
            except Exception as e:
                operation.fail()
                ok, msg, imgs, names = False, str(e), [], []
            finally:
                self.loader.progress_callback, self.loader.should_cancel, self.prepare_result = prev_cb, self._previous_should_cancel, None
            if self.is_cancelled:
                operation.cancel()
            if self.is_cancelled or not ok:
                self.restore_loader_state(loaded_images if loaded_images is not None else imgs if ok else self._previous_loader_state['images'])
            if self.is_cancelled:
                ok, msg, imgs, names = False, 'CANCELLED', [], []
            if not ok:
                self.prepared_options = None
                self._previous_loader_state.clear()
            self.finished_load.emit(ok, msg, imgs, names)




class RenderWorker(_RenderPipelineMixin, _BaseWorker):
    """QThread-backed alignment and fusion render worker for the desktop UI."""

    finished_signal = pyqtSignal(object, object, bool, float, float, str)
    progress_signal = pyqtSignal(int, int)
    stage_signal = pyqtSignal(str)
    cpu_fallback_signal = pyqtSignal(tuple)
    error_signal = pyqtSignal(str)
