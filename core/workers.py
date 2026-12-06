from typing import Optional

from functools import partial
from contextlib import nullcontext
from dataclasses import dataclass, replace
from PyQt6.QtCore import QThread, pyqtSignal
import time
import os
import cv2
import numpy as np
from core.registration import ImageRegistration, RegistrationCancelled, deferred_alignment_timer
from core.render_context import RegistrationDetails
from core.multi_focus_fusion import MultiFocusFusion
from core.fusion_diagnostics import log_effective_fusion
from core.frame_storage import is_mapped_frame, store_frame, scratch_directory, estimate_fusion_space
from core.source_frames import materialize_frames, processing_preview, resolve_frame
from core.resource_policy import ResourceLimitError, heavy_job, require_memory
from utils import resource_path
from utils.image_utils import prepare_fusion_input, to_display_uint8
from utils.output_sharpen import DEFAULT_SHARPEN_STRENGTH, validate_sharpen_strength
from copy import deepcopy
from utils.export_paths import create_stack_directory, frame_export_name
from utils.logging_setup import frame_details, get_logger, log_action, log_operation
from utils.path_identity import PathIdentitySet
from utils import performance_profile
from core.storage_preflight import defers_warps
from utils.platform_utils import configure_native_worker_stack
from constants import (
    TILE_BLOCK_SIZE, TILE_OVERLAP, TILE_THRESHOLD,
    DEFAULT_THREAD_COUNT
)
from core.algorithms import (get_fusion, alignment_steps, resolve_fusion_parameters,
                             desktop_registration_parameters)
from core.registration_errors import RejectedAlignmentFrame
from core.resource_policy import cpu_facts, log_render_resources


def _render_error_category(exc):
    for exception_type, category in (
            (ResourceLimitError, 'resource_limit'), (MemoryError, 'memory'),
            (OSError, 'os'), (ValueError, 'value'), (RuntimeError, 'runtime')):
        if isinstance(exc, exception_type):
            return category
    return 'other'

logger = get_logger(__name__)


def _crop_transparent_for_gui(images, should_cancel=None):
    from core.source_frames import crop_transparent_frames
    try:
        return crop_transparent_frames(images, should_cancel)
    except ValueError as exc:
        from locales import trans
        raise ValueError(trans.t('transparent_desktop_unsupported').format(path='') + ' ' + str(exc)) from exc


def _validate_sensor_sources_for_gui(paths, should_cancel):
    from locales import trans
    from utils.sensor_cleanup import validate_sensor_source_orientation
    for path in paths:
        if not path:
            raise ValueError(trans.t('sensor_source_missing'))
        try:
            validate_sensor_source_orientation([path], cancel_callback=should_cancel)
        except ValueError as exc:
            raise ValueError(trans.t('sensor_source_orientation').format(path=path)) from exc


# A quick preview must be *obviously* quicker, not marginally so. The old
# absolute cap of 1200 px did almost nothing at the sizes people actually use:
# a 1344 px stack shrank by 11%, and the extra downscale plus the forced
# re-registration of the small frames made the "quick" path slower than the
# full render (measured 7.7 s vs 6.1 s on a 1344x1021 stack with ECC). Scaling
# by a fraction fixes the class of problem instead of one resolution: half the
# linear size is a quarter of the pixels, so the transform-heavy methods really
# do finish faster. The floor keeps the draft legible and avoids a preview that
# is slower because of per-tile / per-batch overhead.
PREVIEW_SCALE = 0.5
PREVIEW_MIN_SIDE = 320


def _downscale_for_preview(img):
    """Halve a frame (never below PREVIEW_MIN_SIDE on the long edge)."""
    h, w = img.shape[:2]
    longest = max(h, w)
    target = max(PREVIEW_MIN_SIDE, int(round(longest * PREVIEW_SCALE)))
    if target >= longest:
        return img
    scale = target / float(longest)
    width, height = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    require_memory(width * height * (img.size // (h * w)) * img.dtype.itemsize)
    return cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)


_LOADER_STATE_FIELDS = ('images', 'image_paths', 'px_size_um', 'source_exif',
                        'source_exifs', 'source_icc_profile', 'source_icc_profiles',
                        'linear_dng_metadata', 'failed_count', 'last_load_outcome',
                        'skipped_derived_count')
_MISSING_LOADER_FIELD = object()


def _stack_load_failure_outcome(loader, ok, msg, *, image_load):
    """Map an unsuccessful or partial stack load to an allowlisted outcome."""
    if ok:
        return 'partial_decode'
    if not image_load:
        from core.video_import import video_failure_outcome
        return video_failure_outcome(msg)
    from utils.report_bundle import LOAD_OUTCOMES
    outcome = getattr(loader, 'last_load_outcome', None)
    if isinstance(outcome, str) and outcome in LOAD_OUTCOMES:
        return outcome
    text = str(msg or '')
    if text == 'Selected path is not a valid directory':
        return 'invalid_directory'
    if text == 'No supported image files found in the folder':
        return 'no_supported_files'
    if text == 'No file paths provided':
        return 'no_file_paths'
    if text == 'Could not load any image files':
        return 'no_images_loaded'
    if text.startswith('Could not load source preview:'):
        return 'preview_failed'
    return 'load_failed'


def _image_write_failure_text(exc):
    """Localize an ImageWriteError code; keep the generic contract otherwise."""
    try:
        from utils.image_utils import ImageWriteError
        if not isinstance(exc, ImageWriteError):
            return str(exc)
        code = getattr(exc, "code", "") or ""
        if not code:
            return str(exc)
        from locales import trans
        key = "image_write_" + code
        text = trans.t(key)
        if text and text != key:
            return text
    except Exception:
        pass
    return str(exc)



def _processing_space(images, registration_steps=0):
    """Estimate new mappings while the input stack remains alive."""
    if not images or (registration_steps and len(images) < 2):
        return 0
    if registration_steps:
        height = max(image.shape[0] for image in images)
        width = max(image.shape[1] for image in images)
        pixel_bytes = max(image.dtype.itemsize * (image.shape[2] if image.ndim == 3 else 1)
                          for image in images)
        return height * width * pixel_bytes * len(images) * min(2, registration_steps)
    return sum(image.nbytes for image in images)


def _check_processing_space(images, registration_steps=0):
    from core.frame_storage import require_disk_space
    size = _processing_space(images, registration_steps)
    if size:
        require_disk_space(size)





class StackLoadWorker(QThread):
    """后台加载图像栈，避免大栈解码时冻结界面"""

    finished_load = pyqtSignal(bool, str, object, object)  # ok, message, images, filenames
    progress = pyqtSignal(int, int)  # completed files, total files
    preparing = pyqtSignal()

    def __init__(self, loader, folder=None, video=None, filepaths=None, scale=1.0,
                 thread_count: int = 0, resource_preference: str = "balanced", exclude_paths=(),
                 linear_raw=False, expected_metadata=None, filter_append_paths=None):
        super().__init__()
        configure_native_worker_stack(self)
        self.loader = loader
        self.folder = folder
        self.video = video
        self.filepaths = filepaths
        self.scale = scale
        self.thread_count = thread_count
        self.resource_preference = resource_preference
        self.exclude_paths = tuple(path for path in exclude_paths if path)
        self.linear_raw = linear_raw
        self.expected_metadata = expected_metadata
        self.filter_append_paths = filter_append_paths
        self.duplicate_sources = 0
        self.duplicates_only = False
        self.linear_dng_metadata = None
        self.source_icc_profiles = ()
        self.prepare_result = None
        self.prepared_options = None
        self.is_cancelled = False
        self._previous_should_cancel = getattr(self.loader, 'should_cancel', None)
        self._previous_loader_state = {
            name: getattr(self.loader, name, _MISSING_LOADER_FIELD)
            for name in _LOADER_STATE_FIELDS
        }
        self.loader.should_cancel = lambda: self.is_cancelled

    def request_cancel(self):
        self.is_cancelled = True

    def restore_loader_state(self, images):
        """Discard only a result still owned by this operation."""
        if getattr(self.loader, 'images', _MISSING_LOADER_FIELD) is not images:
            self._previous_loader_state.clear()
            return
        for name, value in self._previous_loader_state.items():
            if value is _MISSING_LOADER_FIELD:
                if hasattr(self.loader, name):
                    delattr(self.loader, name)
            else:
                setattr(self.loader, name, value)
        self._previous_loader_state.clear()

    def _filter_folder_append_paths(self, paths):
        paths, self.duplicate_sources = self.filter_append_paths(paths)
        self.duplicates_only = bool(self.duplicate_sources and not paths)
        return paths

    def run(self):
        from core.image_loader import SourceExifTooLarge
        source = "folder" if self.folder else "video" if self.video else "files"
        with log_operation("stack_load", source=source,
                           folder=self.folder, video=self.video, scale=self.scale,
                           thread_count=self.thread_count, resource_preference=self.resource_preference,
                           file_count=len(self.filepaths) if self.filepaths is not None else None) as operation:
            previous_progress_callback = getattr(self.loader, 'progress_callback', None)
            self.loader.progress_callback = self.progress.emit
            loaded_images = None
            try:
                with heavy_job(lambda: self.is_cancelled):
                    log_action('stack_load.admitted')
                    if self.is_cancelled:
                        operation.cancel()
                        self._previous_loader_state.clear()
                        self.finished_load.emit(False, 'CANCELLED', [], [])
                        return
                    options = dict(thread_count=self.thread_count,
                                   resource_preference=self.resource_preference)
                    if not self.folder or self.linear_raw:
                        self.loader.skipped_derived_count = 0
                    if self.linear_raw:
                        from core.image_loader import is_raw_source
                        from utils.path_identity import same_path
                        import os
                        if self.folder:
                            paths = []
                            for name in os.listdir(self.folder):
                                if self.is_cancelled:
                                    raise RegistrationCancelled()
                                path = os.path.join(self.folder, name)
                                if is_raw_source(path):
                                    paths.append(path)
                            from utils.sorting import natural_sort_key
                            paths.sort(key=lambda path: natural_sort_key(os.path.basename(path)))
                        else:
                            paths = list(self.filepaths or ([self.video] if self.video else []))
                        paths = [path for path in paths if not any(
                            same_path(path, excluded) for excluded in self.exclude_paths)]
                        if self.filter_append_paths is not None:
                            paths = self._filter_folder_append_paths(paths)
                        if self.duplicates_only:
                            ok, msg, imgs, names = False, '', [], []
                        else:
                            ok, msg, imgs, names = self.loader.load_linear_raw_stack(
                                paths, scale_factor=self.scale, thread_count=self.thread_count,
                                resource_preference=self.resource_preference,
                                expected_metadata=self.expected_metadata)
                        if ok:
                            self.linear_dng_metadata = self.loader.linear_dng_metadata
                    elif self.folder:
                        if self.filter_append_paths is not None:
                            options['filter_paths'] = self._filter_folder_append_paths
                        ok, msg, imgs, names = self.loader.load_from_folder(
                            self.folder, scale_factor=self.scale, exclude_paths=self.exclude_paths, **options)
                    elif self.video:
                        from core.video_import import load_video
                        ok, msg, imgs = load_video(
                            self.video, self.scale, self.loader.should_cancel,
                            progress_callback=self.progress.emit)
                        names = self.loader._set_video_frames(self.video, imgs) if ok else []
                    else:
                        from utils.path_identity import same_path
                        paths = [path for path in self.filepaths if not any(
                            same_path(path, excluded) for excluded in self.exclude_paths)]
                        ok, msg, imgs, names = self.loader.load_from_filepaths(
                            paths, scale_factor=self.scale, **options)
                    if ok:
                        self.source_icc_profiles = tuple(getattr(self.loader, 'source_icc_profiles', ()))
                    log_action("stack_load.decoded", **frame_details(imgs))
                    # Only a successful image load publishes a fresh failure count.
                    image_load = bool(self.folder) or not self.video
                    failed_count = getattr(self.loader, 'failed_count', 0) if image_load and ok else 0
                    if (not ok or failed_count) and not self.duplicates_only:
                        if self.is_cancelled or msg == 'CANCELLED':
                            operation.cancel()
                        else:
                            outcome = _stack_load_failure_outcome(
                                self.loader, ok, msg, image_load=image_load)
                            failure_details = {'load_outcome': outcome, 'source': source}
                            if isinstance(failed_count, int) and failed_count > 0:
                                failure_details['failed_count'] = failed_count
                            operation.fail(**failure_details)
                            logger.warning("stack load failed (%s): %s", outcome, msg)
                    if ok and self.prepare_result is not None and not self.is_cancelled:
                        loaded_images = imgs
                        self.preparing.emit()
                        self.prepared_options = self.prepare_result(imgs, names)
            except RegistrationCancelled:
                operation.cancel()
                ok, msg, imgs, names = False, 'CANCELLED', [], []
            except SourceExifTooLarge as exc:
                operation.fail()
                try:
                    from locales import trans
                    message = trans.t('source_exif_snapshot_too_large').format(
                        path=exc.path)
                except Exception:
                    message = str(exc)
                ok, msg, imgs, names = False, message, [], []
            except Exception as e:
                operation.fail()
                ok, msg, imgs, names = False, str(e), [], []
            finally:
                self.loader.progress_callback = previous_progress_callback
                self.loader.should_cancel = self._previous_should_cancel
                self.prepare_result = None
            if self.is_cancelled:
                operation.cancel()
            if self.is_cancelled or not ok:
                # A preparation error can occur after the decoder replaced
                # loader metadata. Roll that result back as well.
                owned_images = (loaded_images if loaded_images is not None else
                                imgs if ok else self._previous_loader_state['images'])
                self.restore_loader_state(owned_images)
            if self.is_cancelled:
                ok, msg, imgs, names = False, 'CANCELLED', [], []
            if not ok:
                self.prepared_options = None
                self._previous_loader_state.clear()
            self.finished_load.emit(ok, msg, imgs, names)




class RenderContextWorker(QThread):
    """Build independent provenance crops without blocking the GUI thread."""
    ready = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, processed_images, result, **context_kwargs):
        super().__init__()
        configure_native_worker_stack(self)
        self.processed_images = tuple(processed_images)
        self.result = result
        self.context_kwargs = deepcopy(context_kwargs)
        self.is_cancelled = False

    def cancel(self):
        self.is_cancelled = True

    def run(self):
        from core.render_context import build_render_context
        try:
            with heavy_job(lambda: self.is_cancelled), scratch_directory():
                if self.is_cancelled:
                    raise RegistrationCancelled()
                context = build_render_context(
                    self.processed_images, self.result,
                    should_cancel=lambda: self.is_cancelled, **self.context_kwargs)
                if self.is_cancelled:
                    raise RegistrationCancelled()
                self.ready.emit(context)
        except RegistrationCancelled:
            self.failed.emit('CANCELLED: render context cancelled')
        except Exception as exc:
            self.failed.emit('CANCELLED: render context cancelled' if self.is_cancelled else str(exc))
        finally:
            self.processed_images = ()
            self.result = None
            self.context_kwargs = {}


class ROIFramePreviewWorker(QThread):
    """Resolve one aligned ROI frame off Qt and deliver only bounded pixels."""
    ready = pyqtSignal(object, object, object, object)
    failed = pyqtSignal(object, str)

    def __init__(self, frame, key, request, *, metadata=None):
        super().__init__()
        configure_native_worker_stack(self)
        self.frame = frame
        self.key = key
        self.request = request
        self.metadata = metadata
        self.next_request = None
        self._cancelled = False

    def request_cancel(self):
        self._cancelled = True

    def run(self):
        from core.source_previews import render_source_region
        image = None
        try:
            with heavy_job(lambda: self._cancelled), scratch_directory():
                if self._cancelled:
                    return
                image = resolve_frame(self.frame)
                if self._cancelled:
                    return
                pixels, rect = render_source_region(image, self.request[2], self.request[3], self.metadata)
                if not self._cancelled:
                    self.ready.emit(self.key, self.request, pixels, rect)
        except Exception as exc:
            if not self._cancelled:
                self.failed.emit(self.key, str(exc))
        finally:
            image = None
            self.frame = None




def _ordered_openfocus_registration(alignment, algorithm, sort_mode):
    return (algorithm in ('openfocus_a', 'openfocus_b', 'openfocus_c')
            and 'openfocus' in alignment_steps(alignment)
            and get_fusion(algorithm).sort_frames and sort_mode == 'desc')


def _registration_process(registration, images, reverse, **kwargs):
    if not reverse:
        return registration.process(images, **kwargs)
    # Report positions in the input stack even when estimation ran in reverse.
    try:
        return registration.process(images, **kwargs)
    except RejectedAlignmentFrame as error:
        error.frame_index = len(images) - 1 - error.frame_index
        raise


class ROIAlignmentWorker(QThread):
    """Align the selected stack for ROI selection on a background thread."""

    finished_signal = pyqtSignal(object, float)  # deferred aligned images, alignment_time
    error_signal = pyqtSignal(str)

    def __init__(self, raw_images, reg_downscale_width=None, thread_count: int = DEFAULT_THREAD_COUNT,
                 resource_preference="balanced", alignment="ecc",
                 registration_parameters=None, exposure_match=False, reverse_registration=False,
                 use_gpu=True, alignment_roi=None, *, auto_defect_repair=False):
        super().__init__()
        configure_native_worker_stack(self)
        self.raw_images = raw_images
        self.reg_downscale_width = reg_downscale_width
        self._cancelled = False
        self.resource_preference = resource_preference
        self.alignment = alignment
        self.registration_parameters = desktop_registration_parameters(alignment, registration_parameters)
        self.exposure_match = bool(exposure_match)
        self.auto_defect_repair = bool(auto_defect_repair)
        self.defect_repair = None
        self.reverse_registration = bool(reverse_registration)
        self.use_gpu = bool(use_gpu)
        self.alignment_roi = tuple(int(v) for v in alignment_roi) if alignment_roi is not None else None
        try:
            self.thread_count = max(0, int(thread_count))
        except (TypeError, ValueError):
            self.thread_count = 0

    def cancel(self):
        self._cancelled = True

    def run(self):
        with log_operation("roi_alignment", method=self.alignment, reg_downscale_width=self.reg_downscale_width,
                           thread_count=self.thread_count, resource_preference=self.resource_preference,
                           **frame_details(self.raw_images)) as operation:
            try:
                with heavy_job(lambda: self._cancelled), scratch_directory():
                    try:
                        self._run_admitted()
                    except RegistrationCancelled:
                        operation.cancel()
                        self.error_signal.emit("CANCELLED: alignment cancelled")
                    except Exception as e:
                        operation.fail()
                        self.error_signal.emit(str(e))
            except RegistrationCancelled:
                operation.cancel()
                self.error_signal.emit("CANCELLED: alignment cancelled")
            except Exception as e:
                operation.fail()
                self.error_signal.emit(str(e))

    def _run_admitted(self):
        """Run the same registration settings as the subsequent render."""
        alignment_start_time = time.time()
        inputs = self.raw_images
        if self.auto_defect_repair:
            from utils.sensor_cleanup import repair_persistent_defects
            inputs, self.defect_repair = repair_persistent_defects(
                inputs, lambda: self._cancelled, return_report=True)
        if not alignment_steps(self.alignment):
            if self._cancelled:
                raise RegistrationCancelled()
            self.registration_details = RegistrationDetails()
            self.finished_signal.emit(inputs, time.time() - alignment_start_time)
            return
        registration = ImageRegistration(
            method=self.alignment, parameters=self.registration_parameters,
            downscale_width=self.reg_downscale_width,
            brightness_reference='last' if self.exposure_match else 'first',
            accelerate_ecc=self.use_gpu, defer_warps=True,
            alignment_roi=self.alignment_roi)

        if self.reverse_registration:
            inputs = list(reversed(inputs))
        aligned_images = _registration_process(
            registration, inputs, self.reverse_registration, output_path=None, thread_count=self.thread_count,
            resource_preference=self.resource_preference,
            should_cancel=lambda: self._cancelled)
        if self.reverse_registration:
            aligned_images = list(reversed(aligned_images))
        alignment_time = time.time() - alignment_start_time
        if self._cancelled:
            raise RegistrationCancelled()
        self.registration_details = RegistrationDetails(getattr(registration, 'dispatch', ()))
    
        self.finished_signal.emit(aligned_images, alignment_time)


class AlignedPreviewWorker(QThread):
    """Compute fast proxy-resolution alignment for live source-panel preview."""

    finished_signal = pyqtSignal(object, object)  # cache_key, aligned proxy frames
    error_signal = pyqtSignal(object, str)        # cache_key, error message

    def __init__(self, frames, *, alignment="ecc", registration_parameters=None,
                 alignment_roi=None, max_edge: int = 640,
                 thread_count: int = DEFAULT_THREAD_COUNT, cache_key=None):
        super().__init__()
        configure_native_worker_stack(self)
        self.frames = list(frames)
        self.alignment = alignment
        self.registration_parameters = (
            desktop_registration_parameters(alignment, registration_parameters)
            if alignment and alignment != "none" else {}
        )
        self.alignment_roi = (tuple(int(v) for v in alignment_roi)
                              if alignment_roi is not None else None)
        self.max_edge = max(128, int(max_edge))
        self.cache_key = cache_key
        try:
            self.thread_count = max(1, min(4, int(thread_count) or 2))
        except (TypeError, ValueError):
            self.thread_count = 2
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def run(self):
        try:
            aligned = self._compute()
            if self._cancelled:
                return
            self.finished_signal.emit(self.cache_key, aligned)
        except RegistrationCancelled:
            return
        except Exception as exc:
            if not self._cancelled:
                self.error_signal.emit(self.cache_key, str(exc))

    def _compute(self):
        from core.source_frames import display_image, ensure_preview, _small

        if self._cancelled:
            raise RegistrationCancelled()
        if not self.frames:
            return []

        src_h, src_w = self.frames[0].shape[:2]
        proxies = []
        for frame in self.frames:
            if self._cancelled:
                raise RegistrationCancelled()
            preview = ensure_preview(frame, should_cancel=lambda: self._cancelled)
            if preview is None:
                preview = resolve_frame(frame, should_cancel=lambda: self._cancelled)
            shown = display_image(preview)
            proxies.append(np.ascontiguousarray(_small(shown, self.max_edge)))

        if len(proxies) < 2 or not self.alignment or self.alignment == "none":
            return proxies

        ph, pw = proxies[0].shape[:2]
        # Ensure uniform proxy dimensions across frames
        proxies = [
            (p if p.shape[:2] == (ph, pw)
             else cv2.resize(p, (pw, ph), interpolation=cv2.INTER_AREA))
            for p in proxies
        ]

        proxy_roi = None
        if self.alignment_roi is not None and src_w > 0 and src_h > 0:
            sx = pw / float(src_w)
            sy = ph / float(src_h)
            rx, ry, rw, rh = self.alignment_roi
            prx = max(0, min(pw - 1, int(round(rx * sx))))
            pry = max(0, min(ph - 1, int(round(ry * sy))))
            prw = max(8, min(pw - prx, int(round(rw * sx))))
            prh = max(8, min(ph - pry, int(round(rh * sy))))
            if prw >= 8 and prh >= 8:
                proxy_roi = (prx, pry, prw, prh)

        params = dict(self.registration_parameters)
        # Keep preview responsive and avoid abrupt aborts unless bounds reject a frame
        registration = ImageRegistration(
            method=self.alignment,
            parameters=params,
            downscale_width=min(512, pw),
            accelerate_ecc=False,
            defer_warps=False,
            alignment_roi=proxy_roi,
        )
        aligned = registration.process(
            proxies,
            thread_count=self.thread_count,
            should_cancel=lambda: self._cancelled,
        )
        if self._cancelled:
            raise RegistrationCancelled()
        return [np.ascontiguousarray(resolve_frame(img, should_cancel=lambda: self._cancelled))
                for img in aligned]


class RenderWorker(QThread):
    """后台执行图像配准和融合的线程（从 main.py 抽离）"""

    finished_signal = pyqtSignal(object, object, bool, float, float, str)
    progress_signal = pyqtSignal(int, int)  # done, total (tiled fusion)
    stage_signal = pyqtSignal(str)  # waiting | prepare | align | fuse | finalize | publish
    cpu_fallback_signal = pyqtSignal(tuple)
    error_signal = pyqtSignal(str)

    def __init__(self, raw_images, aligned_images=None, is_images_aligned=False,
                 last_alignment_options=None, *, algorithm, alignment='none',
                 fusion_parameters=None, registration_parameters=None, need_fusion=True,
                 tile_enabled=None, tile_block_size=None, tile_overlap=None,
                 tile_threshold=None, reg_downscale_width=None,
                 thread_count=DEFAULT_THREAD_COUNT, ai_batch_size=2,
                 roi_rect=None, roi_mode='crop', roi_base_index=0, use_gpu=True,
                 base_frame='none', sort_mode='asc', exposure_match=False,
                 exposure_reference_index=None, exposure_match_rgb=False,
                 disk_cache=None, resource_preference='balanced', preview=False,
                 sharpen_output=False, sharpen_strength=DEFAULT_SHARPEN_STRENGTH,
                 defect_mask_path='', sensor_denoise=False, auto_defect_repair=False,
                 roi_preprocessed=False, roi_defect_repair=None, aligned_defect_repair=None,
                 load_scale_factor=1.0, source_paths=None,
                 collect_alignment_report=False, prepared_cache=None,
                 retain_preparation=False, profile_performance=False,
                 retain_aligned_pixels=False, alignment_roi=None, fusion_masks=None,
                 fusion_color=None):
        super().__init__()
        configure_native_worker_stack(self)
        if algorithm is None:
            if need_fusion or fusion_parameters:
                raise ValueError("A fusion render requires an explicit registered algorithm")
            self.fusion_parameters = {}
        else:
            get_fusion(algorithm)
            self.fusion_parameters = resolve_fusion_parameters(algorithm, fusion_parameters)
        self.algorithm = algorithm
        self.alignment = alignment_steps(alignment)
        self.registration_parameters = desktop_registration_parameters(alignment, registration_parameters)
        self.alignment_roi = tuple(int(v) for v in alignment_roi) if alignment_roi is not None else None
        self.raw_images = raw_images
        self.aligned_images = [] if aligned_images is None else aligned_images
        self.is_images_aligned = bool(is_images_aligned)
        self.last_alignment_options = last_alignment_options
        self.need_fusion = bool(need_fusion)
        self.preview = bool(preview)
        self.live_preview_sink = None
        self.roi_rect = roi_rect
        self.roi_mode = roi_mode
        self.roi_base_index = roi_base_index
        self.tile_enabled = tile_enabled
        self.tile_block_size = tile_block_size
        self.tile_overlap = tile_overlap
        self.tile_threshold = tile_threshold
        self.reg_downscale_width = reg_downscale_width
        self.thread_count = max(0, int(thread_count))
        self.ai_batch_size = max(1, int(ai_batch_size))
        self.use_gpu = bool(use_gpu)
        self.base_frame = base_frame
        self.sort_mode = sort_mode
        self._reverse_registration = _ordered_openfocus_registration(self.alignment, algorithm, sort_mode)
        self.exposure_match = bool(exposure_match)
        self.exposure_reference_index = exposure_reference_index
        self.exposure_match_rgb = bool(exposure_match_rgb)
        self.sharpen_output = bool(sharpen_output)
        self.sharpen_strength = validate_sharpen_strength(sharpen_strength)
        self.defect_mask_path = defect_mask_path or ''
        self.sensor_denoise = bool(sensor_denoise)
        self.auto_defect_repair = bool(auto_defect_repair)
        self.roi_preprocessed = bool(roi_preprocessed)
        self.roi_defect_repair = (roi_defect_repair
                                  if self.roi_preprocessed and self.auto_defect_repair else None)
        self.aligned_defect_repair = aligned_defect_repair if self.auto_defect_repair else None
        self.defect_repair = None
        self.load_scale_factor = float(load_scale_factor)
        self.source_paths = list(source_paths or [])
        self._cache_source_images = self.raw_images
        self.is_cancelled = False
        self.disk_cache = deepcopy(disk_cache) if disk_cache and not self.auto_defect_repair else None
        if self.disk_cache is not None and (self.registration_parameters or self.defect_mask_path or self.sensor_denoise or self._reverse_registration):
            self.disk_cache['identity'] = dict(self.disk_cache.get('identity') or {})
        self._cache_identity_prepared = False
        self.fusion_masks = dict(fusion_masks or {}) if self.need_fusion else {}
        self.fusion_color = fusion_color if self.need_fusion else None
        self._defer_warps = defers_warps(self.alignment, self.preview, self.need_fusion,
                                         self.algorithm, preserve_geometry=bool(self.fusion_masks))
        self._alignment_plan = None
        self.resource_preference = resource_preference
        self.alignment_reused = False
        self.alignment_computed = False
        self.registration_details = None
        self._ecc_recovery_applied = False
        self.alignment_report = [] if collect_alignment_report else None
        self.prepared_cache = prepared_cache
        self.retain_preparation = bool(retain_preparation)
        self.retain_aligned_pixels = bool(retain_aligned_pixels)
        self.alignment_report_provenance = None
        self.profile_performance = bool(profile_performance)
        self.performance_report = None
        self.rendered_depth = None
        self.render_timings = {}
        self.fusion_details = None
        self._pending_fusion_details = None
        self._deferred_alignment_time = 0.0
        self._fusion_preparation_time = 0.0
        self._render_error_category = None

    def cancel(self):
        """Request cancellation; checked between registration/fusion stages."""
        self.is_cancelled = True

    def _record_render_error(self, exc):
        self._render_error_category = _render_error_category(exc)

    def run(self):
        self._render_error_category = None
        self.fusion_details = None
        self.defect_repair = None
        self.render_timings = {}
        self.registration_details = None
        self._pending_fusion_details = None
        with log_operation("render", method=self.algorithm, parameters=self.fusion_parameters,
                           registration=self.alignment, registration_parameters=self.registration_parameters,
                           reg_downscale_width=self.reg_downscale_width, thread_count=self.thread_count,
                           resource_preference=self.resource_preference, use_gpu=self.use_gpu,
                           need_fusion=self.need_fusion, preview=self.preview, roi_rect=self.roi_rect,
                           roi_mode=self.roi_mode, roi_base_index=self.roi_base_index,
                           tile_enabled=self.tile_enabled, tile_block_size=self.tile_block_size,
                           tile_overlap=self.tile_overlap, tile_threshold=self.tile_threshold,
                           ai_batch_size=self.ai_batch_size, base_frame=self.base_frame,
                           sort_mode=self.sort_mode, exposure_match=self.exposure_match,
                           sharpen_output=self.sharpen_output, sharpen_strength=self.sharpen_strength,
                           sensor_denoise=self.sensor_denoise,
                           defect_mask=bool(self.defect_mask_path), load_scale_factor=self.load_scale_factor,
                           registration_brightness_reference='last' if self.exposure_match else 'first',
                           reverse_registration=self._reverse_registration,
                           **frame_details(self.raw_images)) as operation:
            profile = (performance_profile.PerformanceProfile() if self.profile_performance
                       else performance_profile.NULL_PROFILE)
            log_render_resources('start', self.resource_preference)
            with performance_profile.active(profile):
                try:
                    self.stage_signal.emit("waiting")
                    with heavy_job(lambda: self.is_cancelled), scratch_directory():
                        try:
                            self.stage_signal.emit("prepare")
                            self._run_admitted()
                        except RegistrationCancelled:
                            operation.cancel()
                            self.error_signal.emit("CANCELLED: render cancelled")
                        except Exception as e:
                            self._record_render_error(e)
                            operation.fail()
                            self.error_signal.emit(str(e))
                except RegistrationCancelled:
                    operation.cancel()
                    self.error_signal.emit("CANCELLED: render cancelled")
                except Exception as e:
                    self._record_render_error(e)
                    operation.fail()
                    self.error_signal.emit(str(e))
                finally:
                    log_render_resources('end')
                    if profile.enabled:
                        self._finish_performance_report(profile, operation)
                    self._pending_fusion_details = None

    def _finish_performance_report(self, profile, operation):
        """Keep the report and log its compact form; never affects the render."""
        try:
            from core.source_frames import SourceFrame
            first = self.raw_images[0] if self.raw_images else None
            profile.set('render', algorithm=self.algorithm,
                        mode=self.fusion_parameters.get('mode'), frames=len(self.raw_images),
                        source_dtype=str(getattr(first, 'dtype', None)), preview=self.preview,
                        resource_preference=self.resource_preference, use_gpu_requested=self.use_gpu,
                        tile_enabled=self.tile_enabled, tile_block_size=self.tile_block_size,
                        tile_overlap=self.tile_overlap)
            profile.set('threads', requested=self.thread_count)
            if any(isinstance(frame, SourceFrame) for frame in self.raw_images):
                profile.unmeasured('source decoding runs lazily inside registration/fusion; '
                                   'see concurrent.source_decode (summed across threads)')
            else:
                profile.unmeasured('source decoding happened before this render (stack load) '
                                   'and is not timed here')
            profile.unmeasured('saving/encoding the output happens after the render and is not timed')
            profile.unmeasured('peak live scratch bytes')
            report = profile.report(operation.status)
            report['operation_id'] = operation.operation_id
            report['finished_at'] = performance_profile.finished_now()
            report['runtime'] = performance_profile.runtime_metadata()
            report['runtime'].update(cpu_facts(self.resource_preference))
            self.performance_report = report
            log_action('render.performance', **performance_profile.compact(report))
        except Exception:
            logger.warning('performance report unavailable', exc_info=True)

    def _run_admitted(self):
        from core.algorithms import alignment_steps
        from core.frame_resolution_cache import (mandatory_staging_bytes, planned_cache_bytes,
                                                 render_scope)
        steps = len(alignment_steps(self.alignment)) if self.alignment else 0
        mandatory = mandatory_staging_bytes(
            self.raw_images, alignment_steps=steps,
            exposure_match=self.exposure_match, deferred=bool(self._defer_warps))
        # What ScopedCache will admit against the bound directory: its plan
        # plus the pipeline's mandatory staging. RAM-only renders plan nothing.
        planned, source_paths = planned_cache_bytes(self.raw_images)
        self._bind_job_scratch(planned + mandatory if planned else 0, source_paths)
        with render_scope(self.raw_images, mandatory_bytes=mandatory,
                          should_cancel=lambda: self.is_cancelled), \
                performance_profile.current().stage('render', resources=True):
            return self._run_admitted_body()

    def _bind_job_scratch(self, goal, source_paths):
        """Choose this render's scratch volume from the whole job's estimate.

        Otherwise the first stage that needs scratch (registration asks for a
        few frames) binds a volume that fits only that request, and the frame
        cache, which follows the bound volume, is disabled when it does not fit.
        RAM-only and in-memory renders (``goal`` 0) bind nothing here.
        """
        if not goal:
            return
        from core.frame_storage import ScratchSpaceError, capture_scratch, select_scratch
        state = capture_scratch()
        if state is None or state.directory is not None:
            return
        if self.is_cancelled:
            raise RegistrationCancelled()
        # An explicit folder stays binding. Automatic placement binds early
        # only when the full estimate fits, so stages can still select later.
        required = 0 if state.explicit_directory is not None else goal
        try:
            directory = select_scratch(required, source_paths)
        except (ScratchSpaceError, OSError):
            # Later stages select for their own allocations, as before.
            logger.warning('could not choose a scratch volume for the whole render', exc_info=True)
            return
        log_action('render.scratch', directory=directory, goal_bytes=int(goal),
                   explicit=state.explicit_directory is not None)

    def _run_admitted_body(self):
        """在线程中执行图像处理流程"""
        if self.is_cancelled:
            raise RegistrationCancelled()
        started = time.monotonic()
        profile = performance_profile.current()
        manual_cleanup = bool(self.defect_mask_path or self.sensor_denoise)
        defect_repair = self.roi_defect_repair
        if self.defect_mask_path and self.load_scale_factor != 1.0:
            raise ValueError('A sensor defect mask requires images loaded at 100% scale')
        if self.defect_mask_path:
            if len(self.source_paths) != len(self.raw_images):
                from locales import trans
                raise ValueError(trans.t('sensor_source_missing'))
            _validate_sensor_sources_for_gui(self.source_paths, lambda: self.is_cancelled)
        alignment_time = registration_time = 0.0
        fusion_time = 0
        device_name = "CPU"
        has_alpha = any(image.ndim == 3 and image.shape[2] == 4 for image in self.raw_images)
        if has_alpha:
            from locales import trans
            if self.alignment or self.preview or self.roi_rect is not None or not self.need_fusion:
                raise ValueError(trans.t('transparent_desktop_unsupported').format(path=''))
    
        current_alignment_options = (self.alignment, self.registration_parameters)
        if 'openfocus' in self.alignment:
            current_alignment_options += (self._reverse_registration,)
        need_registration = bool(self.alignment)
        can_reuse_aligned_images = (
            self.alignment_report is None
            and self.is_images_aligned
            and bool(self.aligned_images)
            and self.last_alignment_options == current_alignment_options
            and not manual_cleanup and not self.preview
            and (not self.auto_defect_repair or self.aligned_defect_repair is not None)
        )
        if can_reuse_aligned_images and self.fusion_masks:
            from core.fusion_masks import has_alignment_geometry

            can_reuse_aligned_images = all(has_alignment_geometry(self.aligned_images[index])
                                           for index in self.fusion_masks)
        lazy_fusion = (self.need_fusion and not self.preview
                       and get_fusion(self.algorithm).streaming_sources)
    
        retained_alignment = None
        # 1. 配准阶段
        if need_registration and can_reuse_aligned_images:
            defect_repair = self.aligned_defect_repair
            if lazy_fusion or self._defer_warps:
                processed_images = list(self.aligned_images)
            else:
                preferred = estimate_fusion_space(self.aligned_images, self.exposure_match) if self.need_fusion else 0
                with profile.stage('materialize', resources=True), deferred_alignment_timer() as align_timer:
                    processed_images = materialize_frames(
                        self.aligned_images, lambda: self.is_cancelled,
                        preferred_staging_bytes=preferred, thread_count=self.thread_count,
                        resource_preference=self.resource_preference,
                        progress_callback=self.progress_signal.emit)
                alignment_time += align_timer.elapsed
                from core.source_frames import RetainedFrame
                retained_alignment = [frame if isinstance(frame, RetainedFrame) else None
                                      for frame in self.aligned_images]
            registration_performed = True
            self.alignment_reused = True
            self.registration_details = RegistrationDetails(reuse='session')
        else:
            sources = self.raw_images
            if self.preview and self.is_images_aligned and not need_registration:
                defect_repair = self.aligned_defect_repair
            if self.auto_defect_repair and defect_repair is None and not self.roi_preprocessed:
                from utils.sensor_cleanup import repair_persistent_defects
                with profile.stage('auto_defect_repair'):
                    if not self.preview:
                        sources, defect_repair = repair_persistent_defects(
                            sources, lambda: self.is_cancelled, return_report=True)
                    else:
                        sources = repair_persistent_defects(sources, lambda: self.is_cancelled)
            if self.preview:
                from core.frame_storage import select_scratch
                from core.source_frames import SourceFrame
                preview_bytes = 0
                source_paths = []
                for frame in sources:
                    if self.is_cancelled:
                        raise RegistrationCancelled()
                    if isinstance(frame, SourceFrame):
                        source_paths.append(frame.path)
                        image = (frame.preview if frame.preview_is_available and frame.linear_metadata is None
                                 else None)
                    else:
                        image = frame
                    if image is None:
                        continue
                    h, w = image.shape[:2]
                    longest = max(h, w)
                    target = max(PREVIEW_MIN_SIDE, int(round(longest * PREVIEW_SCALE)))
                    scale = min(1.0, target / float(longest))
                    width, height = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
                    channels = int(np.prod(image.shape[2:])) if len(image.shape) > 2 else 1
                    preview_bytes += width * height * channels * image.dtype.itemsize
                select_scratch(preview_bytes, source_paths,
                               preferred_size=preview_bytes * (1 + min(2, len(self.alignment))))
                processed_images = []
                for frame in sources:
                    if self.is_cancelled:
                        raise RegistrationCancelled()
                    processed_images.append(store_frame(_downscale_for_preview(processing_preview(frame))))
                    self.progress_signal.emit(len(processed_images), len(self.raw_images))
            elif self._defer_warps or (lazy_fusion and not need_registration):
                processed_images = list(sources)
            else:
                staging = _processing_space(sources) if manual_cleanup else 0
                preferred = (_processing_space(self.raw_images, len(self.alignment))
                             if need_registration else 0)
                if self.need_fusion:
                    preferred += estimate_fusion_space(self.raw_images, self.exposure_match)
                with profile.stage('materialize', resources=True):
                    processed_images = materialize_frames(
                        sources, lambda: self.is_cancelled, staging_bytes=staging,
                        preferred_staging_bytes=preferred, thread_count=self.thread_count,
                        resource_preference=self.resource_preference,
                        progress_callback=self.progress_signal.emit)
            if manual_cleanup:
                from utils.sensor_cleanup import (load_sensor_defect_mask, cleanup_sensor_image,
                                                  require_sensor_cleanup_stack)
                require_sensor_cleanup_stack(processed_images, self.defect_mask_path,
                                             self.sensor_denoise, disk_backed=True)
                mask = (load_sensor_defect_mask(self.defect_mask_path, cancel_callback=lambda: self.is_cancelled)
                        if self.defect_mask_path else None)
                if not (self._defer_warps or (lazy_fusion and not need_registration)):
                    _check_processing_space(processed_images)
                if self.preview and mask is not None and any(
                        frame.shape[:2] != (mask.height, mask.width) for frame in self.raw_images):
                    raise ValueError('Sensor defect mask dimensions do not match the image')
                cleaned = []
                for image in processed_images:
                    if self.is_cancelled:
                        raise RegistrationCancelled()
                    image_mask = mask
                    if self.preview and mask is not None and image.shape[:2] != (mask.height, mask.width):
                        from utils.sensor_cleanup import SensorDefectMask
                        height, width = image.shape[:2]
                        pixels = (cv2.resize(mask._pixels.astype(np.float32), (width, height),
                                             interpolation=cv2.INTER_AREA) > 0).astype(np.uint8)
                        image_mask = SensorDefectMask(width, height, float(pixels.mean()), pixels)
                    if self._defer_warps or (lazy_fusion and not need_registration):
                        from core.source_frames import process_frame
                        cleanup_image = partial(cleanup_sensor_image, defect_mask_path=image_mask,
                            sensor_denoise=self.sensor_denoise,
                            cancel_callback=lambda: self.is_cancelled)
                        cleaned.append(process_frame(image, cleanup_image,
                            should_cancel=lambda: self.is_cancelled))
                    else:
                        cleaned.append(store_frame(cleanup_sensor_image(image, defect_mask_path=image_mask,
                                       sensor_denoise=self.sensor_denoise,
                                       cancel_callback=lambda: self.is_cancelled)))
                processed_images = cleaned
            self._cache_source_images = (list(reversed(processed_images))
                                         if self._reverse_registration else processed_images)
            registration_performed = False
    
            if need_registration:
                if self.is_cancelled:
                    raise RegistrationCancelled()
                # Disk cache lookup happens here, on the worker thread:
                # the GUI used to decode every cached PNG synchronously
                # before starting a render.
                with profile.stage('alignment_cache_lookup'):
                    cached = (self._load_cached_alignment()
                              if self.alignment_report is None and not self.preview else None)
                if cached is not None:
                    processed_images = cached
                    registration_performed = True
                    self.alignment_reused = True
                    alignment_time = 0.0
                else:
                    self.stage_signal.emit("align")
                    with profile.stage('registration', resources=True):
                        if self.alignment_report is None:
                            processed_images, alignment_time = self._run_registration(
                                self._cache_source_images, should_cancel=lambda: self.is_cancelled)
                        else:
                            from core.registration import alignment_report
                            token = alignment_report.set(self.alignment_report)
                            try:
                                processed_images, alignment_time = self._run_registration(
                                    self._cache_source_images, should_cancel=lambda: self.is_cancelled)
                            finally:
                                alignment_report.reset(token)
                                if self._reverse_registration:
                                    for entry in self.alignment_report:
                                        for key in ('frame_index', 'reference_index'):
                                            if entry.get(key) is not None:
                                                entry[key] = len(self.raw_images) - 1 - entry[key]
                            self.alignment_report_provenance = 'fresh'
                    registration_performed = True
                    self.alignment_computed = True
                    registration_time = alignment_time
                if self._reverse_registration:
                    processed_images = list(reversed(processed_images))
    
        if self.is_cancelled:
            raise RegistrationCancelled()
        # 2. ROI裁剪阶段
        with deferred_alignment_timer() as roi_align_timer:
            cropped_images, base_full_image, roi_rect_int = self._apply_roi_cropping(processed_images)
        alignment_time += roi_align_timer.elapsed
        preparation_time = max(0.0, time.monotonic() - started - alignment_time)
    
        # 3. 融合阶段
        fusion_result = None
        if self.need_fusion:
            if self.is_cancelled:
                raise RegistrationCancelled()
            aligned_depth = registration_performed or (roi_rect_int is not None and self.is_images_aligned)
            self.stage_signal.emit("fuse")
            spec = get_fusion(self.algorithm)
            render_depth = not self.preview and spec.depth is not None and spec.depth.render_attached
            full_frame_roi = roi_rect_int is not None and spec.roi is None
            fusion_images = (processed_images if full_frame_roi or cropped_images is None
                             else cropped_images)
            log_action('render.fusion_region', roi_rect=roi_rect_int, full_frame_roi=full_frame_roi,
                       roi_base_index=(max(0, min(self.roi_base_index, len(processed_images) - 1))
                                       if self.roi_mode == 'paste' and processed_images else None),
                       alignment_reused=self.alignment_reused, alignment_computed=self.alignment_computed)
            focus_region = {'depth_crop': roi_rect_int} if full_frame_roi and render_depth else {}
            validity = None
            from core.source_frames import NativePreparedCache
            previous_preparation = self.prepared_cache
            if (isinstance(previous_preparation, NativePreparedCache)
                    and aligned_depth and not self.alignment_reused):
                # The cache describes the earlier alignment, not new warps.
                previous_preparation = self.prepared_cache = None
            observer = nullcontext()
            if render_depth and aligned_depth:
                from core.render_context import RenderAlignmentMask
                from core.source_frames import observe_resolved_frames
                validity = RenderAlignmentMask(fusion_images, roi_rect_int if full_frame_roi else None,
                                               lambda: self.is_cancelled)
                observer = observe_resolved_frames(validity.capture)
            self._deferred_alignment_time = 0.0
            self._fusion_preparation_time = 0.0
            with observer:
                fusion_result, device_name, fusion_time = self._run_fusion(
                    fusion_images, should_cancel=lambda: self.is_cancelled,
                    progress_callback=self._fusion_progress(), **focus_region)
            preparation_time += self._fusion_preparation_time
            alignment_time += self._deferred_alignment_time
            if self.is_cancelled:
                raise RegistrationCancelled()
            if self.rendered_depth is not None and validity is not None:
                prepared = self.prepared_cache
                if isinstance(prepared, NativePreparedCache) and prepared is previous_preparation:
                    mask, failed = prepared.valid_mask, False
                else:
                    with profile.stage('retain_depth_validity'), deferred_alignment_timer() as validity_align_timer:
                        mask, failed = validity.complete()
                    alignment_time += validity_align_timer.elapsed
                    if isinstance(prepared, NativePreparedCache):
                        self.prepared_cache = None if failed else replace(prepared, valid_mask=mask)
                if failed:
                    logger.warning('could not retain aligned focus validity')
                    self.rendered_depth = None
                else:
                    self.rendered_depth['valid_mask'] = mask
            elif validity is not None and isinstance(self.prepared_cache, NativePreparedCache):
                # No proven validity to reuse alongside this aligned stack.
                self.prepared_cache = None
            if self.rendered_depth is not None:
                self.rendered_depth.update(method=self.algorithm, roi_rect=roi_rect_int)
                log_action('render.depth_retained', method=self.algorithm, roi=roi_rect_int,
                           shape=list(self.rendered_depth['index'].shape),
                           reverse_order=self.rendered_depth['reverse_order'],
                           parameters=self.rendered_depth['parameters'])
            if full_frame_roi:
                x, y, width, height = roi_rect_int
                fusion_result = store_frame(fusion_result[y:y + height, x:x + width])
    
            # ROI粘贴阶段
            if self.roi_mode == "paste" and base_full_image is not None and fusion_result is not None and roi_rect_int is not None:
                fusion_result = self._apply_roi_pasting(fusion_result, base_full_image, roi_rect_int)
    
        else:
            self.stage_signal.emit('finalize')
    
        # Finalize the render and persist fresh alignment for later reuse.
        # Deferred warps may have been applied during fusion; cache writing is
        # not another alignment stage.
        if self.is_cancelled:
            raise RegistrationCancelled()
        if self.alignment_computed and not self._ecc_recovery_applied:
            with profile.stage('alignment_cache_save'):
                self._save_cached_alignment(list(reversed(processed_images))
                                            if self._reverse_registration else processed_images)
        if self.is_cancelled:
            raise RegistrationCancelled()
    
        result_details = None
        if fusion_result is not None:
            result_details = {'shape': tuple(fusion_result.shape), 'dtype': str(fusion_result.dtype)}
            if profile.enabled:
                profile.set('render', output_shape=list(fusion_result.shape),
                            output_dtype=str(fusion_result.dtype), device=device_name)
        logger.info("render final result device=%s alignment_reused=%s alignment_seconds=%.6f "
                    "fusion_seconds=%.6f pixels=%s", device_name,
                    self.alignment_reused, alignment_time, fusion_time, result_details)
        if retained_alignment is not None:
            processed_images = [original if original is not None else image
                                for original, image in zip(retained_alignment, processed_images)]
        from core.frame_resolution_cache import RETAINED_FRAME_LIMIT_BYTES
        from core.source_frames import RetainedFrame
        retained_bytes = sum(frame.nbytes for frame in processed_images
                             if isinstance(frame, RetainedFrame))
        prepared_bytes = sum(frame.nbytes for frame in self.prepared_cache or ())
        if retained_bytes and retained_bytes + prepared_bytes > RETAINED_FRAME_LIMIT_BYTES:
            self.prepared_cache = None
            prepared_bytes = 0
        if (self.retain_aligned_pixels and registration_performed and self.need_fusion
                and not self.preview and self.roi_rect is None and not manual_cleanup
                and self.alignment_report is None):
            from core.frame_resolution_cache import retain_aligned_frames
            processed_images = retain_aligned_frames(
                processed_images, should_cancel=lambda: self.is_cancelled,
                limit_bytes=max(0, RETAINED_FRAME_LIMIT_BYTES - prepared_bytes))
        if self.is_cancelled:
            raise RegistrationCancelled()
        self.fusion_details = self._pending_fusion_details if fusion_result is not None else None
        if self.fusion_details is not None and defect_repair is not None:
            self.fusion_details = replace(self.fusion_details, defect_repair=defect_repair)
        self.defect_repair = defect_repair
        self.render_timings = {
            'preparation_seconds': preparation_time,
            'registration_stage_seconds': registration_time,
            'deferred_warp_seconds': max(0.0, alignment_time - registration_time),
            'finalization_seconds': max(
                0.0, time.monotonic() - started - preparation_time - alignment_time - fusion_time),
        }
        self.finished_signal.emit(
            processed_images,
            fusion_result,
            registration_performed,
            alignment_time,
            fusion_time,
            device_name,
        )

    def _prepare_cache_identity(self):
        request = self.disk_cache
        if self._defer_warps:
            if self._cache_identity_prepared:
                return
            identity = dict(request.get('identity') or {})
            if self._reverse_registration:
                identity['registration_order'] = 'reverse-v1'
            if self.alignment_roi is not None:
                identity['alignment_roi'] = list(self.alignment_roi)
            identity.update(alignment_steps=list(self.alignment),
                            registration_parameters=dict(self.registration_parameters),
                            registration_backend=('openfocus-wide4d-v3' if self.alignment == ('openfocus',)
                                                  else 'opencv-perspective-v1'),
                            downscale_width=self.reg_downscale_width,
                            scale_factor=request.get('scale_factor', 1.0),
                            frame_shape=request.get('frame_shape'),
                            brightness_reference='last' if self.exposure_match else 'first')
            request['identity'] = identity
            self._cache_identity_prepared = True
            return
        if self._cache_identity_prepared or request.get("identity") is None:
            return
        request['align_options'] = self.alignment
        request['identity']['alignment_steps'] = list(self.alignment)
        if 'openfocus' in self.alignment:
            request['identity']['registration_backend'] = 'openfocus-wide4d-v3'
        if self._reverse_registration:
            request['identity']['registration_order'] = 'reverse-v1'
        if self.alignment_roi is not None:
            request['identity']['alignment_roi'] = list(self.alignment_roi)
        request['identity']['registration_parameters'] = dict(self.registration_parameters)
        import hashlib
        digest = hashlib.sha256()
        for image in self._cache_source_images:
            if self.is_cancelled:
                raise RegistrationCancelled()
            digest.update(str((image.shape, image.dtype.str)).encode("ascii"))
            if image.flags.c_contiguous:
                digest.update(memoryview(image))
            else:
                for row in image:
                    if self.is_cancelled:
                        raise RegistrationCancelled()
                    digest.update(memoryview(np.ascontiguousarray(row)))
        request["identity"]["source_pixels_sha256"] = digest.hexdigest()
        self._cache_identity_prepared = True

    def _load_cached_alignment(self):
        """Load arrays for generic registration or an immutable deferred plan."""
        request = self.disk_cache
        if not request or request.get("mode") != "load":
            return None
        if self._defer_warps and (self.defect_mask_path or self.sensor_denoise):
            return None
        is_current = request.get("is_current", lambda: True)
        from utils import align_cache
        try:
            if self.is_cancelled or not is_current():
                raise RegistrationCancelled()
            self._prepare_cache_identity()
            if self._defer_warps:
                hit = align_cache.load_alignment_plan(
                    request.get('folder', ''), self._cache_filenames(),
                    self._cache_source_images, identity=request.get('identity'), with_dispatch=True,
                    should_cancel=lambda: self.is_cancelled or not is_current())
                if hit is None:
                    return None
                plan, dispatch = hit
                from core.registration import apply_alignment_plan
                cached = apply_alignment_plan(self._cache_source_images, plan,
                    defer_warps=True, should_cancel=lambda: self.is_cancelled)
                self._alignment_plan = plan
                reuse = 'disk_plan'
            else:
                hit = align_cache.load_aligned(
                    request.get("folder", ""),
                    self._cache_filenames(),
                    tuple(request.get("align_options") or ()),
                    request.get("downscale_width"),
                    request.get("scale_factor", 1.0),
                    request.get("frame_shape"),
                    identity=request.get("identity"),
                    with_dispatch=True,
                    should_cancel=lambda: self.is_cancelled or not is_current(),
                )
                if hit is None:
                    return None
                cached, dispatch = hit
                reuse = 'disk_pixels'
        except RegistrationCancelled:
            raise
        except Exception:
            logger.exception("could not read the alignment cache")
            return None
        if cached is None:
            return None
        if len(cached) != len(self.raw_images):
            return None
        if self.is_cancelled or not is_current():
            raise RegistrationCancelled()
        self.registration_details = RegistrationDetails(dispatch, reuse)
        logger.debug("Registration cache hit — skipping alignment")
        return cached

    def _cache_filenames(self):
        names = list(self.disk_cache.get('filenames') or [])
        return list(reversed(names)) if self._reverse_registration else names

    def _save_cached_alignment(self, images) -> None:
        """Persist the alignment produced by this run (worker thread only).

        The cache holds the *source* frames' alignment; a preview or ROI run
        must never write it, which the request's mode already encodes.
        """
        request = self.disk_cache
        if not request or not request.get("save", request.get("mode") == "save") or not images or self.is_cancelled:
            return
        if self._defer_warps and (self.defect_mask_path or self.sensor_denoise
                                  or self._alignment_plan is None):
            return
        is_current = request.get("is_current", lambda: True)
        if not is_current():
            raise RegistrationCancelled()
        from utils import align_cache
        try:
            self._prepare_cache_identity()
            dispatch = self.registration_details.dispatch if self.registration_details else ()
            if self._defer_warps:
                align_cache.save_alignment_plan(
                    request.get('folder', ''), self._cache_filenames(),
                    self._alignment_plan, self._cache_source_images,
                    identity=request.get('identity'),
                    registration_dispatch=dispatch,
                    should_cancel=lambda: self.is_cancelled or not is_current())
            else:
                align_cache.save_aligned(
                    request.get("folder", ""),
                    self._cache_filenames(),
                    list(images),
                    tuple(request.get("align_options") or ()),
                    request.get("downscale_width"),
                    request.get("scale_factor", 1.0),
                    request.get("frame_shape"),
                    identity=request.get("identity"),
                    registration_dispatch=dispatch,
                    should_cancel=lambda: self.is_cancelled or not is_current(),
                )
        except RegistrationCancelled:
            raise
        except Exception:
            # A cache write failure must never turn a finished fusion into a
            # failed one.
            logger.exception("could not write the alignment cache")

    def _run_registration(self, images, should_cancel=None):
        started = time.monotonic()
        effective_roi = self.alignment_roi
        if effective_roi is not None and images and self.raw_images:
            orig_h, orig_w = self.raw_images[0].shape[:2]
            cur_h, cur_w = images[0].shape[:2]
            if (cur_h, cur_w) != (orig_h, orig_w) and orig_w > 0 and orig_h > 0:
                sx, sy = cur_w / float(orig_w), cur_h / float(orig_h)
                rx, ry, rw, rh = effective_roi
                effective_roi = (
                    max(0, min(cur_w - 1, int(round(rx * sx)))),
                    max(0, min(cur_h - 1, int(round(ry * sy)))),
                    max(8, min(cur_w, int(round(rw * sx)))),
                    max(8, min(cur_h, int(round(rh * sy)))),
                )
        registration = ImageRegistration(method=self.alignment,
            parameters=self.registration_parameters,
            downscale_width=self.reg_downscale_width,
            brightness_reference='last' if self.exposure_match else 'first',
            accelerate_ecc=self.use_gpu, defer_warps=self._defer_warps,
            alignment_roi=effective_roi, recover_ecc=self.need_fusion and 'ecc' in self.alignment)
        try:
            images = _registration_process(registration, images, self._reverse_registration,
                thread_count=self.thread_count, resource_preference=self.resource_preference,
                should_cancel=should_cancel,
                progress_callback=self.progress_signal.emit)
        except RejectedAlignmentFrame as error:
            if self.alignment_report is None:
                self.alignment_report = [{'method': error.method.lower(), 'status': 'failed',
                    'frame_index': error.frame_index, 'reason': error.reason}]
            raise
        recovery = registration.ecc_recovery_report
        if recovery:
            self._ecc_recovery_applied = True
            if self.alignment_report is None:
                if self._reverse_registration:
                    for entry in recovery:
                        for key in ('frame_index', 'reference_index'):
                            entry[key] = len(images) - 1 - entry[key]
                self.alignment_report = recovery
                self.alignment_report_provenance = 'fresh'
        self._alignment_plan = registration.alignment_plan if self._defer_warps else None
        self.registration_details = RegistrationDetails(getattr(registration, 'dispatch', ()))
        return images, time.monotonic() - started

    def _apply_roi_cropping(self, images):
        """应用ROI裁剪，返回(裁剪后图像栈, 基准图像, ROI矩形)"""
        base_full_image = None
        roi_rect_int = None

        if self.roi_rect is not None and len(images) > 0:
            rx, ry, rw, rh = self._normalize_roi_rect(images[0].shape)

            roi_rect_int = (rx, ry, rw, rh)

            if self.roi_mode == "paste":
                idx = max(0, min(self.roi_base_index, len(images) - 1))
                base = images[idx] if self.fusion_color is None else self.fusion_color.frame(images[idx], idx)
                base_full_image = store_frame(resolve_frame(base, should_cancel=lambda: self.is_cancelled))

            from core.source_frames import crop_frame
            cropped_stack = [crop_frame(image, rx, ry, rw, rh,
                                       should_cancel=lambda: self.is_cancelled)
                             for image in images]

            return cropped_stack, base_full_image, roi_rect_int

        return None, None, None

    def _normalize_roi_rect(self, image_shape):
        """规范化ROI矩形边界"""
        rx = int(self.roi_rect.x())
        ry = int(self.roi_rect.y())
        rw = int(self.roi_rect.width())
        rh = int(self.roi_rect.height())

        h, w = image_shape[:2]
        from utils.validators import intersect_roi
        region = intersect_roi(rx, ry, rw, rh, w, h)
        if region is None:
            # The render manager refuses such a selection before starting.
            raise ValueError(f"ROI ({rx}, {ry}, {rw}x{rh}) does not intersect the image {w}x{h}")
        return region

    def _fusion_progress(self):
        """Forward completed frames during staging and backend counts during fusion."""
        preparing = False

        def tiles(done, total):
            nonlocal preparing
            if preparing:
                preparing = False
                self.stage_signal.emit('fuse')
            self.progress_signal.emit(done, total)

        def preparation(done, total):
            nonlocal preparing
            if not preparing:
                preparing = True
                self.stage_signal.emit('prepare')
            self.progress_signal.emit(done, total)

        def mask(done, total):
            if done == 0:
                self.stage_signal.emit('mask')
            self.progress_signal.emit(done, total)

        tiles.mask = mask
        tiles.preparation = preparation
        return tiles

    def _run_fusion(self, images, should_cancel=None, progress_callback=None, depth_crop=None):
        """Run the selected descriptor with its complete parameter mapping."""
        self._deferred_alignment_time = 0.0
        started = time.monotonic()
        from core.transparency import restore_transparent_canvas
        spec = get_fusion(self.algorithm)
        self.rendered_depth = None
        domain_shape = images[0].shape[:2]
        with deferred_alignment_timer() as align_timer:
            images, transparent = _crop_transparent_for_gui(images, should_cancel)
            geometry = images
            if self.fusion_color is not None:
                images = self.fusion_color.apply(images)
            from utils.image_utils import quantize_fuse_output
            fusion = MultiFocusFusion(algorithm=self.algorithm,
                fusion_parameters=self.fusion_parameters, use_gpu=self.use_gpu,
                tile_enabled=(False if not spec.manual_tiling_supported
                              else self.tile_enabled if self.tile_enabled is not None else True),
                tile_block_size=self.tile_block_size if self.tile_block_size is not None else TILE_BLOCK_SIZE,
                tile_overlap=self.tile_overlap if self.tile_overlap is not None else TILE_OVERLAP,
                tile_threshold=self.tile_threshold if self.tile_threshold is not None else TILE_THRESHOLD,
                ai_batch_size=self.ai_batch_size, base_frame=self.base_frame,
                sort_mode=self.sort_mode, exposure_match=self.exposure_match,
                exposure_reference_index=self.exposure_reference_index,
                exposure_match_rgb=self.exposure_match_rgb,
                resource_preference=self.resource_preference)
            log_effective_fusion(fusion, images, origin='render', thread_count=self.thread_count,
                                  sharpen_output=self.sharpen_output,
                                  sharpen_strength=self.sharpen_strength,
                                  auto_defect_repair=self.auto_defect_repair,
                                  registration=self.alignment, registration_parameters=self.registration_parameters,
                                  registration_brightness_reference='last' if self.exposure_match else 'first',
                                  reverse_registration=self._reverse_registration)
            fusion.prepared_cache = self.prepared_cache
            fusion.retain_preparation = self.retain_preparation
            if (self.retain_aligned_pixels and not self.preview and self.roi_rect is None
                    and not self.defect_mask_path and not self.sensor_denoise
                    and self.alignment_report is None):
                from core.frame_resolution_cache import within_retention_limit
                from core.source_frames import ProcessedFrame
                fusion.retain_aligned_pixels = (within_retention_limit(images)
                                                and any(isinstance(frame, ProcessedFrame) for frame in images))
            profile = performance_profile.current()
            with profile.stage('prepare_input'):
                images, is_16bit = prepare_fusion_input(images, should_cancel)
            callbacks = {}
            if not self.preview and spec.depth is not None and spec.depth.render_attached:
                from core.render_context import store_rendered_focus

                def capture(positions, scale):
                    try:
                        depth = store_rendered_focus(positions, scale, domain_shape,
                            crop=depth_crop, transparent=transparent, should_cancel=should_cancel)
                    except (OSError, MemoryError):
                        logger.warning('could not retain rendered focus positions', exc_info=True)
                        return
                    if depth is not None:
                        index, valid_rect = depth
                        index.flags.writeable = False
                        self.rendered_depth = {
                            'index': index, 'valid_rect': valid_rect, 'frame_count': len(images),
                            'reverse_order': fusion.descriptor.sort_frames and fusion.sort_mode == 'desc',
                            'parameters': dict(self.fusion_parameters),
                        }

                callbacks['focus_callback'] = capture
            if self.fusion_masks:
                from core.fusion_masks import mask_regions

                with profile.stage('fusion_mask_projection'):
                    callbacks['mask_regions'] = mask_regions(geometry, self.fusion_masks, should_cancel)
            if (self.live_preview_sink is not None and not self.preview and not self.fusion_masks
                    and spec.supports_live_preview):
                from core.fusion_live_preview import LiveFusionPreview
                callbacks['live_preview'] = LiveFusionPreview(self.live_preview_sink)
            fusion_started = time.monotonic()
            warp_before_fusion = align_timer.elapsed
            with profile.stage('fusion', resources=True), profile.stage('fuse'):
                result = fusion.fuse(images, thread_count=self.thread_count,
                    should_cancel=should_cancel, progress_callback=progress_callback,
                    cpu_fallback_callback=self.cpu_fallback_signal.emit, **callbacks)
        preparation_wall = fusion_started - started
        preparation_warp = min(warp_before_fusion, preparation_wall)
        self._fusion_preparation_time = preparation_wall - preparation_warp
        raw_fusion_time = time.monotonic() - fusion_started
        fusion_warp = min(max(0.0, align_timer.elapsed - warp_before_fusion), raw_fusion_time)
        self._deferred_alignment_time = preparation_warp + fusion_warp
        fusion_time = raw_fusion_time - fusion_warp
        if should_cancel is not None and should_cancel():
            raise RegistrationCancelled()
        self.stage_signal.emit('finalize')
        self.prepared_cache = fusion.prepared_cache
        if self.registration_details is not None and fusion.ecc_warp_device:
            details = self.registration_details
            if self.alignment_computed:
                devices = fusion.registration_warp_devices
                dispatch = tuple(replace(stage, warp=devices[stage.method])
                                 if stage.method in devices else stage
                                 for stage in details.dispatch)
                self.registration_details = replace(details, dispatch=dispatch)
            elif details.reuse in ('session', 'disk_plan'):
                self.registration_details = replace(details, applied_warp=fusion.ecc_warp_device)
        if self.sharpen_output and result is not None:
            from utils.output_sharpen import sharpen_output
            with profile.stage('sharpen'):
                result = sharpen_output(result, should_cancel, strength=self.sharpen_strength,
                                        thread_count=self.thread_count)
        device = fusion.get_info()['device'] if spec.neural or spec.opencl else 'CPU'
        with profile.stage('finalize_output'):
            quantized = quantize_fuse_output(result, is_16bit)
            if transparent is not None:
                result = store_frame(restore_transparent_canvas(quantized, transparent))
            elif self.sharpen_output and self.sharpen_strength and quantized is result and result is not None and not is_mapped_frame(result):
                result = store_frame(result)
            else:
                result = quantized
        details = fusion.fusion_details
        if details is not None:
            options = details.options + (
                ('sharpen_output', self.sharpen_output),
                ('sensor_denoise', self.sensor_denoise),
                ('defect_mask', bool(self.defect_mask_path)),
                ('auto_defect_repair', self.auto_defect_repair),
            )
            if self.fusion_masks:
                options += (('fusion_mask_frames', len(self.fusion_masks)),)
            if self.sharpen_output:
                options += (('sharpen_strength', self.sharpen_strength),)
            self._pending_fusion_details = replace(details, options=options)
        return result, device, fusion_time

    def _apply_roi_pasting(self, fusion_result, base_image, roi_rect_int):
        """将融合结果粘贴回基准图像"""
        rx, ry, rw, rh = roi_rect_int

        # 确保融合结果尺寸匹配（分块融合时可能尺寸不完全一致）
        fr_h, fr_w = fusion_result.shape[:2]
        copy_h = min(fr_h, rh)
        copy_w = min(fr_w, rw)

        if base_image.ndim == 3 and fusion_result.ndim == 3:
            base_image[ry:ry+copy_h, rx:rx+copy_w, :] = fusion_result[:copy_h, :copy_w, :]
        elif base_image.ndim == 2 and fusion_result.ndim == 2:
            base_image[ry:ry+copy_h, rx:rx+copy_w] = fusion_result[:copy_h, :copy_w]
        elif base_image.ndim == 3 and fusion_result.ndim == 2:
            for c in range(3):
                base_image[ry:ry+copy_h, rx:rx+copy_w, c] = fusion_result[:copy_h, :copy_w]

        return base_image


class BatchImportWorker(QThread):
    """Decode folders for the batch dialog without touching the GUI thread.

    The dialog used to call ImageStackLoader synchronously to build thumbnails
    and split previews; with bounded parallel decoding and the heavy-job lease
    that would freeze the window (or block behind a running render). This
    worker returns plain NumPy data only — QPixmap/QIcon creation stays in the
    dialog's slot.
    """

    folder_loaded = pyqtSignal(str, object)   # folder path, first image or None
    folders_loaded = pyqtSignal(object)       # [(folder, first image or None)]
    stack_loaded = pyqtSignal(str, object, str)  # folder, entries, message

    def __init__(self, mode: str, folder_paths=None, folder_path=None,
                 scale_factor: float = 1.0, sort_by: str = 'filename',
                 thread_count: int = 0, resource_preference: str = "balanced",
                 parent=None, exclude_paths=()):
        super().__init__(parent)
        configure_native_worker_stack(self)
        self.mode = mode
        self.folder_paths = list(folder_paths or [])
        self.folder_path = folder_path
        self.scale_factor = scale_factor
        self.sort_by = sort_by
        self.thread_count = thread_count
        self.resource_preference = resource_preference
        self.exclude_paths = tuple(path for path in exclude_paths if path)
        self.is_cancelled = False
        self._load_failure_details = {}

    def cancel(self):
        self.is_cancelled = True

    def _loader(self):
        from core.image_loader import ImageStackLoader
        loader = ImageStackLoader()
        loader.should_cancel = lambda: self.is_cancelled
        return loader

    def run(self):
        self._load_failure_details = {}
        with log_operation("batch_import", mode=self.mode, folder=self.folder_path,
                           scale_factor=self.scale_factor, sort_by=self.sort_by,
                           folder_count=len(self.folder_paths), thread_count=self.thread_count,
                           resource_preference=self.resource_preference) as operation:
            try:
                with heavy_job(lambda: self.is_cancelled):
                    if self.mode == 'stack':
                        ok, error = self._load_stack(), None
                    else:
                        ok, error = self._load_thumbnails()
                if self.is_cancelled:
                    operation.cancel()
                elif ok is False:
                    operation.fail(error, **self._load_failure_details)
            except RegistrationCancelled:
                operation.cancel()
            except Exception as exc:  # noqa: BLE001 - surfaced by the dialog
                operation.fail()
                if self.mode == 'stack':
                    self.stack_loaded.emit(self.folder_path or "", [], str(exc))
                else:
                    self.folders_loaded.emit([])

    def _decode_bounded_thumbnail(self, path: str):
        """Extract a bounded preview (reusing embedded RAW/TIFF previews when present)."""
        from core.image_loader import decode_image
        from core.source_frames import ensure_preview, scan_source

        cancelled = lambda: self.is_cancelled
        first = None
        full_edge = None
        error = None
        try:
            frames = scan_source(path, page_index=0, should_cancel=cancelled)
            if frames:
                frame = frames[0]
                full_edge = max(frame.shape[:2])
                if getattr(frame, 'preview_is_available', True):
                    first = ensure_preview(frame, should_cancel=cancelled)
        except InterruptedError:
            return None, None
        except Exception as exc:
            error = exc
        if first is None and not self.is_cancelled:
            from PIL import Image
            try:
                with Image.open(path) as header:
                    width, height = header.size
                require_memory(width * height * 16 + os.path.getsize(path))
            except (OSError, ValueError):
                # Match the existing serial loader for formats whose
                # dimensions cannot be inspected without decoding (RAW,
                # for example). Only one source is decoded at a time.
                pass
            try:
                first = decode_image(path)
            except Exception as exc:
                logger.warning('batch thumbnail decode failed: %s', path, exc_info=True)
                return None, exc
        if first is None:
            return None, error
        height, width = first.shape[:2]
        full_edge = full_edge or max(height, width)
        factor = self.scale_factor if 0 < self.scale_factor < 1.0 else 1.0
        edge = min(60, max(1, round(full_edge * factor)))
        ratio = min(1.0, edge / max(height, width))
        if ratio < 1.0:
            first = cv2.resize(
                first, (max(1, round(width * ratio)), max(1, round(height * ratio))),
                interpolation=cv2.INTER_AREA)
        return first, None

    def _load_thumbnails(self):
        from contextlib import ExitStack
        from core.video_import import VideoDecodeSession, extract_video_thumbnail, is_video_file
        from utils.sorting import natural_sort_key
        loader = self._loader()
        excluded = PathIdentitySet(self.exclude_paths)
        results = []
        failed_count = 0
        failure = None
        video_session = None
        with ExitStack() as stack:
            def get_video_session():
                nonlocal video_session
                if video_session is None:
                    video_session = stack.enter_context(VideoDecodeSession())
                return video_session

            for folder in self.folder_paths:
                if self.is_cancelled:
                    break
                source = 'folder'
                error = None
                try:
                    if os.path.isfile(folder) and is_video_file(folder):
                        source = 'video'
                        first = extract_video_thumbnail(
                            folder, self.scale_factor, lambda: self.is_cancelled,
                            session=get_video_session(), max_edge=60,
                        )
                    else:
                        files = loader.folder_image_files(folder, excluded)
                        files.sort(key=lambda item: natural_sort_key(item[0]))
                        first = None
                        for _, path in files:
                            if self.is_cancelled:
                                break
                            first, decode_error = self._decode_bounded_thumbnail(path)
                            if first is not None:
                                break
                            if error is None:
                                error = decode_error
                except Exception as exc:
                    logger.warning('batch folder thumbnail failed: %s', folder, exc_info=True)
                    first, error = None, exc
                if first is None:
                    if failed_count == 0 or (failure is None and error is not None):
                        failure = error
                        self._load_failure_details = {'load_outcome': 'preview_failed', 'source': source}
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
            self.folder_path, sort_by=self.sort_by,
            scale_factor=self.scale_factor,
            thread_count=self.thread_count,
            resource_preference=self.resource_preference, exclude_paths=self.exclude_paths)
        logger.info("batch import decoded frame_count=%s first_shape=%s first_dtype=%s",
                    len(entries), entries[0][1].shape if entries else None,
                    str(entries[0][1].dtype) if entries else None)
        if self.is_cancelled:
            return
        if not ok or loader.failed_count:
            outcome = _stack_load_failure_outcome(loader, ok, message, image_load=True)
            details = {'load_outcome': outcome, 'source': 'folder'}
            if isinstance(loader.failed_count, int) and loader.failed_count > 0:
                details['failed_count'] = loader.failed_count
            self._load_failure_details = details
            logger.warning("batch stack import failed (%s): %s", outcome, message)
            self.stack_loaded.emit(self.folder_path or "", [],
                                   message or "load failed")
            return False
        self.stack_loaded.emit(self.folder_path or "", entries, "")
        return True


class AdaptiveSplitWorker(QThread):
    """Analyze a single folder's frames off the GUI thread to detect stack boundaries."""

    progress = pyqtSignal(int, int)            # done, total
    split_ready = pyqtSignal(object, object)   # stacks, descriptors
    failed = pyqtSignal(str)

    def __init__(self, entries, *, descriptors=None, thread_count: int = 0, parent=None):
        super().__init__(parent)
        configure_native_worker_stack(self)
        self.entries = list(entries or [])
        self.descriptors = descriptors
        self.thread_count = thread_count
        self.is_cancelled = False

    def cancel(self):
        self.is_cancelled = True

    def run(self):
        from core.adaptive_split import split_entries_adaptive

        with log_operation("batch_adaptive_split", frame_count=len(self.entries),
                           thread_count=self.thread_count) as operation:
            try:
                stacks, descriptors, _similarities = split_entries_adaptive(
                    self.entries,
                    descriptors=self.descriptors,
                    thread_count=self.thread_count,
                    should_cancel=lambda: self.is_cancelled,
                    progress_callback=self._emit_progress,
                )
                if self.is_cancelled:
                    operation.cancel()
                    return
                self.split_ready.emit(stacks, descriptors)
            except InterruptedError:
                operation.cancel()
            except Exception as exc:  # noqa: BLE001 - surfaced by dialog
                operation.fail()
                if not self.is_cancelled:
                    self.failed.emit(str(exc))

    def _emit_progress(self, done: int, total: int) -> None:
        if not self.is_cancelled:
            self.progress.emit(done, total)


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


class BatchWorker(QThread):
    """批处理工作线程"""

    progress_updated = pyqtSignal(int, int, str)  # 当前进度, 总数, 消息
    finished = pyqtSignal(dict)  # 处理结果
    error = pyqtSignal(str)  # 错误信息

    def __init__(self, folder_paths, output_type, output_path, processing_settings, reg_downscale_width=None,
                 tile_enabled=None, tile_block_size=None, tile_overlap=None, tile_threshold=None, thread_count: int = 4,
                 ai_batch_size: int = 2,
                 import_mode="multiple_folders", split_method=None, split_param=None,
                 single_folder_images_with_times=None, use_gpu: bool = True,
                 exposure_match: bool = False, resource_preference="balanced",
                 runtime_settings=None, registration_parameters=None, *,
                 retry_tasks=None, previous_artifacts=()):
        super().__init__()
        configure_native_worker_stack(self)
        self.resource_preference = resource_preference
        self.folder_paths = list(folder_paths)
        self._retry_tasks = retry_tasks
        if retry_tasks is not None and import_mode == 'multiple_folders':
            self.folder_paths = [task.data for task in retry_tasks]
        self.output_type = output_type
        self.output_path = output_path
        settings = processing_settings or {}
        self.processing_settings = deepcopy({key: value for key, value in settings.items()
                                             if key != 'frozen_stacks'})
        self._frozen_stacks = ([list(stack) for stack in (settings['frozen_stacks'] or ())]
                               if 'frozen_stacks' in settings else None)
        self._excluded_frame_paths = PathIdentitySet((
            self.processing_settings.get('flat_field_path', ''),
            self.processing_settings.get('defect_mask_path', ''),
        ))
        for path in previous_artifacts:
            self._excluded_frame_paths.add(path)
        self._strip_exif = bool(self.processing_settings.get('strip_exif', False))
        self.written_paths = []
        self.aligned_stacks = []
        self.task_results = []
        self._task_artifacts = []
        self._task_failures = []
        self._source_icc_profile = b""
        self._linear_dng_metadata = None
        self.is_cancelled = False
        self.import_mode = import_mode
        self.split_method = split_method
        self.split_param = split_param
        self.single_folder_images_with_times = single_folder_images_with_times or []
        # The fusion registry determines which methods can use the GPU preference.
        self.use_gpu = bool(use_gpu)
        self.runtime_settings = dict(self.processing_settings.get('runtime_settings') or {})
        self.runtime_settings.update(runtime_settings or {})
        self.registration_parameters = desktop_registration_parameters(
            self.processing_settings.get('alignment', self.processing_settings.get('reg_methods', ())),
            registration_parameters if registration_parameters is not None
            else self.processing_settings.get('registration_parameters'))
        self.exposure_match = bool(self.runtime_settings.get('exposure_match', exposure_match))
        self.exposure_reference_index = self.runtime_settings.get('exposure_reference_index')
        self.exposure_match_rgb = bool(self.runtime_settings.get('exposure_match_rgb', False))
        self.sharpen_strength = validate_sharpen_strength(
            self.runtime_settings.get('sharpen_strength', DEFAULT_SHARPEN_STRENGTH))

        from core.image_loader import ImageStackLoader
        self.image_loader = ImageStackLoader()
        self.image_loader.should_cancel = lambda: self.is_cancelled
        from core.registration import ImageRegistration
        self.reg_downscale_width = reg_downscale_width
        self.tile_enabled = tile_enabled
        self.tile_block_size = tile_block_size
        self.tile_overlap = tile_overlap
        self.tile_threshold = tile_threshold
        self.ai_batch_size = max(1, int(ai_batch_size)) if ai_batch_size else 2
        try:
            self.thread_count = max(0, int(thread_count))
        except (TypeError, ValueError):
            self.thread_count = 0

    def _registration_width(self, images) -> int | None:
        """Registration downscale width for this stack.

        The batch dialog exposes a *ratio* of the stack's own width, so a
        4000 px folder and a 900 px folder are both scaled sensibly; 100%
        keeps whatever the main window is configured with.
        """
        ratio = self.processing_settings.get('reg_scale_percent', 100)
        if ratio is None or int(ratio) >= 100:
            return self.reg_downscale_width
        try:
            widest = max(int(img.shape[1]) for img in images)
        except Exception:
            return self.reg_downscale_width
        return max(64, int(round(widest * int(ratio) / 100.0)))

    def _frame_exif(self, path, cached=None):
        """Use the frame snapshot, even if the page had no exportable tags."""
        if self._strip_exif:
            return b''
        if cached is not None:
            return cached
        from core.image_loader import _read_exif_bytes
        return _read_exif_bytes(path) if path else b''

    def _save_image(self, path: str, image, extension: str, scale_cfg=None,
                    watermark_cfg=None, exif=b'', ome_metadata=None, icc_profile=None) -> bool:
        """Commit a file and record only real, successful artifacts."""
        if self.is_cancelled:
            raise RegistrationCancelled()
        params = []
        if extension.lower().lstrip('.') in ('jpg', 'jpeg', 'jpe', 'jfif'):
            quality = int(self.processing_settings.get('jpg_quality', 100))
            params = [cv2.IMWRITE_JPEG_QUALITY, max(0, min(100, quality))]
        from utils.export_paths import publish_unique
        with log_operation("batch_image_write", path=path, extension=extension,
                           parameters=params, shape=image.shape, dtype=str(image.dtype)) as operation:
            try:
                from utils.image_utils import imwrite_auto
                image = resolve_frame(image)
                if self.is_cancelled:
                    raise RegistrationCancelled()
                if scale_cfg:
                    from utils import scalebar
                    image = scalebar.burn(image, scale_cfg, strict=True)
                if watermark_cfg:
                    from utils import watermark
                    try:
                        image = watermark.burn(
                            image, watermark_cfg,
                            should_cancel=lambda: self.is_cancelled)
                    except watermark.WatermarkCancelled as exc:
                        raise RegistrationCancelled() from exc
                is_dng = extension.lower().lstrip('.') == 'dng'
                profile = b'' if is_dng else (self._source_icc_profile if icc_profile is None else icc_profile)
                linear_meta = self._linear_dng_metadata if is_dng else None
                linear_px = getattr(self.image_loader, 'px_size_um', None) if is_dng else None

                def write_image(staging):
                    return imwrite_auto(
                        staging, image, params, exif=exif,
                        icc_profile=profile,
                        linear_dng_metadata=linear_meta,
                        linear_dng_px_size_um=linear_px, strip_exif=self._strip_exif)

                should_cancel = lambda: self.is_cancelled
                if ome_metadata is None:
                    path = publish_unique(path, write_image, should_cancel=should_cancel)
                elif extension.lower().lstrip('.') in ('tif', 'tiff'):
                    from core.ome_tiff import write_ome_image
                    path = publish_unique(
                        path, lambda staging: write_ome_image(
                            staging, image, ome_metadata, profile),
                        should_cancel=should_cancel)
                else:
                    from core.ome_tiff import publish_ome_image_with_sidecar
                    path, sidecar = publish_ome_image_with_sidecar(
                        path, write_image, ome_metadata, should_cancel)
                    self._task_artifacts.append(sidecar)
            except RegistrationCancelled:
                operation.cancel()
                raise
            except InterruptedError as exc:
                operation.cancel()
                raise RegistrationCancelled() from exc
            except Exception as exc:
                operation.fail()
                self._task_failures.append({'path': path,
                                            'error': _image_write_failure_text(exc)})
                return False
            self._task_artifacts.append(path)
            self._excluded_frame_paths.add(path)
            return True

    def run(self):
        """Run all input modes with identical terminal-state accounting."""
        from contextlib import ExitStack
        from core.video_import import VideoDecodeSession, is_video_file

        ome = self.import_mode == 'ome_tiff'
        ome_reader_path = None
        listing_errors = {}
        video_session = None
        missing_groups = {}

        def _task_name_for(path):
            if os.path.isfile(path) and is_video_file(path):
                return os.path.splitext(os.path.basename(path))[0]
            return os.path.basename(os.path.normpath(path))

        with log_operation("batch", method=self.processing_settings.get('fusion_method'),
                           parameters=self.processing_settings.get('fusion_params'),
                           registration=self.processing_settings.get('alignment', self.processing_settings.get('reg_methods', ())),
                           registration_parameters=self.registration_parameters,
                           output_type=self.output_type, output_path=self.output_path,
                           runtime_settings=self.runtime_settings,
                           folder_count=len(self.folder_paths), import_mode=self.import_mode,
                           split_method=self.split_method, split_param=self.split_param,
                           thread_count=self.thread_count, resource_preference=self.resource_preference,
                           use_gpu=self.use_gpu, reg_downscale_width=self.reg_downscale_width,
                           tile_enabled=self.tile_enabled, tile_block_size=self.tile_block_size,
                           tile_overlap=self.tile_overlap, tile_threshold=self.tile_threshold,
                           ai_batch_size=self.ai_batch_size, exposure_match=self.exposure_match) as operation, \
                ExitStack() as ome_readers, ExitStack() as video_stack:
            def get_video_session():
                nonlocal video_session
                if video_session is None:
                    video_session = video_stack.enter_context(VideoDecodeSession())
                return video_session

            try:
                if self.processing_settings.get('group_size', 0) and self.import_mode != 'multiple_folders':
                    raise ValueError('Grouped fusion supports multiple folder mode only; split mode preloads frames')
                split = self.import_mode == 'single_folder'
                if ome:
                    from core.ome_tiff import inspect_ome_tiff, OmeGroup
                    from tifffile import TiffFile
                    retry_by_source = None
                    if self._retry_tasks is not None:
                        retry_by_source = {}
                        for retry in self._retry_tasks:
                            groups = retry_by_source.setdefault(retry.paths[0], [])
                            if isinstance(retry.data, OmeGroup):
                                groups.append(retry.data)
                    from locales import trans
                    output_format = self.processing_settings.get('format', 'png').lstrip('.').lower()
                    if output_format not in ('png', 'jpg', 'jpeg', 'bmp', 'tif', 'tiff'):
                        raise ValueError(trans.t('batch_ome_format_error'))
                    tasks = []
                    for path in self.folder_paths if retry_by_source is None else retry_by_source:
                        requested = retry_by_source[path] if retry_by_source is not None else ()
                        try:
                            series = inspect_ome_tiff(path, lambda: self.is_cancelled)
                            groups = (group for item in series for group in item.groups())
                            if requested:
                                selected = {group.name for group in requested}
                                by_name = {group.name: group for group in groups if group.name in selected}
                                for group in requested:
                                    refreshed = by_name.get(group.name)
                                    if refreshed is None:
                                        missing_groups[path, group.name] = KeyError(group.name)
                                    tasks.append((group.name, refreshed or group))
                            else:
                                tasks.extend((group.name, group) for group in groups)
                        except RegistrationCancelled:
                            break
                        except Exception as exc:
                            listing_errors[path] = exc
                            if requested:
                                tasks.extend((group.name, group) for group in requested)
                            else:
                                tasks.append((os.path.basename(path), path))
                elif self._retry_tasks is not None:
                    tasks = [(task.name, task.data) for task in self._retry_tasks]
                    if split:
                        source = self._retry_tasks[0].split_source
                elif split:
                    stacks = self._split_images_for_processing()
                    source = os.path.dirname(stacks[0][0][0]) if stacks and stacks[0] else ''
                    tasks = [(f'{os.path.basename(source)}_{i + 1:03d}', stack)
                             for i, stack in enumerate(stacks)]
                else:
                    tasks = [(_task_name_for(path), path) for path in self.folder_paths]
                if not ome and not (split and self._retry_tasks is not None):
                    self._refuse_earlier_result_as_input(stacks if split else None, listing_errors)
                total = len(tasks)
                retry_tasks = []
                for index, (name, data) in enumerate(tasks):
                    task = {'name': name, 'status': 'not_started', 'artifacts': [], 'failures': []}
                    self.task_results.append(task)
                    if self.is_cancelled:
                        continue
                    self._task_artifacts = task['artifacts']
                    self._task_failures = task['failures']
                    self._linear_dng_metadata = None
                    self._task_progress = (index, total)
                    self.progress_updated.emit(index, total, trans_batch_progress(index + 1, total, name))
                    group = data if ome and isinstance(data, OmeGroup) else None
                    source_path = group.series.source if group else (source if split else data)
                    with log_operation("batch_folder", task_name=name, folder=source_path,
                                       index=index, total=total) as folder_operation:
                        try:
                            if not split and source_path in listing_errors:
                                raise listing_errors[source_path]
                            if group is not None and (source_path, name) in missing_groups:
                                raise missing_groups[source_path, name]
                            with heavy_job(lambda: self.is_cancelled), scratch_directory(separate=True):
                                if split:
                                    output_format = self.processing_settings.get('format', 'png').lstrip('.').lower()
                                    if output_format == 'dng':
                                        # load_linear_raw_stack scans camera metadata, EXIF, and px_size_um directly.
                                        self._source_icc_profile = b''
                                    else:
                                        from core.image_loader import common_icc_profile, _consistent_px_size_um
                                        from utils.scalebar import detect_px_size_um
                                        paths = list(dict.fromkeys(item[0] for item in data))
                                        self._source_icc_profile = common_icc_profile(paths)
                                        self.image_loader.px_size_um = _consistent_px_size_um(
                                            [detect_px_size_um(path) for path in paths])
                                    self._process_single_stack(data, self._get_output_path_for_single_folder(source), name, index)
                                elif group is not None:
                                    if source_path != ome_reader_path:
                                        ome_readers.close()
                                        ome_reader_path = None
                                        ome_reader = ome_readers.enter_context(TiffFile(source_path))
                                        ome_reader_path = source_path
                                    self._process_ome_group(ome_reader, group, name, index)
                                elif os.path.isfile(data) and is_video_file(data):
                                    self.process_single_video(data, video_session=get_video_session())
                                else:
                                    self.process_single_folder(data)
                                if self.is_cancelled:
                                    raise RegistrationCancelled()
                            task['status'] = 'success'
                        except RegistrationCancelled:
                            folder_operation.cancel()
                            self.is_cancelled = True
                            task['status'] = 'cancelled'
                        except Exception as exc:
                            folder_operation.fail()
                            task['status'] = 'partial' if task['artifacts'] else 'failed'
                            task['error'] = str(exc)
                            if isinstance(exc, RejectedAlignmentFrame) and exc.source_name:
                                task['error'] += f'\n{exc.source_name}'
                            if split:
                                if data and all(item[0] for item in data):
                                    paths = tuple(dict.fromkeys(item[0] for item in data))
                                    retry_tasks.append(_BatchRetryTask(name, data, paths, split_source=source))
                            else:
                                directory = not ome and (
                                    not is_video_file(source_path) or os.path.isdir(source_path)
                                )
                                retry_tasks.append(_BatchRetryTask(name, data, (source_path,), directory))
                    self.progress_updated.emit(index + 1, total, trans_batch_progress(index + 1, total, name))
                counts = _count_task_states(self.task_results, total)
                if counts['failed'] or counts['partial']:
                    operation.fail()
                if self.is_cancelled:
                    operation.cancel()
                self.finished.emit({
                    'success': counts['success'], 'total': total,
                    'failed': [f"{task['name']}: {task['error']}" for task in self.task_results if 'error' in task],
                    'cancelled': self.is_cancelled, 'outputs': list(self.written_paths),
                    'aligned_stacks': [item for item in self.aligned_stacks if item['files']],
                    'watermark_outputs': bool(self._stack_watermark('output')),
                    'retry_tasks': retry_tasks if not self.is_cancelled else [],
                    'tasks': list(self.task_results), 'counts': counts})
            except Exception as exc:
                operation.fail()
                self.error.emit(str(exc))

    def _process_ome_group(self, tif, group, name, index):
        from core.ome_tiff import load_ome_group

        scale = float(self.processing_settings.get('load_scale_factor', 1.0))
        entries, self._source_icc_profile, x_scale, y_scale, transposed = load_ome_group(
            tif, group, scale, lambda: self.is_cancelled)
        physical_x = group.series.physical_sizes.get('Y' if transposed else 'X')
        micrometres = physical_x.as_micrometres() if physical_x else None
        # The shared scale-bar configuration divides the detected spacing by
        # the requested scale. Account for rounding to the actual output size.
        self.image_loader.px_size_um = micrometres * scale / x_scale if micrometres else None
        output_dir = self._get_output_path_for_single_folder(os.path.dirname(group.series.source))
        self._process_single_stack(entries, output_dir, name, index, ome_group=group,
                                   ome_transform=(x_scale, y_scale, transposed))

    def _refuse_earlier_result_as_input(self, stacks, listing_errors):
        """Stop before any work when a planned result is already an input frame.

        An earlier run's result in a source folder would otherwise be fused
        into the new one as an extra frame.
        """
        method = self.processing_settings.get('fusion_method')
        if not method or method == 'none':
            return
        from utils.export_paths import batch_result_among_inputs
        existing = batch_result_among_inputs(
            () if stacks is not None else self.folder_paths,
            [[item[0] for item in stack] for stack in stacks] if stacks is not None else None,
            self.output_type, self.output_path, self.processing_settings.get('format', 'png'),
            exclude_paths=self._excluded_frame_paths,
            prefix=self.processing_settings.get('output_name_prefix') or '',
            template=self.processing_settings.get('output_filename_template') or '',
            listing_errors=listing_errors)
        if existing:
            from locales import trans
            raise ValueError(trans.t('batch_result_is_input').format(path=existing))

    def _is_correction_reference(self, path) -> bool:
        from utils.path_identity import same_path
        references = (self.processing_settings.get('flat_field_path', ''),
                      self.processing_settings.get('defect_mask_path', ''))
        return any(same_path(path, reference) for reference in references if reference)

    def _resolve_tile_kwargs(self, method: str) -> dict:
        runtime = self.runtime_settings
        tile_kwargs = {
            'tile_enabled': self.tile_enabled if self.tile_enabled is not None else True,
            'tile_block_size': self.tile_block_size if self.tile_block_size is not None else TILE_BLOCK_SIZE,
            'tile_overlap': self.tile_overlap if self.tile_overlap is not None else TILE_OVERLAP,
            'tile_threshold': self.tile_threshold if self.tile_threshold is not None else TILE_THRESHOLD,
            'ai_batch_size': self.ai_batch_size,
        }
        for key in tile_kwargs:
            if runtime.get(key) is not None:
                tile_kwargs[key] = runtime[key]
        spec = None
        if method and method != 'none':
            try:
                spec = get_fusion(method)
            except ValueError:
                spec = None
        if spec is not None and not spec.manual_tiling_supported:
            tile_kwargs['tile_enabled'] = False
        return tile_kwargs

    def _split_images_for_processing(self):
        """分割单文件夹中的图像"""
        def keep(item):
            return not self._is_correction_reference(item[0])
        if self._frozen_stacks is not None:
            if not self._frozen_stacks or any(not stack for stack in self._frozen_stacks):
                raise ValueError('Frozen batch plan contains no frames')
            if any(not keep(item) for stack in self._frozen_stacks for item in stack):
                raise ValueError('Frozen batch plan contains a correction reference')
            return self._frozen_stacks
        entries = [item for item in self.single_folder_images_with_times if keep(item)]
        if not entries:
            return [[]] if self.single_folder_images_with_times else []
        if self.split_method == "adaptive":
            return self.image_loader.split_adaptive(entries, thread_count=self.thread_count)
        elif self.split_method == "count":
            return self.image_loader.split_by_count(entries, self.split_param or 5)
        elif self.split_method == "time_threshold":
            return self.image_loader.split_by_time_threshold(entries, self.split_param or 5.0)
        elif self.split_method == "exposure":
            from core.exposure_split import split_by_exposure
            return split_by_exposure(entries, ev_step=float(self.split_param or (1.0 / 3.0)))
        return [entries]

    def _stack_scale_cfg(self, target='output') -> Optional[dict]:
        from utils import scalebar

        cfg = dict(self.processing_settings.get('scale_bar') or {})
        if not cfg:
            return None
        scope = cfg.pop('target', 'all')
        if not scalebar.applies_to(scope, target):
            return None
        manual = float(cfg.pop('manual_px_um', 0) or 0)
        detected = getattr(self.image_loader, 'px_size_um', None)
        scale = float(self.processing_settings.get('load_scale_factor', 1.0))
        px_um = manual / scale if manual > 0 else (detected / scale if detected else None)
        if not px_um:
            return None
        cfg['px_um'] = px_um
        return cfg

    def _stack_watermark(self, target='output') -> Optional[dict]:
        """Frozen watermark for this batch task, scoped to one artifact kind."""
        from utils import watermark
        raw = self.processing_settings.get('watermark')
        if not isinstance(raw, dict):
            return None
        if any(item in raw for item in watermark.TARGETS):
            cfg = watermark.safe_config(raw.get(target))
            return cfg.to_dict() if cfg is not None else None
        # Older callers stored one shared style plus a scope list.
        targets = raw.get('targets') or ()
        if target not in targets:
            return None
        mapping = {key: raw.get(key, default)
                   for key, (_attr, default) in watermark.ATTRS.items()}
        cfg = watermark.safe_config(mapping)
        return cfg.to_dict() if cfg is not None else None

    def _process_single_stack(self, stack_images_with_times, output_dir,
                              stack_name, stack_index, *, ome_group=None, ome_transform=None):
        """Process one stack produced by splitting a folder.
    
        Alignment, optional fusion and the exports are separate steps: the
        align-only mode used to be nested inside the fusion branch, so it
        wrote no files at all while still being counted as a success.
        """
        stack_images_with_times = [item for item in stack_images_with_times
                                   if not self._is_correction_reference(item[0])]
        output_format = self.processing_settings.get('format', 'png').lstrip('.').lower()
        needs_linear_reload = (output_format == 'dng' and self._linear_dng_metadata is None)
        images = ([] if needs_linear_reload else [item[1] for item in stack_images_with_times])
        with log_operation("batch_stack", stack_name=stack_name, stack_index=stack_index,
                           method=self.processing_settings.get('fusion_method'),
                           parameters=self.processing_settings.get('fusion_params'),
                           registration=self.processing_settings.get('alignment', self.processing_settings.get('reg_methods', ())),
                           registration_parameters=self.registration_parameters,
                           **(frame_details(images) if not needs_linear_reload else {"frame_count": len(stack_images_with_times)})) as operation:
            try:
                original_paths = [item[0] for item in stack_images_with_times]
                export_names = [item[3] if len(item) > 3 else item[0] for item in stack_images_with_times]
                frame_exifs = [item[4] if len(item) > 4 else None for item in stack_images_with_times]
                frame_profiles = [item[5] if len(item) > 5 else None for item in stack_images_with_times]
                result_profile = self._source_icc_profile
                if self.is_cancelled:
                    raise RegistrationCancelled()
                if not stack_images_with_times:
                    raise ValueError('No frames to process')
                method = self.processing_settings.get('fusion_method')
                single_ome_plane = ome_group is not None and len(stack_images_with_times) == 1
                if method and method != 'none' and len(stack_images_with_times) < 2 and not single_ome_plane:
                    raise ValueError('Fusion requires at least two frames')
                if needs_linear_reload:
                    if not original_paths or any(not p for p in original_paths):
                        raise ValueError('Linear DNG export requires matching camera RAW source files')
                    self.image_loader.should_cancel = lambda: self.is_cancelled
                    scale = float(self.processing_settings.get('load_scale_factor', 1.0))
                    ok, msg, linear_images, linear_names = self.image_loader.load_linear_raw_stack(
                        original_paths, scale_factor=scale,
                        thread_count=self.thread_count,
                        resource_preference=getattr(self, 'resource_preference', 'balanced'))
                    if self.is_cancelled:
                        raise RegistrationCancelled()
                    if not ok or not linear_images or getattr(self.image_loader, 'linear_dng_metadata', None) is None:
                        raise ValueError(msg or 'Linear DNG export requires matching camera RAW frames')
                    images = linear_images
                    if linear_names and len(linear_names) == len(export_names):
                        export_names = linear_names
                    loader_exifs = tuple(getattr(self.image_loader, 'source_exifs', ()) or ())
                    if len(loader_exifs) == len(images):
                        frame_exifs = [ex if ex is not None else lex for ex, lex in zip(frame_exifs, loader_exifs)]
                    self._linear_dng_metadata = self.image_loader.linear_dng_metadata
                    self._source_icc_profile = b''
                    frame_profiles = [b''] * len(images)
                    result_profile = b''
        
                alignment = self.processing_settings.get('alignment', self.processing_settings.get('reg_methods', ()))
                steps = alignment_steps(alignment)
                if single_ome_plane:
                    steps = ()
                cleanup = any(self.processing_settings.get(key) for key in
                              ('defect_mask_path', 'sensor_denoise', 'flat_field_path'))
                lazy_fusion = ((not method or method == 'none' or get_fusion(method).streaming_sources)
                               and all(step in ('openfocus', 'homography', 'ecc') for step in steps))
                if lazy_fusion:
                    aligned_images = list(images)
                else:
                    staging = _processing_space(images) if cleanup else 0
                    preferred = _processing_space(images, len(steps)) if steps else 0
                    if method and method != 'none':
                        preferred += estimate_fusion_space(images, self.exposure_match)
                    aligned_images = materialize_frames(images, lambda: self.is_cancelled,
                                                        staging_bytes=staging,
                                                        preferred_staging_bytes=preferred)
                mask_path = self.processing_settings.get('defect_mask_path', '')
                denoise = bool(self.processing_settings.get('sensor_denoise', False))
                if mask_path and float(self.processing_settings.get('load_scale_factor', 1.0)) != 1.0:
                    raise ValueError('A sensor defect mask requires images loaded at 100% scale')
                if mask_path:
                    _validate_sensor_sources_for_gui(original_paths, lambda: self.is_cancelled)
                if mask_path or denoise:
                    from utils.sensor_cleanup import (load_sensor_defect_mask, cleanup_sensor_image,
                                                      require_sensor_cleanup_stack)
                    require_sensor_cleanup_stack(aligned_images, mask_path, denoise, disk_backed=True)
                    mask = (load_sensor_defect_mask(mask_path, cancel_callback=lambda: self.is_cancelled)
                            if mask_path else None)
                    def clean(frame):
                        return cleanup_sensor_image(frame, defect_mask_path=mask, sensor_denoise=denoise,
                                                    cancel_callback=lambda: self.is_cancelled)
                    if lazy_fusion:
                        from core.source_frames import process_frame
                        aligned_images = [process_frame(frame, clean, should_cancel=lambda: self.is_cancelled)
                                          for frame in aligned_images]
                    else:
                        _check_processing_space(aligned_images)
                        aligned_images = [store_frame(clean(frame)) for frame in aligned_images]
                reference = self.processing_settings.get('flat_field_path', '')
                if reference and any(image.ndim == 3 and image.shape[2] == 4 for image in images):
                    raise ValueError('Flat-field correction is not supported for transparent input')
                if reference:
                    from utils.dust_map import (load_flat_field_reference, compute_flat_field,
                                                apply_flat_field)
                    scale = float(self.processing_settings.get('load_scale_factor', 1.0))
                    white, _ = load_flat_field_reference(reference, scale=scale)
                    if self.is_cancelled:
                        raise RegistrationCancelled()
                    gain = compute_flat_field(white)
                    if not lazy_fusion:
                        _check_processing_space(aligned_images)
                    corrected = []
                    for frame in aligned_images:
                        if self.is_cancelled:
                            raise RegistrationCancelled()
                        if lazy_fusion:
                            from core.source_frames import process_frame
                            corrected.append(process_frame(frame, lambda pixels: apply_flat_field(pixels, gain),
                                                           should_cancel=lambda: self.is_cancelled))
                        else:
                            corrected.append(store_frame(apply_flat_field(frame, gain)))
                    aligned_images = corrected
                has_alpha = any(image.ndim == 3 and image.shape[2] == 4 for image in images)
                if has_alpha:
                    from locales import trans
                    if (steps or not method or method == 'none'
                            or self.processing_settings.get('format', 'png').lstrip('.').lower() != 'png'
                            or self.processing_settings.get('scale_bar')
                            or self.processing_settings.get('save_aligned', False)):
                        raise ValueError(trans.t('transparent_desktop_unsupported').format(path=''))
                if steps:
                    registration_width = self._registration_width(aligned_images)
                    registration = ImageRegistration(method=alignment,
                        parameters=self.registration_parameters,
                        downscale_width=registration_width,
                        brightness_reference='last' if self.exposure_match else 'first',
                        accelerate_ecc=self.use_gpu, defer_warps=lazy_fusion)
                    reverse_registration = _ordered_openfocus_registration(
                        alignment, method, self.runtime_settings.get('sort_mode', 'asc'))
                    registration_inputs = (list(reversed(aligned_images))
                                           if reverse_registration else aligned_images)
                    aligned_images = _registration_process(registration, registration_inputs,
                        reverse_registration, thread_count=self.thread_count,
                        resource_preference=self.resource_preference,
                        should_cancel=lambda: self.is_cancelled)
                    if reverse_registration:
                        aligned_images = list(reversed(aligned_images))
        
                output_format = self.processing_settings.get('format', 'png').lstrip('.').lower()
                fusion_method = self.processing_settings.get('fusion_method')
                if fusion_method == "none":
                    fusion_method = None
        
                result = None
                # The align-only mode exports these frames too; assigning the list
                # inside the fusion branch left it None and wrote no files at all.
                aligned_for_export = list(aligned_images)
                if fusion_method and single_ome_plane:
                    save_aligned = bool(self.processing_settings.get('save_aligned', False))
                    result = resolve_frame(aligned_images[0])
                    if self.runtime_settings.get('sharpen_output', False):
                        from utils.output_sharpen import sharpen_output
                        result = sharpen_output(result, lambda: self.is_cancelled,
                                                strength=self.sharpen_strength, thread_count=self.thread_count)
                elif fusion_method:
                    fusion_params = resolve_fusion_parameters(fusion_method,
                        self.processing_settings.get('fusion_params'))
                    runtime = self.runtime_settings
                    tile_kwargs = self._resolve_tile_kwargs(fusion_method)
        
                    from utils.image_utils import quantize_fuse_output
                    save_aligned = bool(self.processing_settings.get('save_aligned', False))
                    if not save_aligned:
                        aligned_for_export = None
                    from core.transparency import restore_transparent_canvas
                    color_frames, transparent = _crop_transparent_for_gui(
                        aligned_images, lambda: self.is_cancelled)
                    if any(frame.dtype == np.uint16 for frame in color_frames) and ome_group is None:
                        from core.fusion_color import plan_fusion_colors
                        from core.image_loader import _read_icc_profile

                        read_profiles = {}
                        for index, (path, source) in enumerate(zip(original_paths, images)):
                            if frame_profiles[index] is not None or not path:
                                continue
                            if self.is_cancelled:
                                raise RegistrationCancelled()
                            key = path, getattr(source, 'page', None)
                            if key not in read_profiles:
                                read_profiles[key] = _read_icc_profile(*key)
                            frame_profiles[index] = read_profiles[key]
                        color = plan_fusion_colors(color_frames, frame_profiles)
                        if color is not None:
                            color_frames = color.apply(color_frames)
                            result_profile = color.output_profile
        
                    fusion = MultiFocusFusion(
                        algorithm=fusion_method, fusion_parameters=fusion_params, use_gpu=self.use_gpu,
                        resource_preference=self.resource_preference,
                        base_frame=runtime.get('base_frame', 'none'),
                        sort_mode=runtime.get('sort_mode', 'asc'),
                        exposure_match=self.exposure_match,
                        exposure_reference_index=self.exposure_reference_index,
                        exposure_match_rgb=self.exposure_match_rgb,
                        **tile_kwargs)
                    log_effective_fusion(fusion, color_frames, origin='batch',
                        thread_count=self.thread_count, registration=steps,
                        registration_parameters=self.registration_parameters,
                        registration_downscale_width=registration_width if steps else None,
                        registration_brightness_reference='last' if self.exposure_match else 'first',
                        reverse_registration=(_ordered_openfocus_registration(alignment, method,
                            runtime.get('sort_mode', 'asc')) if steps else False),
                        sharpen_output=bool(runtime.get('sharpen_output', False)),
                        sharpen_strength=self.sharpen_strength,
                        sensor_denoise=denoise, defect_mask=bool(mask_path), flat_field=bool(reference),
                        load_scale_factor=float(self.processing_settings.get('load_scale_factor', 1.0)))
                    fusion_input, is_16bit = prepare_fusion_input(color_frames, lambda: self.is_cancelled)
                    if aligned_for_export is None:
                        del aligned_images
                    result = self._fuse_one_stack(fusion, fusion_method, fusion_input, fusion_params)
                    if runtime.get('sharpen_output', False) and result is not None:
                        from utils.output_sharpen import sharpen_output
                        result = sharpen_output(result, lambda: self.is_cancelled,
                                                strength=self.sharpen_strength, thread_count=self.thread_count)
                    result = quantize_fuse_output(result, is_16bit)
                    result = restore_transparent_canvas(result, transparent)
                else:
                    save_aligned = True
        
                stack_cfg = self._stack_scale_cfg()
                stack_wm = self._stack_watermark('output')
                saved = []
                if result is not None:
                    if ome_group is not None and ome_group.series.samples == 1 and result.ndim == 3:
                        from core.frame_storage import create_transient_frame
                        monochrome = create_transient_frame(result.shape[:2], result.dtype)
                        cv2.cvtColor(result, cv2.COLOR_BGR2GRAY, dst=monochrome)
                        result = monochrome
                    stem = self._format_batch_output_stem(
                        stack_name,
                        filenames=export_names,
                        folder_path=stack_name,
                        result=result,
                        frame_count=len(images),
                        fusion_method=fusion_method,
                        alignment=alignment,
                    )
                    output_path = os.path.join(output_dir, f'{stem}.{output_format}')
                    metadata = ({'ome_metadata': ome_group.metadata(*ome_transform)}
                                if ome_group is not None else {})
                    ok = self._save_image(output_path, result, output_format,
                                          scale_cfg=stack_cfg, watermark_cfg=stack_wm,
                                          exif=self._frame_exif(original_paths[0], frame_exifs[0]),
                                          icc_profile=result_profile,
                                          **metadata)
                    saved.append(ok)
                    if ok:
                        self.written_paths.append(self._task_artifacts[-1])
        
                if save_aligned and aligned_for_export is not None:
                    stack_cfg = self._stack_scale_cfg('registered')
                    stack_wm = self._stack_watermark('registered')
                    directory = create_stack_directory(output_dir, f'{stack_name}_aligned')
                    artifact = {'path': directory, 'name': stack_name, 'files': [],
                                'annotations_baked': bool(stack_cfg),
                                'watermark_baked': bool(stack_wm)}
                    self.aligned_stacks.append(artifact)
                    for index, image in enumerate(aligned_for_export):
                        filename = frame_export_name(export_names[index], index, output_format)
                        exif = self._frame_exif(original_paths[index], frame_exifs[index])
                        metadata = ({'ome_metadata': ome_group.metadata(*ome_transform, z=index)}
                                    if ome_group is not None else {})
                        ok = self._save_image(os.path.join(directory, filename), image,
                                              output_format, scale_cfg=stack_cfg,
                                              watermark_cfg=stack_wm, exif=exif,
                                              icc_profile=frame_profiles[index], **metadata)
                        saved.append(ok)
                        if ok:
                            artifact['files'].append(self._task_artifacts[-1])
        
                written = sum(saved)
                if not written:
                    raise OSError(f'No files were written for {stack_name}')
                if written != len(saved):
                    raise PartialWriteError(f'{written}/{len(saved)} files were written for {stack_name}')
            except RejectedAlignmentFrame as error:
                name = export_names[error.frame_index]
                error.source_name = os.path.basename(name) if name else None
                raise
            except RegistrationCancelled:
                operation.cancel()
                raise

    def _fuse_one_stack(self, fusion, fusion_method, fusion_input, fusion_params):
        """Dispatch every declared parameter through the common entry point."""
        return fusion.fuse(fusion_input,
            parameters=resolve_fusion_parameters(fusion_method, fusion_params),
            thread_count=self.thread_count, should_cancel=lambda: self.is_cancelled)

    def _collect_folder_image_paths(self, folder_path):
        from utils.sorting import natural_sort_key

        if not os.path.isdir(folder_path):
            raise ValueError("Selected path is not a valid directory")
        image_files = self.image_loader.folder_image_files(folder_path, self._excluded_frame_paths)
        if not image_files:
            raise ValueError("No supported image files found in the folder")
        image_files.sort(key=lambda x: natural_sort_key(x[0]))
        return [path for _, path in image_files]

    def process_single_folder(self, folder_path):
        """Both entry points share the same registration/fusion/write pipeline."""
        if self.processing_settings.get('group_size', 0):
            return self._process_grouped_folder(folder_path)
        scale = float(self.processing_settings.get('load_scale_factor', 1.0))
        self.image_loader.should_cancel = lambda: self.is_cancelled
        output_format = self.processing_settings.get('format', 'png').lstrip('.').lower()
        if output_format == 'dng':
            raw_paths = self._collect_folder_image_paths(folder_path)
            success, message, images, filenames = self.image_loader.load_linear_raw_stack(
                raw_paths, scale_factor=scale,
                thread_count=self.thread_count,
                resource_preference=getattr(self, 'resource_preference', 'balanced'))
            if self.is_cancelled:
                raise RegistrationCancelled()
            if not success or not images or getattr(self.image_loader, 'linear_dng_metadata', None) is None:
                raise ValueError(message or 'Linear DNG export requires matching camera RAW frames')
            self._linear_dng_metadata = self.image_loader.linear_dng_metadata
            self._source_icc_profile = b''
            source_paths = raw_paths
        else:
            self._linear_dng_metadata = None
            success, message, images, filenames = self.image_loader.load_from_folder(
                folder_path, scale_factor=scale,
                thread_count=self.thread_count,
                resource_preference=getattr(self, 'resource_preference', 'balanced'),
                exclude_paths=self._excluded_frame_paths)
            if self.is_cancelled:
                raise RegistrationCancelled()
            if getattr(self.image_loader, 'failed_count', 0):
                raise ValueError(message)
            if not success or not images:
                raise ValueError(message)
            self._source_icc_profile = getattr(self.image_loader, 'source_icc_profile', b'')
            source_paths = getattr(self.image_loader, 'image_paths', None) or []
        if len(source_paths) != len(images):
            source_paths = ([None] * len(images) if self.processing_settings.get('defect_mask_path')
                            else [os.path.join(folder_path, name) for name in filenames])
        exifs = tuple(getattr(self.image_loader, 'source_exifs', ()) or ())
        if len(exifs) != len(images):
            exifs = (None,) * len(images)
        profiles = tuple(getattr(self.image_loader, 'source_icc_profiles', ()) or ())
        if len(profiles) != len(images):
            profiles = (None,) * len(images)
        entries = [(source_path, image, None, name, exif, icc)
                   for name, image, source_path, exif, icc
                   in zip(filenames, images, source_paths, exifs, profiles)]
        self._process_single_stack(entries, self._get_output_path_for_single_folder(folder_path),
                                   os.path.basename(os.path.normpath(folder_path)), 0)

    def process_single_video(self, video_path, video_session=None):
        """Decode one video out-of-process and run the shared stack pipeline."""
        from core.video_import import load_video

        if self.processing_settings.get('group_size', 0):
            raise ValueError('Grouped fusion does not support video inputs; disable grouping to process video files')
        output_format = self.processing_settings.get('format', 'png').lstrip('.').lower()
        if output_format == 'dng':
            raise ValueError('Linear DNG export requires matching camera RAW frames')
        if self.processing_settings.get('defect_mask_path', ''):
            raise ValueError('Cannot use a sensor defect mask with video frames')

        scale = float(self.processing_settings.get('load_scale_factor', 1.0))
        success, message, images = load_video(
            video_path, scale, lambda: self.is_cancelled, session=video_session,
        )
        if self.is_cancelled or message == 'CANCELLED':
            raise RegistrationCancelled()
        if not success or not images:
            raise ValueError(message or 'No frames could be extracted from the video')

        self._linear_dng_metadata = None
        self._source_icc_profile = b''
        self.image_loader.px_size_um = None
        abs_video = os.path.abspath(video_path)
        stem = os.path.splitext(os.path.basename(abs_video))[0]
        entries = [
            (abs_video, image, None, f'{stem}_frame_{idx:04d}.png', b'', b'')
            for idx, image in enumerate(images)
        ]
        try:
            self._process_single_stack(
                entries,
                self._get_output_path_for_single_folder(os.path.dirname(abs_video)),
                stem,
                0,
            )
        finally:
            entries.clear()
            images.clear()

    def _process_grouped_folder(self, folder_path):
        from core.grouped_fusion import grouped_fuse
        from core.image_loader import common_icc_profile, _consistent_px_size_um
        from utils.image_utils import normalize_fuse_input, quantize_fuse_output
        from utils.scalebar import detect_px_size_um
        from utils.sorting import natural_sort_key

        settings = self.processing_settings
        if settings.get('format', 'png').lstrip('.').lower() == 'dng':
            raise ValueError('Grouped fusion does not support Linear DNG export')
        size = settings.get('group_size', 0)
        overlap = settings.get('group_overlap', 0)
        method = settings.get('fusion_method')
        if not isinstance(size, int) or isinstance(size, bool) or size < 2:
            raise ValueError('Grouped fusion requires group size at least 2')
        if not isinstance(overlap, int) or isinstance(overlap, bool) or not 0 <= overlap <= size - 2:
            raise ValueError('Grouped fusion overlap must be between 0 and group size minus 2')
        if not method or method == 'none':
            raise ValueError('Grouped fusion requires a fusion method')
        if settings.get('save_aligned'):
            raise ValueError('Grouped fusion cannot export aligned frames')
        if any(settings.get(key) for key in ('depth_map', 'provenance', 'save_depth', 'save_provenance')):
            raise ValueError('Grouped fusion cannot export original-frame depth or provenance')
        if self.exposure_match and self.exposure_reference_index is not None:
            raise ValueError('Grouped fusion uses a reference within each group. '
                             'Set the exposure reference to Auto or disable grouping.')
        runtime = self.runtime_settings
        if not os.path.isdir(folder_path):
            raise ValueError('Selected path is not a valid directory')
        files = self.image_loader.folder_image_files(folder_path, self._excluded_frame_paths)
        files.sort(key=lambda item: natural_sort_key(item[0]))
        paths = [path for _, path in files]
        if len(paths) < 2:
            raise ValueError('Fusion requires at least two frames')
        if settings.get('defect_mask_path', ''):
            _validate_sensor_sources_for_gui(paths, lambda: self.is_cancelled)
        source_exif = self._frame_exif(paths[0])
        self._source_icc_profile = common_icc_profile(paths)
        self.image_loader.px_size_um = _consistent_px_size_um(
            [detect_px_size_um(path) for path in paths])
        sort_mode = runtime.get('sort_mode', 'asc')
        if sort_mode == 'desc' and get_fusion(method).sort_frames:
            paths.reverse()
            sort_mode = 'asc'
        params = resolve_fusion_parameters(method, settings.get('fusion_params'))
        alignment = settings.get('alignment', settings.get('reg_methods', ()))
        if ('openfocus' in alignment_steps(alignment)
                and self.registration_parameters.get('reference_frame', 1) != 1):
            raise ValueError('Grouped fusion cannot use a stack-wide alignment reference; use frame 1 or disable grouping')
        tile_kwargs = self._resolve_tile_kwargs(method)
        fusion = MultiFocusFusion(algorithm=method, fusion_parameters=params, use_gpu=self.use_gpu,
            resource_preference=self.resource_preference, base_frame=runtime.get('base_frame', 'none'),
            sort_mode=sort_mode, exposure_match=self.exposure_match,
            exposure_match_rgb=self.exposure_match_rgb, **tile_kwargs)

        mask_path = settings.get('defect_mask_path', '')
        denoise = bool(settings.get('sensor_denoise', False))
        if mask_path and float(settings.get('load_scale_factor', 1.0)) != 1.0:
            raise ValueError('A sensor defect mask requires images loaded at 100% scale')
        mask = None
        if mask_path or denoise:
            from utils.sensor_cleanup import load_sensor_defect_mask, cleanup_sensor_image
            if mask_path:
                mask = load_sensor_defect_mask(mask_path, cancel_callback=lambda: self.is_cancelled)
        reference = settings.get('flat_field_path', '')
        gain = None
        if reference:
            from utils.dust_map import grouped_flat_field_gain, apply_flat_field
            gain = grouped_flat_field_gain(reference, scale=float(settings.get('load_scale_factor', 1.0)),
                                           should_cancel=lambda: self.is_cancelled)
        preprocess = None
        if mask_path or denoise or reference:
            def preprocess(image):
                if mask_path or denoise:
                    image = cleanup_sensor_image(image, defect_mask_path=mask, sensor_denoise=denoise,
                                                 cancel_callback=lambda: self.is_cancelled)
                if reference:
                    image = apply_flat_field(image, gain)
                return image

        group_number = 0
        def fuse_group(images):
            nonlocal group_number
            group_number += 1
            registration_width = None
            if alignment_steps(alignment):
                registration_width = self._registration_width(images)
                registration = ImageRegistration(method=alignment, parameters=self.registration_parameters,
                    downscale_width=registration_width,
                    brightness_reference='last' if self.exposure_match else 'first', accelerate_ecc=self.use_gpu,
                    defer_warps=get_fusion(method).streaming_sources)
                images = registration.process(images, thread_count=self.thread_count,
                    resource_preference=self.resource_preference, should_cancel=lambda: self.is_cancelled)
            log_effective_fusion(fusion, images, origin='batch_group', group_number=group_number,
                group_size=size, group_overlap=overlap, thread_count=self.thread_count,
                registration=alignment_steps(alignment), registration_parameters=self.registration_parameters,
                registration_downscale_width=registration_width,
                registration_brightness_reference='last' if self.exposure_match else 'first',
                source_order_reversed=(runtime.get('sort_mode', 'asc') == 'desc' and get_fusion(method).sort_frames),
                sharpen_output=bool(runtime.get('sharpen_output', False)),
                sharpen_strength=self.sharpen_strength,
                sensor_denoise=denoise, defect_mask=bool(mask_path), flat_field=bool(reference),
                load_scale_factor=float(settings.get('load_scale_factor', 1.0)))
            fusion_input, is_16bit = prepare_fusion_input(images)
            result = self._fuse_one_stack(fusion, method, fusion_input, params)
            return quantize_fuse_output(result, is_16bit)

        from locales import trans
        def progress(stage, completed, total):
            task_index, task_total = getattr(self, '_task_progress', (0, 1))
            self.progress_updated.emit(task_index, task_total, trans.t('batch_group_progress').format(
                stage=stage, completed=completed, total=total))

        from core.grouped_fusion import prepare_grouped_colors

        color_preparation = prepare_grouped_colors(paths, should_cancel=lambda: self.is_cancelled)
        result = grouped_fuse(paths, size, overlap, fuse_group,
            scale_factor=float(settings.get('load_scale_factor', 1.0)), thread_count=self.thread_count,
            resource_preference=self.resource_preference, should_cancel=lambda: self.is_cancelled,
            progress=progress, preprocess=preprocess, color_preparation=color_preparation)
        if runtime.get('sharpen_output', False) and self.sharpen_strength:
            from utils.output_sharpen import sharpen_output
            frames, is_16bit = normalize_fuse_input([result])
            result = quantize_fuse_output(sharpen_output(
                frames[0], lambda: self.is_cancelled, strength=self.sharpen_strength,
                thread_count=self.thread_count), is_16bit)
        output_format = settings.get('format', 'png').lstrip('.').lower()
        name = os.path.basename(os.path.normpath(folder_path))
        stem = self._format_batch_output_stem(
            name,
            filenames=[fname for fname, _ in files],
            folder_path=folder_path,
            result=result,
            frame_count=len(paths),
            fusion_method=method,
            alignment=alignment,
        )
        output = os.path.join(self._get_output_path_for_single_folder(folder_path), f'{stem}.{output_format}')
        if not self._save_image(output, result, output_format,
                                scale_cfg=self._stack_scale_cfg(),
                                watermark_cfg=self._stack_watermark('output'), exif=source_exif,
                                icc_profile=color_preparation.output_profile):
            raise OSError(f'No files were written for {name}')
        self.written_paths.append(self._task_artifacts[-1])

    def _format_batch_output_stem(
        self,
        default_stem: str,
        *,
        filenames,
        folder_path: str,
        result,
        frame_count: int,
        fusion_method,
        alignment,
    ) -> str:
        template = (self.processing_settings.get('output_filename_template') or '').strip()
        prefix = self.processing_settings.get('output_name_prefix') or ''
        if not template and not prefix:
            return default_stem
        from core.algorithms import get_registration
        from core.filename_template import apply_output_naming, build_template_context
        f_tag = 'None' if not fusion_method or fusion_method == 'none' else get_fusion(fusion_method).file_tag
        align_id = alignment if isinstance(alignment, str) else (
            alignment[0] if isinstance(alignment, (list, tuple)) and alignment else 'none'
        )
        try:
            a_tag = 'NoAlign' if not align_id or align_id == 'none' else get_registration(align_id).file_tag
        except Exception:
            a_tag = str(align_id or 'NoAlign')
        width = height = None
        if result is not None and hasattr(result, 'shape') and len(result.shape) >= 2:
            height, width = int(result.shape[0]), int(result.shape[1])
        ctx = build_template_context(
            filenames=filenames,
            folder_path=folder_path,
            method=f_tag,
            align=a_tag,
            frame_count=frame_count,
            width=width,
            height=height,
            fusion_params=self.processing_settings.get('fusion_params'),
        )
        return apply_output_naming(default_stem, template=template, prefix=prefix, context=ctx)

    def _get_output_path_for_single_folder(self, source_folder_path):
        from utils.export_paths import batch_output_dir
        output_dir = batch_output_dir(source_folder_path, self.output_type, self.output_path)
        os.makedirs(output_dir, exist_ok=True)
        return output_dir

    def cancel(self):
        """取消批处理"""
        self.is_cancelled = True


class GifSaverWorker(QThread):
    """后台保存GIF的线程"""
    finished_signal = pyqtSignal(bool, str)  # success, message

    def __init__(self, images, file_path, duration_sec, label_manager, target_type, scale_cfg=None,
                 linear_dng_metadata=None, watermark_cfg=None, *, watermark_context=None,
                 resolution='original'):
        super().__init__()
        configure_native_worker_stack(self)
        self.images = tuple(images)
        self.file_path = file_path
        self.duration_sec = duration_sec
        self.label_manager = label_manager
        self.target_type = target_type
        self.scale_cfg = scale_cfg
        self.watermark_cfg = watermark_cfg
        self.watermark_context = watermark_context
        self.linear_dng_metadata = linear_dng_metadata
        self.resolution = resolution
        self.is_cancelled = False

    def cancel(self):
        self.is_cancelled = True

    def run(self):
        import tempfile
        from PIL import Image, GifImagePlugin
        from core.source_frames import without_source_cache_growth
        from core.stack_video_export import RESOLUTION_PRESETS

        temporary = None
        with log_operation("gif_save", file_path=self.file_path, duration_sec=self.duration_sec,
                           target_type=self.target_type, scale_cfg=self.scale_cfg,
                           resolution=self.resolution,
                           **frame_details(self.images)) as operation:
            try:
                max_edge = RESOLUTION_PRESETS[self.resolution]
                if not self.images:
                    raise ValueError('Cannot save a GIF without frames')
                duration_ms = round(self.duration_sec * 1000)
                handle, temporary = tempfile.mkstemp(suffix='.gif', prefix='.openfocus-',
                                                     dir=os.path.dirname(os.path.abspath(self.file_path)))
                os.close(handle)
                # Keep Pillow's header and frame blocks intact: imageio's legacy
                # writer assumes a 256-color table even when Pillow emits fewer.
                # getdata encodes only the current frame, unlike save_all.
                with without_source_cache_growth(), open(temporary, 'wb') as writer:
                    for index, frame in enumerate(self.images):
                        if self.is_cancelled:
                            raise RegistrationCancelled()
                        image = resolve_frame(frame)
                        if self.is_cancelled:
                            raise RegistrationCancelled()
                        if image.ndim == 3 and image.shape[2] == 4:
                            from locales import trans
                            raise ValueError(trans.t('transparent_desktop_unsupported').format(path=''))
                        if self.linear_dng_metadata is not None:
                            from utils.linear_dng import develop_linear
                            image = develop_linear(image, self.linear_dng_metadata)
                        if self.label_manager is not None:
                            image = self.label_manager.prepare_bgr_image(self.target_type, image, index)
                        if self.scale_cfg:
                            from utils import scalebar
                            image = scalebar.burn(image, self.scale_cfg, strict=True)
                        if self.watermark_cfg:
                            from utils import watermark
                            exif, value = self.watermark_context(index) if self.watermark_context else (None, None)
                            try:
                                image = watermark.burn(
                                    image, self.watermark_cfg,
                                    exif_meta=exif, value=value,
                                    should_cancel=lambda: self.is_cancelled)
                            except watermark.WatermarkCancelled as exc:
                                raise RegistrationCancelled() from exc
                        image = to_display_uint8(image)
                        if max_edge:
                            height, width = image.shape[:2]
                            long_edge = max(width, height)
                            if long_edge > max_edge:
                                ratio = max_edge / long_edge
                                size = (max(1, round(width * ratio)), max(1, round(height * ratio)))
                                image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
                        if image.ndim == 2:
                            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
                        elif image.shape[2] == 3:
                            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                        if self.is_cancelled:
                            raise RegistrationCancelled()
                        with Image.fromarray(image) as rgb, rgb.quantize(colors=256) as paletted:
                            if index == 0:
                                for block in GifImagePlugin.getheader(paletted, info={'loop': 0})[0]:
                                    writer.write(block)
                            for block in GifImagePlugin.getdata(
                                    paletted, duration=duration_ms, disposal=2,
                                    include_color_table=index > 0):
                                writer.write(block)
                        del image
                    writer.write(b';')
                if self.is_cancelled:
                    raise RegistrationCancelled()
                from utils.file_modes import apply_destination_mode
                apply_destination_mode(temporary, self.file_path)
                os.replace(temporary, self.file_path)
                temporary = None
                self.finished_signal.emit(True, self.file_path)
            except RegistrationCancelled:
                operation.cancel()
                self.finished_signal.emit(False, 'CANCELLED')
            except Exception as exc:
                operation.fail()
                self.finished_signal.emit(False, str(exc))
            finally:
                if temporary and os.path.exists(temporary):
                    os.remove(temporary)


class VideoSaverWorker(QThread):
    """Background worker that streams an image stack to a video file."""

    progress_signal = pyqtSignal(int, int)  # done, total
    finished_signal = pyqtSignal(bool, str, object)  # success, message_or_path, VideoExportResult | None

    def __init__(
        self,
        images,
        file_path: str,
        options,
        label_manager=None,
        target_type: str = "registered",
        *,
        scale_cfg=None,
        watermark_cfg=None,
        watermark_context=None,
        linear_dng_metadata=None,
        prefer_ffmpeg: bool = True,
        checked_indices=None,
        frame_names=None,
    ):
        super().__init__()
        configure_native_worker_stack(self)
        self.images = tuple(images)
        self.file_path = file_path
        self.options = options
        self.label_manager = label_manager
        self.target_type = target_type
        self.scale_cfg = scale_cfg
        self.watermark_cfg = watermark_cfg
        self.watermark_context = watermark_context
        self.linear_dng_metadata = linear_dng_metadata
        self.prefer_ffmpeg = bool(prefer_ffmpeg)
        self.checked_indices = None if checked_indices is None else tuple(checked_indices)
        self.frame_names = None if frame_names is None else tuple(frame_names)
        self.is_cancelled = False

    def cancel(self):
        self.is_cancelled = True

    def run(self):
        from core.stack_video_export import (
            VideoExportCancelled,
            VideoExportOptions,
            export_stack_video,
        )

        opts = (
            self.options.normalized()
            if isinstance(self.options, VideoExportOptions)
            else VideoExportOptions().normalized()
        )
        with log_operation(
            "video_save",
            file_path=self.file_path,
            fps=opts.fps,
            container=opts.container,
            quality=opts.quality,
            resolution=opts.resolution,
            playback_mode=opts.playback_mode,
            stride=opts.stride,
            loops=opts.loops,
            codec=opts.codec,
            target_type=self.target_type,
            scale_cfg=self.scale_cfg,
            **frame_details(self.images),
        ) as operation:
            last_update = 0.0

            def report_progress(done, total):
                nonlocal last_update
                now = time.monotonic()
                if not self.is_cancelled and (done in (0, total) or now - last_update >= 0.04):
                    self.progress_signal.emit(done, total)
                    last_update = now

            try:
                result = export_stack_video(
                    self.images,
                    self.file_path,
                    opts,
                    target_type=self.target_type,
                    label_manager=self.label_manager,
                    scale_cfg=self.scale_cfg,
                    watermark_cfg=self.watermark_cfg,
                    watermark_context=self.watermark_context,
                    linear_dng_metadata=self.linear_dng_metadata,
                    progress_callback=report_progress,
                    should_cancel=lambda: self.is_cancelled,
                    prefer_ffmpeg=self.prefer_ffmpeg,
                    checked_indices=self.checked_indices,
                    frame_names=self.frame_names,
                )
                self.finished_signal.emit(True, result.output_path, result)
            except (VideoExportCancelled, RegistrationCancelled):
                operation.cancel()
                self.finished_signal.emit(False, "CANCELLED", None)
            except Exception as exc:
                if self.is_cancelled:
                    operation.cancel()
                    self.finished_signal.emit(False, "CANCELLED", None)
                else:
                    operation.fail()
                    self.finished_signal.emit(False, str(exc) or type(exc).__name__, None)


class PartialWriteError(Exception):
    """Some, but not all, required artifacts of one task were written."""


def trans_batch_progress(done: int, total: int, name: str) -> str:
    """Localized progress text; the UI never parses this string."""
    from locales import trans
    if not name:
        return ""
    return trans.t("batch_progress_task").format(
        i=done, n=total, name=name)


def _count_task_states(tasks, total: int) -> dict:
    """Success/partial/failed/cancelled/not-started counts for one batch."""
    counts = {"success": 0, "partial": 0, "failed": 0,
              "cancelled": 0, "not_started": 0}
    for task in tasks:
        status = task.get("status", "failed")
        if status in counts:
            counts[status] += 1
    accounted = sum(counts.values())
    if accounted < total:
        counts["not_started"] += total - accounted
    return counts
