from copy import deepcopy
from contextlib import nullcontext
from dataclasses import replace
from functools import partial
import importlib
import os
import time

import cv2
import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal

from constants import (DEFAULT_THREAD_COUNT, RESOURCE_PREFERENCE_DEFAULT, TILE_BLOCK_SIZE, TILE_OVERLAP,
                       TILE_THRESHOLD, OPENFOCUS_WIDE_ALIGNMENT_BACKEND, PERSPECTIVE_PLAN_BACKEND)
from core import frame_resolution_cache as _frc, frame_storage as _fs, image_loader, render_context, source_frames
from core.algorithms import alignment_steps, desktop_registration_parameters, get_fusion, resolve_fusion_parameters
from core.frame_storage import estimate_fusion_space, is_mapped_frame, scratch_directory, store_frame
from core.fusion_diagnostics import log_effective_fusion
from core.multi_focus_fusion import MultiFocusFusion
from core.registration import ImageRegistration, RegistrationCancelled, deferred_alignment_timer
from core.registration_errors import RejectedAlignmentFrame
from core.render_context import RegistrationDetails
from core.resource_policy import ResourceLimitError, cpu_facts, heavy_job, log_render_resources, require_memory
from core.source_frames import materialize_frames, process_frame, processing_preview, resolve_frame
from core.storage_preflight import defers_warps, stream_without_snapshots
from core.transparency import restore_transparent_canvas
from locales import trans
from utils import (
    output_sharpen as _output_sharpen,
    performance_profile,
    scalebar,
    sensor_cleanup,
    watermark
)
from utils.image_utils import prepare_fusion_input, quantize_fuse_output
from utils.logging_setup import frame_details, get_logger, log_action, log_operation
from utils.output_sharpen import DEFAULT_SHARPEN_STRENGTH, validate_sharpen_strength
from utils.path_identity import same_path
from utils.platform_utils import configure_native_worker_stack
from utils.sorting import natural_sort_key

logger = get_logger(__name__)

PREVIEW_SCALE = 0.5
PREVIEW_MIN_SIDE = 320

_LOADER_STATE_FIELDS = (
    'images', 'image_paths', 'px_size_um', 'source_exif', 'source_exifs',
    'source_icc_profile', 'source_icc_profiles', 'linear_dng_metadata',
    'failed_count', 'last_load_outcome', 'last_load_details', 'skipped_derived_count')
_MISSING_LOADER_FIELD = object()
_LOAD_FAILURE_BY_MSG = {
    'Selected path is not a valid directory': 'invalid_directory',
    'No supported image files found in the folder': 'no_supported_files',
    'No file paths provided': 'no_file_paths',
    'Could not load any image files': 'no_images_loaded',
}


def _render_error_category(exc):
    for exc_type, cat in ((ResourceLimitError, 'resource_limit'), (MemoryError, 'memory'),
                          (OSError, 'os'), (ValueError, 'value'), (RuntimeError, 'runtime')):
        if isinstance(exc, exc_type):
            return cat
    return 'other'


def _crop_transparent_for_gui(images, should_cancel=None):
    try:
        return source_frames.crop_transparent_frames(images, should_cancel)
    except ValueError as exc:
        raise ValueError(trans.t('transparent_desktop_unsupported').format(path='') + ' ' + str(exc)) from exc


def _validate_sensor_sources_for_gui(paths, should_cancel):
    for path in paths:
        if not path:
            raise ValueError(trans.t('sensor_source_missing'))
        try:
            sensor_cleanup.validate_sensor_source_orientation([path], cancel_callback=should_cancel)
        except ValueError as exc:
            raise ValueError(trans.t('sensor_source_orientation').format(path=path)) from exc


def _downscale_for_preview(img):
    h, w = img.shape[:2]
    longest = max(h, w)
    target = max(PREVIEW_MIN_SIDE, int(round(longest * PREVIEW_SCALE)))
    if target >= longest:
        return img
    scale = target / float(longest)
    width, height = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    require_memory(width * height * (img.size // (h * w)) * img.dtype.itemsize)
    return cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)


def _stack_load_failure_info(loader, ok, msg, *, image_load, source, warn_label, failed_count):
    if ok:
        outcome = 'partial_decode'
    elif not image_load:
        from core.video_import import video_failure_outcome
        outcome = video_failure_outcome(msg)
    else:
        from utils.report_bundle import LOAD_OUTCOMES
        raw, text = getattr(loader, 'last_load_outcome', None), str(msg or '')
        outcome = raw if isinstance(raw, str) and raw in LOAD_OUTCOMES else _LOAD_FAILURE_BY_MSG.get(
            text, 'preview_failed' if text.startswith('Could not load source preview:') else 'load_failed')
    details = {'load_outcome': outcome, 'source': source,
               **(getattr(loader, 'last_load_details', None) or {})}
    if isinstance(failed_count, int) and failed_count > 0:
        details['failed_count'] = failed_count
    logger.warning("%s (%s): %s", warn_label, outcome, msg)
    return details


def _processing_space(images, registration_steps=0):
    if not images or (registration_steps and len(images) < 2):
        return 0
    if not registration_steps:
        return sum(image.nbytes for image in images)
    h = max(img.shape[0] for img in images)
    w = max(img.shape[1] for img in images)
    bpp = max(img.dtype.itemsize * (img.shape[2] if img.ndim == 3 else 1) for img in images)
    return h * w * bpp * len(images) * min(2, registration_steps)


def _check_processing_space(images, registration_steps=0):
    if size := _processing_space(images, registration_steps):
        _fs.require_disk_space(size)


def _scale_roi(roi, src_hw, dst_hw, *, clip_to_origin=False):
    if roi is None or dst_hw == src_hw or src_hw[0] <= 0 or src_hw[1] <= 0:
        return roi
    sx, sy, (rx, ry, rw, rh) = dst_hw[1] / float(src_hw[1]), dst_hw[0] / float(src_hw[0]), roi
    nx, ny = max(0, min(dst_hw[1] - 1, int(round(rx * sx)))), max(0, min(dst_hw[0] - 1, int(round(ry * sy))))
    nw = max(8, min(dst_hw[1] - nx if clip_to_origin else dst_hw[1], int(round(rw * sx))))
    nh = max(8, min(dst_hw[0] - ny if clip_to_origin else dst_hw[0], int(round(rh * sy))))
    return None if clip_to_origin and (nw < 8 or nh < 8) else (nx, ny, nw, nh)


def _adjust_reversed_report(entries, count):
    for entry in entries:
        for key in ('frame_index', 'reference_index'):
            if entry.get(key) is not None:
                entry[key] = count - 1 - entry[key]


def _ordered_openfocus_registration(alignment, algorithm, sort_mode):
    return (algorithm in ('openfocus_a', 'openfocus_b', 'openfocus_c')
            and 'openfocus' in alignment_steps(alignment) and get_fusion(algorithm).sort_frames and sort_mode == 'desc')


def _registration_process(registration, images, reverse=False, **process_kwargs):
    try:
        return registration.process(images, **process_kwargs)
    except RejectedAlignmentFrame as error:
        if reverse:
            error.frame_index = len(images) - 1 - error.frame_index
        raise


def _align_ordered(images, *, method, parameters, downscale_width, exposure_match, use_gpu, defer_warps,
                   reversed_inputs=False, alignment_roi=None, recover_ecc=False, thread_count=0,
                   resource_preference=RESOURCE_PREFERENCE_DEFAULT, should_cancel=None, progress_callback=None, **process_kwargs):
    registration = ImageRegistration(
        method=method, parameters=parameters, downscale_width=downscale_width,
        brightness_reference='last' if exposure_match else 'first', accelerate_ecc=use_gpu,
        defer_warps=defer_warps, alignment_roi=alignment_roi, recover_ecc=recover_ecc)
    aligned = _registration_process(
        registration, images, reversed_inputs, thread_count=thread_count, resource_preference=resource_preference,
        should_cancel=should_cancel, progress_callback=progress_callback, **process_kwargs)
    return aligned, registration


def _raise_if_alpha_disallowed(images, disallowed: bool):
    if disallowed and any(img.ndim == 3 and img.shape[2] == 4 for img in images):
        raise ValueError(trans.t('transparent_desktop_unsupported').format(path=''))


def _preflight_defect_mask(mask_path, scale_factor, paths, should_cancel, *, require_matching_count=False, count=0):
    if not mask_path:
        return
    if float(scale_factor) != 1.0:
        raise ValueError('A sensor defect mask requires images loaded at 100% scale')
    if require_matching_count and len(paths) != count:
        raise ValueError(trans.t('sensor_source_missing'))
    _validate_sensor_sources_for_gui(paths, should_cancel)


def _materialize_pipeline_stack(images, raw_images, should_cancel, *, need_fusion, exposure_match, steps_count=0,
                                manual_cleanup=False, thread_count=0, resource_preference=RESOURCE_PREFERENCE_DEFAULT, progress_callback=None):
    staging = _processing_space(images) if manual_cleanup else 0
    preferred = (_processing_space(raw_images, steps_count) if steps_count else 0) + (
        estimate_fusion_space(raw_images, exposure_match) if need_fusion else 0)
    return materialize_frames(
        images, should_cancel, staging_bytes=staging, preferred_staging_bytes=preferred,
        thread_count=thread_count, resource_preference=resource_preference, progress_callback=progress_callback)


def _filter_excluded(paths, exclude_paths):
    return [p for p in paths if not any(same_path(p, ex) for ex in exclude_paths)] if exclude_paths else list(paths)


def _apply_optional_sharpen(result, enabled, strength, thread_count, should_cancel):
    return _output_sharpen.sharpen_output(result, should_cancel, strength=strength, thread_count=thread_count) if enabled and result is not None else result


def _burn_frame_annotations(image, *, scale_cfg=None, watermark_cfg=None, exif_meta=None, value=None, should_cancel=None):
    if scale_cfg:
        image = scalebar.burn(image, scale_cfg, strict=True)
    if watermark_cfg:
        try:
            image = watermark.burn(image, watermark_cfg, exif_meta=exif_meta, value=value, should_cancel=should_cancel)
        except watermark.WatermarkCancelled as exc:
            raise RegistrationCancelled() from exc
    return image


def _map_stack_frames(images, should_cancel, fn_for, *, lazy=False):
    if not lazy:
        _check_processing_space(images)
    out = []
    for image in images:
        if should_cancel():
            raise RegistrationCancelled()
        fn = fn_for(image)
        out.append(process_frame(image, fn, should_cancel=should_cancel) if lazy else store_frame(fn(image)))
    return out


def _apply_manual_sensor_cleanup(images, mask_path, should_cancel, *, lazy=False, preview=False, raw_images=None):
    sensor_cleanup.require_sensor_cleanup_stack(images, mask_path, disk_backed=True)
    mask = sensor_cleanup.load_sensor_defect_mask(mask_path, cancel_callback=should_cancel) if mask_path else None
    if preview and mask is not None and any(f.shape[:2] != (mask.height, mask.width) for f in raw_images):
        raise ValueError('Sensor defect mask dimensions do not match the image')
    def _fn_for(image):
        image_mask = mask
        if preview and mask is not None and image.shape[:2] != (mask.height, mask.width):
            h, w = image.shape[:2]
            pixels = (cv2.resize(mask._pixels.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) > 0).astype(np.uint8)
            image_mask = sensor_cleanup.SensorDefectMask(w, h, float(pixels.mean()), pixels)
        return partial(sensor_cleanup.cleanup_sensor_image, defect_mask_path=image_mask, cancel_callback=should_cancel)
    return _map_stack_frames(images, should_cancel, _fn_for, lazy=lazy)


class _BaseWorker(QThread):
    """Shared cancellation flag, runtime option setup, and worker execution wrappers."""

    def __init__(self, parent=None):
        super().__init__(parent)
        configure_native_worker_stack(self)
        self.is_cancelled = False

    @property
    def _cancelled(self):
        return self.is_cancelled

    @_cancelled.setter
    def _cancelled(self, value):
        self.is_cancelled = bool(value)

    def cancel(self):
        self.is_cancelled = True

    def request_cancel(self):
        self.is_cancelled = True

    def _raise_if_cancelled(self):
        if self.is_cancelled:
            raise RegistrationCancelled()

    @staticmethod
    def _clamp_thread_count(value, minimum=0, maximum=None):
        try:
            count = max(minimum, int(value))
        except (TypeError, ValueError):
            return minimum
        return min(maximum, count) if maximum is not None else count

    def _init_pipeline_options(self, *, reg_downscale_width, tile_enabled, tile_block_size, tile_overlap,
                               tile_threshold, ai_batch_size, use_gpu, exposure_match,
                               exposure_reference_index, exposure_match_rgb, resource_preference,
                               thread_count, min_batch=1):
        self.reg_downscale_width, self.resource_preference = reg_downscale_width, resource_preference
        self.tile_enabled, self.tile_block_size = tile_enabled, tile_block_size
        self.tile_overlap, self.tile_threshold = tile_overlap, tile_threshold
        self.ai_batch_size = max(1, int(ai_batch_size)) if ai_batch_size else min_batch
        self.use_gpu, self.exposure_match = bool(use_gpu), bool(exposure_match)
        self.exposure_reference_index, self.exposure_match_rgb = exposure_reference_index, bool(exposure_match_rgb)
        self.thread_count = self._clamp_thread_count(thread_count)

    def _pipeline_log_fields(self):
        return {k: getattr(self, k) for k in (
            'reg_downscale_width', 'thread_count', 'resource_preference', 'use_gpu', 'tile_enabled',
            'tile_block_size', 'tile_overlap', 'tile_threshold', 'ai_batch_size', 'exposure_match')}

    def _tile_kwargs(self, algorithm=None, runtime=None):
        rt = runtime or {}
        kw = {
            'tile_enabled': self.tile_enabled if self.tile_enabled is not None else True,
            'tile_block_size': self.tile_block_size if self.tile_block_size is not None else TILE_BLOCK_SIZE,
            'tile_overlap': self.tile_overlap if self.tile_overlap is not None else TILE_OVERLAP,
            'tile_threshold': self.tile_threshold if self.tile_threshold is not None else TILE_THRESHOLD,
            'ai_batch_size': self.ai_batch_size,
        }
        for key in kw:
            if rt.get(key) is not None:
                kw[key] = rt[key]
        if algorithm and algorithm != 'none':
            try:
                if not get_fusion(algorithm).manual_tiling_supported:
                    kw['tile_enabled'] = False
            except ValueError:
                pass
        return kw

    def _build_fusion(self, algorithm, fusion_parameters, *, base_frame='none', sort_mode='asc', **tile_kw):
        return MultiFocusFusion(
            algorithm=algorithm, fusion_parameters=fusion_parameters, use_gpu=self.use_gpu,
            tile_enabled=tile_kw.get('tile_enabled', self.tile_enabled),
            tile_block_size=tile_kw.get('tile_block_size', self.tile_block_size),
            tile_overlap=tile_kw.get('tile_overlap', self.tile_overlap),
            tile_threshold=tile_kw.get('tile_threshold', self.tile_threshold),
            ai_batch_size=tile_kw.get('ai_batch_size', self.ai_batch_size),
            base_frame=base_frame, sort_mode=sort_mode, exposure_match=self.exposure_match,
            exposure_reference_index=tile_kw.get('exposure_reference_index', self.exposure_reference_index),
            exposure_match_rgb=self.exposure_match_rgb, resource_preference=self.resource_preference)

    def _run_guard(self, fn, *, heavy=True, on_cancel=None, on_error=None, on_finally=None):
        try:
            with (heavy_job(lambda: self.is_cancelled) if heavy else nullcontext()), \
                    (scratch_directory() if heavy else nullcontext()):
                self._raise_if_cancelled()
                return fn()
        except RegistrationCancelled:
            if on_cancel:
                on_cancel()
        except Exception as exc:
            if self.is_cancelled:
                if on_cancel:
                    on_cancel()
            elif on_error:
                on_error(exc)
        finally:
            if on_finally:
                on_finally()

    def _run_logged_job(self, op_name, op_kwargs, fn, *, cancel_excs=(RegistrationCancelled,),
                        on_cancel=None, on_error=None, check_cancelled_on_exc=False):
        with log_operation(op_name, **op_kwargs) as operation:
            try:
                return fn(operation)
            except cancel_excs:
                operation.cancel()
                if on_cancel:
                    on_cancel()
            except Exception as exc:
                if check_cancelled_on_exc and self.is_cancelled:
                    operation.cancel()
                    if on_cancel:
                        on_cancel()
                else:
                    operation.fail()
                    if on_error:
                        on_error(exc)


class StackLoadWorker(_BaseWorker):
    finished_load = pyqtSignal(bool, str, object, object)
    progress = pyqtSignal(int, int)
    demo_download_progress = pyqtSignal(int, int)
    preparing = pyqtSignal()

    def __init__(self, loader, folder=None, video=None, filepaths=None, scale=1.0,
                 thread_count: int = 0, resource_preference: str = RESOURCE_PREFERENCE_DEFAULT, exclude_paths=(),
                 linear_raw=False, expected_metadata=None, filter_append_paths=None, *, demo=False):
        super().__init__()
        self.loader, self.folder, self.video, self.filepaths = loader, folder, video, filepaths
        self.scale, self.thread_count, self.resource_preference = scale, thread_count, resource_preference
        self.exclude_paths = tuple(p for p in exclude_paths if p)
        self.linear_raw, self.expected_metadata, self.filter_append_paths = linear_raw, expected_metadata, filter_append_paths
        self.demo, self.duplicate_sources, self.duplicates_only = demo, 0, False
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

    def _load_linear_raw_paths(self, options):
        if self.folder:
            paths = sorted((os.path.join(self.folder, n) for n in os.listdir(self.folder)
                            if (self._raise_if_cancelled(), image_loader.is_raw_source(os.path.join(self.folder, n)))[1]),
                           key=lambda p: natural_sort_key(os.path.basename(p)))
        else:
            paths = list(self.filepaths or ([self.video] if self.video else []))
        paths = _filter_excluded(paths, self.exclude_paths)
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
            prev_cb, self.loader.progress_callback, loaded_images = getattr(self.loader, 'progress_callback', None), self.progress.emit, None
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
                        if self.filter_append_paths is not None:
                            opts['filter_paths'] = self._filter_folder_append_paths
                        ok, msg, imgs, names = self.loader.load_from_folder(self.folder, scale_factor=self.scale, exclude_paths=self.exclude_paths, **opts)
                    elif self.video:
                        from core.video_import import load_video
                        ok, msg, imgs = load_video(self.video, self.scale, self.loader.should_cancel, progress_callback=self.progress.emit)
                        names = self.loader._set_video_frames(self.video, imgs) if ok else []
                    else:
                        ok, msg, imgs, names = self.loader.load_from_filepaths(_filter_excluded(self.filepaths, self.exclude_paths), scale_factor=self.scale, **opts)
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


class RenderWorker(_BaseWorker):
    """后台执行图像配准和融合的线程（从 main.py 抽离）"""

    finished_signal = pyqtSignal(object, object, bool, float, float, str)
    progress_signal = pyqtSignal(int, int)
    stage_signal = pyqtSignal(str)
    cpu_fallback_signal = pyqtSignal(tuple)
    error_signal = pyqtSignal(str)

    def __init__(self, raw_images, aligned_images=None, is_images_aligned=False, last_alignment_options=None,
                 *, algorithm, alignment='none', fusion_parameters=None, registration_parameters=None,
                 need_fusion=True, tile_enabled=None, tile_block_size=None, tile_overlap=None, tile_threshold=None,
                 reg_downscale_width=None, thread_count=DEFAULT_THREAD_COUNT, ai_batch_size=2,
                 roi_rect=None, roi_mode='crop', roi_base_index=0, use_gpu=True, base_frame='none',
                 sort_mode='asc', exposure_match=False, exposure_reference_index=None, exposure_match_rgb=False,
                 disk_cache=None, resource_preference=RESOURCE_PREFERENCE_DEFAULT, preview=False, sharpen_output=False,
                 sharpen_strength=DEFAULT_SHARPEN_STRENGTH, defect_mask_path='', sensor_denoise=False,
                 auto_defect_repair=False, roi_preprocessed=False, roi_defect_repair=None, aligned_defect_repair=None,
                 load_scale_factor=1.0, source_paths=None, collect_alignment_report=False, prepared_cache=None,
                 retain_preparation=False, profile_performance=False, retain_aligned_pixels=False,
                 alignment_roi=None, fusion_masks=None, fusion_color=None):
        super().__init__()
        if algorithm is None:
            if need_fusion or fusion_parameters:
                raise ValueError("A fusion render requires an explicit registered algorithm")
            self.fusion_parameters = {}
        else:
            get_fusion(algorithm)
            self.fusion_parameters = resolve_fusion_parameters(algorithm, fusion_parameters)
        self.algorithm, self.alignment = algorithm, alignment_steps(alignment)
        self.registration_parameters = desktop_registration_parameters(alignment, registration_parameters)
        self.alignment_roi = tuple(int(v) for v in alignment_roi) if alignment_roi is not None else None
        self.raw_images, self.aligned_images = raw_images, ([] if aligned_images is None else aligned_images)
        self.is_images_aligned, self.last_alignment_options = bool(is_images_aligned), last_alignment_options
        self.need_fusion, self.preview, self.live_preview_sink = bool(need_fusion), bool(preview), None
        self.roi_rect, self.roi_mode, self.roi_base_index = roi_rect, roi_mode, roi_base_index
        self._init_pipeline_options(
            reg_downscale_width=reg_downscale_width, tile_enabled=tile_enabled, tile_block_size=tile_block_size,
            tile_overlap=tile_overlap, tile_threshold=tile_threshold, ai_batch_size=ai_batch_size, use_gpu=use_gpu,
            exposure_match=exposure_match, exposure_reference_index=exposure_reference_index,
            exposure_match_rgb=exposure_match_rgb, resource_preference=resource_preference, thread_count=thread_count)
        self.base_frame, self.sort_mode = base_frame, sort_mode
        self._reverse_registration = _ordered_openfocus_registration(self.alignment, algorithm, sort_mode)
        self.sharpen_output, self.sharpen_strength = bool(sharpen_output), validate_sharpen_strength(sharpen_strength)
        self.defect_mask_path, self.sensor_denoise = defect_mask_path or '', bool(sensor_denoise)
        self.auto_defect_repair, self.roi_preprocessed = bool(auto_defect_repair), bool(roi_preprocessed)
        self.roi_defect_repair = roi_defect_repair if self.roi_preprocessed and self.auto_defect_repair else None
        self.aligned_defect_repair = aligned_defect_repair if self.auto_defect_repair else None
        self.load_scale_factor, self.source_paths = float(load_scale_factor), list(source_paths or [])
        self._cache_source_images = self.raw_images
        self.disk_cache = deepcopy(disk_cache) if disk_cache and not self.auto_defect_repair else None
        if self.disk_cache is not None and (
                self.registration_parameters or self.defect_mask_path or self._reverse_registration):
            self.disk_cache['identity'] = dict(self.disk_cache.get('identity') or {})
        self._cache_identity_prepared = self.alignment_reused = self.alignment_computed = self._ecc_recovery_applied = False
        self.fusion_masks = dict(fusion_masks or {}) if self.need_fusion else {}
        self.fusion_color = fusion_color if self.need_fusion else None
        self._defer_warps = defers_warps(self.alignment, self.preview, self.need_fusion, self.algorithm, preserve_geometry=bool(self.fusion_masks))
        self.alignment_report = [] if collect_alignment_report else None
        self.prepared_cache = prepared_cache
        self.retain_preparation, self.retain_aligned_pixels = bool(retain_preparation), bool(retain_aligned_pixels)
        self.profile_performance, self.render_timings = bool(profile_performance), {}
        self._deferred_alignment_time = self._fusion_preparation_time = 0.0
        self.defect_repair = self._alignment_plan = self.registration_details = self.performance_report = None
        self.alignment_report_provenance = self.rendered_depth = self.fusion_details = self._pending_fusion_details = self._render_error_category = None

    def _record_render_error(self, exc):
        self._render_error_category = _render_error_category(exc)

    def run(self):
        self._render_error_category = self.fusion_details = self.defect_repair = self.registration_details = self._pending_fusion_details = None
        self.render_timings = {}
        log_fields = dict(
            method=self.algorithm, parameters=self.fusion_parameters, registration=self.alignment,
            registration_parameters=self.registration_parameters, need_fusion=self.need_fusion, preview=self.preview,
            roi_rect=self.roi_rect, roi_mode=self.roi_mode, roi_base_index=self.roi_base_index, base_frame=self.base_frame,
            sort_mode=self.sort_mode, sharpen_output=self.sharpen_output, sharpen_strength=self.sharpen_strength,
            sensor_denoise=self.sensor_denoise, defect_mask=bool(self.defect_mask_path), load_scale_factor=self.load_scale_factor,
            registration_brightness_reference='last' if self.exposure_match else 'first',
            reverse_registration=self._reverse_registration, **self._pipeline_log_fields(), **frame_details(self.raw_images))
        profile = performance_profile.PerformanceProfile() if self.profile_performance else performance_profile.NULL_PROFILE
        log_render_resources('start', self.resource_preference)
        with log_operation("render", **log_fields) as operation, performance_profile.active(profile):
            try:
                self.stage_signal.emit("waiting")
                with heavy_job(lambda: self.is_cancelled), scratch_directory():
                    self.stage_signal.emit("prepare")
                    self._run_admitted()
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
        try:
            first = self.raw_images[0] if self.raw_images else None
            profile.set('render', algorithm=self.algorithm, mode=self.fusion_parameters.get('mode'),
                        frames=len(self.raw_images), source_dtype=str(getattr(first, 'dtype', None)), preview=self.preview,
                        resource_preference=self.resource_preference, use_gpu_requested=self.use_gpu,
                        tile_enabled=self.tile_enabled, tile_block_size=self.tile_block_size, tile_overlap=self.tile_overlap)
            profile.set('threads', requested=self.thread_count)
            lazy_src = any(isinstance(f, source_frames.SourceFrame) for f in self.raw_images)
            for note in (
                'source decoding runs lazily inside registration/fusion; see concurrent.source_decode (summed across threads)'
                if lazy_src else 'source decoding happened before this render (stack load) and is not timed here',
                'saving/encoding the output happens after the render and is not timed',
                'peak live scratch bytes',
            ):
                profile.unmeasured(note)
            report = profile.report(operation.status)
            report.update(operation_id=operation.operation_id, finished_at=performance_profile.finished_now(),
                          runtime={**performance_profile.runtime_metadata(), **cpu_facts(self.resource_preference)})
            self.performance_report = report
            log_action('render.performance', **performance_profile.compact(report))
        except Exception:
            logger.warning('performance report unavailable', exc_info=True)

    def _run_admitted(self):
        steps = len(self.alignment)
        tile_threshold = None if self.tile_enabled is False else (
            TILE_THRESHOLD if self.tile_threshold is None else self.tile_threshold)
        reuse_only = stream_without_snapshots(
            self.raw_images, get_fusion(self.algorithm) if self.need_fusion else None,
            tile_threshold)
        mandatory = _frc.mandatory_staging_bytes(
            self.raw_images, alignment_steps=steps, exposure_match=self.exposure_match,
            deferred=self._defer_warps or (reuse_only and not steps))
        planned, source_paths = _frc.planned_cache_bytes(self.raw_images, reuse_only=reuse_only)
        goal = planned + mandatory if planned else 0
        if goal and (state := _fs.capture_scratch()) is not None and state.directory is None:
            self._raise_if_cancelled()
            try:
                directory = _fs.select_scratch(0 if state.explicit_directory is not None else goal, source_paths)
                log_action('render.scratch', directory=directory, goal_bytes=int(goal), explicit=state.explicit_directory is not None)
            except (_fs.ScratchSpaceError, OSError):
                logger.warning('could not choose a scratch volume for the whole render', exc_info=True)
        with _frc.render_scope(self.raw_images, mandatory_bytes=mandatory, reuse_only=reuse_only,
                               should_cancel=lambda: self.is_cancelled), \
                performance_profile.current().stage('render', resources=True):
            return self._run_admitted_body()

    def _prepare_preview_frames(self, sources):
        preview_bytes, source_paths = 0, []
        for frame in sources:
            self._raise_if_cancelled()
            if isinstance(frame, source_frames.SourceFrame):
                source_paths.append(frame.path)
                image = frame.preview if frame.preview_is_available and frame.linear_metadata is None else None
            else:
                image = frame
            if image is not None:
                h, w = image.shape[:2]
                scale = min(1.0, max(PREVIEW_MIN_SIDE, int(round(max(h, w) * PREVIEW_SCALE))) / float(max(h, w)))
                ch = int(np.prod(image.shape[2:])) if len(image.shape) > 2 else 1
                preview_bytes += max(1, int(round(w * scale))) * max(1, int(round(h * scale))) * ch * image.dtype.itemsize
        _fs.select_scratch(preview_bytes, source_paths, preferred_size=preview_bytes * (1 + min(2, len(self.alignment))))
        processed = []
        for frame in sources:
            self._raise_if_cancelled()
            processed.append(store_frame(_downscale_for_preview(processing_preview(frame))))
            self.progress_signal.emit(len(processed), len(self.raw_images))
        return processed

    def _execute_alignment_with_report(self):
        if self.alignment_report is None:
            return self._run_registration(self._cache_source_images, should_cancel=lambda: self.is_cancelled)
        from core.registration import alignment_report
        token = alignment_report.set(self.alignment_report)
        try:
            return self._run_registration(self._cache_source_images, should_cancel=lambda: self.is_cancelled)
        finally:
            alignment_report.reset(token)
            if self._reverse_registration:
                _adjust_reversed_report(self.alignment_report, len(self.raw_images))

    def _prepare_render_sources(self, need_registration, lazy_fusion, manual_cleanup, defect_repair, profile):
        sources = self.raw_images
        if self.preview and self.is_images_aligned and not need_registration:
            defect_repair = self.aligned_defect_repair
        if self.auto_defect_repair and defect_repair is None and not self.roi_preprocessed:
            with profile.stage('auto_defect_repair'):
                out = sensor_cleanup.repair_persistent_defects(sources, lambda: self.is_cancelled, return_report=not self.preview)
                sources, defect_repair = out if not self.preview else (out, defect_repair)
        lazy_step = self._defer_warps or (lazy_fusion and not need_registration)
        if self.preview:
            processed_images = self._prepare_preview_frames(sources)
        elif lazy_step:
            processed_images = list(sources)
        else:
            with profile.stage('materialize', resources=True):
                processed_images = _materialize_pipeline_stack(
                    sources, self.raw_images, lambda: self.is_cancelled, need_fusion=self.need_fusion,
                    exposure_match=self.exposure_match, steps_count=len(self.alignment) if need_registration else 0,
                    manual_cleanup=manual_cleanup, thread_count=self.thread_count,
                    resource_preference=self.resource_preference, progress_callback=self.progress_signal.emit)
        if manual_cleanup:
            processed_images = _apply_manual_sensor_cleanup(
                processed_images, self.defect_mask_path, lambda: self.is_cancelled, lazy=lazy_step, preview=self.preview, raw_images=self.raw_images)
        self._cache_source_images = list(reversed(processed_images)) if self._reverse_registration else processed_images
        registration_performed = alignment_time = registration_time = 0.0
        if need_registration:
            self._raise_if_cancelled()
            with profile.stage('alignment_cache_lookup'):
                cached = self._load_cached_alignment() if self.alignment_report is None and not self.preview else None
            if cached is not None:
                processed_images, registration_performed, self.alignment_reused = cached, True, True
            else:
                self.stage_signal.emit("align")
                with profile.stage('registration', resources=True):
                    processed_images, alignment_time = self._execute_alignment_with_report()
                    if self.alignment_report is not None:
                        self.alignment_report_provenance = 'fresh'
                registration_performed = self.alignment_computed = True
                registration_time = alignment_time
            if self._reverse_registration:
                processed_images = list(reversed(processed_images))
        return processed_images, defect_repair, bool(registration_performed), float(alignment_time), float(registration_time)

    def _resolve_depth_validity(self, validity, previous_preparation, profile, roi_rect_int):
        added_align = 0.0
        if self.rendered_depth is not None and validity is not None:
            prepared = self.prepared_cache
            if isinstance(prepared, source_frames.NativePreparedCache) and prepared is previous_preparation:
                mask, failed = prepared.valid_mask, False
            else:
                with profile.stage('retain_depth_validity'), deferred_alignment_timer() as vat:
                    mask, failed = validity.complete()
                added_align = vat.elapsed
                if isinstance(prepared, source_frames.NativePreparedCache):
                    self.prepared_cache = None if failed else replace(prepared, valid_mask=mask)
            if failed:
                logger.warning('could not retain aligned focus validity')
                self.rendered_depth = None
            else:
                self.rendered_depth['valid_mask'] = mask
        elif validity is not None and isinstance(self.prepared_cache, source_frames.NativePreparedCache):
            self.prepared_cache = None
        if self.rendered_depth is not None:
            self.rendered_depth.update(method=self.algorithm, roi_rect=roi_rect_int)
            log_action('render.depth_retained', method=self.algorithm, roi=roi_rect_int, shape=list(self.rendered_depth['index'].shape),
                       reverse_order=self.rendered_depth['reverse_order'], parameters=self.rendered_depth['parameters'])
        return added_align

    def _run_admitted_body(self):
        self._raise_if_cancelled()
        started, profile = time.monotonic(), performance_profile.current()
        manual_cleanup, defect_repair = bool(self.defect_mask_path), self.roi_defect_repair
        _preflight_defect_mask(self.defect_mask_path, self.load_scale_factor, self.source_paths,
                               lambda: self.is_cancelled, require_matching_count=True, count=len(self.raw_images))
        alignment_time, registration_time, fusion_time, device_name = 0.0, 0.0, 0.0, "CPU"
        _raise_if_alpha_disallowed(self.raw_images, bool(self.alignment or self.preview or self.roi_rect is not None or not self.need_fusion))
        align_opts = (self.alignment, self.registration_parameters) + ((self._reverse_registration,) if 'openfocus' in self.alignment else ())
        need_registration = bool(self.alignment)
        can_reuse = (self.alignment_report is None and self.is_images_aligned and bool(self.aligned_images) and self.last_alignment_options == align_opts
                     and not manual_cleanup and not self.preview and (not self.auto_defect_repair or self.aligned_defect_repair is not None))
        if can_reuse and self.fusion_masks:
            from core.fusion_masks import has_alignment_geometry
            can_reuse = all(has_alignment_geometry(self.aligned_images[i]) for i in self.fusion_masks)
        lazy_fusion, retained_alignment = self.need_fusion and not self.preview and get_fusion(self.algorithm).streaming_sources, None
        from core._stream_worker_bridge import try_stream_render_align_fuse
        if (stream_hit := try_stream_render_align_fuse(self, manual_cleanup=manual_cleanup) if need_registration and not can_reuse else None) is not None:
            processed_images, fusion_result, device_name, fusion_time = stream_hit
            registration_performed, preparation_time = True, max(0.0, time.monotonic() - started - fusion_time)
        else:
            if need_registration and can_reuse:
                defect_repair = self.aligned_defect_repair
                if lazy_fusion or self._defer_warps: processed_images = list(self.aligned_images)
                else:
                    preferred = estimate_fusion_space(self.aligned_images, self.exposure_match) if self.need_fusion else 0
                    with profile.stage('materialize', resources=True), deferred_alignment_timer() as align_timer:
                        processed_images = materialize_frames(
                            self.aligned_images, lambda: self.is_cancelled, preferred_staging_bytes=preferred,
                            thread_count=self.thread_count, resource_preference=self.resource_preference, progress_callback=self.progress_signal.emit)
                    alignment_time += align_timer.elapsed
                    retained_alignment = [f if isinstance(f, source_frames.RetainedFrame) else None for f in self.aligned_images]
                registration_performed = self.alignment_reused = True
                self.registration_details = RegistrationDetails(reuse='session')
            else:
                processed_images, defect_repair, registration_performed, alignment_time, registration_time = self._prepare_render_sources(
                    need_registration, lazy_fusion, manual_cleanup, defect_repair, profile)
            self._raise_if_cancelled()
            with deferred_alignment_timer() as roi_align_timer: cropped_images, base_full_image, roi_rect_int = self._apply_roi_cropping(processed_images)
            alignment_time += roi_align_timer.elapsed
            preparation_time = max(0.0, time.monotonic() - started - alignment_time)
            fusion_result = None
            if self.need_fusion:
                self._raise_if_cancelled()
                aligned_depth = registration_performed or (roi_rect_int is not None and self.is_images_aligned)
                self.stage_signal.emit("fuse")
                spec = get_fusion(self.algorithm)
                render_depth, full_frame_roi = (not self.preview and spec.depth is not None and spec.depth.render_attached), (roi_rect_int is not None and spec.roi is None)
                fusion_images = processed_images if full_frame_roi or cropped_images is None else cropped_images
                roi_base = max(0, min(self.roi_base_index, len(processed_images) - 1)) if self.roi_mode == 'paste' and processed_images else None
                log_action('render.fusion_region', roi_rect=roi_rect_int, full_frame_roi=full_frame_roi, roi_base_index=roi_base,
                           alignment_reused=self.alignment_reused, alignment_computed=self.alignment_computed)
                previous_preparation = self.prepared_cache
                if isinstance(previous_preparation, source_frames.NativePreparedCache) and aligned_depth and not self.alignment_reused:
                    previous_preparation = self.prepared_cache = None
                validity, observer = None, nullcontext()
                if render_depth and aligned_depth:
                    validity = render_context.RenderAlignmentMask(fusion_images, roi_rect_int if full_frame_roi else None, lambda: self.is_cancelled)
                    observer = source_frames.observe_resolved_frames(validity.capture)
                self._deferred_alignment_time = self._fusion_preparation_time = 0.0
                with observer:
                    fusion_result, device_name, fusion_time = self._run_fusion(
                        fusion_images, should_cancel=lambda: self.is_cancelled, progress_callback=self._fusion_progress(len(fusion_images)),
                        **({'depth_crop': roi_rect_int} if full_frame_roi and render_depth else {}))
                preparation_time += self._fusion_preparation_time
                alignment_time += self._deferred_alignment_time
                self._raise_if_cancelled()
                alignment_time += self._resolve_depth_validity(validity, previous_preparation, profile, roi_rect_int)
                if full_frame_roi:
                    x, y, width, height = roi_rect_int
                    fusion_result = store_frame(fusion_result[y:y + height, x:x + width])
                if self.roi_mode == "paste" and base_full_image is not None and fusion_result is not None and roi_rect_int is not None:
                    fusion_result = self._apply_roi_pasting(fusion_result, base_full_image, roi_rect_int)
            else: self.stage_signal.emit('finalize')
        self._raise_if_cancelled()
        if self.alignment_computed and not self._ecc_recovery_applied:
            with profile.stage('alignment_cache_save'):
                self._save_cached_alignment(list(reversed(processed_images)) if self._reverse_registration else processed_images)
        self._raise_if_cancelled()
        result_details = {'shape': tuple(fusion_result.shape), 'dtype': str(fusion_result.dtype)} if fusion_result is not None else None
        if fusion_result is not None and profile.enabled:
            profile.set('render', output_shape=list(fusion_result.shape), output_dtype=str(fusion_result.dtype), device=device_name)
        logger.info("render final result device=%s alignment_reused=%s alignment_seconds=%.6f fusion_seconds=%.6f pixels=%s",
                    device_name, self.alignment_reused, alignment_time, fusion_time, result_details)
        if retained_alignment is not None:
            processed_images = [orig if orig is not None else img for orig, img in zip(retained_alignment, processed_images)]
        retained_bytes = sum(f.nbytes for f in processed_images if isinstance(f, source_frames.RetainedFrame))
        prepared_bytes = sum(f.nbytes for f in self.prepared_cache or ())
        if retained_bytes and retained_bytes + prepared_bytes > _frc.RETAINED_FRAME_LIMIT_BYTES:
            self.prepared_cache, prepared_bytes = None, 0
        if (self.retain_aligned_pixels and registration_performed and self.need_fusion and not self.preview
                and self.roi_rect is None and not manual_cleanup and self.alignment_report is None):
            processed_images = _frc.retain_aligned_frames(
                processed_images, should_cancel=lambda: self.is_cancelled,
                limit_bytes=max(0, _frc.RETAINED_FRAME_LIMIT_BYTES - prepared_bytes))
        self.fusion_details = self._pending_fusion_details if fusion_result is not None else None
        if self.fusion_details is not None and defect_repair is not None:
            self.fusion_details = replace(self.fusion_details, defect_repair=defect_repair)
        self.defect_repair = defect_repair
        self._raise_if_cancelled()
        self.render_timings = {
            'preparation_seconds': preparation_time, 'registration_stage_seconds': registration_time,
            'deferred_warp_seconds': max(0.0, alignment_time - registration_time),
            'finalization_seconds': max(0.0, time.monotonic() - started - preparation_time - alignment_time - fusion_time),
        }
        self.finished_signal.emit(processed_images, fusion_result, registration_performed, alignment_time, fusion_time, device_name)

    def _prepare_cache_identity(self):
        request = self.disk_cache
        if self._cache_identity_prepared or (not self._defer_warps and request.get("identity") is None):
            return
        identity = dict(request.get('identity') or {}) if self._defer_warps else request['identity']
        if self._reverse_registration:
            identity['registration_order'] = 'reverse-v1'
        if self.alignment_roi is not None:
            identity['alignment_roi'] = list(self.alignment_roi)
        identity['alignment_steps'], identity['registration_parameters'] = list(self.alignment), dict(self.registration_parameters)
        if self._defer_warps or 'openfocus' in self.alignment:
            identity['registration_backend'] = (
                OPENFOCUS_WIDE_ALIGNMENT_BACKEND
                if (self.alignment == ('openfocus',) or (not self._defer_warps and 'openfocus' in self.alignment))
                else PERSPECTIVE_PLAN_BACKEND)
        if self._defer_warps:
            identity.update(downscale_width=self.reg_downscale_width, scale_factor=request.get('scale_factor', 1.0),
                            frame_shape=request.get('frame_shape'))
            request['identity'], self._cache_identity_prepared = identity, True
            return
        request['align_options'] = self.alignment
        import hashlib
        digest = hashlib.sha256()
        for image in self._cache_source_images:
            self._raise_if_cancelled()
            digest.update(str((image.shape, image.dtype.str)).encode("ascii"))
            if image.flags.c_contiguous:
                digest.update(memoryview(image))
            else:
                for row in image:
                    self._raise_if_cancelled()
                    digest.update(memoryview(np.ascontiguousarray(row)))
        identity["source_pixels_sha256"], self._cache_identity_prepared = digest.hexdigest(), True

    def _run_cache_io(self, require_save, op_name, fn):
        request = self.disk_cache
        if (not request or (require_save and (not request.get("save", request.get("mode") == "save") or self.is_cancelled))
                or (not require_save and request.get("mode") != "load")
                or (self._defer_warps and (self.defect_mask_path or (require_save and self._alignment_plan is None)))):
            return None
        is_current = request.get("is_current", lambda: True)
        if require_save and not is_current():
            raise RegistrationCancelled()
        from utils import align_cache
        should_cancel = lambda: self.is_cancelled or not is_current()
        names = list(request.get('filenames') or [])
        names = list(reversed(names)) if self._reverse_registration else names
        aligned_args = (tuple(request.get("align_options") or ()), request.get("downscale_width"),
                        request.get("scale_factor", 1.0), request.get("frame_shape"))
        try:
            if should_cancel():
                raise RegistrationCancelled()
            self._prepare_cache_identity()
            return fn(align_cache, request, request.get("folder", ""), names, aligned_args, should_cancel)
        except RegistrationCancelled:
            raise
        except Exception:
            logger.exception("could not %s the alignment cache", op_name)
            return None

    def _load_cached_alignment(self):
        def _do(align_cache, request, folder, names, aligned_args, should_cancel):
            if self._defer_warps:
                if (hit := align_cache.load_alignment_plan(
                        folder, names, self._cache_source_images, identity=request.get("identity"),
                        with_dispatch=True, should_cancel=should_cancel)) is None:
                    return None
                plan, dispatch = hit
                from core.registration import apply_alignment_plan
                cached = apply_alignment_plan(self._cache_source_images, plan, defer_warps=True, should_cancel=lambda: self.is_cancelled)
                self._alignment_plan, reuse = plan, 'disk_plan'
            else:
                if (hit := align_cache.load_aligned(
                        folder, names, *aligned_args, identity=request.get("identity"), with_dispatch=True, should_cancel=should_cancel)) is None:
                    return None
                cached, dispatch = hit
                reuse = 'disk_pixels'
            if cached is None or len(cached) != len(self.raw_images):
                return None
            if should_cancel():
                raise RegistrationCancelled()
            self.registration_details = RegistrationDetails(dispatch, reuse)
            logger.debug("Registration cache hit — skipping alignment")
            return cached
        return self._run_cache_io(False, 'read', _do)

    def _save_cached_alignment(self, images) -> None:
        if not images:
            return
        def _do(align_cache, request, folder, names, aligned_args, should_cancel):
            dispatch = self.registration_details.dispatch if self.registration_details else ()
            if self._defer_warps:
                align_cache.save_alignment_plan(
                    folder, names, self._alignment_plan, self._cache_source_images,
                    identity=request.get("identity"), registration_dispatch=dispatch, should_cancel=should_cancel)
            else:
                align_cache.save_aligned(
                    folder, names, list(images), *aligned_args,
                    identity=request.get("identity"), registration_dispatch=dispatch, should_cancel=should_cancel)
        self._run_cache_io(True, 'write', _do)

    def _run_registration(self, images, should_cancel=None):
        started = time.monotonic()
        effective_roi = (_scale_roi(self.alignment_roi, self.raw_images[0].shape[:2], images[0].shape[:2])
                         if self.alignment_roi is not None and images and self.raw_images else self.alignment_roi)
        try:
            images, registration = _align_ordered(
                images, method=self.alignment, parameters=self.registration_parameters, downscale_width=self.reg_downscale_width,
                exposure_match=self.exposure_match, use_gpu=self.use_gpu, defer_warps=self._defer_warps,
                reversed_inputs=self._reverse_registration, alignment_roi=effective_roi,
                recover_ecc=self.need_fusion and 'ecc' in self.alignment, thread_count=self.thread_count,
                resource_preference=self.resource_preference,
                should_cancel=should_cancel, progress_callback=self.progress_signal.emit)
        except RejectedAlignmentFrame as error:
            if self.alignment_report is None:
                self.alignment_report = [{'method': error.method.lower(), 'status': 'failed',
                                          'frame_index': error.frame_index, 'reason': error.reason}]
            raise
        if recovery := registration.ecc_recovery_report:
            self._ecc_recovery_applied = True
            if self.alignment_report is None:
                if self._reverse_registration:
                    _adjust_reversed_report(recovery, len(images))
                self.alignment_report, self.alignment_report_provenance = recovery, 'fresh'
        self._alignment_plan = registration.alignment_plan if self._defer_warps else None
        self.registration_details = RegistrationDetails(getattr(registration, 'dispatch', ()))
        return images, time.monotonic() - started

    def _apply_roi_cropping(self, images):
        if self.roi_rect is None or not images:
            return None, None, None
        rx, ry, rw, rh = roi_rect_int = self._normalize_roi_rect(images[0].shape)
        base_full_image = None
        if self.roi_mode == "paste":
            idx = max(0, min(self.roi_base_index, len(images) - 1))
            base = images[idx] if self.fusion_color is None else self.fusion_color.frame(images[idx], idx)
            base_full_image = store_frame(resolve_frame(base, should_cancel=lambda: self.is_cancelled))
        return [source_frames.crop_frame(img, rx, ry, rw, rh, should_cancel=lambda: self.is_cancelled) for img in images], base_full_image, roi_rect_int

    def _normalize_roi_rect(self, image_shape):
        rx, ry, rw, rh = int(self.roi_rect.x()), int(self.roi_rect.y()), int(self.roi_rect.width()), int(self.roi_rect.height())
        from utils.validators import intersect_roi
        if (region := intersect_roi(rx, ry, rw, rh, image_shape[1], image_shape[0])) is None:
            raise ValueError(f"ROI ({rx}, {ry}, {rw}x{rh}) does not intersect the image {image_shape[1]}x{image_shape[0]}")
        return region

    def _fusion_progress(self, frame_count: int | None = None):
        preparing, target = False, int(frame_count or 0)
        def _emit(stage, flag, done, total):
            nonlocal preparing
            if flag is not None and preparing != flag:
                preparing = flag
                self.stage_signal.emit(stage)
            elif stage == 'mask' and done == 0:
                self.stage_signal.emit('mask')
            if target > 0 and (unit := int(total)) > 0: done, total = (0, target) if int(done) <= 0 else (target, target) if int(done) >= unit else (max(1 if target > 1 else 0, min(target - 1, (int(done) * target + unit // 2) // unit)), target)
            self.progress_signal.emit(done, total)
        tiles = lambda done, total: _emit('fuse', False, done, total)
        tiles.preparation, tiles.mask = (lambda done, total: _emit('prepare', True, done, total)), (lambda done, total: _emit('mask', None, done, total))
        return tiles

    def _run_fusion(self, images, should_cancel=None, progress_callback=None, depth_crop=None):
        self._deferred_alignment_time = 0.0
        started, spec, self.rendered_depth, domain_shape = time.monotonic(), get_fusion(self.algorithm), None, images[0].shape[:2]
        with deferred_alignment_timer() as align_timer:
            images, transparent = _crop_transparent_for_gui(images, should_cancel)
            geometry = images
            if self.fusion_color is not None:
                images = self.fusion_color.apply(images)
            fusion = self._build_fusion(self.algorithm, self.fusion_parameters,
                                        base_frame=self.base_frame, sort_mode=self.sort_mode, **self._tile_kwargs(self.algorithm))
            log_effective_fusion(fusion, images, origin='render', thread_count=self.thread_count,
                                 sharpen_output=self.sharpen_output, sharpen_strength=self.sharpen_strength,
                                 auto_defect_repair=self.auto_defect_repair, registration=self.alignment,
                                 registration_parameters=self.registration_parameters,
                                 registration_brightness_reference='last' if self.exposure_match else 'first',
                                 reverse_registration=self._reverse_registration)
            fusion.prepared_cache, fusion.retain_preparation = self.prepared_cache, self.retain_preparation
            if (self.retain_aligned_pixels and not self.preview and self.roi_rect is None
                    and not self.defect_mask_path and self.alignment_report is None):
                fusion.retain_aligned_pixels = _frc.within_retention_limit(images) and any(
                    isinstance(f, source_frames.ProcessedFrame) for f in images)
            profile = performance_profile.current()
            with profile.stage('prepare_input'):
                images, is_16bit = prepare_fusion_input(images, should_cancel)
            callbacks = {}
            if not self.preview and spec.depth is not None and spec.depth.render_attached:
                def capture(positions, scale):
                    try:
                        depth = render_context.store_rendered_focus(
                            positions, scale, domain_shape, crop=depth_crop, transparent=transparent, should_cancel=should_cancel)
                    except (OSError, MemoryError):
                        logger.warning('could not retain rendered focus positions', exc_info=True)
                        return
                    if depth is not None:
                        depth[0].flags.writeable = False
                        self.rendered_depth = {
                            'index': depth[0], 'valid_rect': depth[1], 'frame_count': len(images),
                            'reverse_order': fusion.descriptor.sort_frames and fusion.sort_mode == 'desc',
                            'parameters': dict(self.fusion_parameters),
                        }
                callbacks['focus_callback'] = capture
            if self.fusion_masks:
                from core.fusion_masks import mask_regions
                with profile.stage('fusion_mask_projection'):
                    callbacks['mask_regions'] = mask_regions(geometry, self.fusion_masks, should_cancel)
            if self.live_preview_sink is not None and not self.preview and not self.fusion_masks and spec.supports_live_preview:
                from core.fusion_live_preview import LiveFusionPreview
                callbacks['live_preview'] = LiveFusionPreview(self.live_preview_sink)
            fusion_started, warp_before_fusion = time.monotonic(), align_timer.elapsed
            with profile.stage('fusion', resources=True), profile.stage('fuse'):
                result = fusion.fuse(images, thread_count=self.thread_count, should_cancel=should_cancel,
                                     progress_callback=progress_callback, cpu_fallback_callback=self.cpu_fallback_signal.emit, **callbacks)
        preparation_wall = fusion_started - started
        preparation_warp = min(warp_before_fusion, preparation_wall)
        self._fusion_preparation_time = preparation_wall - preparation_warp
        raw_fusion_time = time.monotonic() - fusion_started
        fusion_warp = min(max(0.0, align_timer.elapsed - warp_before_fusion), raw_fusion_time)
        self._deferred_alignment_time, fusion_time = preparation_warp + fusion_warp, raw_fusion_time - fusion_warp
        if should_cancel is not None and should_cancel():
            raise RegistrationCancelled()
        self.stage_signal.emit('finalize')
        self.prepared_cache = fusion.prepared_cache
        if (details := self.registration_details) is not None and fusion.ecc_warp_device:
            if self.alignment_computed:
                devices = fusion.registration_warp_devices
                self.registration_details = replace(details, dispatch=tuple(
                    replace(s, warp=devices[s.method]) if s.method in devices else s for s in details.dispatch))
            elif details.reuse in ('session', 'disk_plan'):
                self.registration_details = replace(details, applied_warp=fusion.ecc_warp_device)
        result = sensor_cleanup.denoise_fused_frame(result, is_16bit=is_16bit, should_cancel=should_cancel) if self.sensor_denoise and result is not None else result
        if self.sharpen_output and result is not None:
            with profile.stage('sharpen'):
                result = _apply_optional_sharpen(result, True, self.sharpen_strength, self.thread_count, should_cancel)
        device = fusion.get_info()['device'] if spec.neural or spec.opencl else 'CPU'
        with profile.stage('finalize_output'):
            quantized = quantize_fuse_output(result, is_16bit)
            if transparent is not None:
                result = store_frame(restore_transparent_canvas(quantized, transparent))
            elif self.sharpen_output and self.sharpen_strength and quantized is result and result is not None and not is_mapped_frame(result):
                result = store_frame(result)
            else:
                result = quantized
        if (details := fusion.fusion_details) is not None:
            options = details.options + (
                ('sharpen_output', self.sharpen_output), ('sensor_denoise', self.sensor_denoise),
                ('defect_mask', bool(self.defect_mask_path)), ('auto_defect_repair', self.auto_defect_repair),
            ) + ((('fusion_mask_frames', len(self.fusion_masks)),) if self.fusion_masks else ()) + (
                (('sharpen_strength', self.sharpen_strength),) if self.sharpen_output else ())
            self._pending_fusion_details = replace(details, options=options)
        return result, device, fusion_time

    def _apply_roi_pasting(self, fusion_result, base_image, roi_rect_int):
        rx, ry, rw, rh = roi_rect_int
        ch, cw = min(fusion_result.shape[0], rh), min(fusion_result.shape[1], rw)
        patch = fusion_result[:ch, :cw]
        if base_image.ndim == 2:
            base_image[ry:ry + ch, rx:rx + cw] = patch
        else:
            base_image[ry:ry + ch, rx:rx + cw, :] = patch if patch.ndim == 3 else patch[:, :, None]
        return base_image


def _downscale_max_edge(image, max_edge: int):
    h, w = image.shape[:2]
    if max_edge and max(h, w) > max_edge:
        ratio = max_edge / max(h, w)
        return cv2.resize(image, (max(1, round(w * ratio)), max(1, round(h * ratio))), interpolation=cv2.INTER_AREA)
    return image


_EXPORTS = {
    'AlignedPreviewWorker': 'core._preview_workers',
    'RenderContextWorker': 'core._preview_workers',
    'ROIFramePreviewWorker': 'core._preview_workers',
    'ROIAlignmentWorker': 'core._preview_workers',
    '_BatchRetryTask': 'core._batch_workers',
    'AdaptiveSplitWorker': 'core._batch_workers',
    'BatchImportWorker': 'core._batch_workers',
    'BatchWorker': 'core._batch_workers',
    '_count_task_states': 'core._batch_workers',
    'trans_batch_progress': 'core._batch_workers',
    '_ExportMediaWorker': 'core._export_workers',
    'GifSaverWorker': 'core._export_workers',
    'PartialWriteError': 'core._batch_workers',
    'VideoSaverWorker': 'core._export_workers',
}


def __getattr__(name):
    """Lazy facade over the batch/export/preview worker modules (PEP 562)."""
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value


# Facade-resolved names (_EXPORTS) stay out of __all__ on purpose: ruff F822
# rejects __all__ entries that are not module-level definitions.
__all__ = ['PREVIEW_MIN_SIDE', 'PREVIEW_SCALE', 'RenderWorker', 'StackLoadWorker']
