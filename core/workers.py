from copy import deepcopy
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass, replace
from functools import partial
import os
import time
from typing import Optional

import cv2
import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal

from constants import (DEFAULT_THREAD_COUNT, TILE_BLOCK_SIZE, TILE_OVERLAP, TILE_THRESHOLD,
                       OPENFOCUS_WIDE_ALIGNMENT_BACKEND, PERSPECTIVE_PLAN_BACKEND)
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
from utils import dust_map, export_paths, output_sharpen as _output_sharpen, performance_profile, resource_path, scalebar, sensor_cleanup, watermark
from utils.export_paths import create_stack_directory, frame_export_name
from utils.image_utils import prepare_fusion_input, quantize_fuse_output, to_display_uint8
from utils.logging_setup import frame_details, get_logger, log_action, log_operation
from utils.output_sharpen import DEFAULT_SHARPEN_STRENGTH, validate_sharpen_strength
from utils.path_identity import PathIdentitySet, same_path
from utils.platform_utils import configure_native_worker_stack
from utils.sorting import natural_sort_key

logger = get_logger(__name__)

PREVIEW_SCALE = 0.5
PREVIEW_MIN_SIDE = 320

_LOADER_STATE_FIELDS = (
    'images', 'image_paths', 'px_size_um', 'source_exif', 'source_exifs',
    'source_icc_profile', 'source_icc_profiles', 'linear_dng_metadata',
    'failed_count', 'last_load_outcome', 'skipped_derived_count')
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
        raw = getattr(loader, 'last_load_outcome', None)
        text = str(msg or '')
        outcome = raw if isinstance(raw, str) and raw in LOAD_OUTCOMES else _LOAD_FAILURE_BY_MSG.get(
            text, 'preview_failed' if text.startswith('Could not load source preview:') else 'load_failed')
    details = {'load_outcome': outcome, 'source': source}
    if isinstance(failed_count, int) and failed_count > 0:
        details['failed_count'] = failed_count
    logger.warning("%s (%s): %s", warn_label, outcome, msg)
    return details


def _image_write_failure_text(exc):
    try:
        from utils.image_utils import ImageWriteError
        code = getattr(exc, "code", "") or "" if isinstance(exc, ImageWriteError) else ""
        if code and (text := trans.t("image_write_" + code)) != "image_write_" + code:
            return text
    except Exception:
        pass
    return str(exc)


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
                   resource_preference='balanced', should_cancel=None, progress_callback=None, **process_kwargs):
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
                                manual_cleanup=False, thread_count=0, resource_preference='balanced', progress_callback=None):
    staging = _processing_space(images) if manual_cleanup else 0
    preferred = (_processing_space(raw_images, steps_count) if steps_count else 0) + (
        estimate_fusion_space(raw_images, exposure_match) if need_fusion else 0)
    return materialize_frames(
        images, should_cancel, staging_bytes=staging, preferred_staging_bytes=preferred,
        thread_count=thread_count, resource_preference=resource_preference, progress_callback=progress_callback)


def _filter_excluded(paths, exclude_paths):
    return [p for p in paths if not any(same_path(p, ex) for ex in exclude_paths)] if exclude_paths else list(paths)


def _finalize_fused_output(result, *, sharpen, strength, thread_count, is_16bit, transparent, should_cancel):
    result = _apply_optional_sharpen(result, sharpen, strength, thread_count, should_cancel)
    return restore_transparent_canvas(quantize_fuse_output(result, is_16bit), transparent)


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


def _apply_manual_sensor_cleanup(images, mask_path, denoise, should_cancel, *, lazy=False, preview=False, raw_images=None):
    sensor_cleanup.require_sensor_cleanup_stack(images, mask_path, denoise, disk_backed=True)
    mask = sensor_cleanup.load_sensor_defect_mask(mask_path, cancel_callback=should_cancel) if mask_path else None
    if preview and mask is not None and any(f.shape[:2] != (mask.height, mask.width) for f in raw_images):
        raise ValueError('Sensor defect mask dimensions do not match the image')
    def _fn_for(image):
        image_mask = mask
        if preview and mask is not None and image.shape[:2] != (mask.height, mask.width):
            h, w = image.shape[:2]
            pixels = (cv2.resize(mask._pixels.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) > 0).astype(np.uint8)
            image_mask = sensor_cleanup.SensorDefectMask(w, h, float(pixels.mean()), pixels)
        return partial(sensor_cleanup.cleanup_sensor_image, defect_mask_path=image_mask, sensor_denoise=denoise, cancel_callback=should_cancel)
    return _map_stack_frames(images, should_cancel, _fn_for, lazy=lazy)


def _apply_flat_field_stack(images, reference_path, scale, should_cancel, *, lazy=False):
    white, _ = dust_map.load_flat_field_reference(reference_path, scale=scale)
    if should_cancel():
        raise RegistrationCancelled()
    gain = dust_map.compute_flat_field(white)
    return _map_stack_frames(images, should_cancel, lambda _img: lambda px: dust_map.apply_flat_field(px, gain), lazy=lazy)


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
                 thread_count: int = 0, resource_preference: str = "balanced", exclude_paths=(),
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


class RenderContextWorker(_BaseWorker):
    ready = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, processed_images, result, **context_kwargs):
        super().__init__()
        self.processed_images, self.result, self.context_kwargs = tuple(processed_images), result, deepcopy(context_kwargs)

    def run(self):
        from core.render_context import build_render_context
        def _exec():
            ctx = build_render_context(self.processed_images, self.result, should_cancel=lambda: self.is_cancelled, **self.context_kwargs)
            self._raise_if_cancelled()
            self.ready.emit(ctx)
        self._run_guard(
            _exec, on_cancel=lambda: self.failed.emit('CANCELLED: render context cancelled'),
            on_error=lambda exc: self.failed.emit(str(exc)),
            on_finally=lambda: setattr(self, 'processed_images', ()) or setattr(self, 'result', None) or setattr(self, 'context_kwargs', {}))


class ROIFramePreviewWorker(_BaseWorker):
    ready = pyqtSignal(object, object, object, object)
    failed = pyqtSignal(object, str)

    def __init__(self, frame, key, request, *, metadata=None):
        super().__init__()
        self.frame, self.key, self.request, self.metadata = frame, key, request, metadata
        self.next_request = None

    def run(self):
        from core.source_previews import render_source_region
        def _exec():
            image = resolve_frame(self.frame)
            self._raise_if_cancelled()
            pixels, rect = render_source_region(image, self.request[2], self.request[3], self.metadata)
            if not self.is_cancelled:
                self.ready.emit(self.key, self.request, pixels, rect)
        self._run_guard(_exec, on_error=lambda exc: self.failed.emit(self.key, str(exc)),
                        on_finally=lambda: setattr(self, 'frame', None))


class ROIAlignmentWorker(_BaseWorker):
    finished_signal = pyqtSignal(object, float)
    error_signal = pyqtSignal(str)

    def __init__(self, raw_images, reg_downscale_width=None, thread_count: int = DEFAULT_THREAD_COUNT,
                 resource_preference="balanced", alignment="ecc", registration_parameters=None,
                 exposure_match=False, reverse_registration=False, use_gpu=True,
                 alignment_roi=None, *, auto_defect_repair=False):
        super().__init__()
        self.raw_images, self.reg_downscale_width = raw_images, reg_downscale_width
        self.resource_preference, self.alignment = resource_preference, alignment
        self.registration_parameters = desktop_registration_parameters(alignment, registration_parameters)
        self.exposure_match, self.auto_defect_repair = bool(exposure_match), bool(auto_defect_repair)
        self.defect_repair, self.reverse_registration, self.use_gpu = None, bool(reverse_registration), bool(use_gpu)
        self.alignment_roi = tuple(int(v) for v in alignment_roi) if alignment_roi is not None else None
        self.thread_count = self._clamp_thread_count(thread_count)

    def run(self):
        def _exec(_op):
            with heavy_job(lambda: self.is_cancelled), scratch_directory():
                self._run_admitted()
        self._run_logged_job(
            "roi_alignment",
            dict(method=self.alignment, reg_downscale_width=self.reg_downscale_width,
                 thread_count=self.thread_count, resource_preference=self.resource_preference, **frame_details(self.raw_images)),
            _exec, on_cancel=lambda: self.error_signal.emit("CANCELLED: alignment cancelled"),
            on_error=lambda e: self.error_signal.emit(str(e)))

    def _run_admitted(self):
        started, inputs = time.time(), self.raw_images
        if self.auto_defect_repair:
            from utils.sensor_cleanup import repair_persistent_defects
            inputs, self.defect_repair = repair_persistent_defects(inputs, lambda: self.is_cancelled, return_report=True)
        if not alignment_steps(self.alignment):
            self._raise_if_cancelled()
            self.registration_details = RegistrationDetails()
            self.finished_signal.emit(inputs, time.time() - started)
            return
        if self.reverse_registration:
            inputs = list(reversed(inputs))
        aligned_images, registration = _align_ordered(
            inputs, method=self.alignment, parameters=self.registration_parameters,
            downscale_width=self.reg_downscale_width, exposure_match=self.exposure_match,
            use_gpu=self.use_gpu, defer_warps=True, reversed_inputs=self.reverse_registration,
            alignment_roi=self.alignment_roi, output_path=None, thread_count=self.thread_count,
            resource_preference=self.resource_preference, should_cancel=lambda: self.is_cancelled)
        self._raise_if_cancelled()
        self.registration_details = RegistrationDetails(getattr(registration, 'dispatch', ()))
        if self.reverse_registration:
            aligned_images = list(reversed(aligned_images))
        self.finished_signal.emit(aligned_images, time.time() - started)


class AlignedPreviewWorker(_BaseWorker):
    finished_signal = pyqtSignal(object, object)
    error_signal = pyqtSignal(object, str)

    def __init__(self, frames, *, alignment="ecc", registration_parameters=None, alignment_roi=None,
                 max_edge: int = 640, thread_count: int = DEFAULT_THREAD_COUNT, cache_key=None):
        super().__init__()
        self.frames, self.alignment = list(frames), alignment
        self.registration_parameters = (
            desktop_registration_parameters(alignment, registration_parameters) if alignment and alignment != "none" else {})
        self.alignment_roi = tuple(int(v) for v in alignment_roi) if alignment_roi is not None else None
        self.max_edge, self.cache_key = max(128, int(max_edge)), cache_key
        self.thread_count = self._clamp_thread_count(thread_count or 2, minimum=1, maximum=4)

    def run(self):
        def publish():
            aligned = self._compute()
            self._raise_if_cancelled()
            self.finished_signal.emit(self.cache_key, aligned)

        self._run_guard(publish, heavy=False, on_error=lambda exc: self.error_signal.emit(self.cache_key, str(exc)))

    def _compute(self):
        from core.source_frames import _small, display_image, ensure_preview
        self._raise_if_cancelled()
        if not self.frames:
            return []
        src_h, src_w = self.frames[0].shape[:2]
        proxies = []
        for frame in self.frames:
            self._raise_if_cancelled()
            preview = ensure_preview(frame, should_cancel=lambda: self.is_cancelled)
            if preview is None:
                preview = resolve_frame(frame, should_cancel=lambda: self.is_cancelled)
            proxies.append(np.ascontiguousarray(_small(display_image(preview), self.max_edge)))
        if len(proxies) < 2 or not self.alignment or self.alignment == "none":
            return proxies
        ph, pw = proxies[0].shape[:2]
        proxies = [p if p.shape[:2] == (ph, pw) else cv2.resize(p, (pw, ph), interpolation=cv2.INTER_AREA) for p in proxies]
        aligned = ImageRegistration(
            method=self.alignment, parameters=dict(self.registration_parameters), downscale_width=min(512, pw),
            accelerate_ecc=False, defer_warps=False,
            alignment_roi=_scale_roi(self.alignment_roi, (src_h, src_w), (ph, pw), clip_to_origin=True),
        ).process(proxies, thread_count=self.thread_count, should_cancel=lambda: self.is_cancelled)
        self._raise_if_cancelled()
        return [np.ascontiguousarray(resolve_frame(img, should_cancel=lambda: self.is_cancelled)) for img in aligned]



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
                 disk_cache=None, resource_preference='balanced', preview=False, sharpen_output=False,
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
                self.registration_parameters or self.defect_mask_path or self.sensor_denoise or self._reverse_registration):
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
                processed_images, self.defect_mask_path, self.sensor_denoise, lambda: self.is_cancelled,
                lazy=lazy_step, preview=self.preview, raw_images=self.raw_images)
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
        manual_cleanup, defect_repair = bool(self.defect_mask_path or self.sensor_denoise), self.roi_defect_repair
        _preflight_defect_mask(self.defect_mask_path, self.load_scale_factor, self.source_paths,
                               lambda: self.is_cancelled, require_matching_count=True, count=len(self.raw_images))
        alignment_time = registration_time = fusion_time = 0.0
        device_name = "CPU"
        _raise_if_alpha_disallowed(self.raw_images, bool(self.alignment or self.preview or self.roi_rect is not None or not self.need_fusion))
        align_opts = (self.alignment, self.registration_parameters) + ((self._reverse_registration,) if 'openfocus' in self.alignment else ())
        need_registration = bool(self.alignment)
        can_reuse = (self.alignment_report is None and self.is_images_aligned and bool(self.aligned_images)
                     and self.last_alignment_options == align_opts and not manual_cleanup and not self.preview
                     and (not self.auto_defect_repair or self.aligned_defect_repair is not None))
        if can_reuse and self.fusion_masks:
            from core.fusion_masks import has_alignment_geometry
            can_reuse = all(has_alignment_geometry(self.aligned_images[i]) for i in self.fusion_masks)
        lazy_fusion, retained_alignment = self.need_fusion and not self.preview and get_fusion(self.algorithm).streaming_sources, None
        if need_registration and can_reuse:
            defect_repair = self.aligned_defect_repair
            if lazy_fusion or self._defer_warps:
                processed_images = list(self.aligned_images)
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
        with deferred_alignment_timer() as roi_align_timer:
            cropped_images, base_full_image, roi_rect_int = self._apply_roi_cropping(processed_images)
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
                    fusion_images, should_cancel=lambda: self.is_cancelled, progress_callback=self._fusion_progress(),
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
        else:
            self.stage_signal.emit('finalize')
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
                            frame_shape=request.get('frame_shape'), brightness_reference='last' if self.exposure_match else 'first')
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
                or (self._defer_warps and (self.defect_mask_path or self.sensor_denoise or (require_save and self._alignment_plan is None)))):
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

    def _fusion_progress(self):
        preparing = False
        def _emit(stage, flag, done, total):
            nonlocal preparing
            if flag is not None and preparing != flag:
                preparing = flag
                self.stage_signal.emit(stage)
            elif stage == 'mask' and done == 0:
                self.stage_signal.emit('mask')
            self.progress_signal.emit(done, total)
        tiles = lambda done, total: _emit('fuse', False, done, total)
        tiles.preparation = lambda done, total: _emit('prepare', True, done, total)
        tiles.mask = lambda done, total: _emit('mask', None, done, total)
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
                    and not self.defect_mask_path and not self.sensor_denoise and self.alignment_report is None):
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


class BatchImportWorker(_BaseWorker):
    """Decode folders for the batch dialog without touching the GUI thread."""

    folder_loaded = pyqtSignal(str, object)
    folders_loaded = pyqtSignal(object)
    stack_loaded = pyqtSignal(str, object, str)

    def __init__(self, mode: str, folder_paths=None, folder_path=None, scale_factor: float = 1.0,
                 sort_by: str = 'filename', thread_count: int = 0, resource_preference: str = "balanced",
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
        if first is None and not self.is_cancelled:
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
        from core.video_import import VideoDecodeSession, extract_video_thumbnail, is_video_file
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
                        source, first = 'video', extract_video_thumbnail(
                            folder, self.scale_factor, lambda: self.is_cancelled, session=video_session, max_edge=60)
                    else:
                        listing = sorted(loader.folder_image_files(folder, excluded), key=lambda item: natural_sort_key(item[0]))
                        candidates = len(listing)
                        for _, path in listing:
                            if self.is_cancelled:
                                break
                            first, decode_error = self._decode_bounded_thumbnail(path)
                            if first is not None:
                                break
                            error = error or decode_error
                except Exception as exc:
                    logger.warning('batch folder thumbnail failed: %s', folder, exc_info=True)
                    first, error = None, exc
                if first is None:
                    if failed_count == 0 or (failure is None and error is not None):
                        details = {'load_outcome': 'no_supported_files' if candidates == 0 else 'preview_failed',
                                   'source': source}
                        if candidates is not None:
                            details['file_count'] = candidates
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


class BatchWorker(_BaseWorker):
    """批处理工作线程"""

    progress_updated = pyqtSignal(int, int, str)
    finished = pyqtSignal(dict)
    error = pyqtSignal(str)

    def __init__(self, folder_paths, output_type, output_path, processing_settings, reg_downscale_width=None,
                 tile_enabled=None, tile_block_size=None, tile_overlap=None, tile_threshold=None, thread_count: int = 4,
                 ai_batch_size: int = 2, import_mode="multiple_folders", split_method=None, split_param=None,
                 single_folder_images_with_times=None, use_gpu: bool = True, exposure_match: bool = False,
                 resource_preference="balanced", runtime_settings=None, registration_parameters=None, *,
                 retry_tasks=None, previous_artifacts=()):
        super().__init__()
        self.resource_preference, self.output_type, self.output_path = resource_preference, output_type, output_path
        self._retry_tasks = retry_tasks
        self.folder_paths = [t.data for t in retry_tasks] if retry_tasks is not None and import_mode == 'multiple_folders' else list(folder_paths)
        settings = processing_settings or {}
        self.processing_settings = deepcopy({k: v for k, v in settings.items() if k != 'frozen_stacks'})
        self._frozen_stacks = [list(s) for s in (settings['frozen_stacks'] or ())] if 'frozen_stacks' in settings else None
        self._excluded_frame_paths = PathIdentitySet((
            self.processing_settings.get('flat_field_path', ''),
            self.processing_settings.get('defect_mask_path', ''), *previous_artifacts))
        self._strip_exif = bool(self.processing_settings.get('strip_exif', False))
        self.written_paths, self.aligned_stacks, self.task_results, self._task_artifacts, self._task_failures = [], [], [], [], []
        self._folder_load_outcome = None
        self._source_icc_profile, self._linear_dng_metadata = b"", None
        self.import_mode, self.split_method, self.split_param = import_mode, split_method, split_param
        self.single_folder_images_with_times, self.use_gpu = single_folder_images_with_times or [], bool(use_gpu)
        self.runtime_settings = {**(self.processing_settings.get('runtime_settings') or {}), **(runtime_settings or {})}
        self.registration_parameters = desktop_registration_parameters(
            self.processing_settings.get('alignment', self.processing_settings.get('reg_methods', ())),
            registration_parameters if registration_parameters is not None else self.processing_settings.get('registration_parameters'))
        self.sharpen_strength = validate_sharpen_strength(self.runtime_settings.get('sharpen_strength', DEFAULT_SHARPEN_STRENGTH))
        self.image_loader = image_loader.ImageStackLoader()
        self.image_loader.should_cancel = lambda: self.is_cancelled
        self._init_pipeline_options(
            reg_downscale_width=reg_downscale_width, tile_enabled=tile_enabled, tile_block_size=tile_block_size,
            tile_overlap=tile_overlap, tile_threshold=tile_threshold, ai_batch_size=ai_batch_size, use_gpu=use_gpu,
            exposure_match=self.runtime_settings.get('exposure_match', exposure_match),
            exposure_reference_index=self.runtime_settings.get('exposure_reference_index'),
            exposure_match_rgb=self.runtime_settings.get('exposure_match_rgb', False),
            resource_preference=resource_preference, thread_count=thread_count, min_batch=2)

    def _registration_width(self, images) -> int | None:
        ratio = self.processing_settings.get('reg_scale_percent', 100)
        if ratio is None or int(ratio) >= 100:
            return self.reg_downscale_width
        try:
            widest = max(int(img.shape[1]) for img in images)
        except Exception:
            return self.reg_downscale_width
        return max(64, int(round(widest * int(ratio) / 100.0)))

    def _frame_exif(self, path, cached=None):
        if self._strip_exif:
            return b''
        return cached if cached is not None else (image_loader._read_exif_bytes(path) if path else b'')

    def _sync_loader_metadata(self, paths):
        self._source_icc_profile = image_loader.common_icc_profile(paths)
        self.image_loader.px_size_um = image_loader._consistent_px_size_um([scalebar.detect_px_size_um(p) for p in paths])

    def _save_image(self, path: str, image, extension: str, scale_cfg=None,
                    watermark_cfg=None, exif=b'', ome_metadata=None, icc_profile=None) -> bool:
        self._raise_if_cancelled()
        ext = extension.lower().lstrip('.')
        params = ([cv2.IMWRITE_JPEG_QUALITY, max(0, min(100, int(self.processing_settings.get('jpg_quality', 100))))]
                  if ext in ('jpg', 'jpeg', 'jpe', 'jfif') else [])
        with log_operation("batch_image_write", path=path, extension=extension,
                           parameters=params, shape=image.shape, dtype=str(image.dtype)) as operation:
            try:
                from utils.image_utils import imwrite_auto
                should_cancel = lambda: self.is_cancelled
                image = _burn_frame_annotations(resolve_frame(image), scale_cfg=scale_cfg, watermark_cfg=watermark_cfg, should_cancel=should_cancel)
                is_dng = ext == 'dng'
                profile = b'' if is_dng else (self._source_icc_profile if icc_profile is None else icc_profile)
                def write_image(staging):
                    return imwrite_auto(
                        staging, image, params, exif=exif, icc_profile=profile, strip_exif=self._strip_exif,
                        linear_dng_metadata=self._linear_dng_metadata if is_dng else None,
                        linear_dng_px_size_um=getattr(self.image_loader, 'px_size_um', None) if is_dng else None)
                if ome_metadata is not None and ext not in ('tif', 'tiff'):
                    from core.ome_tiff import publish_ome_image_with_sidecar
                    path, sidecar = publish_ome_image_with_sidecar(path, write_image, ome_metadata, should_cancel)
                    self._task_artifacts.append(sidecar)
                else:
                    if ome_metadata is not None:
                        from core.ome_tiff import write_ome_image
                        writer = lambda staging: write_ome_image(staging, image, ome_metadata, profile)
                    else:
                        writer = write_image
                    path = export_paths.publish_unique(path, writer, should_cancel=should_cancel)
            except RegistrationCancelled:
                operation.cancel()
                raise
            except InterruptedError as exc:
                operation.cancel()
                raise RegistrationCancelled() from exc
            except Exception as exc:
                operation.fail()
                self._task_failures.append({'path': path, 'error': _image_write_failure_text(exc)})
                return False
            self._task_artifacts.append(path)
            self._excluded_frame_paths.add(path)
            return True

    def _build_ome_tasks(self, listing_errors, missing_groups):
        from core.ome_tiff import OmeGroup, inspect_ome_tiff
        if self.processing_settings.get('format', 'png').lstrip('.').lower() not in ('png', 'jpg', 'jpeg', 'bmp', 'tif', 'tiff'):
            raise ValueError(trans.t('batch_ome_format_error'))
        retry_by_source = None
        if self._retry_tasks is not None:
            retry_by_source = {}
            for retry in self._retry_tasks:
                groups = retry_by_source.setdefault(retry.paths[0], [])
                if isinstance(retry.data, OmeGroup):
                    groups.append(retry.data)
        tasks = []
        for path in (self.folder_paths if retry_by_source is None else retry_by_source):
            requested = retry_by_source[path] if retry_by_source is not None else ()
            try:
                groups = (g for item in inspect_ome_tiff(path, lambda: self.is_cancelled) for g in item.groups())
                if requested:
                    by_name = {g.name: g for g in groups if g.name in {r.name for r in requested}}
                    for g in requested:
                        if (refreshed := by_name.get(g.name)) is None:
                            missing_groups[path, g.name] = KeyError(g.name)
                        tasks.append((g.name, refreshed or g))
                else:
                    tasks.extend((g.name, g) for g in groups)
            except RegistrationCancelled:
                break
            except Exception as exc:
                listing_errors[path] = exc
                tasks.extend((g.name, g) for g in requested) if requested else tasks.append((os.path.basename(path), path))
        return tasks

    def run(self):
        """Run all input modes with identical terminal-state accounting."""
        from core.ome_tiff import OmeGroup
        from core.video_import import VideoDecodeSession, is_video_file
        from tifffile import TiffFile
        ome, ome_reader_path, video_session, listing_errors, missing_groups = self.import_mode == 'ome_tiff', None, None, {}, {}
        settings = dict(
            method=self.processing_settings.get('fusion_method'), parameters=self.processing_settings.get('fusion_params'),
            registration=self.processing_settings.get('alignment', self.processing_settings.get('reg_methods', ())),
            registration_parameters=self.registration_parameters, output_type=self.output_type, output_path=self.output_path,
            runtime_settings=self.runtime_settings, folder_count=len(self.folder_paths), import_mode=self.import_mode,
            split_method=self.split_method, split_param=self.split_param, **self._pipeline_log_fields())
        with log_operation("batch", **settings) as operation, ExitStack() as ome_readers, ExitStack() as video_stack:
            try:
                if self.processing_settings.get('group_size', 0) and self.import_mode != 'multiple_folders':
                    raise ValueError('Grouped fusion supports multiple folder mode only; split mode preloads frames')
                split, stacks, source = self.import_mode == 'single_folder', None, None
                if ome:
                    tasks = self._build_ome_tasks(listing_errors, missing_groups)
                elif self._retry_tasks is not None:
                    tasks = [(t.name, t.data) for t in self._retry_tasks]
                    source = self._retry_tasks[0].split_source if split else None
                elif split:
                    stacks = self._split_images_for_processing()
                    source = os.path.dirname(stacks[0][0][0]) if stacks and stacks[0] else ''
                    tasks = [(f'{os.path.basename(source)}_{i + 1:03d}', stack) for i, stack in enumerate(stacks)]
                else:
                    tasks = [(os.path.splitext(os.path.basename(p))[0] if os.path.isfile(p) and is_video_file(p)
                              else os.path.basename(os.path.normpath(p)), p) for p in self.folder_paths]
                if not ome and not (split and self._retry_tasks is not None):
                    self._refuse_earlier_result_as_input(stacks if split else None, listing_errors)
                total, retry_tasks = len(tasks), []
                for index, (name, data) in enumerate(tasks):
                    task = {'name': name, 'status': 'not_started', 'artifacts': [], 'failures': []}
                    self.task_results.append(task)
                    if self.is_cancelled:
                        continue
                    self._task_artifacts, self._task_failures, self._linear_dng_metadata = task['artifacts'], task['failures'], None
                    self._folder_load_outcome = None
                    self._task_progress = (index, total)
                    self.progress_updated.emit(index, total, trans_batch_progress(index + 1, total, name))
                    group = data if ome and isinstance(data, OmeGroup) else None
                    source_path = group.series.source if group else (source if split else data)
                    with log_operation("batch_folder", task_name=name, folder=source_path, index=index, total=total) as folder_op:
                        try:
                            if not split and source_path in listing_errors:
                                raise listing_errors[source_path]
                            if group is not None and (source_path, name) in missing_groups:
                                raise missing_groups[source_path, name]
                            with heavy_job(lambda: self.is_cancelled), scratch_directory(separate=True):
                                if split:
                                    if self.processing_settings.get('format', 'png').lstrip('.').lower() == 'dng':
                                        self._source_icc_profile = b''
                                    else:
                                        self._sync_loader_metadata(list(dict.fromkeys(item[0] for item in data)))
                                    self._process_single_stack(data, self._get_output_path_for_single_folder(source), name, index)
                                elif group is not None:
                                    if source_path != ome_reader_path:
                                        ome_readers.close()
                                        ome_reader_path = None
                                        ome_reader = ome_readers.enter_context(TiffFile(source_path))
                                        ome_reader_path = source_path
                                    self._process_ome_group(ome_reader, group, name, index)
                                elif os.path.isfile(data) and is_video_file(data):
                                    video_session = video_session or video_stack.enter_context(VideoDecodeSession())
                                    self.process_single_video(data, video_session=video_session)
                                else:
                                    self.process_single_folder(data)
                                self._raise_if_cancelled()
                            task['status'] = 'success'
                        except RegistrationCancelled:
                            folder_op.cancel()
                            self.is_cancelled, task['status'] = True, 'cancelled'
                        except Exception as exc:
                            from utils.report_bundle import LOAD_OUTCOMES
                            details = {}
                            if (outcome := self._folder_load_outcome) in LOAD_OUTCOMES:
                                details['load_outcome'] = outcome
                                if (failed := getattr(self.image_loader, 'failed_count', 0)) > 0:
                                    details['failed_count'] = failed
                            folder_op.fail(exc, **details)
                            task['status'] = 'partial' if task['artifacts'] else 'failed'
                            task['error'] = str(exc) + (f'\n{exc.source_name}' if isinstance(exc, RejectedAlignmentFrame) and exc.source_name else '')
                            if split:
                                if data and all(item[0] for item in data):
                                    retry_tasks.append(_BatchRetryTask(name, data, tuple(dict.fromkeys(item[0] for item in data)), split_source=source))
                            else:
                                retry_tasks.append(_BatchRetryTask(name, data, (source_path,), not ome and (not is_video_file(source_path) or os.path.isdir(source_path))))
                    self.progress_updated.emit(index + 1, total, trans_batch_progress(index + 1, total, name))
                counts = _count_task_states(self.task_results, total)
                if counts['failed'] or counts['partial']:
                    operation.fail()
                if self.is_cancelled:
                    operation.cancel()
                self.finished.emit({
                    'success': counts['success'], 'total': total,
                    'failed': [f"{t['name']}: {t['error']}" for t in self.task_results if 'error' in t],
                    'cancelled': self.is_cancelled, 'outputs': list(self.written_paths),
                    'aligned_stacks': [item for item in self.aligned_stacks if item['files']],
                    'watermark_outputs': bool(self._stack_watermark('output')),
                    'retry_tasks': retry_tasks if not self.is_cancelled else [],
                    'tasks': list(self.task_results), 'counts': counts,
                })
            except Exception as exc:
                operation.fail()
                self.error.emit(str(exc))

    def _process_ome_group(self, tif, group, name, index):
        from core.ome_tiff import load_ome_group
        scale = float(self.processing_settings.get('load_scale_factor', 1.0))
        entries, self._source_icc_profile, x_scale, y_scale, transposed = load_ome_group(tif, group, scale, lambda: self.is_cancelled)
        physical_x = group.series.physical_sizes.get('Y' if transposed else 'X')
        micrometres = physical_x.as_micrometres() if physical_x else None
        self.image_loader.px_size_um = micrometres * scale / x_scale if micrometres else None
        self._process_single_stack(entries, self._get_output_path_for_single_folder(os.path.dirname(group.series.source)),
                                   name, index, ome_group=group, ome_transform=(x_scale, y_scale, transposed))

    def _refuse_earlier_result_as_input(self, stacks, listing_errors):
        method = self.processing_settings.get('fusion_method')
        if not method or method == 'none':
            return
        if existing := export_paths.batch_result_among_inputs(
                () if stacks is not None else self.folder_paths,
                [[item[0] for item in stack] for stack in stacks] if stacks is not None else None,
                self.output_type, self.output_path, self.processing_settings.get('format', 'png'),
                exclude_paths=self._excluded_frame_paths, prefix=self.processing_settings.get('output_name_prefix') or '',
                template=self.processing_settings.get('output_filename_template') or '', listing_errors=listing_errors):
            raise ValueError(trans.t('batch_result_is_input').format(path=existing))

    def _is_correction_reference(self, path) -> bool:
        return any(same_path(path, ref) for ref in (
            self.processing_settings.get('flat_field_path', ''), self.processing_settings.get('defect_mask_path', '')) if ref)

    def _resolve_tile_kwargs(self, method: str) -> dict:
        return self._tile_kwargs(method, runtime=self.runtime_settings)

    def _split_images_for_processing(self):
        keep = lambda item: not self._is_correction_reference(item[0])
        if self._frozen_stacks is not None:
            if not self._frozen_stacks or any(not stack for stack in self._frozen_stacks):
                raise ValueError('Frozen batch plan contains no frames')
            if any(not keep(item) for stack in self._frozen_stacks for item in stack):
                raise ValueError('Frozen batch plan contains a correction reference')
            return self._frozen_stacks
        entries = [item for item in self.single_folder_images_with_times if keep(item)]
        if not entries:
            return [[]] if self.single_folder_images_with_times else []
        if self.split_method in ("count", "time_threshold"):
            fn = self.image_loader.split_by_count if self.split_method == "count" else self.image_loader.split_by_time_threshold
            return fn(entries, self.split_param or (5 if self.split_method == "count" else 5.0))
        if self.split_method == "adaptive":
            return self.image_loader.split_adaptive(entries, thread_count=self.thread_count)
        if self.split_method == "exposure":
            from core.exposure_split import split_by_exposure
            return split_by_exposure(entries, ev_step=float(self.split_param or (1.0 / 3.0)))
        return [entries]

    def _stack_scale_cfg(self, target='output') -> Optional[dict]:
        cfg = dict(self.processing_settings.get('scale_bar') or {})
        if not cfg or not scalebar.applies_to(cfg.pop('target', 'all'), target):
            return None
        manual, detected = float(cfg.pop('manual_px_um', 0) or 0), getattr(self.image_loader, 'px_size_um', None)
        scale = float(self.processing_settings.get('load_scale_factor', 1.0))
        if not (px_um := manual / scale if manual > 0 else (detected / scale if detected else None)):
            return None
        cfg['px_um'] = px_um
        return cfg

    def _stack_watermark(self, target='output') -> Optional[dict]:
        raw = self.processing_settings.get('watermark')
        if not isinstance(raw, dict):
            return None
        if any(item in raw for item in watermark.TARGETS):
            cfg = watermark.safe_config(raw.get(target))
        elif target in (raw.get('targets') or ()):
            cfg = watermark.safe_config({k: raw.get(k, d) for k, (_a, d) in watermark.ATTRS.items()})
        else:
            return None
        return cfg.to_dict() if cfg is not None else None

    def _load_linear_raw_checked(self, raw_paths, scale):
        self.image_loader.should_cancel = lambda: self.is_cancelled
        ok, msg, images, names = self.image_loader.load_linear_raw_stack(
            raw_paths, scale_factor=scale, thread_count=self.thread_count,
            resource_preference=getattr(self, 'resource_preference', 'balanced'))
        self._folder_load_outcome = getattr(self.image_loader, 'last_load_outcome', None)
        self._raise_if_cancelled()
        if not ok or not images or getattr(self.image_loader, 'linear_dng_metadata', None) is None:
            raise ValueError(msg or 'Linear DNG export requires matching camera RAW frames')
        self._linear_dng_metadata, self._source_icc_profile = self.image_loader.linear_dng_metadata, b''
        return images, names

    def _log_batch_fusion(self, fusion, frames, *, origin, steps, registration_width, **extra):
        runtime, settings = self.runtime_settings, self.processing_settings
        log_effective_fusion(
            fusion, frames, origin=origin, thread_count=self.thread_count,
            registration=steps, registration_parameters=self.registration_parameters,
            registration_downscale_width=registration_width,
            registration_brightness_reference='last' if self.exposure_match else 'first',
            sharpen_output=bool(runtime.get('sharpen_output', False)), sharpen_strength=self.sharpen_strength,
            sensor_denoise=bool(settings.get('sensor_denoise', False)),
            defect_mask=bool(settings.get('defect_mask_path', '')), flat_field=bool(settings.get('flat_field_path', '')),
            load_scale_factor=float(settings.get('load_scale_factor', 1.0)), **extra)

    def _align_batch_frames(self, images, alignment, *, defer_warps, reverse=False):
        reg_width = self._registration_width(images)
        if reverse:
            images = list(reversed(images))
        aligned, _ = _align_ordered(
            images, method=alignment, parameters=self.registration_parameters, downscale_width=reg_width,
            exposure_match=self.exposure_match, use_gpu=self.use_gpu, defer_warps=defer_warps, reversed_inputs=reverse,
            thread_count=self.thread_count, resource_preference=self.resource_preference, should_cancel=lambda: self.is_cancelled)
        if reverse:
            aligned = list(reversed(aligned))
        return aligned, reg_width

    def _run_batch_fusion(self, fusion, method, params, frames, *, origin, steps, registration_width,
                          prepare_cancel=None, log_extra=None):
        self._log_batch_fusion(fusion, frames, origin=origin, steps=steps,
                               registration_width=registration_width, **(log_extra or {}))
        fusion_input, is_16bit = prepare_fusion_input(frames, prepare_cancel)
        return self._fuse_one_stack(fusion, method, fusion_input, params), is_16bit

    def _process_single_stack(self, stack_images_with_times, output_dir, stack_name, stack_index, *, ome_group=None, ome_transform=None):
        """Process one stack produced by splitting a folder."""
        stack_images_with_times = [item for item in stack_images_with_times if not self._is_correction_reference(item[0])]
        settings, runtime = self.processing_settings, self.runtime_settings
        output_format = settings.get('format', 'png').lstrip('.').lower()
        needs_linear_reload = (output_format == 'dng' and self._linear_dng_metadata is None)
        images = [] if needs_linear_reload else [item[1] for item in stack_images_with_times]
        alignment = settings.get('alignment', settings.get('reg_methods', ()))
        with log_operation("batch_stack", stack_name=stack_name, stack_index=stack_index,
                           method=settings.get('fusion_method'), parameters=settings.get('fusion_params'),
                           registration=alignment, registration_parameters=self.registration_parameters,
                           **(frame_details(images) if not needs_linear_reload else {"frame_count": len(stack_images_with_times)})) as operation:
            try:
                original_paths = [item[0] for item in stack_images_with_times]
                export_names = [item[3] if len(item) > 3 else item[0] for item in stack_images_with_times]
                frame_exifs = [item[4] if len(item) > 4 else None for item in stack_images_with_times]
                frame_profiles = [item[5] if len(item) > 5 else None for item in stack_images_with_times]
                result_profile = self._source_icc_profile
                self._raise_if_cancelled()
                if not stack_images_with_times:
                    raise ValueError('No frames to process')
                method = settings.get('fusion_method')
                single_ome_plane = ome_group is not None and len(stack_images_with_times) == 1
                if method and method != 'none' and len(stack_images_with_times) < 2 and not single_ome_plane:
                    raise ValueError('Fusion requires at least two frames')
                scale = float(settings.get('load_scale_factor', 1.0))
                if needs_linear_reload:
                    if not original_paths or any(not p for p in original_paths):
                        raise ValueError('Linear DNG export requires matching camera RAW source files')
                    images, linear_names = self._load_linear_raw_checked(original_paths, scale)
                    if linear_names and len(linear_names) == len(export_names):
                        export_names = linear_names
                    if len(loader_exifs := tuple(getattr(self.image_loader, 'source_exifs', ()) or ())) == len(images):
                        frame_exifs = [ex if ex is not None else lex for ex, lex in zip(frame_exifs, loader_exifs)]
                    frame_profiles, result_profile = [b''] * len(images), b''
                steps = () if single_ome_plane else alignment_steps(alignment)
                mask_path, denoise = settings.get('defect_mask_path', ''), bool(settings.get('sensor_denoise', False))
                reference, has_method = settings.get('flat_field_path', ''), bool(method and method != 'none')
                lazy_fusion = ((not has_method or get_fusion(method).streaming_sources) and all(s in ('openfocus', 'homography', 'ecc') for s in steps))
                aligned_images = (list(images) if lazy_fusion else _materialize_pipeline_stack(
                    images, images, lambda: self.is_cancelled, need_fusion=has_method,
                    exposure_match=self.exposure_match, steps_count=len(steps), manual_cleanup=bool(mask_path or denoise or reference)))
                _preflight_defect_mask(mask_path, scale, original_paths, lambda: self.is_cancelled)
                if mask_path or denoise:
                    aligned_images = _apply_manual_sensor_cleanup(aligned_images, mask_path, denoise, lambda: self.is_cancelled, lazy=lazy_fusion)
                if reference and any(img.ndim == 3 and img.shape[2] == 4 for img in images):
                    raise ValueError('Flat-field correction is not supported for transparent input')
                if reference:
                    aligned_images = _apply_flat_field_stack(aligned_images, reference, scale, lambda: self.is_cancelled, lazy=lazy_fusion)
                _raise_if_alpha_disallowed(images, bool(
                    steps or not has_method or output_format != 'png' or settings.get('scale_bar') or settings.get('save_aligned', False)))
                registration_width, reverse_reg = None, _ordered_openfocus_registration(alignment, method, runtime.get('sort_mode', 'asc'))
                if steps:
                    aligned_images, registration_width = self._align_batch_frames(aligned_images, alignment, defer_warps=lazy_fusion, reverse=reverse_reg)
                fusion_method, result, aligned_for_export = (None if method == "none" else method), None, list(aligned_images)
                save_aligned, sharpen = bool(settings.get('save_aligned', False)), bool(runtime.get('sharpen_output', False))
                if fusion_method and single_ome_plane:
                    result = _apply_optional_sharpen(resolve_frame(aligned_images[0]), sharpen, self.sharpen_strength, self.thread_count, lambda: self.is_cancelled)
                elif fusion_method:
                    fusion_params = resolve_fusion_parameters(fusion_method, settings.get('fusion_params'))
                    if not save_aligned:
                        aligned_for_export = None
                    color_frames, transparent = _crop_transparent_for_gui(aligned_images, lambda: self.is_cancelled)
                    if any(f.dtype == np.uint16 for f in color_frames) and ome_group is None:
                        from core.fusion_color import plan_fusion_colors
                        read_profiles = {}
                        for idx, (path, source) in enumerate(zip(original_paths, images)):
                            if frame_profiles[idx] is None and path:
                                self._raise_if_cancelled()
                                key = path, getattr(source, 'page', None)
                                frame_profiles[idx] = read_profiles.setdefault(key, image_loader._read_icc_profile(*key))
                        if (color := plan_fusion_colors(color_frames, frame_profiles)) is not None:
                            color_frames, result_profile = color.apply(color_frames), color.output_profile
                    fusion = self._build_fusion(fusion_method, fusion_params, base_frame=runtime.get('base_frame', 'none'),
                                                sort_mode=runtime.get('sort_mode', 'asc'), **self._resolve_tile_kwargs(fusion_method))
                    if aligned_for_export is None:
                        del aligned_images
                    fused, is_16bit = self._run_batch_fusion(
                        fusion, fusion_method, fusion_params, color_frames, origin='batch', steps=steps,
                        registration_width=registration_width if steps else None, prepare_cancel=lambda: self.is_cancelled,
                        log_extra={'reverse_registration': reverse_reg if steps else False})
                    result = _finalize_fused_output(
                        fused, sharpen=sharpen, strength=self.sharpen_strength, thread_count=self.thread_count,
                        is_16bit=is_16bit, transparent=transparent, should_cancel=lambda: self.is_cancelled)
                else:
                    save_aligned = True
                saved = self._export_stack_outputs(
                    output_dir, stack_name, output_format, result, aligned_for_export, save_aligned,
                    images, export_names, original_paths, frame_exifs, frame_profiles, result_profile,
                    fusion_method, alignment, ome_group, ome_transform)
                if not (written := sum(saved)):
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

    def _export_stack_outputs(self, output_dir, stack_name, output_format, result, aligned_for_export,
                              save_aligned, images, export_names, original_paths, frame_exifs,
                              frame_profiles, result_profile, fusion_method, alignment, ome_group, ome_transform):
        saved = []
        def _save_and_record(dest, img, scale_cfg, wm_cfg, exif, profile, z=None, bucket=self.written_paths):
            meta = {'ome_metadata': ome_group.metadata(*ome_transform, **({'z': z} if z is not None else {}))} if ome_group is not None else {}
            ok = self._save_image(dest, img, output_format, scale_cfg=scale_cfg, watermark_cfg=wm_cfg, exif=exif, icc_profile=profile, **meta)
            saved.append(ok)
            if ok:
                bucket.append(self._task_artifacts[-1])
        if result is not None:
            if ome_group is not None and ome_group.series.samples == 1 and result.ndim == 3:
                monochrome = _fs.create_transient_frame(result.shape[:2], result.dtype)
                cv2.cvtColor(result, cv2.COLOR_BGR2GRAY, dst=monochrome)
                result = monochrome
            stem = self._format_batch_output_stem(stack_name, filenames=export_names, folder_path=stack_name,
                                                  result=result, frame_count=len(images), fusion_method=fusion_method, alignment=alignment)
            _save_and_record(os.path.join(output_dir, f'{stem}.{output_format}'), result, self._stack_scale_cfg(),
                             self._stack_watermark('output'), self._frame_exif(original_paths[0], frame_exifs[0]), result_profile)
        if save_aligned and aligned_for_export is not None:
            stack_cfg, stack_wm = self._stack_scale_cfg('registered'), self._stack_watermark('registered')
            directory = create_stack_directory(output_dir, f'{stack_name}_aligned')
            artifact = {'path': directory, 'name': stack_name, 'files': [], 'annotations_baked': bool(stack_cfg), 'watermark_baked': bool(stack_wm)}
            self.aligned_stacks.append(artifact)
            for idx, image in enumerate(aligned_for_export):
                _save_and_record(os.path.join(directory, frame_export_name(export_names[idx], idx, output_format)),
                                 image, stack_cfg, stack_wm, self._frame_exif(original_paths[idx], frame_exifs[idx]),
                                 frame_profiles[idx], z=idx, bucket=artifact['files'])
        return saved

    def _fuse_one_stack(self, fusion, fusion_method, fusion_input, fusion_params):
        return fusion.fuse(fusion_input, parameters=resolve_fusion_parameters(fusion_method, fusion_params),
                           thread_count=self.thread_count, should_cancel=lambda: self.is_cancelled)

    def _collect_folder_image_paths(self, folder_path):
        if not os.path.isdir(folder_path):
            raise ValueError("Selected path is not a valid directory")
        if not (image_files := self.image_loader.folder_image_files(folder_path, self._excluded_frame_paths)):
            raise ValueError("No supported image files found in the folder")
        image_files.sort(key=lambda x: natural_sort_key(x[0]))
        return [path for _, path in image_files]

    def process_single_folder(self, folder_path):
        if self.processing_settings.get('group_size', 0):
            return self._process_grouped_folder(folder_path)
        scale = float(self.processing_settings.get('load_scale_factor', 1.0))
        self.image_loader.should_cancel = lambda: self.is_cancelled
        if self.processing_settings.get('format', 'png').lstrip('.').lower() == 'dng':
            source_paths = self._collect_folder_image_paths(folder_path)
            images, filenames = self._load_linear_raw_checked(source_paths, scale)
        else:
            self._linear_dng_metadata = None
            success, message, images, filenames = self.image_loader.load_from_folder(
                folder_path, scale_factor=scale, thread_count=self.thread_count,
                resource_preference=getattr(self, 'resource_preference', 'balanced'), exclude_paths=self._excluded_frame_paths)
            self._raise_if_cancelled()
            self._folder_load_outcome = getattr(self.image_loader, 'last_load_outcome', None)
            if getattr(self.image_loader, 'failed_count', 0) or not success or not images:
                raise ValueError(message)
            self._source_icc_profile = getattr(self.image_loader, 'source_icc_profile', b'')
            source_paths = getattr(self.image_loader, 'image_paths', None) or []
        if len(source_paths) != len(images):
            source_paths = ([None] * len(images) if self.processing_settings.get('defect_mask_path')
                            else [os.path.join(folder_path, name) for name in filenames])
        pad = lambda attr: (vals if len(vals := tuple(getattr(self.image_loader, attr, ()) or ())) == len(images) else (None,) * len(images))
        entries = [(sp, img, None, name, ex, icc)
                   for name, img, sp, ex, icc in zip(filenames, images, source_paths, pad('source_exifs'), pad('source_icc_profiles'))]
        self._process_single_stack(entries, self._get_output_path_for_single_folder(folder_path),
                                   os.path.basename(os.path.normpath(folder_path)), 0)

    def process_single_video(self, video_path, video_session=None):
        from core.video_import import load_video
        for cond, msg in (
            (self.processing_settings.get('group_size', 0), 'Grouped fusion does not support video inputs; disable grouping to process video files'),
            (self.processing_settings.get('format', 'png').lstrip('.').lower() == 'dng', 'Linear DNG export requires matching camera RAW frames'),
            (self.processing_settings.get('defect_mask_path', ''), 'Cannot use a sensor defect mask with video frames'),
        ):
            if cond:
                raise ValueError(msg)
        scale = float(self.processing_settings.get('load_scale_factor', 1.0))
        success, message, images = load_video(video_path, scale, lambda: self.is_cancelled, session=video_session)
        if self.is_cancelled or message == 'CANCELLED':
            raise RegistrationCancelled()
        if not success or not images:
            raise ValueError(message or 'No frames could be extracted from the video')
        self._linear_dng_metadata, self._source_icc_profile, self.image_loader.px_size_um = None, b'', None
        abs_video = os.path.abspath(video_path)
        stem = os.path.splitext(os.path.basename(abs_video))[0]
        entries = [(abs_video, img, None, f'{stem}_frame_{idx:04d}.png', b'', b'') for idx, img in enumerate(images)]
        try:
            self._process_single_stack(entries, self._get_output_path_for_single_folder(os.path.dirname(abs_video)), stem, 0)
        finally:
            entries.clear()
            images.clear()

    def _process_grouped_folder(self, folder_path):
        from core.grouped_fusion import grouped_fuse, prepare_grouped_colors
        from utils.image_utils import normalize_fuse_input
        settings, runtime = self.processing_settings, self.runtime_settings
        size, overlap, method = settings.get('group_size', 0), settings.get('group_overlap', 0), settings.get('fusion_method')
        checks = (
            (settings.get('format', 'png').lstrip('.').lower() == 'dng', 'Grouped fusion does not support Linear DNG export'),
            (not isinstance(size, int) or isinstance(size, bool) or size < 2, 'Grouped fusion requires group size at least 2'),
            (not isinstance(overlap, int) or isinstance(overlap, bool) or not 0 <= overlap <= size - 2, 'Grouped fusion overlap must be between 0 and group size minus 2'),
            (not method or method == 'none', 'Grouped fusion requires a fusion method'),
            (settings.get('save_aligned'), 'Grouped fusion cannot export aligned frames'),
            (any(settings.get(k) for k in ('depth_map', 'provenance', 'save_depth', 'save_provenance')), 'Grouped fusion cannot export original-frame depth or provenance'),
            (self.exposure_match and self.exposure_reference_index is not None,
             'Grouped fusion uses a reference within each group. Set the exposure reference to Auto or disable grouping.'),
            (not os.path.isdir(folder_path), 'Selected path is not a valid directory'),
        )
        for cond, msg in checks:
            if cond:
                raise ValueError(msg)
        files = sorted(self.image_loader.folder_image_files(folder_path, self._excluded_frame_paths), key=lambda item: natural_sort_key(item[0]))
        if len(paths := [p for _, p in files]) < 2:
            raise ValueError('Fusion requires at least two frames')
        scale, mask_path, denoise = float(settings.get('load_scale_factor', 1.0)), settings.get('defect_mask_path', ''), bool(settings.get('sensor_denoise', False))
        _preflight_defect_mask(mask_path, scale, paths, lambda: self.is_cancelled)
        source_exif = self._frame_exif(paths[0])
        self._sync_loader_metadata(paths)
        sort_mode = runtime.get('sort_mode', 'asc')
        if sort_mode == 'desc' and get_fusion(method).sort_frames:
            paths.reverse()
            sort_mode = 'asc'
        params, alignment = resolve_fusion_parameters(method, settings.get('fusion_params')), settings.get('alignment', settings.get('reg_methods', ()))
        steps = alignment_steps(alignment)
        if 'openfocus' in steps and self.registration_parameters.get('reference_frame', 1) != 1:
            raise ValueError('Grouped fusion cannot use a stack-wide alignment reference; use frame 1 or disable grouping')
        fusion = self._build_fusion(method, params, base_frame=runtime.get('base_frame', 'none'),
                                    sort_mode=sort_mode, exposure_reference_index=None, **self._resolve_tile_kwargs(method))
        mask = sensor_cleanup.load_sensor_defect_mask(mask_path, cancel_callback=lambda: self.is_cancelled) if mask_path else None
        reference = settings.get('flat_field_path', '')
        gain = dust_map.grouped_flat_field_gain(reference, scale=scale, should_cancel=lambda: self.is_cancelled) if reference else None
        def preprocess(image):
            if mask_path or denoise:
                image = sensor_cleanup.cleanup_sensor_image(image, defect_mask_path=mask, sensor_denoise=denoise, cancel_callback=lambda: self.is_cancelled)
            return dust_map.apply_flat_field(image, gain) if reference else image
        group_number = 0
        def fuse_group(images):
            nonlocal group_number
            group_number += 1
            reg_width = None
            if steps:
                images, reg_width = self._align_batch_frames(images, alignment, defer_warps=get_fusion(method).streaming_sources)
            fused, is_16bit = self._run_batch_fusion(
                fusion, method, params, images, origin='batch_group', steps=steps, registration_width=reg_width,
                log_extra={'group_number': group_number, 'group_size': size, 'group_overlap': overlap,
                           'source_order_reversed': runtime.get('sort_mode', 'asc') == 'desc' and get_fusion(method).sort_frames})
            return quantize_fuse_output(fused, is_16bit)
        def progress(stage, completed, total):
            task_index, task_total = getattr(self, '_task_progress', (0, 1))
            self.progress_updated.emit(task_index, task_total, trans.t('batch_group_progress').format(stage=stage, completed=completed, total=total))
        color_preparation = prepare_grouped_colors(paths, should_cancel=lambda: self.is_cancelled)
        result = grouped_fuse(paths, size, overlap, fuse_group, scale_factor=scale, thread_count=self.thread_count,
                              resource_preference=self.resource_preference, should_cancel=lambda: self.is_cancelled,
                              progress=progress, preprocess=preprocess if (mask_path or denoise or reference) else None,
                              color_preparation=color_preparation)
        if runtime.get('sharpen_output', False) and self.sharpen_strength:
            frames, is_16bit = normalize_fuse_input([result])
            result = quantize_fuse_output(_apply_optional_sharpen(
                frames[0], True, self.sharpen_strength, self.thread_count, lambda: self.is_cancelled), is_16bit)
        output_format, name = settings.get('format', 'png').lstrip('.').lower(), os.path.basename(os.path.normpath(folder_path))
        stem = self._format_batch_output_stem(name, filenames=[fn for fn, _ in files], folder_path=folder_path,
                                              result=result, frame_count=len(paths), fusion_method=method, alignment=alignment)
        output = os.path.join(self._get_output_path_for_single_folder(folder_path), f'{stem}.{output_format}')
        if not self._save_image(output, result, output_format, scale_cfg=self._stack_scale_cfg(),
                                watermark_cfg=self._stack_watermark('output'), exif=source_exif, icc_profile=color_preparation.output_profile):
            raise OSError(f'No files were written for {name}')
        self.written_paths.append(self._task_artifacts[-1])

    def _format_batch_output_stem(self, default_stem: str, *, filenames, folder_path: str,
                                  result, frame_count: int, fusion_method, alignment) -> str:
        template = (self.processing_settings.get('output_filename_template') or '').strip()
        prefix = self.processing_settings.get('output_name_prefix') or ''
        if not template and not prefix:
            return default_stem
        from core.algorithms import get_registration
        from core.filename_template import apply_output_naming, build_template_context
        f_tag = 'None' if not fusion_method or fusion_method == 'none' else get_fusion(fusion_method).file_tag
        align_id = alignment if isinstance(alignment, str) else (alignment[0] if isinstance(alignment, (list, tuple)) and alignment else 'none')
        try:
            a_tag = 'NoAlign' if not align_id or align_id == 'none' else get_registration(align_id).file_tag
        except Exception:
            a_tag = str(align_id or 'NoAlign')
        height, width = (int(result.shape[0]), int(result.shape[1])) if result is not None and getattr(result, 'ndim', 0) >= 2 else (None, None)
        ctx = build_template_context(
            filenames=filenames, folder_path=folder_path, method=f_tag, align=a_tag, frame_count=frame_count,
            width=width, height=height, fusion_params=self.processing_settings.get('fusion_params'))
        return apply_output_naming(default_stem, template=template, prefix=prefix, context=ctx)

    def _get_output_path_for_single_folder(self, source_folder_path):
        output_dir = export_paths.batch_output_dir(source_folder_path, self.output_type, self.output_path)
        os.makedirs(output_dir, exist_ok=True)
        return output_dir


class _ExportMediaWorker(_BaseWorker):
    """Shared metadata state for animated GIF and video export workers."""

    def __init__(self, images, file_path: str, label_manager, target_type: str,
                 scale_cfg, watermark_cfg, watermark_context, linear_dng_metadata):
        super().__init__()
        self.images, self.file_path = tuple(images), file_path
        self.label_manager, self.target_type = label_manager, target_type
        self.scale_cfg, self.watermark_cfg, self.watermark_context = scale_cfg, watermark_cfg, watermark_context
        self.linear_dng_metadata = linear_dng_metadata


class GifSaverWorker(_ExportMediaWorker):
    """后台保存GIF的线程"""
    finished_signal = pyqtSignal(bool, str)

    def __init__(self, images, file_path, duration_sec, label_manager, target_type, scale_cfg=None,
                 linear_dng_metadata=None, watermark_cfg=None, *, watermark_context=None, resolution='original'):
        super().__init__(images, file_path, label_manager, target_type, scale_cfg, watermark_cfg, watermark_context, linear_dng_metadata)
        self.duration_sec, self.resolution = duration_sec, resolution

    def run(self):
        import tempfile
        from PIL import GifImagePlugin, Image
        from core.stack_video_export import RESOLUTION_PRESETS
        temporary = None
        def _exec(_op):
            nonlocal temporary
            max_edge = RESOLUTION_PRESETS[self.resolution]
            if not self.images:
                raise ValueError('Cannot save a GIF without frames')
            duration_ms = round(self.duration_sec * 1000)
            handle, temporary = tempfile.mkstemp(suffix='.gif', prefix='.openfocus-', dir=os.path.dirname(os.path.abspath(self.file_path)))
            os.close(handle)
            with source_frames.without_source_cache_growth(), open(temporary, 'wb') as writer:
                for index, frame in enumerate(self.images):
                    self._raise_if_cancelled()
                    image = resolve_frame(frame)
                    self._raise_if_cancelled()
                    _raise_if_alpha_disallowed((image,), True)
                    if self.linear_dng_metadata is not None:
                        from utils.linear_dng import develop_linear
                        image = develop_linear(image, self.linear_dng_metadata)
                    if self.label_manager is not None:
                        image = self.label_manager.prepare_bgr_image(self.target_type, image, index)
                    exif, value = self.watermark_context(index) if self.watermark_cfg and self.watermark_context else (None, None)
                    image = _downscale_max_edge(to_display_uint8(_burn_frame_annotations(
                        image, scale_cfg=self.scale_cfg, watermark_cfg=self.watermark_cfg,
                        exif_meta=exif, value=value, should_cancel=lambda: self.is_cancelled)), max_edge)
                    image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB if image.ndim == 2 else cv2.COLOR_BGR2RGB)
                    self._raise_if_cancelled()
                    with Image.fromarray(image) as rgb, rgb.quantize(colors=256) as paletted:
                        if index == 0:
                            writer.write(b''.join(GifImagePlugin.getheader(paletted, info={'loop': 0})[0]))
                        writer.write(b''.join(GifImagePlugin.getdata(paletted, duration=duration_ms, disposal=2, include_color_table=index > 0)))
                    del image
                writer.write(b';')
            self._raise_if_cancelled()
            from utils.file_modes import apply_destination_mode
            apply_destination_mode(temporary, self.file_path)
            os.replace(temporary, self.file_path)
            temporary = None
            self.finished_signal.emit(True, self.file_path)
        try:
            self._run_logged_job(
                "gif_save",
                dict(file_path=self.file_path, duration_sec=self.duration_sec, target_type=self.target_type,
                     scale_cfg=self.scale_cfg, resolution=self.resolution, **frame_details(self.images)),
                _exec, on_cancel=lambda: self.finished_signal.emit(False, 'CANCELLED'),
                on_error=lambda exc: self.finished_signal.emit(False, str(exc)))
        finally:
            if temporary and os.path.exists(temporary):
                os.remove(temporary)


class VideoSaverWorker(_ExportMediaWorker):
    progress_signal = pyqtSignal(int, int)
    finished_signal = pyqtSignal(bool, str, object)

    def __init__(self, images, file_path: str, options, label_manager=None, target_type: str = "registered", *,
                 scale_cfg=None, watermark_cfg=None, watermark_context=None, linear_dng_metadata=None,
                 prefer_ffmpeg: bool = True, checked_indices=None, frame_names=None):
        super().__init__(images, file_path, label_manager, target_type, scale_cfg, watermark_cfg, watermark_context, linear_dng_metadata)
        self.options, self.prefer_ffmpeg = options, bool(prefer_ffmpeg)
        self.checked_indices = None if checked_indices is None else tuple(checked_indices)
        self.frame_names = None if frame_names is None else tuple(frame_names)

    def run(self):
        from core.stack_video_export import VideoExportCancelled, VideoExportOptions, export_stack_video
        opts = self.options.normalized() if isinstance(self.options, VideoExportOptions) else VideoExportOptions().normalized()
        last_update = 0.0
        def report_progress(done, total):
            nonlocal last_update
            now = time.monotonic()
            if not self.is_cancelled and (done in (0, total) or now - last_update >= 0.04):
                self.progress_signal.emit(done, total)
                last_update = now
        def _exec(_op):
            result = export_stack_video(
                self.images, self.file_path, opts, target_type=self.target_type, label_manager=self.label_manager,
                scale_cfg=self.scale_cfg, watermark_cfg=self.watermark_cfg, watermark_context=self.watermark_context,
                linear_dng_metadata=self.linear_dng_metadata, progress_callback=report_progress,
                should_cancel=lambda: self.is_cancelled, prefer_ffmpeg=self.prefer_ffmpeg,
                checked_indices=self.checked_indices, frame_names=self.frame_names)
            self.finished_signal.emit(True, result.output_path, result)
        self._run_logged_job(
            "video_save",
            dict(file_path=self.file_path, fps=opts.fps, container=opts.container, quality=opts.quality,
                 resolution=opts.resolution, playback_mode=opts.playback_mode, stride=opts.stride, loops=opts.loops,
                 codec=opts.codec, target_type=self.target_type, scale_cfg=self.scale_cfg, **frame_details(self.images)),
            _exec, cancel_excs=(VideoExportCancelled, RegistrationCancelled),
            on_cancel=lambda: self.finished_signal.emit(False, "CANCELLED", None),
            on_error=lambda exc: self.finished_signal.emit(False, str(exc) or type(exc).__name__, None),
            check_cancelled_on_exc=True)


class PartialWriteError(Exception):
    """Some, but not all, required artifacts of one task were written."""


def trans_batch_progress(done: int, total: int, name: str) -> str:
    """Localized progress text; the UI never parses this string."""
    return trans.t("batch_progress_task").format(i=done, n=total, name=name) if name else ""


def _count_task_states(tasks, total: int) -> dict:
    """Success/partial/failed/cancelled/not-started counts for one batch."""
    counts = {"success": 0, "partial": 0, "failed": 0, "cancelled": 0, "not_started": 0}
    for task in tasks:
        status = task.get("status", "failed")
        if status in counts:
            counts[status] += 1
    if (accounted := sum(counts.values())) < total:
        counts["not_started"] += total - accounted
    return counts
