from contextlib import nullcontext
from functools import partial

import cv2
import numpy as np

from constants import (RESOURCE_PREFERENCE_DEFAULT, TILE_BLOCK_SIZE, TILE_OVERLAP,
                       TILE_THRESHOLD)
from core import frame_storage as _fs, source_frames
from core.algorithms import alignment_steps, get_fusion
from core.frame_storage import estimate_fusion_space, scratch_directory, store_frame
from core.multi_focus_fusion import MultiFocusFusion
from core.registration import ImageRegistration, RegistrationCancelled
from core.registration_errors import RejectedAlignmentFrame
from core.resource_policy import ResourceLimitError, heavy_job, require_memory
from core.source_frames import materialize_frames, process_frame, processing_preview, resolve_frame  # noqa: F401
from locales import trans
from utils import (
    output_sharpen as _output_sharpen,
    scalebar,
    sensor_cleanup,
    watermark
)
from utils.logging_setup import get_logger, log_action, log_operation  # noqa: F401
from utils.path_identity import same_path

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




class _DirectSignal:
    """Synchronous pure-Python signal for headless and child-process workers."""

    def __init__(self):
        self._slots = []

    def connect(self, slot, *_args, **_kwargs):
        if callable(slot) and slot not in self._slots:
            self._slots.append(slot)

    def disconnect(self, slot=None):
        if slot is None:
            self._slots.clear()
            return
        try:
            self._slots.remove(slot)
        except ValueError:
            pass

    def emit(self, *args):
        for slot in list(self._slots):
            slot(*args)


class _BasePipelineMixin:
    """Shared cancellation flag, runtime option setup, and worker execution wrappers."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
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



def _downscale_max_edge(image, max_edge: int):
    h, w = image.shape[:2]
    if max_edge and max(h, w) > max_edge:
        ratio = max_edge / max(h, w)
        return cv2.resize(image, (max(1, round(w * ratio)), max(1, round(h * ratio))), interpolation=cv2.INTER_AREA)
    return image



__all__ = ['PREVIEW_MIN_SIDE', 'PREVIEW_SCALE', '_BasePipelineMixin', '_DirectSignal', 'materialize_frames', 'process_frame', 'processing_preview', 'resolve_frame']
