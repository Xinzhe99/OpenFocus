"""Cooperative alignment and comparison renders, independent of dialog state."""
from constants import RESOURCE_PREFERENCE_DEFAULT
from collections import OrderedDict
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import astuple, replace
from threading import Event, RLock, Semaphore
from typing import Any
import weakref

import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal

from core import frame_resolution_cache
from core.algorithms import depth_parameters, get_fusion, resolve_fusion_parameters, resolve_runner
from core.frame_storage import scratch_directory, store_frame
from core.registration import RegistrationCancelled
from core.resource_policy import heavy_job
from core.source_frames import materialize_frames
from utils.logging_setup import frame_details, get_logger, log_operation
from utils.output_sharpen import DEFAULT_SHARPEN_STRENGTH, validate_sharpen_strength
from utils.platform_utils import configure_native_worker_stack

class _CancellableWorker(QThread):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._cancelled = Event()

    def cancel(self):
        self._cancelled.set()
        self.requestInterruption()

    def _should_cancel(self):
        return self._cancelled.is_set() or self.isInterruptionRequested()

def align_frames(images, alignment, shared, should_cancel, reverse_registration=False, *, return_report=False):
    """Register a captured stack without writing files or reading live UI state."""
    from core.algorithms import alignment_steps, desktop_registration_parameters
    from core.registration import ImageRegistration

    if not (frames := list(images)):
        raise ValueError("The image stack is empty.")
    if should_cancel():
        return (None, None) if return_report else None
    defect_repair = None
    if shared.get('auto_defect_repair', False):
        from utils.sensor_cleanup import repair_persistent_defects
        if return_report:
            frames, defect_repair = repair_persistent_defects(frames, should_cancel, return_report=True)
        else:
            frames = repair_persistent_defects(frames, should_cancel)
    if reverse_registration:
        frames.reverse()
    from core.storage_preflight import defers_warps
    steps = alignment_steps(alignment)
    defer_warps = defers_warps(steps, False, False, alignment)
    if alignment != 'none' and not defer_warps:
        from core.workers import _processing_space
        frames = materialize_frames(frames, should_cancel,
                                    preferred_staging_bytes=_processing_space(frames, len(alignment_steps(alignment))))
    if alignment != "none":
        from core.workers import _registration_process
        settings = {
            "method": alignment,
            "brightness_reference": shared.get("brightness_reference",
                                               "last" if shared.get("exposure_match", True) else "first"),
            "accelerate_ecc": bool(shared.get('use_gpu', True)),
            "recover_ecc": 'ecc' in steps,
            "parameters": desktop_registration_parameters(alignment, shared.get('registration_parameters')),
            "defer_warps": defer_warps,
        }
        if shared.get('reg_downscale_width') is not None:
            settings['downscale_width'] = shared['reg_downscale_width']
        frames = _registration_process(
            ImageRegistration(**settings), frames, reverse_registration, output_path=None,
            thread_count=max(0, int(shared.get("thread_count", 0))),
            resource_preference=shared.get("resource_preference", RESOURCE_PREFERENCE_DEFAULT), should_cancel=should_cancel)
    if reverse_registration:
        frames = list(reversed(frames))
    if should_cancel():
        return (None, None) if return_report else None
    return (frames, defect_repair) if return_report else frames

class AlignmentWorker(_CancellableWorker):
    """Register once; ready retains repeatable deferred sources for each render."""

    ready = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, images, alignment, shared, parent=None, *, reverse_registration=False):
        super().__init__(parent)
        configure_native_worker_stack(self)
        self.images, self.alignment, self.shared = images, alignment, deepcopy(shared)
        self.reverse_registration, self.defect_repair = reverse_registration, None

    def run(self):
        with log_operation("comparison_alignment", registration=self.alignment,
                           registration_parameters=self.shared.get('registration_parameters'),
                           parameters=self.shared, **frame_details(self.images)) as operation:
            if self._should_cancel():
                operation.cancel()
                return
            try:
                with heavy_job(self._should_cancel), scratch_directory():
                    images, self.defect_repair = align_frames(
                        self.images, self.alignment, self.shared, self._cancelled.is_set,
                        reverse_registration=self.reverse_registration, return_report=True)
                if images is not None and not self._should_cancel():
                    self.ready.emit(images)
                else:
                    operation.cancel()
            except Exception as exc:
                operation.cancel() if self._should_cancel() or isinstance(exc, RegistrationCancelled) else operation.fail()
                if not self._should_cancel():
                    self.failed.emit(str(exc) or type(exc).__name__)

class _TrackingRLock:
    def __init__(self) -> None:
        self._lock, self._depth = RLock(), 0

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        if acquired := self._lock.acquire(blocking, timeout):
            self._depth += 1
        return acquired

    def release(self) -> None:
        self._depth = max(0, self._depth - 1)
        self._lock.release()

    def locked(self) -> bool:
        return self._depth > 0

    def __enter__(self) -> "_TrackingRLock":
        self.acquire()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.release()

_DISPLAY_TURN = Semaphore(1)
_ROI_CROP_CACHE: OrderedDict[int, tuple[weakref.ref, tuple[int, int, int, int], tuple[Any, ...], np.ndarray]] = OrderedDict()
_ROI_CROP_CACHE_LOCK = _TrackingRLock()
_ROI_CROP_CACHE_MAX_BYTES = 64 * 1024 * 1024

def clear_roi_crop_cache() -> None:
    """Drop all cached comparison ROI crops (e.g. after RAW Develop settings change)."""
    with _ROI_CROP_CACHE_LOCK:
        _ROI_CROP_CACHE.clear()

def _unwrap_lazy_source(frame):
    from core.source_frames import ProcessedFrame
    cursor = frame
    while isinstance(cursor, ProcessedFrame):
        cursor = cursor.source
    return cursor

def _validate_lazy_source(frame) -> None:
    if callable(validate := getattr(_unwrap_lazy_source(frame), "validate_source", None)):
        validate()

def _roi_raw_develop_key(frame) -> tuple[Any, ...]:
    cursor = _unwrap_lazy_source(frame)
    path = getattr(cursor, "path", None)
    if not path or getattr(cursor, "linear_metadata", None) is not None:
        return ()
    from core.image_loader import is_raw_source
    if not is_raw_source(path):
        return ()
    from core.raw_develop import load_raw_develop_settings
    return astuple(load_raw_develop_settings().normalized())

def _evict_dead_roi_entry(dead_ref, key: int) -> None:
    with _ROI_CROP_CACHE_LOCK:
        if (entry := _ROI_CROP_CACHE.get(key)) is not None and entry[0] is dead_ref:
            _ROI_CROP_CACHE.pop(key, None)

def _roi_cache_get(frame, box: tuple[int, int, int, int]) -> np.ndarray | None:
    x0, y0, cw, ch = box
    fid = id(frame)
    try:
        _validate_lazy_source(frame)
    except Exception:
        with _ROI_CROP_CACHE_LOCK:
            _ROI_CROP_CACHE.pop(fid, None)
        raise
    dev_key = _roi_raw_develop_key(frame)
    with _ROI_CROP_CACHE_LOCK:
        if (entry := _ROI_CROP_CACHE.get(fid)) is None:
            return None
        ref, (cx0, cy0, ccw, cch), cached_dev_key, arr = entry
        if ref() is not frame or cached_dev_key != dev_key:
            _ROI_CROP_CACHE.pop(fid, None)
            return None
        if x0 < cx0 or y0 < cy0 or x0 + cw > cx0 + ccw or y0 + ch > cy0 + cch:
            return None
        _ROI_CROP_CACHE.move_to_end(fid)
        return np.ascontiguousarray(arr[y0 - cy0:y0 - cy0 + ch, x0 - cx0:x0 - cx0 + cw])

def _roi_cache_put(frame, box: tuple[int, int, int, int], arr: np.ndarray) -> None:
    if int(arr.nbytes) > _ROI_CROP_CACHE_MAX_BYTES // 2:
        return
    fid, dev_key = id(frame), _roi_raw_develop_key(frame)
    try:
        ref = weakref.ref(frame, lambda dead, key=fid: _evict_dead_roi_entry(dead, key))
    except TypeError:
        return
    with _ROI_CROP_CACHE_LOCK:
        _ROI_CROP_CACHE.pop(fid, None)
        _ROI_CROP_CACHE[fid] = (ref, box, dev_key, arr)
        # A weakref callback can evict an entry under this lock during accounting.
        while (sum(item[3].nbytes for item in tuple(_ROI_CROP_CACHE.values())) > _ROI_CROP_CACHE_MAX_BYTES
               and len(_ROI_CROP_CACHE) > 1):
            _ROI_CROP_CACHE.popitem(last=False)

class DisplayWorker(_CancellableWorker):
    """Develop and resize one candidate without allocating a full Qt pixmap."""
    ready = pyqtSignal(object, object, bool)
    failed = pyqtSignal(str)

    def __init__(self, image, bounds, region, full, max_side, metadata, retained_bytes,
                 *, source_profile=b'', display_profile=b'', apply_icc=True):
        super().__init__()
        self.image, self.bounds, self.region = image, bounds, region
        self.full, self.max_side = full, max_side
        self.metadata, self.retained_bytes = metadata, retained_bytes
        self.source_profile, self.display_profile, self.apply_icc = source_profile, display_profile, apply_icc

    def run(self):
        import cv2
        from core.resource_policy import require_memory
        try:
            while not self._should_cancel():
                if _DISPLAY_TURN.acquire(timeout=.05):
                    break
            else:
                return
            try:
                x, y, w, h = self.bounds
                if self.full:
                    region = self.bounds
                else:
                    if (region := self.region) is None:
                        raise ValueError('No comparison region')
                    rx, ry, rw, rh = region
                    if rx < x or ry < y or rx + rw > x + w or ry + rh > y + h:
                        raise ValueError('Comparison region is outside the result')
                rx, ry, rw, rh = region
                pixels = self.image[ry - y:ry - y + rh, rx - x:rx - x + rw]
                scale = min(1.0, self.max_side / max(rw, rh))
                size = (max(1, int(round(rw * scale))), max(1, int(round(rh * scale))))
                resize = size != (rw, rh)
                channels = pixels.shape[2] if pixels.ndim == 3 else 1
                base = size[0] * size[1] * channels * pixels.dtype.itemsize if resize else pixels.nbytes
                mult = (14 if self.metadata is not None else 3) if resize else (12 if self.metadata is not None else 2)
                require_memory(self.retained_bytes + base * mult + size[0] * size[1] * 20)
                if self._should_cancel():
                    return
                if resize:
                    pixels = cv2.resize(pixels, size, interpolation=cv2.INTER_AREA)
                if self._should_cancel():
                    return
                if self.metadata is not None:
                    from utils.linear_dng import develop_linear
                    pixels = develop_linear(pixels, self.metadata)
                if self._should_cancel():
                    return
                if self.apply_icc and (self.source_profile or self.display_profile):
                    from core.color_management import convert_bgr_for_display
                    pixels = convert_bgr_for_display(pixels, self.source_profile, self.display_profile)
                if not self._should_cancel():
                    self.ready.emit(pixels, region, self.full)
            finally:
                _DISPLAY_TURN.release()
        except Exception as exc:
            if not self._should_cancel():
                self.failed.emit(str(exc) or type(exc).__name__)

class PreviewWorker(_CancellableWorker):
    """Fuse selected methods sequentially against the same aligned stack."""

    result_ready = pyqtSignal(str, object, object)
    method_failed = pyqtSignal(str, str)
    progress = pyqtSignal(int, int, str)
    cpu_fallback = pyqtSignal(str, tuple)

    def __init__(self, images, methods, per_method, shared, region,
                 roi_only=True, parent=None, *, defect_repair=None, aligned=False, linear_metadata=None):
        super().__init__(parent)
        configure_native_worker_stack(self)
        self.images, self.methods = images, tuple(methods)
        self.per_method, self.shared = deepcopy(per_method), deepcopy(shared)
        self.sharpen_strength = validate_sharpen_strength(self.shared.get('sharpen_strength', DEFAULT_SHARPEN_STRENGTH))
        self.region = tuple(region) if region is not None else None
        self.roi_only, self._materialized_images = bool(roi_only), None
        self.rendered_depth, self.aligned, self.fusion_details, self.defect_repair = {}, aligned, {}, defect_repair
        self.source_exclusions = {}
        self.linear_metadata = linear_metadata

    def _settings(self, method):
        own, shared = self.per_method.get(method, {}), self.shared
        options = shared.get('method_options', {}).get(method, shared)
        constructor = {
            'algorithm': method, 'fusion_parameters': resolve_fusion_parameters(method, own),
            'use_gpu': bool(shared.get('use_gpu', True)),
            'resource_preference': shared.get('resource_preference', RESOURCE_PREFERENCE_DEFAULT),
            'tile_enabled': bool(shared.get('tile_enabled', True)) and get_fusion(method).manual_tiling_supported,
            'ai_batch_size': int(shared.get('ai_batch_size', 2)), 'base_frame': options.get('base_frame', 'none'),
            'sort_mode': shared.get('sort_mode', 'asc'), 'exposure_match': bool(options.get('exposure_match', False)),
            'exposure_reference_index': shared.get('exposure_reference_index'),
            'exposure_match_rgb': bool(shared.get('exposure_match_rgb', False)),
            **{k: shared[k] for k in ('tile_block_size', 'tile_overlap', 'tile_threshold') if shared.get(k) is not None},
        }
        return constructor, {'thread_count': max(0, int(shared.get('thread_count', 0)))}

    def _input_bounds(self, method, params, width, height):
        if not self.roi_only:
            return (0, 0, width, height), (0, 0, width, height)
        if self.region is None or len(self.region) != 4:
            raise ValueError("A comparison region is required.")
        x, y, w, h = self.region
        if any(not isinstance(v, (int, np.integer)) for v in self.region):
            raise ValueError("Comparison bounds must be integer image coordinates.")
        if x < 0 or y < 0 or w < 1 or h < 1 or x + w > width or y + h > height:
            raise ValueError("The comparison region lies outside the aligned image.")
        if (spec := get_fusion(method)).roi is None:
            return (0, 0, width, height), (x, y, w, h)
        halo, grid = resolve_runner(spec.roi)(resolve_fusion_parameters(method, self.per_method.get(method)), width, height)
        if self.shared.get('method_options', {}).get(method, self.shared).get('base_frame', 'none') in ("first", "last"):
            halo += 128
        if self.shared.get('sharpen_output', False) and self.sharpen_strength:
            halo += 4
        x0, y0 = max(0, ((x - halo) // grid) * grid), max(0, ((y - halo) // grid) * grid)
        x1, y1 = min(width, ((x + w + halo + grid - 1) // grid) * grid), min(height, ((y + h + halo + grid - 1) // grid) * grid)
        return (x0, y0, x1 - x0, y1 - y0), (x, y, w, h)

    def _can_cache_box(self, w: int, h: int, channels: int, itemsize: int) -> bool:
        b = w * h * channels * itemsize
        return b <= _ROI_CROP_CACHE_MAX_BYTES // 2 and b * len(self.images) <= _ROI_CROP_CACHE_MAX_BYTES

    def _prepare_inputs(self, method, context, width, height, streaming, need_masks):
        x0, y0, cw, ch = context
        if context == (0, 0, width, height):
            if streaming:
                return list(self.images), None
            if self._materialized_images is None:
                self._materialized_images = materialize_frames(self.images, self._should_cancel)
            return list(self._materialized_images), None
        from core.source_frames import ProcessedFrame, SourceFrame, crop_frame
        crop_all = lambda bx, by, bw, bh: [crop_frame(f, bx, by, bw, bh, should_cancel=self._should_cancel) for f in self.images]
        if not any(isinstance(f, (SourceFrame, ProcessedFrame)) for f in self.images):
            cropped = crop_all(x0, y0, cw, ch)
            return (cropped if streaming else materialize_frames(cropped, self._should_cancel)), cropped
        cached_crops = [_roi_cache_get(f, context) for f in self.images]
        missing = [index for index, crop in enumerate(cached_crops) if crop is None]
        if not missing:
            return cached_crops, (crop_all(x0, y0, cw, ch) if need_masks else None)
        channels, itemsize = (self.images[0].shape[2] if self.images[0].ndim == 3 else 1), np.dtype(self.images[0].dtype).itemsize
        if streaming and not self._can_cache_box(cw, ch, channels, itemsize):
            return (cropped := crop_all(x0, y0, cw, ch)), cropped
        union_box = context
        if len(self.methods) > 1:
            boxes = [context]
            for other in self.methods:
                if other != method and get_fusion(other).roi is not None:
                    _, _op = self._settings(other)
                    if (octx := self._input_bounds(other, _op, width, height)[0]) != (0, 0, width, height):
                        boxes.append(octx)
            ux0, uy0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
            uw, uh = max(b[0] + b[2] for b in boxes) - ux0, max(b[1] + b[3] for b in boxes) - uy0
            if self._can_cache_box(uw, uh, channels, itemsize):
                union_box = (ux0, uy0, uw, uh)
        ux0, uy0, uw, uh = union_box
        # Partial cache miss: reuse valid hits, materialize only missing frames, keep masks on the full list.
        missing_crops = materialize_frames(
            [crop_frame(self.images[index], ux0, uy0, uw, uh, should_cancel=self._should_cancel) for index in missing],
            self._should_cancel)
        if self._can_cache_box(uw, uh, channels, itemsize):
            for index, crop_arr in zip(missing, missing_crops):
                if isinstance(frame := self.images[index], (SourceFrame, ProcessedFrame)):
                    _roi_cache_put(frame, union_box, crop_arr)
        for position, index in enumerate(missing):
            crop_arr = missing_crops[position]
            cached_crops[index] = (crop_arr if union_box == context
                                   else np.ascontiguousarray(crop_arr[y0 - uy0:y0 - uy0 + ch, x0 - ux0:x0 - ux0 + cw]))
        return cached_crops, (crop_all(x0, y0, cw, ch) if need_masks else None)

    def _fuse(self, method):
        from core.fusion_diagnostics import log_effective_fusion
        from core.multi_focus_fusion import MultiFocusFusion
        from utils._linear_tones import linear_stack
        from utils.image_utils import prepare_fusion_input, quantize_fuse_output

        if not self.images:
            raise ValueError("The image stack is empty.")
        source_masks = self.shared.get('fusion_masks', {})
        height, width = self.images[0].shape[:2]
        if any(image.shape[:2] != (height, width) for image in self.images):
            raise ValueError("Comparison images must have the same aligned dimensions.")
        constructor, params = self._settings(method)
        context, bounds = self._input_bounds(method, params, width, height)
        x0, y0, cw, ch = context
        inputs, cropped = self._prepare_inputs(
            method, context, width, height, get_fusion(method).streaming_sources, bool(source_masks))
        if source_masks:
            from core.fusion_masks import mask_regions, source_exclusions
            params['mask_regions'] = mask_regions(self.images if context == (0, 0, width, height) else cropped,
                                                  source_masks, self._should_cancel)
            if not self.roi_only:
                self.source_exclusions[method] = source_exclusions(params['mask_regions'], (height, width))
        geometry = inputs
        if (color := self.shared.get('fusion_color')) is not None:
            inputs = color.apply(inputs)
        fusion, sharpened = MultiFocusFusion(**constructor), bool(self.shared.get('sharpen_output', False))
        log_effective_fusion(
            fusion, inputs, origin='comparison', thread_count=params['thread_count'], roi_only=self.roi_only,
            requested_region=self.region, input_region=context, output_region=bounds, sharpen_output=sharpened,
            sharpen_strength=self.sharpen_strength, auto_defect_repair=bool(self.shared.get('auto_defect_repair', False)),
            registration_parameters=self.shared.get('registration_parameters'))
        inputs, is_16bit = prepare_fusion_input(inputs, self._should_cancel)
        if self._should_cancel():
            return None
        observer, validity, depth, depth_spec = nullcontext(), None, None, fusion.descriptor.depth
        if not self.roi_only and depth_spec is not None and depth_spec.render_attached:
            from core.render_context import RenderAlignmentMask, store_rendered_focus
            from core.source_frames import observe_resolved_frames

            def capture(positions, scale):
                nonlocal depth
                try:
                    stored = store_rendered_focus(positions, scale, (ch, cw), should_cancel=self._should_cancel)
                except (OSError, MemoryError):
                    get_logger(__name__).warning('could not retain rendered focus positions', exc_info=True)
                    return
                if stored is not None:
                    stored[0].flags.writeable = False
                    depth = {'index': stored[0], 'valid_rect': stored[1], 'frame_count': len(inputs),
                             'reverse_order': fusion.descriptor.sort_frames and fusion.sort_mode == 'desc',
                             'parameters': depth_parameters(method, constructor['fusion_parameters']), 'method': method, 'roi_rect': None}

            params['focus_callback'] = capture
            if self.aligned:
                validity = RenderAlignmentMask(geometry, None, self._should_cancel)
                observer = observe_resolved_frames(validity.capture)
        with observer, linear_stack(self.linear_metadata):
            result = fusion.fuse(input_source=inputs, img_resize=None, should_cancel=self._should_cancel,
                                 cpu_fallback_callback=lambda reasons: self.cpu_fallback.emit(method, reasons), **params)
        if self._should_cancel():
            return None
        if depth is not None and validity is not None:
            mask, failed = validity.complete()
            if failed:
                get_logger(__name__).warning('could not retain aligned focus validity')
                depth = None
            else:
                depth['valid_mask'] = mask
        if not isinstance(result, np.ndarray) or result.shape[:2] != (ch, cw):
            raise ValueError("Fusion returned an invalid comparison image size.")
        if sharpened:
            from utils.output_sharpen import sharpen_output
            result = sharpen_output(result, self._should_cancel, strength=self.sharpen_strength,
                                    thread_count=params['thread_count'])
        x, y, w, h = bounds
        if context != bounds:
            result = result[y - y0:y - y0 + h, x - x0:x - x0 + w]
        result = store_frame(quantize_fuse_output(result, is_16bit))
        if (details := fusion.fusion_details) is not None:
            options = details.options + (('sharpen_output', sharpened),)
            if source_masks:
                options += (('fusion_mask_frames', len(source_masks)),)
            if sharpened:
                options += (('sharpen_strength', self.sharpen_strength),)
            self.fusion_details[method] = replace(details, options=options, defect_repair=self.defect_repair)
        if depth is not None:
            self.rendered_depth[method] = depth
        return result, bounds

    def run(self):
        with log_operation("comparison_preview", methods=self.methods, parameters=self.per_method,
                           shared_parameters=self.shared, region=self.region, roi_only=self.roi_only,
                           **frame_details(self.images)) as operation:
            try:
                with (heavy_job(self._should_cancel),
                      frame_resolution_cache.render_scope(self.images, should_cancel=self._should_cancel)):
                    failed = self._run_admitted()
                if failed:
                    operation.fail()
                if self._should_cancel():
                    operation.cancel()
            except RegistrationCancelled:
                operation.cancel()
                return

    def _run_admitted(self):
        total, failed = len(self.methods), False
        for index, method in enumerate(self.methods):
            if self._should_cancel():
                return failed
            self.progress.emit(index, total, method)
            if self._should_cancel():
                return failed
            with log_operation("comparison_method", method=method, parameters=self.per_method.get(method, {}),
                               shared_parameters=self.shared, region=self.region, roi_only=self.roi_only,
                               **frame_details(self.images)) as operation:
                try:
                    rendered = self._fuse(method)
                    if self._should_cancel():
                        operation.cancel()
                        return failed
                    if rendered is not None:
                        result, bounds = rendered
                        from utils.logging_setup import image_result_details
                        get_logger(__name__).info('comparison final result method=%s bounds=%s pixels=%s',
                                                  method, bounds, image_result_details(result))
                        self.result_ready.emit(method, result, bounds)
                except Exception as exc:
                    if self._should_cancel():
                        operation.cancel()
                        return failed
                    operation.fail()
                    failed = True
                    self.method_failed.emit(method, str(exc) or type(exc).__name__)
        if not self._should_cancel():
            self.progress.emit(total, total, "")
        return failed
