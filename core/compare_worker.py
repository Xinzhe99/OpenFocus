"""Cooperative alignment and comparison renders, independent of dialog state.

ROI renders use a context halo and return exactly the requested aligned-image
bounds. They are previews: global exposure statistics, tiling and image-size
adaptive algorithms can differ from a full-frame render. Native operations are
allowed to finish when cancelled; their output is never published afterwards.
"""

from collections import OrderedDict
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
from threading import Event, RLock, Semaphore
from typing import Any
import weakref

import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal
from core.resource_policy import heavy_job
from core.registration import RegistrationCancelled
from utils.logging_setup import frame_details, get_logger, log_operation
from utils.platform_utils import configure_native_worker_stack
from utils.output_sharpen import DEFAULT_SHARPEN_STRENGTH, validate_sharpen_strength
from core.frame_storage import store_frame, scratch_directory
from core.source_frames import materialize_frames


from core.algorithms import get_fusion, resolve_fusion_parameters, resolve_runner


class _CancellableWorker(QThread):
    def __init__(self, parent=None):
        super().__init__(parent)
        # QThread ignores requestInterruption before start(). Retain that request
        # too, so replacing a queued job cannot accidentally start useful work.
        self._cancelled = Event()

    def cancel(self):
        self._cancelled.set()
        self.requestInterruption()

    def _should_cancel(self):
        return self._cancelled.is_set() or self.isInterruptionRequested()


def align_frames(images, alignment, shared, should_cancel, reverse_registration=False, *, return_report=False):
    """Register a captured stack without writing files or reading live UI state."""
    from core.registration import ImageRegistration
    frames = list(images)
    if not frames:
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
    from core.algorithms import alignment_steps, desktop_registration_parameters
    defer_warps = all(step in ('openfocus', 'homography', 'ecc') for step in alignment_steps(alignment))
    if alignment != 'none' and not defer_warps:
        from core.workers import _processing_space
        staging = _processing_space(frames, len(alignment_steps(alignment)))
        frames = materialize_frames(frames, should_cancel, preferred_staging_bytes=staging)
    if alignment != "none":
        settings = {"method": alignment, "brightness_reference": shared.get(
            "brightness_reference", "last" if shared.get("exposure_match", False) else "first"),
            "accelerate_ecc": bool(shared.get('use_gpu', True)),
            "parameters": desktop_registration_parameters(alignment, shared.get('registration_parameters')),
            "defer_warps": defer_warps}
        if shared.get('reg_downscale_width') is not None:
            settings['downscale_width'] = shared['reg_downscale_width']
        registration = ImageRegistration(**settings)
        from core.workers import _registration_process
        frames = _registration_process(registration, frames, reverse_registration, output_path=None,
            thread_count=max(0, int(shared.get("thread_count", 0))),
            resource_preference=shared.get("resource_preference", "balanced"),
            should_cancel=should_cancel)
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
        self.images = images
        self.alignment = alignment
        self.shared = deepcopy(shared)
        self.reverse_registration = reverse_registration
        self.defect_repair = None

    def run(self):
        with log_operation("comparison_alignment", registration=self.alignment,
                           registration_parameters=self.shared.get('registration_parameters'),
                           parameters=self.shared, **frame_details(self.images)) as operation:
            if self._should_cancel():
                operation.cancel()
                return
            try:
                with heavy_job(self._should_cancel), scratch_directory():
                    # Returned descriptors outlive this QThread's native object.
                    # cancel() sets the event even before the thread starts.
                    images, self.defect_repair = align_frames(
                        self.images, self.alignment, self.shared, self._cancelled.is_set,
                        reverse_registration=self.reverse_registration, return_report=True)
                if images is not None and not self._should_cancel():
                    self.ready.emit(images)
                else:
                    operation.cancel()
            except Exception as exc:
                if self._should_cancel() or isinstance(exc, RegistrationCancelled):
                    operation.cancel()
                else:
                    operation.fail()
                if not self._should_cancel():
                    self.failed.emit(str(exc) or type(exc).__name__)


class _TrackingRLock:
    """Reentrant cache lock exposing ``locked()`` alongside context-manager semantics."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._depth = 0

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        acquired = self._lock.acquire(blocking, timeout)
        if acquired:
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
    cursor = _unwrap_lazy_source(frame)
    validate = getattr(cursor, "validate_source", None)
    if callable(validate):
        validate()


def _roi_raw_develop_key(frame) -> tuple[Any, ...]:
    """Return active RawDevelopSettings tuple for developed RAW frames."""
    cursor = _unwrap_lazy_source(frame)
    path = getattr(cursor, "path", None)
    if not path or getattr(cursor, "linear_metadata", None) is not None:
        return ()
    from core.image_loader import is_raw_source

    if not is_raw_source(path):
        return ()
    from dataclasses import astuple
    from core.raw_develop import load_raw_develop_settings

    return astuple(load_raw_develop_settings().normalized())


def _evict_dead_roi_entry(dead_ref, key: int) -> None:
    with _ROI_CROP_CACHE_LOCK:
        entry = _ROI_CROP_CACHE.get(key)
        if entry is not None and entry[0] is dead_ref:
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
        entry = _ROI_CROP_CACHE.get(fid)
        if entry is None:
            return None
        ref, cached_box, cached_dev_key, arr = entry
        if ref() is not frame or cached_dev_key != dev_key:
            _ROI_CROP_CACHE.pop(fid, None)
            return None
        cx0, cy0, ccw, cch = cached_box
        if x0 < cx0 or y0 < cy0 or x0 + cw > cx0 + ccw or y0 + ch > cy0 + cch:
            return None
        _ROI_CROP_CACHE.move_to_end(fid)
        sub = arr[y0 - cy0:y0 - cy0 + ch, x0 - cx0:x0 - cx0 + cw]
        return np.ascontiguousarray(sub)


def _roi_cache_put(frame, box: tuple[int, int, int, int], arr: np.ndarray) -> None:
    if int(arr.nbytes) > _ROI_CROP_CACHE_MAX_BYTES // 2:
        return
    fid = id(frame)
    dev_key = _roi_raw_develop_key(frame)
    try:
        ref = weakref.ref(frame, lambda dead, key=fid: _evict_dead_roi_entry(dead, key))
    except TypeError:
        return
    with _ROI_CROP_CACHE_LOCK:
        _ROI_CROP_CACHE.pop(fid, None)
        _ROI_CROP_CACHE[fid] = (ref, box, dev_key, arr)
        total = sum(item[3].nbytes for item in tuple(_ROI_CROP_CACHE.values()))
        while len(_ROI_CROP_CACHE) > 1 and total > _ROI_CROP_CACHE_MAX_BYTES:
            _ROI_CROP_CACHE.popitem(last=False)
            total = sum(item[3].nbytes for item in tuple(_ROI_CROP_CACHE.values()))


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
        self.source_profile, self.display_profile = source_profile, display_profile
        self.apply_icc = apply_icc

    def run(self):
        import cv2
        from core.resource_policy import require_memory
        try:
            # Already-rendered pixels need only one display working set at a
            # time. They must stay interactive while fusion owns admission.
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
                    region = self.region
                    if region is None:
                        raise ValueError('No comparison region')
                    rx, ry, rw, rh = region
                    if rx < x or ry < y or rx + rw > x + w or ry + rh > y + h:
                        raise ValueError('Comparison region is outside the result')
                rx, ry, rw, rh = region
                pixels = self.image[ry-y:ry-y+rh, rx-x:rx-x+rw]
                scale = min(1.0, self.max_side / max(rw, rh))
                size = (max(1, int(round(rw * scale))), max(1, int(round(rh * scale))))
                if size != (rw, rh):
                    channels = pixels.shape[2] if pixels.ndim == 3 else 1
                    scaled_bytes = size[0] * size[1] * channels * pixels.dtype.itemsize
                    require_memory(self.retained_bytes + scaled_bytes * (14 if self.metadata is not None else 3)
                                   + size[0] * size[1] * 20)
                    if self._should_cancel():
                        return
                    pixels = cv2.resize(pixels, size, interpolation=cv2.INTER_AREA)
                else:
                    require_memory(self.retained_bytes + pixels.nbytes * (12 if self.metadata is not None else 2)
                                   + size[0] * size[1] * 20)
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
    """Fuse selected methods sequentially against the same aligned stack.

    Configurations are snapshots; frame storage is shared and must remain
    immutable until finished. result_ready bounds are (x, y, width, height),
    with origin (0, 0) for full renders. QThread owns the finished signal.
    """

    result_ready = pyqtSignal(str, object, object)
    method_failed = pyqtSignal(str, str)
    progress = pyqtSignal(int, int, str)
    cpu_fallback = pyqtSignal(str, tuple)

    def __init__(self, images, methods, per_method, shared, region,
                 roi_only=True, parent=None, *, defect_repair=None, aligned=False):
        super().__init__(parent)
        configure_native_worker_stack(self)
        self.images = images
        self.methods = tuple(methods)
        self.per_method = deepcopy(per_method)
        self.shared = deepcopy(shared)
        self.sharpen_strength = validate_sharpen_strength(
            self.shared.get('sharpen_strength', DEFAULT_SHARPEN_STRENGTH))
        self.region = tuple(region) if region is not None else None
        self.roi_only = bool(roi_only)
        self._materialized_images = None
        self.rendered_depth = {}
        self.aligned = aligned
        self.fusion_details = {}
        self.defect_repair = defect_repair

    def _settings(self, method):
        own = self.per_method.get(method, {})
        shared = self.shared
        options = shared.get('method_options', {}).get(method, shared)
        constructor = {
            'algorithm': method,
            'fusion_parameters': resolve_fusion_parameters(method, own),
            'use_gpu': bool(shared.get('use_gpu', True)),
            'resource_preference': shared.get('resource_preference', 'balanced'),
            'tile_enabled': (False if method in ('openfocus_a', 'openfocus_b', 'openfocus_c')
                             else bool(shared.get('tile_enabled', True))),
            'ai_batch_size': int(shared.get('ai_batch_size', 2)),
            'base_frame': options.get('base_frame', 'none'),
            'sort_mode': shared.get('sort_mode', 'asc'),
            'exposure_match': bool(options.get('exposure_match', False)),
            'exposure_reference_index': shared.get('exposure_reference_index'),
            'exposure_match_rgb': bool(shared.get('exposure_match_rgb', False)),
        }
        for key in ('tile_block_size', 'tile_overlap', 'tile_threshold'):
            if shared.get(key) is not None:
                constructor[key] = shared[key]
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

        spec = get_fusion(method)
        if spec.roi is None:
            return (0, 0, width, height), (x, y, w, h)
        parameters = resolve_fusion_parameters(method, self.per_method.get(method))
        halo, grid = resolve_runner(spec.roi)(parameters, width, height)
        base_frame = self.shared.get('method_options', {}).get(method, self.shared).get('base_frame', 'none')
        if base_frame in ("first", "last"):
            halo += 4 * 32  # Low-pass base correction follows fusion.
        if self.shared.get('sharpen_output', False) and self.sharpen_strength:
            halo += 4

        x0 = max(0, ((x - halo) // grid) * grid)
        y0 = max(0, ((y - halo) // grid) * grid)
        x1 = min(width, ((x + w + halo + grid - 1) // grid) * grid)
        y1 = min(height, ((y + h + halo + grid - 1) // grid) * grid)
        return (x0, y0, x1 - x0, y1 - y0), (x, y, w, h)

    def _fuse(self, method):
        from core.multi_focus_fusion import MultiFocusFusion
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
        streaming = get_fusion(method).streaming_sources
        cropped = None
        if context == (0, 0, width, height):
            if streaming:
                inputs = list(self.images)
            else:
                if self._materialized_images is None:
                    self._materialized_images = materialize_frames(self.images, self._should_cancel)
                inputs = list(self._materialized_images)
        else:
            from core.source_frames import ProcessedFrame, SourceFrame, crop_frame

            lazy_sources = any(isinstance(f, (SourceFrame, ProcessedFrame)) for f in self.images)
            if lazy_sources:
                cached_crops = [_roi_cache_get(f, context) for f in self.images]
                if all(c is not None for c in cached_crops):
                    inputs = cached_crops
                    cropped = ([crop_frame(f, x0, y0, cw, ch, should_cancel=self._should_cancel)
                                for f in self.images] if source_masks else None)
                else:
                    channels = self.images[0].shape[2] if self.images[0].ndim == 3 else 1
                    itemsize = np.dtype(self.images[0].dtype).itemsize
                    ctx_bytes = cw * ch * channels * itemsize
                    can_cache_ctx = (
                        ctx_bytes <= _ROI_CROP_CACHE_MAX_BYTES // 2
                        and ctx_bytes * len(self.images) <= _ROI_CROP_CACHE_MAX_BYTES
                    )
                    if streaming and not can_cache_ctx:
                        # Oversized partial ROI for a streaming method: pass lazy crops
                        # directly instead of materializing the whole ROI stack at once.
                        cropped = [
                            crop_frame(frame, x0, y0, cw, ch, should_cancel=self._should_cancel)
                            for frame in self.images
                        ]
                        inputs = cropped
                    else:
                        # Extract the union ROI box across all selected ROI methods once so
                        # switching/running multiple methods never re-demosaics full RAWs.
                        union_box = context
                        if len(self.methods) > 1:
                            boxes = [context]
                            for other in self.methods:
                                if other != method and get_fusion(other).roi is not None:
                                    _oc, _op = self._settings(other)
                                    octx, _ = self._input_bounds(other, _op, width, height)
                                    if octx != (0, 0, width, height):
                                        boxes.append(octx)
                            ux0 = min(b[0] for b in boxes)
                            uy0 = min(b[1] for b in boxes)
                            ux1 = max(b[0] + b[2] for b in boxes)
                            uy1 = max(b[1] + b[3] for b in boxes)
                            uw, uh = ux1 - ux0, uy1 - uy0
                            est_bytes = uw * uh * channels * itemsize
                            if (
                                est_bytes <= _ROI_CROP_CACHE_MAX_BYTES // 2
                                and est_bytes * len(self.images) <= _ROI_CROP_CACHE_MAX_BYTES
                            ):
                                union_box = (ux0, uy0, uw, uh)
                        ux0, uy0, uw, uh = union_box
                        union_lazy = [
                            crop_frame(frame, ux0, uy0, uw, uh, should_cancel=self._should_cancel)
                            for frame in self.images
                        ]
                        union_crops = materialize_frames(union_lazy, self._should_cancel)
                        union_bytes = uw * uh * channels * itemsize
                        if (
                            union_bytes <= _ROI_CROP_CACHE_MAX_BYTES // 2
                            and union_bytes * len(self.images) <= _ROI_CROP_CACHE_MAX_BYTES
                        ):
                            for frame, crop_arr in zip(self.images, union_crops):
                                if isinstance(frame, (SourceFrame, ProcessedFrame)):
                                    _roi_cache_put(frame, union_box, crop_arr)
                        if union_box == context:
                            inputs = list(union_crops)
                        else:
                            inputs = [
                                np.ascontiguousarray(c[y0 - uy0:y0 - uy0 + ch, x0 - ux0:x0 - ux0 + cw])
                                for c in union_crops
                            ]
                        cropped = ([crop_frame(f, x0, y0, cw, ch, should_cancel=self._should_cancel)
                                    for f in self.images] if source_masks else None)
            else:
                cropped = [crop_frame(frame, x0, y0, cw, ch, should_cancel=self._should_cancel)
                           for frame in self.images]
                inputs = cropped if streaming else materialize_frames(cropped, self._should_cancel)
        if source_masks:
            from core.fusion_masks import mask_regions

            geometry = self.images if context == (0, 0, width, height) else cropped
            params['mask_regions'] = mask_regions(geometry, source_masks, self._should_cancel)
        geometry = inputs
        color = self.shared.get('fusion_color')
        if color is not None:
            inputs = color.apply(inputs)
        # Fusion owns normalization under its processing lease.
        fusion = MultiFocusFusion(**constructor)
        from core.fusion_diagnostics import log_effective_fusion
        log_effective_fusion(fusion, inputs, origin='comparison',
                              thread_count=params['thread_count'], roi_only=self.roi_only,
                              requested_region=self.region, input_region=context, output_region=bounds,
                              sharpen_output=bool(self.shared.get('sharpen_output', False)),
                              sharpen_strength=self.sharpen_strength,
                              auto_defect_repair=bool(self.shared.get('auto_defect_repair', False)),
                              registration_parameters=self.shared.get('registration_parameters'))
        inputs, is_16bit = prepare_fusion_input(inputs, self._should_cancel)
        if self._should_cancel():
            return None
        observer = nullcontext()
        validity = None
        depth = None
        depth_spec = fusion.descriptor.depth
        if not self.roi_only and depth_spec is not None and depth_spec.render_attached:
            from core.render_context import RenderAlignmentMask, store_rendered_focus
            from core.source_frames import observe_resolved_frames

            def capture(positions, scale):
                nonlocal depth
                try:
                    stored = store_rendered_focus(positions, scale, (ch, cw),
                                                  should_cancel=self._should_cancel)
                except (OSError, MemoryError):
                    get_logger(__name__).warning('could not retain rendered focus positions', exc_info=True)
                    return
                if stored is not None:
                    index, valid_rect = stored
                    index.flags.writeable = False
                    depth = {
                        'index': index, 'valid_rect': valid_rect, 'frame_count': len(inputs),
                        'reverse_order': fusion.descriptor.sort_frames and fusion.sort_mode == 'desc',
                        'parameters': dict(constructor['fusion_parameters']),
                        'method': method, 'roi_rect': None,
                    }

            params['focus_callback'] = capture
            if self.aligned:
                validity = RenderAlignmentMask(geometry, None, self._should_cancel)
                observer = observe_resolved_frames(validity.capture)
        with observer:
            result = fusion.fuse(input_source=inputs, img_resize=None,
                                 should_cancel=self._should_cancel,
                                 cpu_fallback_callback=lambda reasons: self.cpu_fallback.emit(method, reasons),
                                 **params)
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
        if self.shared.get('sharpen_output', False):
            from utils.output_sharpen import sharpen_output
            result = sharpen_output(result, self._should_cancel, strength=self.sharpen_strength,
                                    thread_count=params['thread_count'])
        x, y, w, h = bounds
        if context != bounds:
            result = result[y - y0:y - y0 + h, x - x0:x - x0 + w]
        result = store_frame(quantize_fuse_output(result, is_16bit))
        details = fusion.fusion_details
        if details is not None:
            sharpened = bool(self.shared.get('sharpen_output', False))
            options = details.options + (('sharpen_output', sharpened),)
            if source_masks:
                options += (('fusion_mask_frames', len(source_masks)),)
            if sharpened:
                options += (('sharpen_strength', self.sharpen_strength),)
            self.fusion_details[method] = replace(details, options=options,
                                                  defect_repair=self.defect_repair)
        if depth is not None:
            self.rendered_depth[method] = depth
        return result, bounds

    def run(self):
        with log_operation("comparison_preview", methods=self.methods, parameters=self.per_method,
                           shared_parameters=self.shared, region=self.region, roi_only=self.roi_only,
                           **frame_details(self.images)) as operation:
            try:
                with heavy_job(self._should_cancel), scratch_directory():
                    failed = self._run_admitted()
                if failed:
                    operation.fail()
                if self._should_cancel():
                    operation.cancel()
            except RegistrationCancelled:
                operation.cancel()
                return

    def _run_admitted(self):
        total = len(self.methods)
        failed = False
        for index, method in enumerate(self.methods):
            if self._should_cancel():
                return failed
            self.progress.emit(index, total, method)
            if self._should_cancel():
                return failed
            with log_operation("comparison_method", method=method,
                               parameters=self.per_method.get(method, {}), shared_parameters=self.shared,
                               region=self.region, roi_only=self.roi_only,
                               **frame_details(self.images)) as operation:
                try:
                    rendered = self._fuse(method)
                    if self._should_cancel():
                        operation.cancel()
                        return failed
                    if rendered is not None:
                        result, bounds = rendered
                        from utils.logging_setup import image_result_details
                        get_logger(__name__).info(
                            'comparison final result method=%s bounds=%s pixels=%s',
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
