"""Headless alignment + fusion render pipeline runner (no Qt dependency)."""
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
import time

import numpy as np

from constants import (
    DEFAULT_THREAD_COUNT, OPENFOCUS_WIDE_ALIGNMENT_BACKEND, PERSPECTIVE_PLAN_BACKEND,
    RESOURCE_PREFERENCE_DEFAULT, TILE_THRESHOLD,
)
from core import frame_resolution_cache as _frc, frame_storage as _fs, render_context, source_frames, workers as _w
from core.algorithms import alignment_steps, desktop_registration_parameters, get_fusion, resolve_fusion_parameters
from core.frame_storage import estimate_fusion_space, is_mapped_frame, scratch_directory, store_frame
from core.fusion_diagnostics import log_effective_fusion
from core.registration import RegistrationCancelled, deferred_alignment_timer
from core.registration_errors import RejectedAlignmentFrame
from core.render_context import RegistrationDetails
from core.resource_policy import cpu_facts, heavy_job, log_render_resources
from core.storage_preflight import defers_warps, stream_without_snapshots
from core.transparency import restore_transparent_canvas
from core.workers import PREVIEW_MIN_SIDE, PREVIEW_SCALE, _BasePipelineMixin, _DirectSignal
from utils import performance_profile, sensor_cleanup
from utils.image_utils import prepare_fusion_input, quantize_fuse_output
from utils.logging_setup import frame_details, get_logger, log_operation
from utils.output_sharpen import DEFAULT_SHARPEN_STRENGTH, validate_sharpen_strength

logger = get_logger(__name__)


class _RenderPipelineMixin:
    """后台执行图像配准和融合的线程（从 main.py 抽离）"""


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
                 alignment_roi=None, fusion_masks=None, fusion_color=None, linear_metadata=None):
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
        self._reverse_registration = _w._ordered_openfocus_registration(self.alignment, algorithm, sort_mode)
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
        self.linear_metadata = linear_metadata
        self._defer_warps = defers_warps(self.alignment, self.preview, self.need_fusion, self.algorithm, preserve_geometry=bool(self.fusion_masks))
        self.alignment_report = [] if collect_alignment_report else None
        self.prepared_cache = prepared_cache
        self.retain_preparation, self.retain_aligned_pixels = bool(retain_preparation), bool(retain_aligned_pixels)
        self.profile_performance, self.render_timings = bool(profile_performance), {}
        self._deferred_alignment_time = self._fusion_preparation_time = 0.0
        self.defect_repair = self._alignment_plan = self.registration_details = self.performance_report = None
        self.cache_aligned_images = None
        self.alignment_report_provenance = self.rendered_depth = self.fusion_details = self._pending_fusion_details = self._render_error_category = None

    def _record_render_error(self, exc):
        self._render_error_category = _w._render_error_category(exc)

    def run(self):
        self._render_error_category = self.fusion_details = self.defect_repair = self.registration_details = self._pending_fusion_details = None
        self.cache_aligned_images = None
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
            _w.log_action('render.performance', **performance_profile.compact(report))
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
                _w.log_action('render.scratch', directory=directory, goal_bytes=int(goal), explicit=state.explicit_directory is not None)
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
            processed.append(store_frame(_w._downscale_for_preview(_w.processing_preview(frame))))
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
                _w._adjust_reversed_report(self.alignment_report, len(self.raw_images))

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
                processed_images = _w._materialize_pipeline_stack(
                    sources, self.raw_images, lambda: self.is_cancelled, need_fusion=self.need_fusion,
                    exposure_match=self.exposure_match, steps_count=len(self.alignment) if need_registration else 0,
                    manual_cleanup=manual_cleanup, thread_count=self.thread_count,
                    resource_preference=self.resource_preference, progress_callback=self.progress_signal.emit)
        if manual_cleanup:
            processed_images = _w._apply_manual_sensor_cleanup(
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
            _w.log_action('render.depth_retained', method=self.algorithm, roi=roi_rect_int, shape=list(self.rendered_depth['index'].shape),
                       reverse_order=self.rendered_depth['reverse_order'], parameters=self.rendered_depth['parameters'])
        return added_align

    def _run_admitted_body(self):
        self._raise_if_cancelled()
        started, profile = time.monotonic(), performance_profile.current()
        manual_cleanup, defect_repair = bool(self.defect_mask_path), self.roi_defect_repair
        _w._preflight_defect_mask(self.defect_mask_path, self.load_scale_factor, self.source_paths,
                               lambda: self.is_cancelled, require_matching_count=True, count=len(self.raw_images))
        alignment_time, registration_time, fusion_time, device_name = 0.0, 0.0, 0.0, "CPU"
        _w._raise_if_alpha_disallowed(self.raw_images, bool(self.alignment or self.preview or self.roi_rect is not None or not self.need_fusion))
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
                        processed_images = _w.materialize_frames(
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
                _w.log_action('render.fusion_region', roi_rect=roi_rect_int, full_frame_roi=full_frame_roi, roi_base_index=roi_base,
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
        if not self.need_fusion and processed_images and self.exposure_match:
            self.cache_aligned_images = processed_images
            with profile.stage('exposure_match'):
                processed_images = source_frames.match_align_only_exposure(
                    processed_images, lambda: self.is_cancelled,
                    exposure_match_rgb=self.exposure_match_rgb,
                    exposure_reference_index=self.exposure_reference_index)
            self._raise_if_cancelled()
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
        effective_roi = (_w._scale_roi(self.alignment_roi, self.raw_images[0].shape[:2], images[0].shape[:2])
                         if self.alignment_roi is not None and images and self.raw_images else self.alignment_roi)
        try:
            images, registration = _w._align_ordered(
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
                    _w._adjust_reversed_report(recovery, len(images))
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
            base_full_image = store_frame(_w.resolve_frame(base, should_cancel=lambda: self.is_cancelled))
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

    def _fusion_files(self, reverse):
        """The file of each photo in the order of the merge, for previews and stored photos, which are bare pixels."""
        from core.focus_order import source_paths
        files = source_paths(self.raw_images)
        if len(self.source_paths) == len(files):
            files = [path or other for path, other in zip(files, self.source_paths)]
        return files[::-1] if reverse else files

    def _run_fusion(self, images, should_cancel=None, progress_callback=None, depth_crop=None):
        self._deferred_alignment_time = 0.0
        started, spec, self.rendered_depth, domain_shape = time.monotonic(), get_fusion(self.algorithm), None, images[0].shape[:2]
        with deferred_alignment_timer() as align_timer:
            images, transparent = _w._crop_transparent_for_gui(images, should_cancel)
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
            from core.focus_order import stack_files
            from utils._linear_tones import linear_stack
            files = self._fusion_files(fusion.descriptor.sort_frames and fusion.sort_mode == 'desc')
            with profile.stage('fusion', resources=True), profile.stage('fuse'), linear_stack(self.linear_metadata), stack_files(files):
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
                result = _w._apply_optional_sharpen(result, True, self.sharpen_strength, self.thread_count, should_cancel)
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




class HeadlessRenderJob(_RenderPipelineMixin, _BasePipelineMixin):
    """Pure-Python render job using synchronous signals (used in isolated child processes)."""

    def __init__(self, *args, **kwargs):
        self.finished_signal = _DirectSignal()
        self.progress_signal = _DirectSignal()
        self.stage_signal = _DirectSignal()
        self.cpu_fallback_signal = _DirectSignal()
        self.error_signal = _DirectSignal()
        super().__init__(*args, **kwargs)
