"""Bridge wiring single-pass streaming align+fuse into RenderWorker (GUI + Queue)."""
from __future__ import annotations

import time
from dataclasses import replace

from core.algorithms import depth_parameters, get_fusion
from core.frame_storage import is_mapped_frame, store_frame
from core.fusion_diagnostics import log_effective_fusion
from core.registration import RegistrationCancelled, apply_alignment_plan
from core.render_context import RegistrationDetails, RenderAlignmentMask, store_rendered_focus
from core.stream_align_fuse import check_streaming_eligibility, stream_align_and_fuse
from utils import performance_profile, sensor_cleanup
from utils._linear_tones import linear_stack
from utils.image_utils import prepare_fusion_input, quantize_fuse_output
from utils.logging_setup import get_logger

logger = get_logger(__name__)


def try_stream_render_align_fuse(worker, *, manual_cleanup: bool):
    """Run zero-wait streaming align+fuse for RenderWorker when eligible.

    Returns ``(processed_images, fusion_result, device_name, fusion_time)`` on
    success, or ``None`` when the render should follow the classic two-pass
    path (cached alignment hit, ROI, masks, preview, non-streaming method, etc.).
    """
    if worker.preview or not worker.need_fusion or not worker.algorithm or worker.algorithm == 'none':
        return None
    frames = list(worker.raw_images)
    tile_kw = worker._tile_kwargs(worker.algorithm)
    if not check_streaming_eligibility(
        steps=worker.alignment, algorithm=worker.algorithm, use_gpu=worker.use_gpu, frames=frames,
        reg_params=worker.registration_parameters, sort_mode=worker.sort_mode,
        base_frame=worker.base_frame, tile_enabled=bool(tile_kw['tile_enabled']),
        tile_threshold=tile_kw['tile_threshold'], preview=worker.preview,
        need_fusion=worker.need_fusion, roi_rect=worker.roi_rect, manual_cleanup=manual_cleanup,
        auto_defect_repair=worker.auto_defect_repair,
        defect_mask_path=getattr(worker, 'defect_mask_path', None),
        flat_field_path=getattr(worker, 'flat_field_path', None),
        mask_regions=worker.fusion_masks,
        fusion_color=worker.fusion_color, exposure_match=worker.exposure_match,
        exposure_match_rgb=worker.exposure_match_rgb, allow_exposure_match_rgb=False,
        exposure_reference_index=worker.exposure_reference_index,
        reverse_registration=worker._reverse_registration, alignment_roi=worker.alignment_roi,
        fusion_parameters=worker.fusion_parameters,
        allow_alignment_roi=False, alignment_report=worker.alignment_report,
    ):
        return None
    worker._cache_source_images = list(frames)
    if worker._load_cached_alignment() is not None:
        return None

    from core.workers import _apply_optional_sharpen
    should_cancel = lambda: worker.is_cancelled
    spec = get_fusion(worker.algorithm)
    profile = performance_profile.current()
    fusion = worker._build_fusion(
        worker.algorithm, worker.fusion_parameters,
        base_frame=worker.base_frame, sort_mode=worker.sort_mode, **tile_kw,
    )
    log_effective_fusion(
        fusion, frames, origin='render', thread_count=worker.thread_count,
        sharpen_output=worker.sharpen_output, sharpen_strength=worker.sharpen_strength,
        auto_defect_repair=worker.auto_defect_repair, registration=worker.alignment,
        registration_parameters=worker.registration_parameters,
        registration_brightness_reference='last' if worker.exposure_match else 'first',
        reverse_registration=worker._reverse_registration,
    )
    fusion.prepared_cache, fusion.retain_preparation = worker.prepared_cache, worker.retain_preparation
    images, is_16bit = prepare_fusion_input(frames, should_cancel)
    live_preview = None
    if worker.live_preview_sink is not None and spec.supports_live_preview:
        from core.fusion_live_preview import LiveFusionPreview
        live_preview = LiveFusionPreview(worker.live_preview_sink)

    fusion_kwargs = {'cpu_fallback_callback': worker.cpu_fallback_signal.emit}
    if not worker.preview and spec.depth is not None and spec.depth.render_attached:
        def capture(positions, scale):
            try:
                depth = store_rendered_focus(
                    positions, scale, positions.shape[:2], should_cancel=should_cancel)
            except (OSError, MemoryError):
                logger.warning('could not retain rendered focus positions', exc_info=True)
                return
            if depth is not None:
                depth[0].flags.writeable = False
                worker.rendered_depth = {
                    'index': depth[0], 'valid_rect': depth[1], 'frame_count': len(images),
                    'reverse_order': fusion.descriptor.sort_frames and fusion.sort_mode == 'desc',
                    'parameters': depth_parameters(worker.algorithm, worker.fusion_parameters),
                }
        fusion_kwargs['focus_callback'] = capture

    worker.stage_signal.emit('fuse')
    started = time.monotonic()
    with profile.stage('fusion', resources=True), profile.stage('fuse'), linear_stack(getattr(worker, 'linear_metadata', None)):
        result, plan = stream_align_and_fuse(
            images, fusion=fusion, reg_params=worker.registration_parameters,
            exposure_match=worker.exposure_match, thread_count=worker.thread_count,
            should_cancel=should_cancel,
            progress_callback=worker._fusion_progress(len(images)),
            live_preview=live_preview,
            fusion_kwargs=fusion_kwargs,
        )
    fusion_time = time.monotonic() - started
    if should_cancel():
        raise RegistrationCancelled()

    worker.stage_signal.emit('finalize')
    worker.prepared_cache = fusion.prepared_cache
    worker._alignment_plan = plan
    worker.alignment_computed = True
    worker.alignment_reused = False
    worker.registration_details = RegistrationDetails(dispatch=())
    processed_images = apply_alignment_plan(
        frames, plan, defer_warps=True, should_cancel=should_cancel)
    if worker.rendered_depth is not None:
        validity = RenderAlignmentMask(processed_images, None, should_cancel)
        worker._resolve_depth_validity(validity, None, profile, None)
    if worker.sensor_denoise and result is not None:
        result = sensor_cleanup.denoise_fused_frame(result, is_16bit=is_16bit, should_cancel=should_cancel)
    if worker.sharpen_output and result is not None:
        with profile.stage('sharpen'):
            result = _apply_optional_sharpen(
                result, True, worker.sharpen_strength, worker.thread_count, should_cancel)
    device = fusion.get_info()['device'] if spec.neural or spec.opencl else 'CPU'
    with profile.stage('finalize_output'):
        quantized = quantize_fuse_output(result, is_16bit)
        if worker.sharpen_output and worker.sharpen_strength and quantized is result and result is not None and not is_mapped_frame(result):
            result = store_frame(result)
        else:
            result = quantized
    if (details := fusion.fusion_details) is not None:
        options = details.options + (
            ('sharpen_output', worker.sharpen_output), ('sensor_denoise', worker.sensor_denoise),
            ('defect_mask', bool(worker.defect_mask_path)), ('auto_defect_repair', worker.auto_defect_repair),
        ) + ((('sharpen_strength', worker.sharpen_strength),) if worker.sharpen_output else ())
        worker._pending_fusion_details = replace(details, options=options)
    return processed_images, result, device, fusion_time
