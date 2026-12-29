"""Bridge: single-pass streaming align+fuse for BatchWorker single-stack renders."""
from core.algorithms import resolve_fusion_parameters
from core.stream_align_fuse import check_streaming_eligibility, stream_align_and_fuse


def try_stream_batch_align_fuse(worker, frames, method, settings, runtime, *, steps):
    """Run the zero-wait single-pass streaming path for one batch stack.

    Returns ``(fused, is_16bit)``, or ``None`` when the stack is not eligible so
    the caller falls back seamlessly to the classic two-pass align -> fuse path.
    """
    if (not steps or not (method and method != 'none')
            or (worker.exposure_match
                and getattr(worker, 'exposure_reference_index', None) not in (None, 0))):
        return None  # short-circuit before tile/param resolution when fusion/steps/ref are ineligible
    frames = list(frames)
    tile = worker._resolve_tile_kwargs(method)
    reg_params = worker.registration_parameters
    if not check_streaming_eligibility(
            steps=steps, algorithm=method, use_gpu=worker.use_gpu, frames=frames,
            reg_params=reg_params, sort_mode=runtime.get('sort_mode', 'asc'),
            base_frame=runtime.get('base_frame', 'none'),
            save_aligned=bool(settings.get('save_aligned', False)), allow_uint16=False,
            tile_enabled=bool(tile['tile_enabled']),
            tile_threshold=tile['tile_threshold'],
            defect_mask_path=settings.get('defect_mask_path'),
            flat_field_path=settings.get('flat_field_path'),
            auto_defect_repair=bool(settings.get('auto_defect_repair') or runtime.get('auto_defect_repair')),
            exposure_match=worker.exposure_match,
            exposure_match_rgb=worker.exposure_match_rgb,
            allow_exposure_match_rgb=False,
            fusion_parameters=settings.get('fusion_params'),
            exposure_reference_index=getattr(worker, 'exposure_reference_index', None)):
        return None
    fusion = worker._build_fusion(method, resolve_fusion_parameters(method, settings.get('fusion_params')),
                                  base_frame=runtime.get('base_frame', 'none'),
                                  sort_mode=runtime.get('sort_mode', 'asc'), **tile)
    worker._log_batch_fusion(fusion, frames, origin='batch', steps=steps, registration_width=None)
    fused, _plan = stream_align_and_fuse(frames, fusion=fusion, reg_params=reg_params,
                                         exposure_match=worker.exposure_match, thread_count=worker.thread_count,
                                         should_cancel=lambda: worker.is_cancelled, cache_plan=False)
    return fused, False


def decode_jpeg_thumbnail(path):
    """Fast 1/8 DCT JPEG decode for batch folder thumbnails, returning None on non-JPEG/error."""
    if not str(path).lower().endswith(('.jpg', '.jpeg')):
        return None
    try:
        import imagecodecs
        with open(path, 'rb') as fh:
            return imagecodecs.jpeg8_decode(fh.read(), outcolorspace='BGR', scale=(1, 8))
    except (ImportError, OSError, ValueError):
        return None
