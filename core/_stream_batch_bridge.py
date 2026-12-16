"""Bridge: single-pass streaming align+fuse for BatchWorker single-stack renders."""
import numpy as np

from core.algorithms import resolve_fusion_parameters
from core.stream_align_fuse import can_stream_align_and_fuse, stream_align_and_fuse


def try_stream_batch_align_fuse(worker, frames, method, settings, runtime, *, steps):
    """Run the zero-wait single-pass streaming path for one batch stack.

    Returns ``(fused, is_16bit)``, or ``None`` when the stack is not eligible so
    the caller falls back seamlessly to the classic two-pass align -> fuse path.
    """
    if not steps or not (method and method != 'none') or settings.get('defect_mask_path') or settings.get('flat_field_path'):
        return None
    frames = list(frames)
    if any(getattr(f, 'dtype', None) == np.uint16 for f in frames):
        return None  # 16-bit stacks need the two-pass ICC color-planning path
    tile = worker._resolve_tile_kwargs(method)
    reg_params = worker.registration_parameters
    if not can_stream_align_and_fuse(
            steps=steps, algorithm=method, use_gpu=worker.use_gpu, tiling=tile['tile_enabled'],
            mask_regions=None, img_resize=None, reg_params=reg_params,
            sort_mode=runtime.get('sort_mode', 'asc'), base_frame=runtime.get('base_frame', 'none'),
            save_aligned=bool(settings.get('save_aligned', False)), frames=frames,
            exposure_match=worker.exposure_match):
        return None
    fusion = worker._build_fusion(method, resolve_fusion_parameters(method, settings.get('fusion_params')),
                                  base_frame=runtime.get('base_frame', 'none'),
                                  sort_mode=runtime.get('sort_mode', 'asc'), **tile)
    worker._log_batch_fusion(fusion, frames, origin='batch', steps=steps, registration_width=None)
    fused, _plan = stream_align_and_fuse(frames, fusion=fusion, reg_params=reg_params,
                                         exposure_match=worker.exposure_match, thread_count=worker.thread_count,
                                         should_cancel=lambda: worker.is_cancelled)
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
