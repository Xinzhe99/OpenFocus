"""Structured fusion diagnostics shared by desktop and headless processing."""
from core.algorithms import get_fusion
from utils.logging_setup import log_action


def log_effective_fusion(fusion, images, **context):
    """Record effective settings and ordered source headers without paths or pixels."""
    keys = ('algorithm', 'fusion_parameters', 'use_gpu', 'resource_preference',
            'tile_enabled', 'tile_block_size', 'tile_overlap', 'tile_threshold',
            'ai_batch_size', 'base_frame', 'sort_mode', 'exposure_match', 'exposure_match_rgb')
    settings = {key: getattr(fusion, key, None) for key in keys}
    sources = [{'index': i, 'shape': tuple(f.shape) if getattr(f, 'shape', None) is not None else None,
                'dtype': str(f.dtype) if getattr(f, 'dtype', None) is not None else None}
               for i, f in enumerate(images)]
    order = list(range(len(sources)))
    if settings['algorithm'] and get_fusion(settings['algorithm']).sort_frames and settings['sort_mode'] == 'desc':
        order.reverse()
    log_action('fusion.effective', settings=settings, sources=sources, fusion_order=order,
               exposure_reference_index=fusion.exposure_reference_for(len(sources)), **context)
