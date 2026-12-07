"""Temporary-storage estimates made before a render starts (no Qt, no pixels)."""
from core.algorithms import alignment_steps, get_fusion


def defers_warps(steps, preview, need_fusion, algorithm, *, preserve_geometry=False):
    """Whether registration keeps lazy warps instead of materializing frames."""
    return (bool(steps) and (preserve_geometry or not preview)
            and all(step in ('openfocus', 'homography', 'ecc') for step in steps)
            and (preserve_geometry or not need_fusion or get_fusion(algorithm).streaming_sources))


def render_storage_estimate(frames, *, algorithm, alignment, need_fusion=True,
                            exposure_match=False, cleanup=False, transfer_request=False):
    """Scratch estimate of a full render from frame metadata: no pixels decoded."""
    from core.frame_resolution_cache import mandatory_staging_bytes, planned_cache_bytes
    from core.source_frames import frame_has_mapped_pixels
    frames = list(frames)
    if not frames:
        return 0, 0, 0, []
    steps = alignment_steps(alignment)
    deferred = defers_warps(steps, False, need_fusion, algorithm)
    lazy = need_fusion and get_fusion(algorithm).streaming_sources
    minimum = materialization = 0
    if not (deferred or (lazy and not steps)):
        materialization = sum(frame.nbytes for frame in frames if not frame_has_mapped_pixels(frame))
        if not steps:
            minimum = materialization
    estimated_extra = materialization - minimum
    if cleanup and materialization:
        estimated_extra += sum(frame.nbytes for frame in frames)
    if need_fusion:
        height, width = frames[0].shape[:2]
        estimated_extra += height * width * (3 * 4 + 4 + 3 * frames[0].dtype.itemsize)
    expected = minimum + estimated_extra + mandatory_staging_bytes(
        frames, alignment_steps=len(steps), exposure_match=exposure_match, deferred=deferred)
    if transfer_request:
        from core.frame_transport import estimate_request_spill
        required_transfer, possible_transfer = estimate_request_spill(frames)
        minimum += required_transfer
        expected += possible_transfer
    optional, sources = planned_cache_bytes(frames)
    return minimum, expected, optional, sources
