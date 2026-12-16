"""Temporary-storage estimates made before a render starts (no Qt, no pixels)."""
from core.algorithms import alignment_steps, get_fusion, resolve_runner


def stream_without_snapshots(frames, spec, tile_threshold=None):
    """Apply the same whole-stack limit before alignment, cropping and fusion."""
    from core import frame_resolution_cache as cache
    if spec is None or spec.family != 'openfocus' or not spec.streaming_sources:
        return False
    if cache.within_retention_limit(frames, cache.NATIVE_PREPARED_FRAME_LIMIT_BYTES):
        return False
    return not (tile_threshold is not None and spec.tile_decider
                and resolve_runner(spec.tile_decider)(frames, tile_threshold))


def defers_warps(steps, preview, need_fusion, algorithm, *, preserve_geometry=False):
    """Whether registration keeps lazy warps instead of materializing frames."""
    return (bool(steps) and (preserve_geometry or not preview)
            and all(step in ('openfocus', 'homography', 'ecc') for step in steps)
            and (preserve_geometry or not need_fusion or get_fusion(algorithm).streaming_sources))


def open_render_scope(frames, *, steps, method, need_fusion, tile_threshold, exposure_match, should_cancel):
    """Enter frame_resolution_cache.render_scope with canonical deferred/reuse sizing."""
    from core import frame_resolution_cache
    defer = defers_warps(steps, False, need_fusion, method)
    reuse_only = stream_without_snapshots(frames, get_fusion(method) if need_fusion else None, tile_threshold)
    mandatory = frame_resolution_cache.mandatory_staging_bytes(
        frames, alignment_steps=len(steps), exposure_match=exposure_match,
        deferred=defer or (reuse_only and not steps))
    return defer, frame_resolution_cache.render_scope(
        frames, mandatory_bytes=mandatory, reuse_only=reuse_only, should_cancel=should_cancel)


def render_storage_estimate(frames, *, algorithm, alignment, need_fusion=True,
                            exposure_match=False, cleanup=False, transfer_request=False, tile_threshold=None):
    """Scratch estimate of a full render from frame metadata: no pixels decoded."""
    from core.frame_resolution_cache import mandatory_staging_bytes, planned_cache_bytes
    from core.source_frames import frame_has_mapped_pixels
    frames = list(frames)
    if not frames:
        return 0, 0, 0, []
    steps = alignment_steps(alignment)
    deferred = defers_warps(steps, False, need_fusion, algorithm)
    spec = get_fusion(algorithm) if need_fusion else None
    lazy = need_fusion and spec.streaming_sources
    reuse_only = stream_without_snapshots(frames, spec, tile_threshold)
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
        frames, alignment_steps=len(steps), exposure_match=exposure_match, deferred=deferred or (reuse_only and not steps))
    if transfer_request:
        from core.frame_transport import estimate_request_spill
        required_transfer, possible_transfer = estimate_request_spill(frames)
        minimum += required_transfer
        expected += possible_transfer
    optional, sources = planned_cache_bytes(frames, reuse_only=reuse_only)
    return minimum, expected, optional, sources
