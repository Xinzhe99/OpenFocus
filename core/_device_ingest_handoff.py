"""Zero-copy handoff: raw-frame geometry + pixels for GPU-resident ABC ingest.

L5a of the GPU-resident zero-copy plan (see the phase-2 spec).
The classic path bakes each frame's alignment into pixels on the host and then
uploads the result, so every frame pays several host->device transfers plus a
per-frame blocking readback.  When the device can warp the *raw* frame itself
(OpenCL Lanczos4 with fp64 + round-to-nearest-even) the drivers instead upload
the un-baked source once and let the ingest kernel do warp + exposure +
normalize on the device.

This module recognizes the alignment processor on a ``ProcessedFrame``, extracts
the dst->src homography and the raw pixels behind the chain, and decides whether
a whole stack can take the passthrough.  It imports neither PyQt6 nor
``source_frames`` at module load; every ``source_frames`` dependency is deferred.
``'alignment'`` processors carry ``AlignmentTransform.inverse_matrix`` (already
dst->src); ``'perspective'`` processors carry ``PerspectiveWarp.matrix`` (src->dst),
inverted with ``cv2.invert``.  Passthrough requires *every* frame to qualify;
any failure drops the stack to ``passthrough=False``.  L5a is the no-crop case:
a non-identity transform must leave ``valid_bounds`` full-frame.
"""
from __future__ import annotations

import cv2
import numpy as np

from fusion_methods._openfocus_gpu_post import DeviceIngestPlan

_PASSTHROUGH_INTERPOLATION = ('lanczos', 'linear', 'bicubic')


def _processor_gain(frame):
    """The scalar exposure gain baked on ``frame``'s top processor, else ``None``."""
    from core.source_frames import _ExposureGain

    processor = getattr(frame, 'processor', None)
    gain = getattr(processor, 'gain', None) if type(processor) is _ExposureGain else None
    return float(gain) if isinstance(gain, (int, float, np.floating)) else None


def extract_frame_geometry(frame):
    """Return ``(raw, dst_to_src, interpolation, top, aligned)`` for a frame chain.

    Walks the ``ProcessedFrame`` chain, peeling alignment and exposure processors
    off the top.  Recognizes ``'alignment'`` (take ``transform.inverse_matrix``
    directly) and ``'perspective'`` (invert ``warp.matrix``); ``aligned`` reports
    whether either was found.  Returns ``None`` when the chain carries an unknown
    processor, a non-integer dtype, more than four channels, or a crop whose
    shape differs from the underlying source.
    """
    from core.source_frames import _match_alignment_processor, _ExposureGain, ProcessedFrame

    raw, interpolation, inverse, aligned = frame, 'lanczos', np.eye(3), False
    while isinstance(raw, ProcessedFrame):
        matched = _match_alignment_processor(raw.processor)
        if matched is not None and matched[0] == 'alignment':
            transform = matched[1]
            inverse = np.asarray(transform.inverse_matrix, np.float64).reshape(3, 3)
            interpolation = matched[2] or 'lanczos'
            aligned, raw = True, raw.source
            continue
        if matched is not None and matched[0] == 'perspective':
            warp = matched[1]
            matrix = np.asarray(warp.matrix, np.float64).reshape(3, 3)
            _, inverted = cv2.invert(matrix)
            if inverted is None:
                return None
            inverse = np.asarray(inverted, np.float64).reshape(3, 3)
            interpolation = getattr(warp, 'interpolation', 'lanczos') or 'lanczos'
            aligned, raw = True, raw.source
            continue
        if type(raw.processor) is _ExposureGain:
            raw = raw.source
            continue
        return None  # ROI / tile / color-transform processor: not L5a-safe
    shape = tuple(raw.shape)
    channels = 1 if len(shape) == 2 else int(shape[2])
    if channels not in (1, 2, 3, 4) or raw.dtype not in (np.uint8, np.uint16):
        return None
    return raw, inverse, interpolation, frame, aligned


def extract_frame_geometry_safe(frame):
    """``extract_frame_geometry`` plus the no-crop guard (L5a)."""
    found = extract_frame_geometry(frame)
    if found is None:
        return None
    raw, inverse, interpolation, top, aligned = found
    if tuple(raw.shape) != tuple(top.shape):
        return None  # auto_crop inset the raw source: L5b territory
    return raw, inverse, interpolation, aligned


def build_device_ingest_plan(chain, frames, gains=None):
    """Build the ingest plan for ``frames``, enabling passthrough when possible.

    Returns ``DeviceIngestPlan(chain=chain)`` (identical to the old empty plan)
    unless every frame qualifies for the GPU-resident Lanczos4 passthrough, in
    which case the matrices, gains and ``passthrough=True`` are filled in.
    """
    frames = list(frames)
    empty = DeviceIngestPlan(chain=chain)
    if chain is None or len(frames) < 2:
        return empty
    device = getattr(chain, 'device', None)
    try:
        from fusion_methods._openfocus_gpu_lanczos import supports_exact_lanczos
        lanczos_ready = supports_exact_lanczos(device)
    except Exception:
        lanczos_ready = False
    if not lanczos_ready:
        return empty
    matrices, exposure_gains, interpolation, aligned = [], [], None, False
    for index, frame in enumerate(frames):
        found = extract_frame_geometry_safe(frame)
        if found is None:
            return empty
        _raw, inverse, frame_interp, has_alignment = found
        aligned = aligned or has_alignment
        if frame_interp not in _PASSTHROUGH_INTERPOLATION:
            return empty
        if interpolation is None:
            interpolation = frame_interp
        elif frame_interp != interpolation:
            return empty
        matrices.append(inverse.astype(np.float64))
        gain = gains[index] if gains is not None and index < len(gains) else None
        if gain is None:
            gain = _processor_gain(frame)
            if gain is None:
                return empty  # an exposure processor without a known gain cannot be device-applied
        exposure_gains.append(gain)
    if not aligned:
        return empty  # an unaligned stack has nothing for the device to warp
    return DeviceIngestPlan(chain=chain, matrices=matrices, exposure_gains=exposure_gains,
                            interpolation=interpolation, crop_rect=None, passthrough=True)


def raw_source_pixels(frame, should_cancel=None):
    """Un-baked pixels behind ``frame`` (or the frame itself when already raw)."""
    from core.source_frames import ProcessedFrame, resolve_frame

    found = extract_frame_geometry(frame) if isinstance(frame, ProcessedFrame) else None
    return resolve_frame(found[0] if found is not None else frame, should_cancel=should_cancel)

__all__ = ['build_device_ingest_plan', 'extract_frame_geometry', 'extract_frame_geometry_safe',
           'raw_source_pixels']