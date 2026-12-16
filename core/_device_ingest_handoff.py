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

from functools import partial

import cv2
import numpy as np

from fusion_methods._openfocus_gpu_post import DeviceIngestPlan

_PASSTHROUGH_INTERPOLATION = ('lanczos', 'linear', 'bicubic')


def _processor_gain(frame):
    """``(has_exposure, gain)`` for the ``_ExposureGain`` on ``frame``'s chain.

    ``has_exposure`` is ``False`` when no exposure processor is present (the
    caller then leaves ``gain`` as ``None`` == no gain).  ``gain`` is the scalar
    or per-channel tuple the processor carries, or ``None`` when present but not
    yet resolved.
    """
    from core.source_frames import _ExposureGain, ProcessedFrame

    node = frame
    while isinstance(node, ProcessedFrame):
        if type(node.processor) is _ExposureGain:
            gain = getattr(node.processor, 'gain', None)
            if isinstance(gain, (int, float, np.floating)):
                return True, float(gain)
            if isinstance(gain, (tuple, list, np.ndarray)):
                return True, tuple(float(v) for v in gain)
            return True, None
        node = node.source
    return False, None


def raw_source_shape(frame):
    """The un-cropped raw source ``frame`` warps from, as ``(height, width)``."""
    from core.source_frames import ProcessedFrame

    found = extract_frame_geometry(frame) if isinstance(frame, ProcessedFrame) else None
    if found is None:
        return None
    raw = found[0]
    return (int(raw.shape[0]), int(raw.shape[1])) if raw.ndim >= 2 else None


def extract_frame_geometry(frame):
    """Return ``(raw, dst_to_src, interpolation, top, aligned, crop_offset)``.

    Walks the ``ProcessedFrame`` chain, peeling alignment, exposure and crop
    processors off the top.  Recognizes ``'alignment'`` (take
    ``transform.inverse_matrix``) and ``'perspective'`` (invert ``warp.matrix``,
    which is already ``T_crop @ H``); ``aligned`` reports whether either was
    found.  A leading ``_crop_pixels`` processor sets ``crop_offset`` to its
    ``(left, top)`` inset, which is then composed into the inverse as
    ``inverse @ T_offset`` (dst -> crop canvas -> pre-crop aligned canvas).
    Returns ``None`` on an unknown processor, a non-integer dtype or more than
    four channels.
    """
    from core.source_frames import (_crop_pixels, _match_alignment_processor, _ExposureGain,
                                    ProcessedFrame)

    raw, interpolation, inverse, aligned, crop_offset = frame, 'lanczos', np.eye(3), False, (0, 0)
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
        if (isinstance(raw.processor, partial) and raw.processor.func is _crop_pixels):
            kw = raw.processor.keywords
            crop_offset = (int(kw['x']), int(kw['y']))
            raw = raw.source
            continue
        return None  # ROI / tile / color-transform processor: not L5b-safe
    if crop_offset != (0, 0):
        left, top = crop_offset
        inverse = inverse @ np.array([[1, 0, left], [0, 1, top], [0, 0, 1]], np.float64)
    shape = tuple(raw.shape)
    channels = 1 if len(shape) == 2 else int(shape[2])
    if channels not in (1, 2, 3, 4) or raw.dtype not in (np.uint8, np.uint16):
        return None
    return raw, inverse, interpolation, frame, aligned, crop_offset


def extract_frame_geometry_safe(frame):
    """``extract_frame_geometry`` plus the crop guard (L5a no-crop, L5b inset crop)."""
    found = extract_frame_geometry(frame)
    if found is None:
        return None
    raw, inverse, interpolation, top, aligned, crop_offset = found
    dst_h, dst_w = tuple(top.shape)[:2]
    raw_h, raw_w = tuple(raw.shape)[:2]
    if dst_h > raw_h or dst_w > raw_w:
        return None  # crop larger than the source is not an L5b inset
    cropped = (crop_offset != (0, 0)) or (dst_w, dst_h) != (raw_w, raw_h)
    return raw, inverse, interpolation, aligned, (0, 0, dst_w, dst_h) if cropped else None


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
    crop_rect = None
    for index, frame in enumerate(frames):
        found = extract_frame_geometry_safe(frame)
        if found is None:
            return empty
        _raw, inverse, frame_interp, has_alignment, frame_crop = found
        aligned = aligned or has_alignment
        if frame_interp not in _PASSTHROUGH_INTERPOLATION:
            return empty
        if interpolation is None:
            interpolation = frame_interp
        elif frame_interp != interpolation:
            return empty
        if frame_crop is not None:
            if crop_rect is not None and frame_crop != crop_rect:
                return empty  # frames disagree on the crop rectangle
            crop_rect = frame_crop
        matrices.append(inverse.astype(np.float64))
        has_exp, proc_gain = _processor_gain(frame)
        gain = gains[index] if gains is not None and index < len(gains) else proc_gain
        if has_exp and gain is None:
            return empty  # an exposure processor without a known gain cannot be device-applied
        exposure_gains.append(gain)
    if not aligned:
        return empty  # an unaligned stack has nothing for the device to warp
    return DeviceIngestPlan(chain=chain, matrices=matrices, exposure_gains=exposure_gains,
                            interpolation=interpolation, crop_rect=crop_rect, passthrough=True)


def raw_source_pixels(frame, should_cancel=None):
    """Un-baked pixels behind ``frame`` (or the frame itself when already raw)."""
    from core.source_frames import ProcessedFrame, resolve_frame

    found = extract_frame_geometry(frame) if isinstance(frame, ProcessedFrame) else None
    return resolve_frame(found[0] if found is not None else frame, should_cancel=should_cancel)


def passthrough_source_bytes(frame) -> int:
    """Host staging bytes when GPU passthrough decodes only the raw source."""
    from core.source_frames import ProcessedFrame, SourceFrame

    found = extract_frame_geometry(frame) if isinstance(frame, ProcessedFrame) else None
    raw = found[0] if found is not None else frame
    nbytes = int(getattr(raw, 'nbytes', 0))
    if type(raw) is SourceFrame and getattr(raw, '_rgb_tiff_offset', None) is None:
        return nbytes
    return nbytes * 2


__all__ = ['build_device_ingest_plan', 'extract_frame_geometry', 'extract_frame_geometry_safe',
           'passthrough_source_bytes', 'raw_source_pixels', 'raw_source_shape']