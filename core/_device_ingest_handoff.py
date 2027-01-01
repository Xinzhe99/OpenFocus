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

An exposure gain that is still to be measured on the aligned photo does not stand
in the way: whoever reads the raw pixels settles it from a reduced, aligned copy.
"""
from __future__ import annotations

from functools import partial
import math

import cv2
import numpy as np

from fusion_methods._openfocus_gpu_post import DeviceIngestPlan

_PASSTHROUGH_INTERPOLATION = ('lanczos', 'linear', 'cubic', 'bicubic')
_GAIN_FULL_SIZE = 1 << 22   # pixels up to which an aligned photo is measured as it is
_GAIN_LONGEST = 32766       # the longest side that OpenCV warps
_GAIN_REDUCTION = 4         # a mean from every 4x4 pixels is within 0.01% of the mean of the whole aligned photo


def _open_gain(frame):
    """The exposure step of ``frame`` when its gain is to be measured on the aligned photo, else ``None``.

    Only where it is the last step, so that the aligned photo is all it depends on.
    """
    from core.source_frames import ProcessedFrame, RepairedFrame, SourceFrame, _ExposureGain

    if type(frame) is not ProcessedFrame or type(frame.processor) is not _ExposureGain:
        return None
    step, node = frame.processor, frame.source
    if step.gain is not None or step.target is None or step.normalize:
        return None
    while type(node) in (ProcessedFrame, RepairedFrame):
        if type(node.processor) is _ExposureGain:
            return None
        node = node.source
    return step if type(node) is SourceFrame else None      # pixels kept from before are read as they are


def _settle_gain(frame, found, pixels, should_cancel):
    """Measure the open exposure gain of ``frame`` on its raw ``pixels``, over the part that the alignment keeps."""
    if found is None or (step := _open_gain(frame)) is None:
        return
    from core.registration import interpolation_flag
    from utils.image_utils import _exposure_gain_for_means, _exposure_mean

    height, width = frame.shape[:2]
    pixels, matrix = np.asarray(pixels), found[1]
    size = max(1, min(_GAIN_REDUCTION, min(height, width) // 64))
    longest = max(height, width, *pixels.shape[:2])
    size = max(size, -(-longest // _GAIN_LONGEST))
    if exact := height * width <= _GAIN_FULL_SIZE and longest <= _GAIN_LONGEST:
        # Cells of a smaller copy would mix in what lies beside a crop, which counts in a small one.
        size = 1
        corners = matrix @ np.array([[0, width - 1, 0, width - 1], [0, 0, height - 1, height - 1], [1, 1, 1, 1]], np.float64)
        if (corners[2] > 0).all():          # read no more of the photo than the interpolation does
            (left, right), (top, bottom) = ((max(0, int(np.floor(side.min())) - 4), max(0, int(np.ceil(side.max())) + 5))
                                            for side in corners[:2] / corners[2])
            if (part := pixels[top:bottom, left:right]).size:
                pixels, matrix = part, np.array([[1, 0, -left], [0, 1, -top], [0, 0, 1]], np.float64) @ matrix

    def reduced(rows, columns):
        """``(width, height)`` that covers all of the photo, and the matrix from there to its own pixels."""
        small = -(-columns // size), -(-rows // size)
        across, down = columns / small[0], rows / small[1]
        return small, np.array([[across, 0, (across - 1) / 2], [0, down, (down - 1) / 2], [0, 0, 1]], np.float64)

    (small_size, from_small), (aligned_size, from_aligned) = reduced(*pixels.shape[:2]), reduced(height, width)
    if pixels.dtype == np.uint8:            # a mean in whole 8-bit steps is too coarse for a dark photo
        narrow = np.empty((pixels.shape[0], small_size[0], *pixels.shape[2:]), np.uint16)
        for top in range(0, len(pixels), 256):
            part = np.multiply(pixels[top:top + 256], 257, dtype=np.uint16)
            narrow[top:top + 256] = cv2.resize(part, (small_size[0], len(part)),
                                               interpolation=cv2.INTER_AREA).reshape(narrow[top:top + 256].shape)
        pixels = narrow
    small = cv2.resize(pixels, small_size, interpolation=cv2.INTER_AREA)
    aligned = cv2.warpPerspective(small, np.linalg.inv(from_small) @ matrix @ from_aligned, aligned_size,
                                  flags=(interpolation_flag(found[2]) if exact else cv2.INTER_LINEAR) | cv2.WARP_INVERSE_MAP)
    mean = _exposure_mean(aligned, should_cancel, normalize_uint16=True, match_rgb=isinstance(step.target, tuple))
    step.gain = _exposure_gain_for_means(mean, step.target)


def _processor_gain(frame):
    """``(has_exposure, gain)`` for all ``_ExposureGain`` wrappers on ``frame``'s chain.

    ``has_exposure`` is ``False`` when no exposure processor is present (the
    caller then leaves ``gain`` as ``None`` == no gain).  ``gain`` is the
    composed scalar or per-channel tuple across every ``_ExposureGain`` on the
    chain, or ``None`` when any processor has not yet resolved its gain.
    """
    from core.source_frames import _ExposureGain, ProcessedFrame

    has_exposure = False
    scalar_gain = 1.0
    channel_gains = None
    node = frame
    while isinstance(node, ProcessedFrame):
        if type(node.processor) is _ExposureGain:
            has_exposure = True
            gain = getattr(node.processor, 'gain', None)
            if isinstance(gain, (int, float, np.floating)):
                scalar_gain *= float(gain)
            elif isinstance(gain, (tuple, list, np.ndarray)):
                vals = tuple(float(v) for v in gain)
                if channel_gains is None:
                    channel_gains = vals
                elif len(channel_gains) == len(vals):
                    channel_gains = tuple(a * b for a, b in zip(channel_gains, vals))
                else:
                    return True, None
            else:
                return True, None
        node = node.source
    if not has_exposure:
        return False, None
    if channel_gains is not None:
        return True, tuple(v * scalar_gain for v in channel_gains)
    return True, scalar_gain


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
    four channels.  A photo whose hot pixels are repaired counts as raw.
    """
    from core.source_frames import (_crop_pixels, _match_alignment_processor, _ExposureGain,
                                    ProcessedFrame, RepairedFrame)
    from utils.fixed_marks import is_sensor_repair

    raw, interpolation, inverse, aligned, crop_offset = frame, 'lanczos', np.eye(3), False, (0, 0)
    while isinstance(raw, ProcessedFrame) and not isinstance(raw, RepairedFrame) and not is_sensor_repair(raw.processor):
        matched = _match_alignment_processor(raw.processor)
        if matched is not None and matched[0] == 'alignment':
            if aligned:
                return None  # composed multi-stage alignment stays on host warp
            transform = matched[1]
            inverse = np.asarray(transform.inverse_matrix, np.float64).reshape(3, 3)
            interpolation = matched[2] or 'lanczos'
            aligned, raw = True, raw.source
            continue
        if matched is not None and matched[0] == 'perspective':
            if aligned:
                return None  # composed multi-stage alignment stays on host warp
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
            if aligned:
                return None  # crop below alignment is not an L5b inset
            kw = raw.processor.keywords
            crop_offset = (crop_offset[0] + int(kw['x']), crop_offset[1] + int(kw['y']))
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


def build_device_ingest_plan(chain, frames, gains=None, *, measure_gains=False):
    """Build the ingest plan for ``frames``, enabling passthrough when possible.

    Returns ``DeviceIngestPlan(chain=chain)`` (identical to the old empty plan)
    unless every frame qualifies for the GPU-resident Lanczos4 passthrough, in
    which case the matrices, gains and ``passthrough=True`` are filled in.
    With ``measure_gains``, a gain may also be open until the photo is read.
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
            gain = _open_gain(frame) if measure_gains else None
            if gain is None:
                return empty  # an exposure processor without a known gain cannot be device-applied
        exposure_gains.append(gain)
    has_exposure = any(g is not None and g != 1.0 for g in exposure_gains)
    if not aligned and not has_exposure:
        return empty  # an unaligned stack without active exposure has nothing for the device to apply
    return DeviceIngestPlan(chain=chain, matrices=matrices, exposure_gains=exposure_gains,
                            interpolation=interpolation, crop_rect=crop_rect, passthrough=True)


def lanczos_source_row_span(matrix, dst_y0: int, dst_y1: int, dst_w: int, src_h: int):
    """Conservative source row slice ``(src_y0, src_y1)`` covering Lanczos4 taps for ``[dst_y0, dst_y1)``."""
    if matrix is None or dst_y1 <= dst_y0 or dst_w <= 0 or src_h <= 0:
        return None
    m = np.asarray(matrix, np.float64).reshape(3, 3)
    d, e, f = float(m[1, 0]), float(m[1, 1]), float(m[1, 2])
    g, h, i = float(m[2, 0]), float(m[2, 1]), float(m[2, 2])
    min_sy = math.inf
    max_sy = -math.inf
    for cx in (0.0, float(dst_w - 1)):
        for cy in (float(dst_y0), float(dst_y1 - 1)):
            w = g * cx + h * cy + i
            if not math.isfinite(w) or w <= 1e-6:
                return None
            sy = (d * cx + e * cy + f) / w
            if not math.isfinite(sy):
                return None
            if sy < min_sy:
                min_sy = sy
            if sy > max_sy:
                max_sy = sy
    src_y0 = max(0, math.floor(min_sy) - 4)
    src_y1 = min(int(src_h), math.ceil(max_sy) + 5)
    if src_y1 <= src_y0 or (src_y1 - src_y0) >= int(src_h) * 0.85:
        return None
    return src_y0, src_y1


def raw_source_pixels_band(frame, src_y0: int, src_y1: int, should_cancel=None):
    """Un-baked pixel row slice ``[src_y0:src_y1)`` behind ``frame``."""
    from core.source_frames import ProcessedFrame, is_direct_rgb_tiff, resolve_frame

    found = extract_frame_geometry(frame) if isinstance(frame, ProcessedFrame) else None
    raw = found[0] if found is not None else frame
    pixels = resolve_frame(raw, should_cancel=should_cancel)
    _settle_gain(frame, found, pixels, should_cancel)
    sliced = pixels[src_y0:src_y1]
    if is_direct_rgb_tiff(raw) or isinstance(getattr(pixels, 'base', None), np.memmap):
        return sliced
    if (src_y1 - src_y0) * 4 < pixels.shape[0] and sliced.flags.c_contiguous:
        return np.array(sliced, copy=True, order='C')
    return sliced


def raw_source_pixels(frame, should_cancel=None):
    """Un-baked pixels behind ``frame`` (or the frame itself when already raw)."""
    from core.source_frames import ProcessedFrame, resolve_frame

    found = extract_frame_geometry(frame) if isinstance(frame, ProcessedFrame) else None
    pixels = resolve_frame(found[0] if found is not None else frame, should_cancel=should_cancel)
    _settle_gain(frame, found, pixels, should_cancel)
    return pixels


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
           'lanczos_source_row_span', 'passthrough_source_bytes', 'raw_source_pixels',
           'raw_source_pixels_band', 'raw_source_shape']