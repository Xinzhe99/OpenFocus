"""One-eighth JPEG decode proxies for exposure-mean measurement.

Exposure matching on a large lazy stack used to decode every full-resolution
frame just to reduce one scalar mean per frame. The RAW proxy decodes a 1024-pixel
RGB preview; the JPEG proxy decodes a 1/8-scale thumbnail, which tracks the
full-resolution global mean closely while reading a small fraction of each file
and holding a few megabytes instead of a full frame -- both let the measurement
run on several workers at once. Scalar luminance matching (the default) decodes
straight to the JPEG's BT.601 Y plane with ``cv2.IMREAD_REDUCED_GRAYSCALE_8``,
skipping Cb/Cr decode and YCbCr->BGR conversion; per-channel RGB matching keeps
``cv2.IMREAD_REDUCED_COLOR_8``.

The proxy applies only when the frame is not already resident (callers resolve
scope and source-cache hits first), the wrapper chain down to the root
``SourceFrame`` is geometry-only (crop, warp, alignment, translation, or a
pass-through exposure gain), and the root is a plain JPEG: uint8, three channels,
no scaling or transforms, and at least 1024 pixels on its long edge. An
explicit crop ROI below 75% of the frame area is mapped onto the thumbnail so
the measured region still matches the full-resolution crop.
"""
from __future__ import annotations

import math
import os
from typing import Any, Optional

import numpy as np

from utils.logging_setup import get_logger

logger = get_logger(__name__)

JPEG_PROXY_EXTENSIONS = ('.jpg', '.jpeg', '.jpe', '.jfif')
_PROXY_MIN_EDGE = 1024
_CROP_AREA_FRACTION = 0.75
_REDUCTION_SHIFT = 3  # cv2.IMREAD_REDUCED_*_8 decodes at 1/8 linear scale


def _jpeg_proxy_source(frame: Any):
    """The root JPEG ``SourceFrame`` when its wrapper chain is geometry-only.

    Mirrors the RAW proxy tail: a scaled, transformed, direct-TIFF, non-uint8,
    or non-three-channel source would no longer mean the same thing after a
    1/8 reduced decode.
    """
    from core.source_frames import SourceFrame
    if type(frame) is not SourceFrame:
        return None
    if (frame.transforms or frame.scale != 1.0 or not frame.path or not frame.fingerprint
            or frame._rgb_tiff_offset is not None or frame.linear_metadata is not None
            or len(frame.shape) != 3 or frame.shape[2] != 3
            or np.dtype(frame.dtype) != np.dtype(np.uint8)):
        return None
    if os.path.splitext(frame.path)[1].lower() not in JPEG_PROXY_EXTENSIONS:
        return None
    return frame


def unwrap_jpeg_exposure_chain(frame: Any) -> Optional[tuple]:
    """Geometry-only wrapper chain down to a JPEG ``SourceFrame``, else ``None``.

    Uses the same processor safety rules as :func:`core.raw_proxy.unwrap_geometry_chain`
    (retained/resolved rasters, warps, crops, alignment, translation, and
    pass-through exposure gains); only the root type differs.  Repaired sensor
    defects are too few and too small to show in the mean of a 1/8 thumbnail.
    """
    from core import raw_proxy
    from utils.fixed_marks import is_sensor_repair
    return raw_proxy.unwrap_geometry_chain(frame, _jpeg_proxy_source, is_sensor_repair)


def is_jpeg_exposure_proxy(frame: Any) -> bool:
    """Whether ``fast_proxy_exposure_mean`` can serve this frame without a full decode."""
    chain = unwrap_jpeg_exposure_chain(frame)
    return chain is not None and max(int(chain[0].shape[0]), int(chain[0].shape[1])) >= _PROXY_MIN_EDGE


def estimate_proxy_decode_bytes(frame: Any, *, match_rgb: bool = False) -> int:
    """Transient workspace for one proxy measurement: file buffer plus thumbnail."""
    chain = unwrap_jpeg_exposure_chain(frame)
    if chain is None:
        return 0
    source = chain[0]
    try:
        encoded = os.path.getsize(source.path)
    except OSError:
        encoded = 0
    thumb_h = max(1, int(source.shape[0]) >> _REDUCTION_SHIFT)
    thumb_w = max(1, int(source.shape[1]) >> _REDUCTION_SHIFT)
    channels = 3 if match_rgb else 1
    return encoded + thumb_h * thumb_w * channels * 4 + 1024 * 1024


def _decode_reduced_thumbnail(path: str, *, grayscale: bool = False) -> Optional[np.ndarray]:
    """Decode a JPEG at 1/8 scale; ``np.fromfile`` keeps Unicode paths reliable.

    ``grayscale=True`` decodes straight to the JPEG's BT.601 Y plane with
    ``IMREAD_REDUCED_GRAYSCALE_8``, skipping Cb/Cr decode, chroma upsampling,
    and YCbCr->BGR conversion: a third of the thumbnail memory and roughly half
    the decode time of the color reduction the scalar mean never needed.
    """
    import cv2
    try:
        buffer = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    if not buffer.size:
        return None
    flag = cv2.IMREAD_REDUCED_GRAYSCALE_8 if grayscale else cv2.IMREAD_REDUCED_COLOR_8
    return cv2.imdecode(buffer, flag)


def _measured_mean(thumbnail: np.ndarray, ops, full_shape, should_cancel,
                   *, normalize_uint16: bool, match_rgb: bool):
    """Mean of the thumbnail, restricted to the mapped crop ROI when one is small."""
    from utils.image_utils import _exposure_mean
    full_h, full_w = int(full_shape[0]), int(full_shape[1])
    x0, y0, x1, y1 = 0, 0, full_w, full_h
    scalar_gain, channel_gains = 1.0, None
    for kind, payload, _out_shape in ops:
        if kind == 'crop':
            x0, y0 = max(x0, int(payload['x'])), max(y0, int(payload['y']))
            x1 = min(x1, int(payload['x']) + int(payload['width']))
            y1 = min(y1, int(payload['y']) + int(payload['height']))
        elif kind == 'exposure':
            gain = payload.gain
            if gain is None:  # deferred gain: the proxy cannot know it yet
                return None
            if isinstance(gain, tuple):
                channel_gains = (tuple(float(value) for value in gain) if channel_gains is None
                                 else tuple(a * b for a, b in zip(channel_gains, gain)))
            else:
                scalar_gain *= float(gain)
    fraction = ((x1 - x0) * (y1 - y0)) / float(max(1, full_w * full_h))
    thumb_h, thumb_w = thumbnail.shape[:2]
    if x1 > x0 and y1 > y0 and fraction < _CROP_AREA_FRACTION:
        # Map the crop rectangle onto the 1/8 thumbnail and average that region.
        sx, sy = thumb_w / float(full_w), thumb_h / float(full_h)
        px0 = min(max(0, int(round(x0 * sx))), thumb_w - 1)
        py0 = min(max(0, int(round(y0 * sy))), thumb_h - 1)
        px1 = min(thumb_w, max(px0 + 1, int(math.ceil(x1 * sx))))
        py1 = min(thumb_h, max(py0 + 1, int(math.ceil(y1 * sy))))
        region = thumbnail[py0:py1, px0:px1]
    else:
        region = thumbnail
    mean = _exposure_mean(region, should_cancel, normalize_uint16=normalize_uint16, match_rgb=match_rgb)
    if scalar_gain != 1.0 or channel_gains is not None:
        # A uint8 JPEG proxy is never renormalized to [0, 1] (255/65535 applies
        # to uint16 only), so an exposure wrapper just scales the mean by its gain.
        if isinstance(mean, tuple):
            mean = tuple(value * (channel_gains[index] if channel_gains else 1.0) * scalar_gain
                         for index, value in enumerate(mean))
        elif channel_gains is not None:
            return None
        else:
            mean = mean * scalar_gain
    return mean


def raw_proxy_exposure_mean(frame: Any, should_cancel, *, normalize_uint16: bool, match_rgb: bool):
    """Exposure mean of an unaltered RAW ``SourceFrame`` via its 1024-pixel RGB proxy."""
    from core import raw_proxy, source_frames
    from utils.fixed_marks import is_sensor_repair
    from utils.image_utils import _exposure_mean
    if isinstance(frame, (np.ndarray, source_frames.RetainedFrame, source_frames.PreparedFrame)):
        return None
    if (chain := raw_proxy.unwrap_raw_geometry_chain(frame, is_sensor_repair)) is None:
        return None
    root_source, ops = chain
    if (proxy := raw_proxy.decode_raw_rgb_proxy(root_source, 1024, dtype=root_source.dtype, should_cancel=should_cancel)) is None:
        return None
    warped = raw_proxy.apply_proxy_geometry_ops(proxy, root_source.shape, ops, should_cancel=should_cancel)
    del proxy
    return None if warped is None else _exposure_mean(warped, should_cancel, normalize_uint16=normalize_uint16, match_rgb=match_rgb)


def raw_reference_mean(frames, index, should_cancel, *, match_rgb: bool):
    """Brightness of a RAW reference photo from its thumbnail, or ``None`` if it is decoded already or not RAW.

    This saves developing it twice. It is also what the depth proxies of OpenFocus B are compared with.
    """
    from core import frame_resolution_cache
    if index is None or not isinstance(frames, list):
        return None
    scope = frame_resolution_cache.current()
    if scope is not None and scope.get(frames[index], should_cancel=should_cancel) is not None:
        return None
    return raw_proxy_exposure_mean(frames[index], should_cancel, normalize_uint16=True, match_rgb=match_rgb)


def _direct_tiff_proxy_source(frame: Any):
    """The root uncompressed RGB TIFF ``SourceFrame`` when geometry-only."""
    from core.source_frames import SourceFrame
    if type(frame) is not SourceFrame:
        return None
    if (frame.transforms or frame.scale != 1.0 or frame.orientation != 1 or not frame.path or not frame.fingerprint
            or (frame._rgb_tiff_offset is None and frame._direct_tiff_hint is None)
            or frame.linear_metadata is not None
            or len(frame.shape) != 3 or frame.shape[2] != 3
            or np.dtype(frame.dtype) not in (np.dtype(np.uint8), np.dtype(np.uint16))):
        return None
    return frame


def unwrap_direct_tiff_exposure_chain(frame: Any) -> Optional[tuple]:
    """Geometry-only wrapper chain down to a direct RGB TIFF ``SourceFrame``, else ``None``.

    Not for repaired photos: this proxy picks single pixels instead of averaging them,
    so a defect that it hits would count many times over.
    """
    from core import raw_proxy
    return raw_proxy.unwrap_geometry_chain(frame, _direct_tiff_proxy_source)


def is_direct_tiff_exposure_proxy(frame: Any) -> bool:
    """Whether ``direct_tiff_proxy_exposure_mean`` should supply upfront gains for direct RGB TIFFs."""
    chain = unwrap_direct_tiff_exposure_chain(frame)
    return (chain is not None
            and max(int(chain[0].shape[0]), int(chain[0].shape[1])) >= _PROXY_MIN_EDGE)


def estimate_direct_tiff_proxy_bytes(frame: Any) -> int:
    """Transient workspace for one strided 1/8 direct-TIFF mmap exposure measurement."""
    chain = unwrap_direct_tiff_exposure_chain(frame)
    if chain is None:
        return 0
    source = chain[0]
    thumb_h = max(1, (int(source.shape[0]) + (1 << _REDUCTION_SHIFT) - 1) >> _REDUCTION_SHIFT)
    thumb_w = max(1, (int(source.shape[1]) + (1 << _REDUCTION_SHIFT) - 1) >> _REDUCTION_SHIFT)
    return thumb_h * thumb_w * 3 * int(np.dtype(source.dtype).itemsize) * 2 + 1024 * 1024


def direct_tiff_proxy_exposure_mean(frame: Any, should_cancel, *, normalize_uint16: bool = False,
                                    match_rgb: bool = False):
    """Exposure mean of a direct RGB TIFF via a strided 1/8 mmap view (zero full-frame copy)."""
    from core._fast_header_scan import open_direct_rgb_tiff_mmap
    from core.registration import _check_cancel
    if isinstance(frame, np.ndarray):
        return None
    chain = unwrap_direct_tiff_exposure_chain(frame)
    if chain is None:
        return None
    source, ops = chain
    if max(int(source.shape[0]), int(source.shape[1])) < _PROXY_MIN_EDGE:
        return None
    _check_cancel(should_cancel)
    try:
        source.validate_source()
        mapped = open_direct_rgb_tiff_mmap(source)
    except OSError:
        return None
    if mapped is None:
        return None
    arr, closer = mapped
    try:
        _check_cancel(should_cancel)
        step = 1 << _REDUCTION_SHIFT
        thumbnail = np.ascontiguousarray(arr[::step, ::step, ::-1])
    finally:
        arr = None
        closer()
    _check_cancel(should_cancel)
    if not thumbnail.size:
        return None
    if any(kind not in ('crop', 'exposure') for kind, _payload, _shape in ops):
        from core import raw_proxy
        from utils.image_utils import _exposure_mean
        warped = raw_proxy.apply_proxy_geometry_ops(thumbnail, source.shape, ops, should_cancel=should_cancel)
        del thumbnail
        return None if warped is None else _exposure_mean(
            warped, should_cancel, normalize_uint16=normalize_uint16, match_rgb=match_rgb)
    return _measured_mean(thumbnail, ops, source.shape, should_cancel,
                          normalize_uint16=normalize_uint16, match_rgb=match_rgb)


def fast_proxy_exposure_mean(frame: Any, should_cancel, *, normalize_uint16: bool = False,
                             match_rgb: bool = False):
    """Exposure mean of ``frame`` from a 1/8 JPEG or direct-TIFF proxy; ``None`` when unavailable.

    Callers must have already resolved in-memory, scope-cached, and source-cached
    pixels; this helper never decodes a frame that is already resident.
    """
    from core.registration import _check_cancel
    if isinstance(frame, np.ndarray):
        return None
    chain = unwrap_jpeg_exposure_chain(frame)
    if chain is None:
        return direct_tiff_proxy_exposure_mean(
            frame, should_cancel, normalize_uint16=normalize_uint16, match_rgb=match_rgb)
    source, ops = chain
    if max(int(source.shape[0]), int(source.shape[1])) < _PROXY_MIN_EDGE:
        return None
    _check_cancel(should_cancel)
    thumbnail = _decode_reduced_thumbnail(source.path, grayscale=not match_rgb)
    _check_cancel(should_cancel)
    if thumbnail is None or not thumbnail.size:
        logger.debug('jpeg exposure proxy unavailable for %s', source.path)
        return None
    if any(kind not in ('crop', 'exposure') for kind, _payload, _shape in ops):
        from core import raw_proxy
        from utils.image_utils import _exposure_mean
        warped = raw_proxy.apply_proxy_geometry_ops(thumbnail, source.shape, ops, should_cancel=should_cancel)
        del thumbnail
        return None if warped is None else _exposure_mean(
            warped, should_cancel, normalize_uint16=normalize_uint16, match_rgb=match_rgb)
    return _measured_mean(thumbnail, ops, source.shape, should_cancel,
                          normalize_uint16=normalize_uint16, match_rgb=match_rgb)


def is_fast_exposure_proxy(frame: Any) -> bool:
    """Whether ``frame`` has a lightweight 1/8 JPEG or direct-TIFF exposure proxy."""
    return is_jpeg_exposure_proxy(frame) or is_direct_tiff_exposure_proxy(frame)


def _proxy_kind(frame: Any) -> Optional[str]:
    from core import raw_proxy
    from utils.fixed_marks import is_sensor_repair
    if is_jpeg_exposure_proxy(frame):
        return 'jpeg'
    if is_direct_tiff_exposure_proxy(frame):
        return 'tiff'
    return 'raw' if raw_proxy.unwrap_raw_geometry_chain(frame, is_sensor_repair) is not None else None


def share_a_proxy(frames) -> bool:
    """Whether thumbnails of one kind can measure all frames.

    Kinds weigh the colors differently: a gray JPEG thumbnail has the luma, the others the mean of the channels.
    """
    kind = _proxy_kind(frames[0]) if frames else None
    return kind is not None and all(_proxy_kind(frame) == kind for frame in frames[1:])


def estimate_fast_proxy_bytes(frame: Any, *, match_rgb: bool = False) -> int:
    """Transient workspace bytes for a JPEG or direct-TIFF exposure proxy, or 0."""
    if is_jpeg_exposure_proxy(frame):
        return estimate_proxy_decode_bytes(frame, match_rgb=match_rgb)
    if is_direct_tiff_exposure_proxy(frame):
        return estimate_direct_tiff_proxy_bytes(frame)
    return 0


def fast_jpeg_exposure_frames(input_source, gains_fn, should_cancel, *,
                              reference_index, thread_count, retain_aligned_pixels):
    """Apply explicit 1/8-JPEG or direct-TIFF proxy exposure gains so GPU ingest stays enabled."""
    from dataclasses import replace
    from core import source_frames
    if not (isinstance(input_source, list) and input_source
            and all(is_jpeg_exposure_proxy(f) or is_direct_tiff_exposure_proxy(f) for f in input_source)):
        return None
    gains = gains_fn(input_source, should_cancel, reference_index=reference_index,
                     normalize_uint16=True, thread_count=thread_count)
    wrapped = source_frames.exposure_frames(input_source, gains, should_cancel, normalize=False)
    if not retain_aligned_pixels:
        wrapped = [replace(f, store_source=False) if type(f) is source_frames.ProcessedFrame else f
                   for f in wrapped]
    return wrapped, gains