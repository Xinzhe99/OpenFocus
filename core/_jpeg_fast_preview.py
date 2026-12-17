"""Direct reduced-DCT preview decode for header-only single-scan JPEG sources.

ensure_preview consults this hook when a header-only scan already proved the source is a
plain sequential JPEG: the imagecodecs decode that _pil_preview would run can then start
from the frame's scan-time facts and the file's current bytes, so reopening through
Pillow (EXIF/ICC parsing, header re-validation) never happens. Any unmet precondition,
budget pressure or decode failure returns None and leaves the frame untouched, so
ensure_preview falls back to scan_source; a changed source fingerprint raises OSError.
"""
import os

import cv2
import numpy as np
from PIL import Image


def fast_single_scan_jpeg_preview(frame, should_cancel):
    """Store one bounded preview directly on *frame*; True when the fast path applied.

    Mirrors the imagecodecs branch of _pil_preview: the same reduced-DCT scale choice,
    working-set guards, orientation handling and bounded preview storage.
    """
    from core.source_frames import (_DEFAULT_PIL_THUMBNAIL, _PREVIEW_WORKING_BYTES, PREVIEW_DECODE_BUDGET,
                                    _check_preview_cancel, _orient, _orient_dims, _scaled_size, store_preview)
    if not (frame.page == 0 and frame.scale == 1.0 and not frame.transforms
            and not getattr(frame, 'icc_profile', None) and frame.linear_metadata is None
            and frame.dtype == np.uint8 and getattr(frame, '_jpeg_single_scan', False)
            and getattr(frame, '_jpeg_components', 0) in (1, 3)
            and Image.Image.thumbnail is _DEFAULT_PIL_THUMBNAIL and os.path.isfile(frame.path)):
        return None
    # frame.shape carries oriented (h, w) at scale 1.0; _pil_preview scales from raw file size.
    raw_w, raw_h = _orient_dims(*frame.shape[:2][::-1], frame.orientation)
    target = _scaled_size(raw_w, raw_h)
    scale_den = next((k for k in (8, 4, 2)
                      if (raw_w + k - 1) // k >= target[0] and (raw_h + k - 1) // k >= target[1]), 1)
    if scale_den <= 1:
        return None
    components = frame._jpeg_components
    working = (((raw_w + scale_den - 1) // scale_den) * ((raw_h + scale_den - 1) // scale_den)
               * max(4, components) * 4 + raw_w * max(4, max(3, components)) * 32)
    if working > PREVIEW_DECODE_BUDGET:
        return None
    from core.resource_policy import ResourceLimitError, require_memory
    stale, raw_bytes = False, None
    try:
        with open(frame.path, 'rb') as fh:
            stat = os.fstat(fh.fileno())
            stale = (stat.st_size, stat.st_mtime_ns) != frame.fingerprint
            if not stale and working + stat.st_size <= max(PREVIEW_DECODE_BUDGET, _PREVIEW_WORKING_BYTES):
                require_memory(working + stat.st_size)
                _check_preview_cancel(should_cancel)
                raw_bytes = fh.read(stat.st_size)
    except InterruptedError:
        raise
    except (OSError, RuntimeError, ValueError, ResourceLimitError):
        raw_bytes = None
    if stale:
        raise OSError(f'Source changed since it was opened: {frame.path}')
    if raw_bytes is None:
        return None
    _check_preview_cancel(should_cancel)
    try:
        import imagecodecs
        try:
            decoded = imagecodecs.jpeg8_decode(raw_bytes, outcolorspace='BGR', scale=(1, scale_den))
        except TypeError:
            decoded = None
    except (ImportError, OSError, RuntimeError, ValueError):
        decoded = None
    del raw_bytes
    if decoded is None:
        return None
    _check_preview_cancel(should_cancel)
    preview = (decoded if decoded.shape[:2][::-1] == target
               else cv2.resize(decoded, target, interpolation=cv2.INTER_AREA))
    object.__setattr__(frame, 'preview', store_preview(_orient(preview, frame.orientation)))
    object.__setattr__(frame, 'preview_is_available', True)
    object.__setattr__(frame, 'preview_is_display', False)
    return True