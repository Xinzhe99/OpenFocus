"""Incremental bounded previews; never decode original pixels on the GUI thread."""
import math
import threading
from contextlib import contextmanager

import cv2
import numpy as np

from core.source_frames import _JPEG_PREVIEW_WORKING_BYTES, _PREVIEW_WORKING_BYTES, ensure_preview
from utils.image_utils import to_display_uint8

_PREVIEW_CONDITION = threading.Condition()
_PREVIEW_ACTIVE = False
_PREVIEW_PRIORITY_WAITERS = 0
_MAX_PREVIEW_WORKERS = 6
_MAX_PREVIEW_WORKING_BYTES = 512 * 1024 * 1024
_SINGLE_SCAN_JPEG_WORKING_BYTES = 24 * 1024 * 1024
_BOUNDED_PREVIEW_MAX_ENTRIES = 16
_BOUNDED_PREVIEW_MAX_BYTES = 24 * 1024 * 1024
DISPLAY_REGION_MAX_SIDE = 4096
_SOURCE_DISPLAY = threading.Semaphore(1)


def _preview_parallelism(working_bytes=_PREVIEW_WORKING_BYTES):
    from core.resource_policy import PREFERENCE_RESPONSIVE, cpu_capacity, probe_resources, ram_budget
    snapshot = probe_resources()
    budget = min(ram_budget(snapshot), _MAX_PREVIEW_WORKING_BYTES)
    return max(1, min(_MAX_PREVIEW_WORKERS, cpu_capacity(snapshot, PREFERENCE_RESPONSIVE), budget // working_bytes))


def _bulk_working_bytes(frames):
    """Admission bytes for one bulk batch: multi-scan JPEGs keep full DCT coefficient
    headroom, while an all-single-scan-JPEG batch decodes at reduced DCT scale cheaply."""
    if any(getattr(frame, '_jpeg_components', 0) and not getattr(frame, '_jpeg_single_scan', False)
           for frame in frames):
        return _JPEG_PREVIEW_WORKING_BYTES
    if frames and all(getattr(frame, '_jpeg_single_scan', False)
                      and getattr(frame, '_jpeg_components', 0) in (1, 3) for frame in frames):
        return _SINGLE_SCAN_JPEG_WORKING_BYTES
    return _PREVIEW_WORKING_BYTES


@contextmanager
def _priority_preview_request():
    global _PREVIEW_PRIORITY_WAITERS
    with _PREVIEW_CONDITION:
        _PREVIEW_PRIORITY_WAITERS += 1
        _PREVIEW_CONDITION.notify_all()
    try:
        yield
    finally:
        with _PREVIEW_CONDITION:
            _PREVIEW_PRIORITY_WAITERS -= 1
            _PREVIEW_CONDITION.notify_all()


def _acquire_preview_turn(cancelled, priority, *, yield_to_priority=False):
    global _PREVIEW_ACTIVE
    with _PREVIEW_CONDITION:
        while not cancelled():
            if yield_to_priority and not priority and _PREVIEW_PRIORITY_WAITERS:
                return False
            if not _PREVIEW_ACTIVE and (priority or not _PREVIEW_PRIORITY_WAITERS):
                _PREVIEW_ACTIVE = True
                return True
            _PREVIEW_CONDITION.wait(.05)
        return False


def _release_preview_turn():
    global _PREVIEW_ACTIVE
    with _PREVIEW_CONDITION:
        _PREVIEW_ACTIVE = False
        _PREVIEW_CONDITION.notify_all()


def _resize_edge(image, max_edge):
    h, w = image.shape[:2]
    factor = min(1.0, max_edge / max(h, w))
    return cv2.resize(image, (max(1, round(w * factor)), max(1, round(h * factor))), interpolation=cv2.INTER_AREA)


def _develop_thumb(image, frame):
    thumb = _resize_edge(image, 40)
    if (getattr(frame, 'linear_metadata', None) is not None
            and not getattr(frame, 'preview_is_display', False)
            and getattr(frame, 'preview_is_available', True)):
        from utils.linear_dng import develop_linear
        thumb = develop_linear(thumb, frame.linear_metadata)
    from core.raw_look import finish_preview
    return to_display_uint8(finish_preview(frame, thumb))


def _make_thumbnail(frame, cancelled):
    return _develop_thumb(ensure_preview(frame, should_cancel=cancelled), frame)


def _make_thumbnail_with_preview(frame, cancelled):
    """Build a 40px thumbnail, plus a bounded 768px preview and sharpness for large arrays."""
    from core.source_frames import PREVIEW_EDGE, SourceFrame
    if isinstance(frame, SourceFrame) or not hasattr(frame, 'shape') or max(frame.shape[:2]) <= PREVIEW_EDGE:
        return _make_thumbnail(frame, cancelled), None, None
    image = ensure_preview(frame, should_cancel=cancelled)
    preview = _resize_edge(image, PREVIEW_EDGE) if max(image.shape[:2]) > PREVIEW_EDGE else image
    thumb = _develop_thumb(preview, frame)
    score = None
    if not (preview.ndim == 3 and preview.shape[2] == 4):
        small = _resize_edge(preview, 320.0) if max(preview.shape[:2]) > 320 else preview
        gray = small if small.ndim == 2 else cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return thumb, preview, score


def _make_display_thumbnail(frame, cancelled):
    from core.source_frames import ensure_display_preview
    ensure_display_preview(frame, should_cancel=cancelled)
    return _make_thumbnail(frame, cancelled)


def render_source_region(image, rect, size, metadata=None, *, preserve_alpha=False,
                         preserve_depth=False, icc_profile=b'', display_profile=b'',
                         should_cancel=None):
    """Sample an original-pixel rectangle without copying its full pixel domain."""
    x, y, width, height = rect
    h, w = image.shape[:2]
    left, top = max(0, math.floor(x)), max(0, math.floor(y))
    right, bottom = min(w, math.ceil(x + width)), min(h, math.ceil(y + height))
    if right <= left or bottom <= top:
        return None, (left, top, 0, 0)
    out_w = max(1, min(DISPLAY_REGION_MAX_SIDE, math.ceil(size[0]) + 2))
    out_h = max(1, min(DISPLAY_REGION_MAX_SIDE, math.ceil(size[1]) + 2))
    factor = min(1.0, out_w / (right - left), out_h / (bottom - top))
    from core.frame_storage import frame_region
    from core.resource_policy import probe_memory, require_memory
    from core.source_frames import borrow_frame_region
    out_w, out_h = max(1, round((right - left) * factor)), max(1, round((bottom - top) * factor))
    working = out_w * out_h * 96 + 1024 * 1024
    key = np.s_[top:bottom, left:right]
    region = (frame_region(image, key) if isinstance(image, np.ndarray)
              else borrow_frame_region(image, key, should_cancel=should_cancel))
    with region as crop:
        channels = crop.shape[2] if crop.ndim == 3 else 1
        pixel_stride = crop.dtype.itemsize * channels
        reverse = factor < 1 and channels > 1 and crop.strides[-1] == -crop.dtype.itemsize
        if reverse:
            crop = crop[..., ::-1]
        if factor < 1 and (crop.strides[0] <= 0 or crop.strides[1] != pixel_stride
                           or crop.strides[-1] != crop.dtype.itemsize):
            working += crop.nbytes
        require_memory(working, snapshot=probe_memory())
        if factor < 1:
            crop = cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_AREA)
            if reverse:
                crop = crop[..., ::-1]
        if metadata is not None:
            from utils.linear_dng import develop_linear
            crop = develop_linear(crop, metadata)
        if icc_profile or display_profile:
            from core.color_management import convert_bgr_for_display
            tile = convert_bgr_for_display(crop, icc_profile, display_profile)
        else:
            tile = crop
        if tile is crop:
            tile = np.array(crop if preserve_depth else to_display_uint8(crop), copy=True, order='C')
    if not preserve_alpha and tile.ndim == 3 and tile.shape[2] == 4:
        tile = _composite_region(tile, (left, top, right - left, bottom - top))
    return tile, (left, top, right - left, bottom - top)


def _composite_region(tile, rect):
    from utils.image_utils import composite_transparent_for_display
    x, y, width, height = rect
    return composite_transparent_for_display(
        tile, origin=(x, y), scale=(width / tile.shape[1], height / tile.shape[0]))


def _to_bgr_if_needed(tile, target):
    return cv2.cvtColor(tile, cv2.COLOR_GRAY2BGR) if tile.ndim == 2 and target != 'output' else tile
