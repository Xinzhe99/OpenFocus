"""Bounded, geometrically registered previews for lazy alignment results."""
from functools import partial
import cv2
import numpy as np

from core.source_frames import (
    PREVIEW_EDGE, PreparedFrame, ProcessedFrame, RetainedFrame, SourceFrame,
    _ExposureGain, _crop_pixels, _normalize_frame, _small, ensure_preview, validate_frame_source,
)


def _operation(frame):
    from core.openfocus_alignment import apply_alignment, apply_translation
    from core.registration import PerspectiveWarp

    if isinstance(frame, (PreparedFrame, RetainedFrame)):
        return 'snapshot', None
    proc = frame.processor
    if isinstance(proc, PerspectiveWarp):
        return 'perspective', proc
    if isinstance(proc, _ExposureGain):
        return 'exposure', proc
    if isinstance(proc, partial):
        for fn, kind in ((_normalize_frame, 'normalize'), (apply_alignment, 'alignment'),
                         (apply_translation, 'translation'), (_crop_pixels, 'crop')):
            if proc.func is fn:
                return kind, proc
    return None, None


def can_preview(frame, *, is_display=False):
    """Whether all intervening operations can replay this source pixel domain."""
    while isinstance(frame, ProcessedFrame):
        kind, operation = _operation(frame)
        if kind is None or (kind == 'exposure' and not operation.can_preview(is_display, frame.linear_metadata)):
            return False
        frame = frame.source
    return isinstance(frame, (SourceFrame, np.ndarray))


def _pixel_map(shape, preview_shape):
    sx, sy = shape[1] / preview_shape[1], shape[0] / preview_shape[0]
    return np.array([[sx, 0., (sx - 1.) / 2.], [0., sy, (sy - 1.) / 2.], [0., 0., 1.]])


def registered_preview(frame, should_cancel=None, *, captured_only=False, edge=PREVIEW_EDGE,
                       source_capture=None):
    """Return registered display pixels and their display-domain flag."""
    if not captured_only:
        validate_frame_source(frame)
    return _registered_preview(frame, should_cancel, captured_only, edge, source_capture)


def _registered_preview(frame, should_cancel, captured_only, edge, source_capture):
    if should_cancel is not None and should_cancel():
        raise InterruptedError('Registration preview cancelled')
    if not isinstance(frame, ProcessedFrame):
        if isinstance(frame, SourceFrame) and source_capture is not None:
            image, is_display = source_capture
        else:
            if isinstance(frame, SourceFrame) and captured_only and frame.preview is None:
                return None
            image = ensure_preview(frame, should_cancel=should_cancel)
            if isinstance(frame, SourceFrame) and not frame.preview_is_available:
                return None
            is_display = bool(getattr(frame, 'preview_is_display', False))
        return (_small(image, edge), is_display) if (image is not None and image.size) else None
    kind, operation = _operation(frame)
    if kind is None:
        return None
    geometry = kind in ('alignment', 'perspective', 'translation', 'crop')
    source = _registered_preview(
        frame.source, should_cancel, captured_only, PREVIEW_EDGE if geometry else edge, source_capture)
    if source is None or kind in ('snapshot', 'normalize'):
        return source
    image, is_display = source
    if kind == 'exposure':
        result = operation.preview(image, is_display, frame.linear_metadata)
        return None if result is None else (result, is_display)
    h, w = frame.shape[:2]
    scale = min(1., edge / max(h, w))
    out_shape = (max(1, round(h * scale)), max(1, round(w * scale)))
    if kind == 'alignment':
        inverse = operation.keywords['transform'].inverse_matrix
    elif kind == 'translation':
        transform = operation.keywords['transform']
        inverse = np.array([[1., 0., -transform.dx], [0., 1., -transform.dy], [0., 0., 1.]])
    elif kind == 'perspective':
        matrix = np.asarray(operation.matrix, dtype=np.float64).reshape(3, 3)
        if out_shape == (h, w) and image.shape[:2] == frame.source.shape[:2]:
            from core.registration import interpolation_flag
            flag = interpolation_flag(getattr(operation, 'interpolation', 'lanczos'))
            return cv2.warpPerspective(image, matrix, (w, h), flags=flag), is_display
        try:
            inverse = np.linalg.inv(matrix)
        except np.linalg.LinAlgError:
            return None
    else:
        options = operation.keywords
        inverse = np.array([[1., 0., options['x']], [0., 1., options['y']], [0., 0., 1.]])
        channels = options.get('channels')
        if channels is not None and image.ndim == 3:
            image = image[:, :, :channels]
    mapping = np.linalg.inv(_pixel_map(frame.source.shape, image.shape)) @ inverse @ _pixel_map(frame.shape, out_shape)
    result = cv2.warpPerspective(
        image, mapping, (out_shape[1], out_shape[0]),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT,
    )
    return result, is_display
