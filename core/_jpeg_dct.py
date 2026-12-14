"""DCT-scaled JPEG decode helpers shared by the image loader.

Extracted from ``core/image_loader.py`` to keep that module inside its line
budget: the reduced-flag table, the public reduced decode helper, the scaled
JPEG gate, and the large-JPEG scaled-decode path live here, and
``core.image_loader`` re-exports all four public names for its callers.
"""
from __future__ import annotations

import os
from typing import Optional

import cv2
import numpy as np


def _jpeg_reduced_flag(denominator, grayscale):
    gray = {2: cv2.IMREAD_REDUCED_GRAYSCALE_2, 4: cv2.IMREAD_REDUCED_GRAYSCALE_4, 8: cv2.IMREAD_REDUCED_GRAYSCALE_8}
    color = {2: cv2.IMREAD_REDUCED_COLOR_2, 4: cv2.IMREAD_REDUCED_COLOR_4, 8: cv2.IMREAD_REDUCED_COLOR_8}
    return (gray if grayscale else color)[denominator]


def decode_jpeg_reduced(path, denominator: int, *, grayscale: bool = False) -> Optional[np.ndarray]:
    """Decode a JPEG at ``1 / denominator`` DCT scale without allocating the full raster.

    ``np.fromfile`` keeps Unicode paths safe; EXIF orientation is left to the
    caller exactly like every other reduced decode here.
    """
    if denominator not in (2, 4, 8):
        raise ValueError(f'DCT reduction must be 2, 4 or 8: {denominator}')
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8),
                        _jpeg_reduced_flag(denominator, grayscale) | cv2.IMREAD_IGNORE_ORIENTATION)


def is_scaled_jpeg(path, scale_factor):
    from core.image_loader import _JPEG_EXTENSIONS
    return 0 < scale_factor < 1 and os.path.splitext(path)[1].lower() in _JPEG_EXTENSIONS


def _decode_jpeg_dct_scaled(raw_bytes, jpeg_mode, jpeg_size, jpeg_scale, preserve_grayscale, area_resizer):
    """Decode a large scaled JPEG at DCT resolution, then resize to the exact target.

    Loads at 50% and below would otherwise decode the full raster only to
    downscale it; the reduced IDCT cuts decode time and peak RAM several fold.
    The bit-exact precision contract keeps the legacy full-decode path instead.
    Returns ``None`` whenever that path must be used or the reduced decode fails.
    """
    from core.image_loader import _normalize_bgr
    if not (0 < jpeg_scale <= 0.5) or jpeg_mode not in ('L', 'RGB') or max(jpeg_size) < 1024:
        return None
    from core.precision import BIT_EXACT, precision_mode
    if precision_mode() == BIT_EXACT:
        return None
    # The gate guarantees 1/2 >= jpeg_scale, so the largest fitting factor exists.
    den = next(d for d in (8, 4, 2) if 1.0 / d >= jpeg_scale)
    reduced = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8),
                           _jpeg_reduced_flag(den, jpeg_mode == 'L' and preserve_grayscale) | cv2.IMREAD_IGNORE_ORIENTATION)
    if reduced is None:
        return None
    # int() truncation matches the legacy _downscale_page target, so mixed
    # JPEG and PNG stacks keep identical pixel dimensions.
    target = (max(1, int(jpeg_size[0] * jpeg_scale)), max(1, int(jpeg_size[1] * jpeg_scale)))
    if (reduced.shape[1], reduced.shape[0]) != target:
        resized = area_resizer.resize(reduced, target) if area_resizer is not None else None
        reduced = resized if resized is not None else cv2.resize(reduced, target, interpolation=cv2.INTER_AREA)
    return _normalize_bgr(reduced, preserve_grayscale=preserve_grayscale)