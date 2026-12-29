"""Reads photos for the retouch brushes one area at a time."""
from __future__ import annotations

import numpy as np

from utils.logging_setup import get_logger

_logger = get_logger(__name__)


class _LazyRegionSource:
    """On-demand region reader for brush compositing without eager full-frame pinning."""

    def __init__(self, lazy_frame, document, index: int):
        self._frame, self._doc, self._index, self._resolved = lazy_frame, document, index, None
        self.shape, self.dtype = tuple(lazy_frame.shape), np.dtype(lazy_frame.dtype)
        self.ndim = len(self.shape)

    def __getitem__(self, key):
        if self._resolved is not None:
            return self._resolved[key]
        from core.frame_storage import frame_region
        from core.source_frames import PreparedFrame, ProcessedFrame, RetainedFrame, _try_resolve_region_direct

        if (isinstance(self._frame, ProcessedFrame)
                and not isinstance(self._frame, (PreparedFrame, RetainedFrame))
                and isinstance(key, tuple) and len(key) == 2
                and all(isinstance(s, slice) and s.step in (None, 1)
                        and s.start is not None and s.stop is not None for s in key)):
            sy, sx = key
            try:
                direct = _try_resolve_region_direct(
                    self._frame, int(sx.start), int(sy.start),
                    int(sx.stop) - int(sx.start), int(sy.stop) - int(sy.start), borrow=True)
            except Exception:
                _logger.debug("Retouch direct region read fell back to source_pixels", exc_info=True)
                direct = None
            if direct is not None:
                with frame_region(direct) as region:
                    return np.array(region, copy=True)

        pixels = self._doc.source_pixels(self._index)
        self._resolved = pixels
        return pixels[key]
