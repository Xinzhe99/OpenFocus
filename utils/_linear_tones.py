"""Camera-linear pixels in the brightness in which they are seen, and back.

Camera-linear pixels hold light, so dark places have very small values and little contrast
there. What counts as visible detail or as noise has to be judged in the brightness of the
developed picture. This applies its white balance and tone curve but not its color matrix,
so every color can be turned back on its own.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np

_stack_metadata = ContextVar('openfocus_linear_stack', default=None)


@contextmanager
def linear_stack(metadata):
    """Within it, photos that have lost their file are taken to be camera-linear with ``metadata``, unless that is ``None``."""
    token = _stack_metadata.set(metadata)
    try:
        yield
    finally:
        _stack_metadata.reset(token)


def linear_metadata(photo):
    """The calibration of a camera-linear photo, or ``None`` for one that is already developed."""
    from core.source_frames import _original_source
    own = getattr(_original_source(photo), 'linear_metadata', None)     # prepared photos do not carry it
    return _stack_metadata.get() if own is None else own


def _as_seen(gain, most=255):
    """How bright the 16-bit linear values look after ``gain``, float32 in levels up to ``most``."""
    light = np.minimum(np.arange(65536) / 65535 * gain, 1)
    return (most * np.where(light <= .0031308, 12.92 * light, 1.055 * light ** (1 / 2.4) - .055)).astype(np.float32)


def gray_look():
    """How bright the linear values of a gray plane look, in 16-bit codes.

    There is no white balance: a gray plane mixes the colors, and a gain for all of them
    would push bright colored places past white, where their detail would be lost.
    """
    return _as_seen(1, 65535)


class LinearTones:
    def __init__(self, metadata):
        from utils.linear_dng import _validate_metadata
        gains = 1 / _validate_metadata(metadata)[1][::-1]           # the pixels are BGR
        self._gains = (gains / gains.min()).astype(np.float32)
        self._curves = _as_seen(self._gains[:, None])

    def shown(self, pixels):
        """16-bit BGR pixels as they look, float32 in 8-bit levels."""
        return np.stack([curve[pixels[..., color]] for color, curve in enumerate(self._curves)], axis=-1)

    def shown_codes(self, pixels):
        """The same in 16 bits, for whole photos."""
        return np.stack([np.rint(curve * 257).astype(np.uint16)[pixels[..., color]]
                         for color, curve in enumerate(self._curves)], axis=-1)

    def stored(self, levels):
        """The linear values of what ``shown`` gave, float32 in 8-bit levels."""
        share = np.clip(levels, 0, 255) / np.float32(255)
        light = np.where(share <= .04045, share / np.float32(12.92), ((share + np.float32(.055)) / np.float32(1.055)) ** np.float32(2.4))
        return light * 255 / self._gains
