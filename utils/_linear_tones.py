"""The brightness in which camera-linear pixels are seen.

Camera-linear pixels hold light, so dark places have very small values and little contrast
there. What counts as visible detail or as noise has to be judged in the brightness of the
developed picture.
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


def gray_look():
    """How bright the linear values of a gray plane look, in 16-bit codes.

    There is no white balance: a gray plane mixes the colors, and a gain for all of them
    would push bright colored places past white, where their detail would be lost.
    """
    light = np.arange(65536) / 65535
    shown = np.where(light <= .0031308, 12.92 * light, 1.055 * light ** (1 / 2.4) - .055)
    return (65535 * shown).astype(np.float32)
