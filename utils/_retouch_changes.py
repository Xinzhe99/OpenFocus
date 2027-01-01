"""Where retouching changed the result, for the tint and the message of the retouch window."""
from __future__ import annotations

import cv2
import numpy as np

_SPREAD = 5.0               # pixels over which changes are averaged, so that fine detail shows as one area
_MOST = 12.0                # 8-bit levels above which a change counts no more
_VISIBLE = (0.4, 1.6)       # average levels from which a place counts as changed, and fully changed
_PAD = 16                   # pixels around an area that its tint depends on
_STRENGTH = 0.55            # share of the tint's color where a place is fully changed


def change_amount(before, after):
    """How clearly two 8-bit pictures of one area differ at every place, 0 to 1; ``None`` when they are the same."""
    difference = cv2.absdiff(before, after)
    if difference.ndim == 3:
        difference = difference.max(axis=2)
    if not difference.any():
        return None
    spread = cv2.GaussianBlur(np.minimum(difference, _MOST).astype(np.float32), (0, 0), _SPREAD, borderType=cv2.BORDER_REFLECT_101)
    return np.clip((spread - _VISIBLE[0]) / (_VISIBLE[1] - _VISIBLE[0]), 0, 1)


def reach(rect, width, height):
    """The area whose tint can change when the pixels in ``rect`` do."""
    x0, y0, x1, y1 = rect
    return max(0, x0 - _PAD), max(0, y0 - _PAD), min(width, x1 + _PAD), min(height, y1 + _PAD)


def tint_changes(display, document, region, seen, color):
    """A copy of ``display``, the 8-bit BGR picture of ``region``, with the changed places tinted.

    ``region`` is rows and columns of the result, and ``seen(pixels)`` gives pixels of the result as they are displayed.
    """
    from utils.retouch import TILE
    out, (rows, columns) = np.array(display), region
    changed = document.history.dirty_tiles() | set(document.history._current or ())
    around = {(tx + x, ty + y) for tx, ty in changed for x in (-1, 0, 1) for y in (-1, 0, 1)}
    for tx, ty in around:
        area = (slice(max(rows.start, ty * TILE), min(rows.stop, (ty + 1) * TILE)),
                slice(max(columns.start, tx * TILE), min(columns.stop, (tx + 1) * TILE)))
        if any(side.start >= side.stop for side in area):
            continue
        wide = tuple(slice(max(0, side.start - _PAD), min(limit, side.stop + _PAD))
                     for side, limit in zip(area, (document.height, document.width)))
        amount = change_amount(*(np.ascontiguousarray(seen(image[wide])) for image in (document.base, document.working)))
        if amount is None:
            continue
        amount = amount[tuple(slice(side.start - outer.start, side.stop - outer.start) for side, outer in zip(area, wide))]
        part = out[area[0].start - rows.start:area[0].stop - rows.start, area[1].start - columns.start:area[1].stop - columns.start]
        part[...] = np.rint(part + (np.float32(color) - part) * (amount * np.float32(_STRENGTH))[..., None])
    return out
