"""Show the background of OpenFocus B softer, on request.

Method B shows a blurry background in the photo that has it clearest. With this step
it moves toward the photo that shows it most blurred and that no focused object's blur
has reached (``_openfocus_spill``). It stays as it is wherever the change would add
contrast to the picture: at objects that only some photos show, and at the outline of
something that keeps its own photo.

Lengths are in cells of the grids of ``_openfocus_background``.
"""
from __future__ import annotations

import cv2
import numpy as np

from fusion_methods._openfocus_background import _LEVEL, _MEDIUM_FLOOR, _blur, _ramp
from fusion_methods._openfocus_spill import _BESIDE, _growth, clean_range, focused_objects

_END = .03                  # share of the stack at either end in which a surface cannot be told from a spill
_OWN = (.7, 1.0)            # medium contrast in 8-bit levels from which a place keeps its photo
_STRENGTH = .5              # share of the way to the most blurred photo
_RISE = .3, .6              # contrast in 8-bit levels that the change may not add
_SCALES = (1., 3.), (3., 8.), (8., 20.)     # sizes at which contrast counts
_ALLOWED = 1.15             # contrast may grow by this factor, which noise explains
_ROUNDS = 8
_LEANS = .6                 # share of the stack past which the clearest photos of the background tell its far end
_NEAR_BEST = .9             # share of the clearest photo's contrast from which another photo counts as clear too
_TELLS = 1.3                # factor by which the clear photos must then outweigh those at the other end


def _unevenness(picture):
    """Return the local contrast of ``picture`` at a few sizes."""
    return [np.sqrt(_blur(np.square(_blur(picture, small) - _blur(picture, large)), large)) for small, large in _SCALES]


def _clear_at_the_ends(grids, region, start, stop, cancel):
    """How much of the clearest contrast of a background the first and the last photos hold.

    The pick is one photo even where others are as clear, so it cannot tell a tie from evidence.
    """
    floor = np.float32(_MEDIUM_FLOOR)
    contrast = lambda root: np.square(np.asarray(root, np.float32)) + floor  # noqa: E731
    photos = grids._medium[start:stop]
    best = contrast(photos.max(0))
    weight = region * (1 - contrast(photos.min(0)) / best)      # what never changes tells nothing
    share = int((1 - _LEANS) * (len(photos) - 1)) + 1
    totals = []
    for end in (photos[:share], photos[-share:]):
        cancel()
        totals.append(sum(float((weight * np.maximum(contrast(photo) / best - np.float32(_NEAR_BEST), 0)).sum()) for photo in end))
    return totals


def soften(grids, current, region, target, contrast, surface, start, stop, cancel=lambda: None):
    """Return ``target`` moved toward the most blurred clean photo where that adds no contrast to the picture.

    Picks count from ``start``; ``region`` weighs the blurry areas, and ``surface`` holds the
    sharpest photo of plain surfaces and -1 elsewhere.
    """
    count = stop - start
    far_last = grids.far_last
    if far_last is None:
        # A background is clearest in the photo with the farthest focus.
        lean = float((region * target).sum() / max(float(region.sum()), 1e-6)) / max(count - 1, 1)
        if 1 - _LEANS < lean < _LEANS:
            return target
        far_last = lean >= _LEANS
        first, last = _clear_at_the_ends(grids, region, start, stop, cancel)
        if (last <= _TELLS * first) if far_last else (first <= _TELLS * last):
            return target
    levels = lambda picks: np.sqrt(grids._medium_at(picks, start, stop)) / np.float32(_LEVEL)  # noqa: E731
    focused = focused_objects(contrast, levels(current))
    near, far = np.zeros_like(target), np.full_like(target, count - 1)
    if focused.any():
        growth = _growth(grids, current, contrast, start, stop, cancel)
        if growth is None:
            return target
        near, far = clean_range(current, focused, growth, count, cancel, _BESIDE)
        ends = np.abs(surface - (count - 1) * np.float32(.5)) > (.5 - _END) * count
        plain = (surface >= 0) & ~ends & ~focused & (surface > near - .5) & (surface < far + .5)
        near, far = clean_range(np.where(plain, surface, current), focused | plain, growth, count, cancel, _BESIDE)
    # Something with a clear shape of its own would lose it, wherever in the stack it is clearest.
    shaped = cv2.morphologyEx((surface >= 0).view(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    shaped = _blur(cv2.dilate(shaped, np.ones((9, 9), np.uint8)).astype(np.float32), 2.)
    amount = np.float32(_STRENGTH) * (1 - shaped) * (1 - _ramp(levels(target), *_OWN))
    gray, shift = grids._gray[start:stop], np.clip(near if far_last else far, 0, count - 1) - target
    shift[near > far] = 0       # no photo is clean there, and toward either end one object spills more
    held = (surface >= 0) & ~focused
    if focused.any() and held.any():
        # A shape that keeps its photo spreads its outline over the background beside it in the others.
        first, last = clean_range(target, held, growth, count, cancel, _BESIDE)
        shift = (np.maximum(shift, np.minimum(first - target, 0)) if far_last
                 else np.minimum(shift, np.maximum(last - target, 0)))
    rows, columns = np.ogrid[:target.shape[0], :target.shape[1]]

    def picture(picks):
        shown = current + region * (picks - current)
        low = np.clip(shown.astype(np.intp), 0, count - 2)
        a, b = (gray[k, rows, columns].astype(np.float32) for k in (low, low + 1))
        return (a + (shown - low) * (b - a)) / np.float32(_LEVEL)

    before = _unevenness(picture(target))
    for _ in range(_ROUNDS):
        cancel()
        after = _unevenness(picture(target + amount * shift))
        worse = np.zeros_like(target)
        for old, new, (_small, large) in zip(before, after, _SCALES):
            size = 2 * round(large) + 1
            bad = _ramp(new - old * np.float32(_ALLOWED), *_RISE)
            np.maximum(worse, _blur(cv2.dilate(bad, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))), large / 2), out=worse)
        if worse.max() < .05:
            break
        amount = amount * (1 - worse)
    return target + _blur(amount, 1.) * shift
