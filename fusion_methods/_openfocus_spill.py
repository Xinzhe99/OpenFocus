"""Tell which photos the blur of focused objects has reached in OpenFocus B.

A focused object is blurred in every other photo and spills over what is beside it. The
blur grows evenly with every photo away from the one that shows the object sharply.
Measuring that growth tells, for each place, which photos the blur has not reached.

Lengths are in cells of the grids of ``_openfocus_background``.
"""
from __future__ import annotations

import cv2
import numpy as np

from fusion_methods._openfocus_background import _LEVEL, _blur

_FOCUSED = 2.5              # fine contrast over the typical photo that marks a focused object
_CLEAR = 4.0                # the same where its blur is measured
_STEPS = (.06, .1, .15, .2, .3, .4, .5)     # distances past focus, in shares of the stack, at which it is measured
_BLURS = (0., .5, .7, 1., 1.4, 2., 2.8, 4.)
_TRUSTED = (.1, .75)        # share of the contrast left for which a blur can be told
_LEAST_CELLS = 100
_REACH = 2.4                # how far a blur spills, in units of its Gaussian width
_BESIDE = 1.0               # cells beside a focused cell that can still hold the object
_LEVELS = 24                # steps in which focused objects are sorted by depth
_SMALL = 12                 # cells; a smaller focused spot spreads too thin to spill
_SOLID = .6                 # medium contrast in 8-bit levels of a focused object, reached by a quarter of its cells


def _band(gray, small, large):
    return np.square(_blur(gray, small) - _blur(gray, large))


def blur_growth(gray, focus, clear, cancel=lambda: None):
    """Width by which a focused object blurs with every photo past ``focus``, or ``None`` when too little tells."""
    count, rows, columns = len(gray), *np.ogrid[:focus.shape[0], :focus.shape[1]]
    first = np.clip(np.rint(focus), 0, count - 1).astype(np.intp)
    inner = cv2.erode(clear.view(np.uint8), np.ones((3, 3), np.uint8)) > 0
    shown = gray[first, rows, columns].astype(np.float32) / np.float32(_LEVEL)
    blurred = [_band(_blur(shown, width) if width else shown, .7, 2.) for width in _BLURS]
    found = []
    for step in sorted({max(1, round(count * share)) for share in _STEPS}):
        cancel()
        usable = inner & (first + step < count)
        if usable.sum() < _LEAST_CELLS:
            break
        later = gray[np.minimum(first + step, count - 1), rows, columns].astype(np.float32) / np.float32(_LEVEL)
        whole = blurred[0][usable].mean()
        left = _band(later, .7, 2.)[usable].mean() / max(whole, 1e-6)
        if _TRUSTED[0] <= left <= _TRUSTED[1]:
            shares = [energy[usable].mean() / whole for energy in blurred]
            found.append(np.interp(-left, np.negative(shares), _BLURS) / step)
    return float(np.median(found)) if found else None


def focused_objects(contrast, strength):
    """Cells of focused objects: areas with fine detail and clear medium contrast, ``strength``.

    Without the second, trails of hot pixels and dust would count. They are sharp, but too faint to spill.
    """
    focused = contrast > _FOCUSED
    found, labels, stats, _ = cv2.connectedComponentsWithStats(focused.view(np.uint8), connectivity=8)
    size = stats[:, cv2.CC_STAT_AREA]
    solid = np.bincount(labels.ravel(), strength.ravel() > _SOLID, found) >= size / 4
    solid[0] = False
    return (solid & (size >= _SMALL))[labels]


def farthest_clear(focus, focused, growth, count, cancel=lambda: None, beside=_BESIDE):
    """The farthest photo at each cell in which no focused object's blur has reached it."""
    limit = np.full(focus.shape, count - 1, np.float32)
    if not focused.any():
        return limit
    slope = 1 / max(_REACH * growth, 1e-3)
    levels = np.unique(np.quantile(focus[focused], np.linspace(0, 1, _LEVELS + 1), method='higher'))
    for low, high in zip(np.r_[-np.inf, levels[:-1]], levels):
        cancel()
        here = focused & (focus > low) & (focus <= high)
        if not here.any():
            continue
        away = cv2.distanceTransform((~here).view(np.uint8), cv2.DIST_L2, 5)
        np.minimum(limit, focus[here].min() + slope * np.maximum(away - np.float32(beside), 0), out=limit)
    return limit


def clean_range(focus, focused, growth, count, cancel, beside):
    """First and last photo at each cell that no focused object's blur has reached."""
    return (count - 1 - farthest_clear(count - 1 - focus, focused, growth, count, cancel, beside),
            farthest_clear(focus, focused, growth, count, cancel, beside))


def _growth(grids, current, contrast, start, stop, cancel):
    count, gray, clear = stop - start, grids._gray[start:stop], contrast > _CLEAR
    return blur_growth(gray, current, clear, cancel) or blur_growth(gray[::-1], count - 1 - current, clear, cancel)
