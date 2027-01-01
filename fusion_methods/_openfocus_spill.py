"""Keep the blur of focused objects out of the background in OpenFocus B.

A focused object is blurred in every other photo and spills over what is beside it. Where
the background is smooth, that spill can be the strongest contrast of any photo, so the
photo that shows it wins and leaves a ring around the object. The blur grows evenly with
every photo away from the one that shows the object sharply. Measuring that growth tells,
for each place, which photos the blur has not reached. Places that chose another one take
the photo of the clean background around them.

Clear medium-size contrast beside an object is more than a spill and keeps its photo.
Lengths are in cells of the grids of ``_openfocus_background``.
"""
from __future__ import annotations

import cv2
import numpy as np

from fusion_methods._openfocus_background import _LEVEL, _blur, _ramp

_FOCUSED = 2.5              # fine contrast over the typical photo that marks a focused object
_CLEAR = 4.0                # the same where its blur is measured
_STEPS = (.06, .1, .15, .2, .3, .4, .5)     # distances past focus, in shares of the stack, at which it is measured
_BLURS = (0., .5, .7, 1., 1.4, 2., 2.8, 4.)
_TRUSTED = (.1, .75)        # share of the contrast left for which a blur can be told
_LEAST_CELLS = 100
_REACH = 2.4                # how far a blur spills, in units of its Gaussian width
_BESIDE = 1.0               # cells beside a focused cell that can still hold the object
_LEVELS = 24                # steps in which focused objects are sorted by depth
_WIDEST = .1                # share of the stack that one of these steps may cover
_SMALL = 12                 # cells; a smaller focused spot spreads too thin to spill
_SOLID = .6                 # medium contrast in 8-bit levels of a focused object, reached by a quarter of its cells
_OUTLINE = 7.0              # cells over which an object's blurred outline still counts as contrast of the background
_FILL = 12.0                # distance over which spilled places take the photo of the background around them
_END = .03                  # share of the stack at either end in which a surface cannot be told from a spill
_GLOW = (.5, 1.5)           # change in brightness, in 8-bit levels, from which a spill beside an edge shows
_GRAIN = .3                 # 8-bit levels of fine contrast that every photo has
_LEFT = (.4, .65)           # share of the fine contrast beside an edge that has to stay,
_VISIBLE = (.6, 1.)         # where it is strong enough to be seen, in 8-bit levels
_SHARPER = (1.2, 1.8)       # gain in fine contrast from which an object's outline changes photo as well
_JUMP = .2                  # change of brightness between neighboring photos (logarithm) that only light explains
_MARGIN = (4., 7.)          # cells from an object up to which its margin reaches; beyond, ``clean_picks`` decides
_ALONG = 3.                 # cells along an edge that a spill colors alike
_EVEN = (.6, .85)           # how much of the change there goes toward the object's brightness
_BAND_LEFT = (.4, .7)       # share of a spill that may still show just outside a corrected place
_SOFT = .15                 # fine contrast that a spill has of its own, as a share of its brightness
_APART = .35                # share of the stack by which the blurs of two objects may overlap
_OWN = (.7, 1.0)            # medium contrast in 8-bit levels from which a place keeps its photo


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


def _depth_steps(depths, count):
    """Upper ends of the steps in which ``depths`` are sorted."""
    levels = np.unique(depths)
    if len(levels) > _LEVELS:
        levels = np.unique(np.quantile(depths, np.linspace(0, 1, _LEVELS + 1), method='higher'))
        # These skip a depth that few cells have. In a wide step it would set the limit for far deeper objects.
        parts = np.ceil(np.diff(levels) / (_WIDEST * count)).astype(int)
        levels = np.unique(np.concatenate([levels, *(
            np.linspace(low, high, part + 1)[1:-1] for low, high, part in zip(levels, levels[1:], parts))]))
    return levels


def _reaches(focus, focused, growth, count, cancel, beside, exact=False):
    """Yield the focus of the focused objects, step by step, and the photos until the blur of each reaches every cell."""
    slope = 1 / max(_REACH * growth, 1e-3)
    levels = np.unique(focus[focused]) if exact else _depth_steps(focus[focused], count)
    for low, high in zip(np.r_[-np.inf, levels[:-1]], levels):
        cancel()
        here = focused & (focus > low) & (focus <= high)
        if here.any():
            away = cv2.distanceTransform((~here).view(np.uint8), cv2.DIST_L2, 5)
            yield focus[here].min(), slope * np.maximum(away - np.float32(beside), 0)


def farthest_clear(focus, focused, growth, count, cancel=lambda: None, beside=_BESIDE, exact=False):
    """The farthest photo at each cell in which no focused object's blur has reached it."""
    limit = np.full(focus.shape, count - 1, np.float32)
    if focused.any():
        for nearest, room in _reaches(focus, focused, growth, count, cancel, beside, exact):
            np.minimum(limit, nearest + room, out=limit)
    return limit


def clean_range(focus, focused, growth, count, cancel, beside, exact=False):
    """First and last photo at each cell that no focused object's blur has reached.

    ``growth`` is that of the blur before and past focus, or one number for both.
    """
    before, past = np.broadcast_to(growth, 2)
    return (count - 1 - farthest_clear(count - 1 - focus, focused, before, count, cancel, beside, exact),
            farthest_clear(focus, focused, past, count, cancel, beside, exact))


def cleanest_range(focus, focused, growth, count, cancel, wanted=True):
    """The same, and where no photo is clean the one in which the worst blur reaches least, twice.

    Cells that are not ``wanted`` save that second step.
    """
    near, far = clean_range(focus, focused, growth, count, cancel, _BESIDE)
    cells = (near > far) & wanted
    if not cells.any():
        return near, far
    before, past = np.broadcast_to(growth, 2)
    later = [(count - 1 - depth, room[cells]) for depth, room in
             _reaches(count - 1 - focus, focused, before, count, cancel, _BESIDE)]
    depths, rooms = zip(*((depth, room[cells]) for depth, room in _reaches(focus, focused, past, count, cancel, _BESIDE)))
    depths, rooms = np.array(depths, np.float32)[:, None], np.stack(rooms)
    # The blurs of two objects reach a cell equally far in the photo that divides the way between them like
    # their room. Where that is farthest, no other object reaches farther in that photo, so it is the best one.
    middle = (near[cells] + far[cells]) / 2
    most, pick, columns = np.zeros_like(middle), middle, np.arange(middle.size)
    for depth, room in later:
        cancel()
        reach = (depth - depths) / np.maximum(room + rooms, np.float32(1e-6))
        worst = reach.argmax(0)
        reach, both = reach[worst, columns], room + rooms[worst, columns]
        pick = np.where(reach > most, np.where(both > 0, depth - reach * room, middle), pick)      # right beside both there is no better one
        most = np.maximum(most, reach)
    near[cells] = far[cells] = pick
    return near, far


def _growth(grids, current, contrast, start, stop, cancel):
    """Growth of the blur before and past focus, which differ when the focus steps do, or ``None``."""
    count, gray, clear = stop - start, grids._gray[start:stop], contrast > _CLEAR
    past = blur_growth(gray, current, clear, cancel)
    before = blur_growth(gray[::-1], count - 1 - current, clear, cancel)
    return (before or past, past or before) if before or past else None


def _steady(gray, away, cancel):
    """Whether the light stayed the same, judged where focused objects are farthest away.

    Blur changes brightness little by little from photo to photo; a jump comes from the light.
    """
    there = away >= np.quantile(away[away > 0], .8)
    levels = np.empty(len(gray), np.float32)
    for index, plane in enumerate(gray):
        cancel()
        levels[index] = np.median(plane[there])
    return bool(np.abs(np.diff(np.log(levels + _LEVEL))).max() < _JUMP)


def _without_bands(use, now, clean, toward, away):
    """Take back corrections with the spill still showing just outside them, which would leave a band."""
    glow = np.maximum((now - clean) * toward, np.float32(1e-3))
    steps = [(row, column) for row in range(-2, 3) for column in range(-2, 3) if max(abs(row), abs(column)) == 2]
    size = away.shape
    around = np.pad(away, 2, constant_values=-1)
    cut = lambda grid, row, column: grid[2 + row:2 + row + size[0], 2 + column:2 + column + size[1]]  # noqa: E731
    for _ in range(3):      # the cells next to one that was taken back need another look
        shown, outside = np.pad(now + use * (clean - now), 2, mode='edge'), np.full(size, -np.inf, np.float32)
        for row, column in steps:
            farther = cut(around, row, column) > away + 1
            np.maximum(outside, (cut(shown, row, column) - clean) * toward, out=outside, where=farther)
        use = use * (1 - _ramp(outside / glow, *_BAND_LEFT))
    return use


def clean_edges(grids, current, weight, target, contrast, sharpest, start, stop, cancel=lambda: None):
    """Return ``(weight, target)`` with the spill right beside focused objects taken out.

    The margin that protects an object's edge keeps the photos that focus stacking chose there.
    Those can show the background with the object's blur over it. They give way to the nearest
    photo without that blur, unless this takes visible fine detail away. ``sharpest`` is the photo
    with the most fine contrast: on an outline, ``current`` averages the object and what is behind it.
    """
    count = stop - start
    seen = lambda picks, grid: np.sqrt(grids._at(grid, picks, start, stop)) / np.float32(_LEVEL)  # noqa: E731
    focused = focused_objects(contrast, seen(current, grids._medium))
    if not focused.any() or (growth := _growth(grids, current, contrast, start, stop, cancel)) is None:
        return weight, target
    now = current + weight * (target - current)
    near, far = clean_range(np.where(focused, sharpest, current), focused, growth, count, cancel, _BESIDE, exact=True)
    # Between two objects at different depths the photo in the middle has the least of both blurs.
    middle, apart = (near + far) / 2, near > far
    clean = np.clip(now, np.where(apart, middle, near), np.where(apart, middle, far))
    away = cv2.distanceTransform((~focused).view(np.uint8), cv2.DIST_L2, 5)
    if not (away > 0).any() or not _steady(grids._gray[start:stop], away, cancel):
        return weight, target       # then a difference in brightness says nothing about a spill
    without = seen(clean, grids._gray)
    glow = seen(now, grids._gray) - without
    # A spill pulls everything along an edge toward the brightness of the object. Changes that go
    # both ways come from what is behind it.
    inside = focused.astype(np.float32)
    object_level = _blur(seen(sharpest, grids._gray) * inside, _ALONG) / (_blur(inside, _ALONG) + np.float32(1e-6))
    plain = contrast < _FOCUSED
    toward = glow * np.sign(object_level - without) * plain
    glow = np.abs(glow)
    even = _blur(toward, _ALONG) / (_blur(glow * plain, _ALONG) + np.float32(1e-3))
    fine, noise = seen(now, grids._fine), np.float32(_GRAIN ** 2)
    left = (np.square(seen(clean, grids._fine)) + noise) / (np.square(fine) + noise)
    shows = _ramp(glow, *_GLOW) * _ramp(even, *_EVEN) * (np.abs(clean - now) > .5) * (near - far < _APART * count)
    margin = 1 - _ramp(away, *_MARGIN)
    kept = (1 - _ramp(left, *_LEFT)) * _ramp(fine - _SOFT * glow, *_VISIBLE)
    beside = margin * shows * plain * (1 - kept)
    beside = _without_bands(beside, seen(now, grids._gray), without, np.sign(object_level - without), away)
    # The outline goes along where the cleaner photo is also the sharper one.
    outline = shows * focused * _ramp(left, *_SHARPER) * (cv2.dilate(beside, np.ones((3, 3), np.uint8)) > .5)
    use = np.maximum(beside, outline)
    use = np.maximum(use, _blur(use, .7) * plain * (1 - kept))
    wanted = now + use * (clean - now)
    weight = np.maximum(weight, use)
    return weight, np.clip(current + (wanted - current) / np.maximum(weight, np.float32(1e-3)), 0, count - 1)


def clean_picks(grids, current, target, region, contrast, surface, start, stop, cancel=lambda: None):
    """Return ``target`` without photos that were chosen for the blur of a focused object beside them.

    Picks count from ``start``; ``region`` weighs the blurry areas, and ``surface`` holds the sharpest
    photo of plain surfaces and -1 elsewhere. Without focused objects, or when the growth of their
    blur cannot be measured, nothing is taken for a spill.
    """
    count = stop - start
    levels = lambda picks: np.sqrt(grids._medium_at(picks, start, stop)) / np.float32(_LEVEL)  # noqa: E731
    focused = focused_objects(contrast, levels(current))
    if not focused.any():
        return target
    growth = _growth(grids, current, contrast, start, stop, cancel)
    if growth is None:
        return target
    middle = (count - 1) * np.float32(.5)
    # A spill is strongest at an end of the stack; in a short one that is just the first and the last photo.
    ends = np.abs(surface - middle) > min((.5 - _END) * count, middle - .5)
    plain = (surface >= 0) & ~focused
    near, far = clean_range(current, focused, growth, count, cancel, _BESIDE)
    plain &= (surface > near - .5) & (surface < far + .5)
    # At an end a surface keeps its photo where no focused object's blurred outline reaches.
    near, far = clean_range(current, focused, growth, count, cancel, _OUTLINE)
    kept = plain & (~ends | ((surface > near - .5) & (surface < far + .5)))
    plain &= ~ends
    focus, focused = np.where(plain, surface, current), focused | plain
    own = np.maximum(_ramp(levels(target), *_OWN), _blur(cv2.dilate(kept.astype(np.float32), np.ones((3, 3), np.uint8)), 1.))
    # The medium contrast that chose the photo looks some cells around itself.
    low, high = clean_range(focus, focused, growth, count, cancel, _OUTLINE)
    spilled = (np.maximum(low - target, target - high) > .5) & (own < .5)
    spill = _blur(spilled.astype(np.float32), 1.)
    source = region * ~focused * (1 - spill) ** 2 * (1 - own) + np.float32(1e-7)
    filled = _blur(target * source, _FILL) / _blur(source, _FILL)
    near, far = cleanest_range(focus, focused, growth, count, cancel, own < 1)
    result = np.clip(target + spill * (filled - target), near, far)
    return target + (1 - own) * (result - target)
