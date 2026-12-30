"""Keep large blurry areas of OpenFocus B on one photo where photo switches would show.

The photo with the most medium contrast is a good pick for a blurry area while the
photos agree about what is there. When the camera moved during the stack they do not:
each photo shows a different part of the background, and every switch between them
leaves an edge or a blob, although each photo alone is smooth. This module measures
how much brightness changes only because the photo changes. Around switches that show,
it moves a large blurry area to the photo that most of it can share, and gives up
contrast that is hard to see for it. Areas without visible switches keep their picks.

A brighter photo also has more noise, which passes for fine detail and keeps spots of a
blurry area out of it. The area itself tells how much noise each brightness has, so
spots beside it that show no more than that in any photo are settled with it.

Lengths are in working pixels, as in ``_openfocus_background``.
"""
from __future__ import annotations

import cv2
import numpy as np

from fusion_methods._openfocus_background import _FINE_FLOOR, _GRID, _LEVEL, _blur, _ramp

try:
    from core._native import load_native
    _native = load_native()
except (ImportError, OSError, RuntimeError, AttributeError):
    _native = None

_AREA = 0.02                # share of the picture from which a blurry area counts as large
_SHOWS = (0.8, 2.0)         # brightness step per cell, in 8-bit levels, that starts and completes a visible switch
_CROWDED = (0.04, 0.12)     # share of visible switches around a cell that starts and completes settling
_TROUBLED = (0.12, 0.30)    # share that makes more contrast worth giving up
_AROUND = 32.0              # distance over which switches are counted
_MARGIN = 16.0              # distance around them that settles with them
_FAINT = (0.5 * _LEVEL) ** 2    # medium contrast that is hard to see
_STRONGEST = 16 * _FAINT    # one strong spot must not decide for a wide area
_NEAR, _STAY = 3.0, 0.3     # photos, and how much staying near the present picks counts
_WIDE = (80.0, 32.0)        # areas that may still choose their own photo, wide to narrow
_CLEARER = (1.5, 2.5)       # contrast ratio that lets them
_LOSS = (0.5, 1.0)          # share of the contrast that may go
_FINE_KEPT = (0.6, 0.8)     # share of fine contrast that must stay
_JOIN, _SMOOTH, _SPREAD = 8.0, 6.0, 16.0
_NOISE_ONLY = 1.6           # fine contrast over the noise of the same brightness that still is only noise
_WORTH = 0.75               # share of the visible switches that may remain, or the area stays as it was


class _Area:
    """One blurry area: its cells, and the grids of all photos cut to it."""

    def __init__(self, grids, box, inside, start, stop):
        self._grids, self._box, self._start, self.count = grids, box, start, stop - start
        self.inside = inside
        self._rows, self._columns = np.ogrid[box]

    def energy(self, index):
        return np.square(np.asarray(self._grids._medium[self._start + index][self._box], np.float32))

    def at(self, stored, picks):
        index = np.clip(np.rint(picks), 0, self.count - 1).astype(np.intp) + self._start
        return np.square(np.asarray(stored[index, self._rows, self._columns], np.float32))


def _shown(gray, picks, start, stop):
    """Brightness of the picture that ``picks`` add up to."""
    picks = np.clip(picks, 0, stop - start - 1)
    first = picks.astype(np.intp)
    rows, columns = np.ogrid[:picks.shape[0], :picks.shape[1]]
    part = picks - first
    first += start
    return ((1 - part) * gray[first, rows, columns] + part * gray[np.minimum(first + 1, stop - 1), rows, columns]).astype(np.float32)


def _switches(grids, picks, start, stop):
    """0 where a change of photo between neighbouring cells cannot be seen, 1 where it is plain."""
    if _native is not None and hasattr(_native, 'of_b_settle_switches_f32'):
        gray = np.ascontiguousarray(grids._gray[start:stop], dtype=np.uint16)
        smooth = np.ascontiguousarray(picks, dtype=np.float32)
        out = np.empty(smooth.shape, np.float32)
        _native.of_b_settle_switches_f32(
            gray, smooth, float(np.float32(grids._sigma(_GRID) / _LEVEL)),
            float(_SHOWS[0]), float(_SHOWS[1]), out)
        return out
    around, gray = np.pad(picks, ((0, 1), (0, 1)), 'edge'), grids._gray
    here = _shown(gray, picks, start, stop)
    step = np.hypot(_shown(gray, around[1:, :-1], start, stop) - here, _shown(gray, around[:-1, 1:], start, stop) - here)
    # A preview cell can cover more of the picture than a full-size one.
    return _ramp(step * np.float32(grids._sigma(_GRID) / _LEVEL), *_SHOWS)


def _noise(grids, area, start, stop, cancel):
    """Fine contrast by brightness in blurry cells, as a table of 256 levels, or ``None`` when too few tell."""
    cells = np.flatnonzero(area)
    # Some 100 000 readings from all over the stack are plenty.
    skip = max(1, len(cells) * (stop - start) // 100_000)
    step, fine = [], []
    for index in range(start, stop):
        cancel()
        some = cells[(index - start) % skip::skip]
        step.append(np.asarray(grids._gray[index]).ravel()[some] >> 11)
        fine.append(np.asarray(grids._fine[index]).ravel()[some])
    step, fine = np.concatenate(step), np.concatenate(fine)
    levels = [level for level, count in enumerate(np.bincount(step)) if count >= 200]
    if not levels:
        return None
    typical = [np.median(fine[step == level]) for level in levels]
    return np.square(np.interp((np.arange(256) + .5) / 8, np.array(levels) + .5, typical)).astype(np.float32)


def _only_noise(grids, area, place, start, stop, cancel):
    """Cells of ``place`` where no photo shows more fine contrast than the noise in the blurry ``area``."""
    noise, cells = _noise(grids, area, start, stop, cancel), np.flatnonzero(place)
    plain = np.zeros(area.shape, bool)
    if noise is None:
        return plain
    limit = np.sqrt(np.float32(_NOISE_ONLY) * noise).astype(np.float16)
    for index in range(start, stop):
        cancel()
        if not cells.size:
            break
        level = np.asarray(grids._gray[index]).ravel()[cells] >> 8
        cells = cells[np.asarray(grids._fine[index]).ravel()[cells] < limit[level]]
    plain.ravel()[cells] = True
    return plain


def _shared_photo(area, present, active, best, cancel):
    """The photo that loses the least contrast over the active cells and is near most of their picks."""
    if _native is not None and hasattr(_native, 'of_b_settle_shared_photo_f16'):
        cancel()
        rows, columns = area._box
        med = area._grids._medium[area._start:area._start + area.count]
        bits = np.ascontiguousarray(med, dtype=np.float16).view(np.uint16)
        present_c = np.ascontiguousarray(present, dtype=np.float32)
        active_c = np.ascontiguousarray(active, dtype=np.uint8)
        best_c = np.ascontiguousarray(best, dtype=np.float32)
        costs = np.empty(area.count, np.float32)
        _native.of_b_settle_shared_photo_f16(
            bits, present_c, active_c, best_c, int(rows.start), int(columns.start),
            float(np.float32(_FAINT)), float(np.float32(_NEAR)), float(np.float32(_STAY)), costs)
        return int(np.argmin(costs))
    best, present = best[active], present[active]
    costs = []
    for index in range(area.count):
        cancel()
        lost = np.minimum((best - area.energy(index)[active]) / np.float32(_FAINT), 1).mean()
        costs.append(lost + _STAY * np.minimum(np.abs(present - index) / np.float32(_NEAR), 1).mean())
    return int(np.argmin(costs))


def _own_photos(area, picks, sigma, room, cancel):
    """Move parts about ``sigma`` cells wide to a photo that shows clearly more there."""
    shrink = max(1, int(sigma // 4))
    size = tuple(max(1, round(side / shrink)) for side in picks.shape[::-1])
    small = lambda grid: cv2.resize(grid, size, interpolation=cv2.INTER_AREA)  # noqa: E731
    share, room, narrow = _blur(small(area.inside), sigma / shrink), small(room), small(picks)
    nearest = np.clip(np.rint(narrow), 0, area.count - 1)
    top, here = np.full(narrow.shape, -1, np.float32), np.zeros(narrow.shape, np.float32)
    winner = np.zeros(narrow.shape, np.float32)
    for index in range(area.count):
        cancel()
        energy = np.minimum(area.energy(index), np.float32(_STRONGEST)) * area.inside
        energy = _blur(small(energy), sigma / shrink) / share
        winner[energy > top] = index
        np.maximum(top, energy, out=top)
        np.copyto(here, energy, where=nearest == index)
    move = _ramp((top + room) / (here + room), *_CLEARER) * (winner - narrow)
    return picks + cv2.resize(move, picks.shape[::-1], interpolation=cv2.INTER_LINEAR)


def _large(blurry):
    """Labels of the connected blurry areas, and the box of each large one."""
    found, labels, stats, _ = cv2.connectedComponentsWithStats(blurry.view(np.uint8), connectivity=8)
    return labels, {index: stats[index, :4] for index in range(1, found)
                    if stats[index, cv2.CC_STAT_AREA] >= _AREA * blurry.size}


def settle(grids, current, weight, target, best, start, stop, cancel=lambda: None):
    """Return ``weight`` and ``target`` with large blurry areas settled where switches between photos show.

    ``best`` is the most medium contrast that any photo shows in each cell.
    """
    blurry = weight > .5
    labels, large = _large(blurry)
    if not large:
        return weight, target
    present = current + weight * (target - current)
    switches = _switches(grids, present, start, stop)
    around = grids._sigma(_AROUND)
    crowd = _blur(switches * blurry, around) / np.maximum(_blur(blurry.astype(np.float32), around), np.float32(.05))
    reach = 2 * max(1, round(grids._sigma(_MARGIN))) + 1
    gate = _blur(cv2.dilate(_ramp(crowd, *_CROWDED), np.ones((reach, reach), np.uint8)), grids._sigma(_SPREAD))
    if not (gate > .5).any():
        return weight, target
    cells = np.ones((3, 3), np.uint8)
    plain = _only_noise(grids, np.isin(labels, list(large)), gate > .5, start, stop, cancel)
    shrunk = lambda mask: cv2.erode(mask.view(np.uint8), cells, borderType=cv2.BORDER_REPLICATE) > 0  # noqa: E731
    blurry |= plain & shrunk(plain | blurry)
    labels, large = _large(blurry)
    # Joined spots and half-settled cells take the new pick whole; focused cells beside the area keep theirs.
    middle = shrunk(blurry & (plain | (weight > .9))).astype(np.float32)
    fuller = np.where(blurry, np.maximum(weight, _blur(middle, 1.)), weight)
    room = np.float32(_FAINT) * np.square(1 + _ramp(crowd, *_TROUBLED))
    margin = 2 * reach
    for label, (left, top, width, height) in large.items():
        box = tuple(slice(max(0, first - margin), min(whole, first + extent + margin)) for first, extent, whole in
                    ((top, height, blurry.shape[0]), (left, width, blurry.shape[1])))
        inside = labels[box] == label
        active = inside & (gate[box] > .5)
        if active.sum() < .05 * inside.sum():
            continue
        cancel()
        area = _Area(grids, box, inside.astype(np.float32) + np.float32(1e-6), start, stop)
        now = present[box]
        picks = np.full(inside.shape, _shared_photo(area, now, active, best[box], cancel), np.float32)
        for length in _WIDE:
            picks = _own_photos(area, picks, grids._sigma(length), room[box], cancel)
        sigma = grids._sigma(_JOIN)
        picks = _blur(picks * area.inside, sigma) / _blur(area.inside, sigma)

        sigma = grids._sigma(_SMOOTH)
        lost = area.at(grids._medium, now) - area.at(grids._medium, picks)
        lost = np.maximum(_blur(lost, sigma), 0) / room[box]
        # A brighter photo has more noise: that much fine contrast may go.
        floor = np.float32(_FINE_FLOOR)
        kept = (area.at(grids._fine, picks) + floor) / (area.at(grids._fine, now) + floor)
        kept = np.maximum(_ramp(_blur(kept, sigma), *_FINE_KEPT), plain[box])
        use = _blur((1 - _ramp(lost, *_LOSS)) * kept * inside * gate[box], sigma)
        # Aim for the new pick where it is used, and keep what is shown now elsewhere.
        share, goal = weight.copy(), target.copy()
        share[box] += use * (fuller[box] - share[box])
        wanted = now + use * (current[box] + fuller[box] * (picks - current[box]) - now)
        goal[box] = np.where(use > 0, current[box] + (wanted - current[box]) / np.maximum(share[box], np.float32(1e-3)), goal[box])
        after = _switches(grids, current + share * (goal - current), start, stop)
        here = labels == label
        if after[here].sum() < _WORTH * switches[here].sum():
            weight, target = share, np.clip(goal, 0, stop - start - 1)
            present = current + weight * (target - current)
    return weight, target
