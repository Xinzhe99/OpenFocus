"""Keep front surfaces in front in OpenFocus B's depth.

Method B gives each spot to the photo with the most contrast around it. Next to
a bright edge far behind, the blurred edge of a near surface can lose that
contest, and the far photo then shows through the near surface as a notch or a
ghost. This module looks for the front-most photo with a clear contrast peak at
each spot, measures every photo's contrast inside the shapes of that front
picture, and moves an area to its front photo only where the evidence for it is
strong and no real detail is lost.

It has to know which end of the stack is nearest and does nothing otherwise.

A cell is a few pixels wide. Lengths are given for a photo with
``_WORKING_EXTENT`` cells on its long side and follow the size of the whole
photo, so a small picture and a region of a large one are judged alike.
"""
from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

from core.frame_storage import create_transient_frame
from fusion_methods._openfocus_background import (
    _LEVEL, _MIN_FRAMES, _MIN_PLANE_SIDE, _WORKING_EXTENT, _blur, _close_dips, run_each, worker_count)

_PEAK_SHARE, _PEAK_LEAST = 0.4, 1.0     # a clear peak: share of the strongest one, and contrast over the quiet photos
_LOCAL, _WIDE = 3.9, 15.55  # Method B's two averaging radii for a 20-megapixel photo
_SHAPE_REACH, _SHAPE_STEP = 15, 0.1     # averaging inside shapes: half width, relative brightness of an edge
_FRONT_AREA, _ISLAND_AREA = 0.0004, 0.0015  # enclosed areas to level, as shares of the picture
_LEAST_CELLS = 40           # smaller areas are left alone
_CELL_EVIDENCE, _CELL_STEADY = 0.2, 14.0    # contrast over the quiet photos, and over the change from photo to photo
_AREA_EVIDENCE, _AREA_STEADY = 0.4, 40.0    # the same for a whole area
_FRONT_OVER_FAR = 0.85      # least front contrast over far contrast, less the detail given up
_KEPT = 0.5                 # share of the fine detail an area has to keep
_LITTLE_LOST, _SURE = 0.8, 2.5      # an area that keeps less than this share needs this much front over far contrast
_MARGIN = 8                 # distance around a candidate that its smoothed evidence reads


@lru_cache(maxsize=8)
def _kernel(radius):
    """Response of Method B's averaging filter; its tails are longer than a Gaussian's."""
    from fusion_methods.openfocus_depth import _weight
    carried = _weight(radius) / 4096       # share passed on to the next pixel
    reach = int(np.ceil(np.log(1e-3) / np.log(carried)))
    kernel = np.convolve(carried ** np.abs(np.arange(-reach, reach + 1.)), (.25, .5, .25))
    return (kernel / kernel.sum()).astype(np.float32)


def _average(plane, radius):
    kernel = _kernel(radius)
    return cv2.sepFilter2D(plane, cv2.CV_32F, kernel, kernel, borderType=cv2.BORDER_REPLICATE)


def whole_extent(frames):
    """Long side of the photo that the frames were cut from, or their own when they are whole."""
    from core.source_frames import PreparedFrame, ProcessedFrame, _crop_pixels
    frame = frames[0]
    extent = max(frame.shape[:2])
    while isinstance(frame, ProcessedFrame):
        inner = frame.original if isinstance(frame, PreparedFrame) else frame.source
        if getattr(frame.processor, 'func', None) is _crop_pixels:
            extent = max(extent, *inner.shape[:2])
        frame = inner
    return extent


def _at_once(count):
    """Cells to rank together, so that each thread reads about 16 MB however many photos there are."""
    return max(1024, min(65536, 2 ** 22 // count))


class FrontSurfaces:
    """Contrast and brightness grids of one stack, and the depth repair derived from them.

    ``threads`` is the most that a step may use.
    """

    def __init__(self, count, plane_shape, near_last, extent=None, threads=None):
        self.count, self.plane_shape = int(count), (int(plane_shape[0]), int(plane_shape[1]))
        self.near_last, self.threads = bool(near_last), threads
        self._reduce = max(1, round(max(self.plane_shape) / _WORKING_EXTENT))
        # An even number of cells, so that blocks of 2x2 cells cover them all.
        self.grid_shape = tuple(side // (2 * self._reduce) * 2 for side in self.plane_shape)
        self.cell = 2 * self._reduce
        # Cells per unit of length.
        self._unit = max(max(self.plane_shape), extent or 0) / (_WORKING_EXTENT * self._reduce)
        self._least = _LEAST_CELLS * min(1., self._unit) ** 2
        # The planes of a small photo miss its finest detail, so there the evidence has to be clearer.
        self._need = _FRONT_OVER_FAR / min(1., self._unit * self._reduce / 2) ** .75
        self._gray = self._strength = self._fine = None
        self.report = None

    @classmethod
    def for_stack(cls, count, plane_shape, near_last, extent=None, threads=None):
        """Return a repair, or ``None`` when the near end is unknown or the stack is too small.

        ``extent`` is the long side of the whole photo, in pixels of the plane, when this is a region of it.
        """
        if near_last is None or count < _MIN_FRAMES or min(plane_shape[:2]) < _MIN_PLANE_SIDE:
            return None
        return cls(count, plane_shape, near_last, extent, threads)

    @property
    def nbytes(self):
        return 6 * self.count * self.grid_shape[0] * self.grid_shape[1]

    @property
    def working_bytes(self):
        """RAM for the repair on one thread, beside the stored grids."""
        cells = self.grid_shape[0] * self.grid_shape[1]
        return max(112 * cells, 48 * cells + self._columns_bytes(cells))

    def _columns_bytes(self, cells):
        """Most RAM that one thread needs to rank ``cells`` cells of all photos."""
        return 12 * self.count * min(cells, _at_once(self.count))

    def begin(self):
        if self._gray is None:
            shape = (self.count, *self.grid_shape)
            self._gray, self._strength, self._fine = (create_transient_frame(shape, kind)
                                                      for kind in (np.uint16, np.uint16, np.float16))

    def measure(self, index, plane, fine, reduced, _wide=None):
        """Store one photo: its gray plane in 16-bit codes, fine energy and reduced plane."""
        rows, columns = self.grid_shape
        size, grid = self._reduce, (columns, rows)
        self._gray[index] = np.rint(reduced[:rows, :columns])
        smooth = _average(plane, _LOCAL * self._unit * self._reduce)
        strength = np.abs(plane - smooth)
        strength *= np.float32(110)
        np.maximum(plane, smooth, out=smooth)
        smooth *= np.float32(100 / 65535)
        smooth += np.float32(10)
        strength /= smooth
        strength = cv2.resize(strength[:rows * size, :columns * size], grid, interpolation=cv2.INTER_AREA)
        self._strength[index] = np.minimum(np.rint(strength), 65535)
        energy = cv2.resize(fine[:rows * size, :columns * size], grid, interpolation=cv2.INTER_AREA)
        self._fine[index] = np.sqrt(energy) / np.float32(_LEVEL)

    def _photo(self, index):
        """Stack position of the ``index``-th photo counted from the near end."""
        return self.count - 1 - index if self.near_last else index

    def _front(self):
        """Front-most photo with a clear contrast peak at each cell, counted from the near end."""
        count, blocks = self.count, tuple(side // 2 for side in self.grid_shape)
        strength = create_transient_frame((count, *blocks), np.float32)

        def average(index):
            plane = cv2.resize(np.asarray(self._strength[self._photo(index)]).astype(np.float32), blocks[::-1],
                               interpolation=cv2.INTER_AREA)
            strength[index] = _average(plane, _WIDE * self._unit / 2) / np.float32(_LEVEL)

        self._each(average, 16 * blocks[0] * blocks[1])
        strength = strength.reshape(count, -1)
        quiet = self._ranked(strength, max(1, count // 8))
        front, reach = np.empty(strength.shape[1], np.float32), max(1, round(count / 18))

        def first_peak(cells):
            # The grid of all photos can be in scratch storage, so only these cells are read into RAM.
            part = np.array(strength[:, cells])
            winner, top = part.argmax(axis=0), part.max(axis=0)
            need = np.maximum(np.float32(_PEAK_SHARE) * (top - quiet[cells]), np.float32(_PEAK_LEAST)) + quiet[cells]
            picked, open_ = winner.copy(), np.ones(winner.shape, bool)
            for index in range(count):
                here = part[index]
                found = open_ & (index <= winner) & (here >= need)
                if found.any():
                    found &= here >= part[max(0, index - reach):index + reach + 1].max(axis=0)
                    picked[found] = index
                    open_ &= ~found
            front[cells] = picked

        self._columns(first_peak, len(front))
        front = _blur(cv2.medianBlur(front.reshape(blocks), 5), 2. * self._unit)
        # Level small enclosed areas that lie behind their surroundings.
        area = max(8, round(_FRONT_AREA * front.size))
        level = count - 1 - _close_dips(count - 1 - front, count, area)
        size = self.grid_shape[::-1]
        front, level = (cv2.resize(grid.astype(np.float32), size, interpolation=cv2.INTER_LINEAR) for grid in (front, level))
        return front, _blur(np.minimum(level, front), 1.5 * self._unit)

    def _length(self, cells):
        return max(1, round(cells * self._unit))

    def _each(self, function, needed):
        """Call ``function`` for every photo; each call needs up to ``needed`` bytes."""
        list(run_each(function, range(self.count), worker_count(self.threads, each=needed)))

    def _columns(self, function, cells):
        """Call ``function`` for slices that cover ``cells`` cells, each small enough to hold all photos in RAM."""
        size = _at_once(self.count)
        list(run_each(function, [slice(first, first + size) for first in range(0, cells, size)],
                      worker_count(self.threads, each=self._columns_bytes(cells))))

    def _ranked(self, stack, rank):
        """The ``rank``-th lowest value of every column."""
        result = np.empty(stack.shape[1], np.float32)

        def some(cells):
            values = np.asarray(stack[:, cells], np.float32).T.copy()
            values.partition(rank, axis=1)
            result[cells] = values[:, rank]

        self._columns(some, stack.shape[1])
        return result

    def _mix(self, grids, picks):
        """Grid values at fractional photo positions counted from the near end."""
        rows, columns = np.ogrid[:self.grid_shape[0], :self.grid_shape[1]]
        first = np.clip(picks.astype(np.intp), 0, self.count - 1)
        second = np.minimum(first + 1, self.count - 1)
        part = (picks - first).astype(np.float32)
        return ((1 - part) * grids[self._photo(first), rows, columns] + part * grids[self._photo(second), rows, columns])

    def _shown_detail(self, picks):
        """Fine contrast of the merged picture around each cell, from one or more picks per cell."""
        total = np.zeros(self.grid_shape, np.float32)
        for pick in picks:
            total += np.square(self._mix(self._fine, pick), dtype=np.float32)
        return np.sqrt(_blur(total / np.float32(len(picks)), 3 / self._reduce))

    def _evidence(self, front, cells, box):
        """Every photo's contrast in the candidate cells, averaged inside the shapes of the front picture."""
        shapes = np.log(self._mix(self._gray, front) + np.float32(10 * _LEVEL)).astype(np.float32)[box]
        side = 2 * self._length(_SHAPE_REACH) + 1
        mean = lambda grid: cv2.blur(grid, (side, side), borderType=cv2.BORDER_REFLECT_101)  # noqa: E731
        middle = mean(shapes)
        spread = mean(shapes * shapes) - middle * middle + np.float32(_SHAPE_STEP ** 2)
        evidence = create_transient_frame((self.count, len(cells)), np.float16)

        def average(index):
            strength = np.asarray(self._strength[self._photo(index)][box]).astype(np.float32) / np.float32(_LEVEL)
            typical = mean(strength)
            slope = (mean(shapes * strength) - middle * typical) / spread
            offset = typical - slope * middle
            smooth = mean(slope) * shapes + mean(offset)
            evidence[index] = np.maximum(smooth.ravel()[cells], 0)

        self._each(average, 48 * shapes.size)
        return evidence

    def repair(self, codes, step, cancel=lambda: None):
        """Move areas hidden by a far photo back to their front photo; returns the codes."""
        self.report = []
        cancel()
        # Codes are at output size, or at the size of the planes when memory is short.
        self.cell = self._reduce * max(1, round(codes.shape[0] / self.plane_shape[0]))
        rows, columns = self.grid_shape
        inside = np.asarray(codes)[:rows * self.cell, :columns * self.cell]
        current = cv2.resize(inside, (columns, rows), interpolation=cv2.INTER_AREA).astype(np.float32) / np.float32(step)
        if self.near_last:
            current = self.count - 1 - current
        front, level = self._front()
        cancel()
        apart = np.float32(max(2.5, .08 * self.count))
        wanted = self._sizable(current - level > apart)
        if not wanted.any():
            return codes
        near = cv2.dilate(wanted.view(np.uint8), np.ones((2 * self._length(_MARGIN) + 1,) * 2, np.uint8)) > 0
        margin = self._length(_MARGIN) + 2 * self._length(_SHAPE_REACH) + 2
        box = tuple(slice(max(0, hit[0] - margin), hit[-1] + 1 + margin)
                    for hit in (np.flatnonzero(near.any(axis=1)), np.flatnonzero(near.any(axis=0))))
        cells = np.flatnonzero(near[box])
        evidence = self._evidence(front, cells, box)
        cancel()
        ratio, over, steady = self._judge(evidence, near, level, current)
        del evidence
        cancel()
        candidates = wanted & (over > _CELL_EVIDENCE) & (steady > _CELL_STEADY)
        samples = self._samples(inside, step)
        before = self._shown_detail([current])
        after = self._shown_detail([level])
        labels, take, scores = self._accept(candidates, ratio, over, steady, before, after)
        if not take.any():
            return codes
        del front, near, wanted, candidates, ratio, over, steady
        moved = take[labels]
        target = np.where(moved, level, current)
        target, moved = self._level_islands(target, moved, before)
        edge = _blur(moved.astype(np.float32), 1.)
        target = np.where(moved | (edge > .05), _blur(target, 1.5), current)
        shift = target - current
        shift[np.abs(shift) <= .02] = 0
        shift = self._confirm(shift, moved, labels, scores, samples)
        cancel()
        return self._apply(codes, shift, step) if shift.any() else codes

    def _sizable(self, mask):
        """Drop connected areas that are too small."""
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.view(np.uint8), connectivity=4)
        large = stats[:, cv2.CC_STAT_AREA] >= self._least
        large[0] = False
        return large[labels]

    def _judge(self, evidence, near, level, current):
        """Front contrast over far contrast, over the quiet photos, and over its photo-to-photo change."""
        quiet = self._ranked(evidence, self.count // 8)
        change = np.empty(evidence.shape[1], np.float32)

        def some(cells):
            values = np.asarray(evidence[:, cells], np.float32)
            bend = values[2:] - 2 * values[1:-1]
            bend += values[:-2]
            del values
            change[cells] = np.median(np.abs(bend, out=bend), axis=0, overwrite_input=True)

        self._columns(some, evidence.shape[1])
        cells = np.arange(evidence.shape[1])
        front, far = (np.asarray(evidence[np.clip(np.rint(picks[near]), 0, self.count - 1).astype(np.intp), cells],
                                 np.float32) - quiet for picks in (level, current))

        def spread(values):
            grid = np.zeros(near.shape, np.float32)
            grid[near] = values
            return grid

        return (spread(front / np.maximum(far, np.float32(.3))),
                _blur(spread(front / np.maximum(quiet, np.float32(.05))), 2. * self._unit),
                _blur(spread(front / np.maximum(change / np.float32(1.65), np.float32(.02))), 2. * self._unit))

    def _accept(self, candidates, ratio, over, steady, before, after):
        """Label candidate areas and decide on each as a whole."""
        found, labels, stats, centres = cv2.connectedComponentsWithStats(candidates.view(np.uint8), connectivity=4)
        take, scores = np.zeros(found, bool), np.zeros(found, np.float32)
        for index in range(1, found):
            x, y, width, height, size = stats[index]
            if size < self._least:
                continue
            box = np.s_[y:y + height, x:x + width]
            area = labels[box] == index
            middle = lambda grid: float(np.median(grid[box][area]))  # noqa: B023, E731
            scores[index], kept = middle(ratio), middle(after) / max(1e-3, middle(before))
            take[index] = (middle(over) >= _AREA_EVIDENCE and middle(steady) >= _AREA_STEADY
                           and scores[index] * min(1., kept) >= self._need)
            self.report.append((int(size), *(int(v * self.cell) for v in centres[index]), round(float(scores[index]), 2),
                                round(kept, 2), bool(take[index])))
        return labels, take, scores

    def _level_islands(self, target, moved, before):
        """Level small far-photo islands left inside or beside a repaired surface."""
        count = self.count
        flat = count - 1 - _close_dips(count - 1 - target, count, max(30, round(_ISLAND_AREA * target.size)))
        holes = (target - flat > 1.5) & ~moved
        found, labels, stats, _ = cv2.connectedComponentsWithStats(holes.view(np.uint8), connectivity=4)
        beside = np.unique(labels[(cv2.dilate(moved.view(np.uint8), np.ones((3, 3), np.uint8)) > 0) & holes])
        beside = [index for index in beside if index and stats[index, cv2.CC_STAT_AREA] >= self._least]
        if not beside:
            return target, moved
        after = self._shown_detail([flat])
        moved = moved.copy()
        for index in beside:
            area = labels == index
            old, new = before[area], after[area]
            if (np.median(new) >= .8 * max(1e-3, np.median(old))
                    and np.percentile(old, 90) <= 1.5 * max(1e-3, np.percentile(new, 90))):
                target = np.where(area, np.minimum(target, flat), target)
                moved |= area
        return target, moved

    def _samples(self, inside, step):
        """Up to four picks per cell, counted from the near end."""
        places = sorted({self.cell // 4, self.cell // 4 + self.cell // 2})
        picks = [np.asarray(inside[y::self.cell, x::self.cell], np.float32) / np.float32(step)
                 for y in places for x in places]
        return [self.count - 1 - pick for pick in picks] if self.near_last else picks

    def _confirm(self, shift, moved, labels, scores, samples):
        """Undo areas that give up more fine detail than their evidence supports."""
        limit, sure = self.count - 1, _SURE * self._need / _FRONT_OVER_FAR
        before = self._shown_detail(samples)
        after = self._shown_detail([np.clip(pick + shift, 0, limit) for pick in samples])
        found, areas = cv2.connectedComponents(moved.view(np.uint8), connectivity=4)
        undone = np.zeros(moved.shape, bool)
        for index in range(1, found):
            area = areas == index
            old, new = before[area], after[area]
            kept = float(np.median(new) / max(.05, np.median(old)))
            inner = labels[area]
            score = float(scores[np.bincount(inner[inner > 0]).argmax()]) if (inner > 0).any() else 0.
            # Lost detail counts twice: a cut hair is worse than a soft edge.
            good = (kept >= _KEPT and score * min(1., kept) ** 2 >= self._need
                    and (kept >= _LITTLE_LOST or score >= sure))
            self.report.append(('kept' if good else 'undone', int(area.sum()),
                                *(int(v.mean() * self.cell) for v in np.nonzero(area)[::-1]), round(score, 2), round(kept, 2)))
            if not good:
                undone |= cv2.dilate(area.view(np.uint8), np.ones((9, 9), np.uint8)) > 0
        return np.where(undone, 0, shift).astype(np.float32)

    def _apply(self, codes, shift, step):
        """Add a grid of photo shifts to the full-size codes."""
        if self.near_last:
            shift = -shift
        if not codes.flags.writeable:
            codes = np.array(codes)
        size, limit = self.cell, np.float32((self.count - 1) * step)
        touched = np.flatnonzero(shift.any(axis=1))
        rows = max(0, (touched[0] - 1) * size), min(codes.shape[0], (touched[-1] + 2) * size)
        if touched[-1] == shift.shape[0] - 1:
            rows = rows[0], codes.shape[0]
        for first in range(rows[0], rows[1], 256):
            last = min(first + 256, rows[1])
            place = np.float32([[size, 0, size / 2 - .5], [0, size, size / 2 - .5 - first]])
            part = cv2.warpAffine(shift * np.float32(step), place, (codes.shape[1], last - first),
                                  flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            hit = part != 0
            if hit.any():
                block = codes[first:last]
                block[hit] = np.rint(np.clip(block[hit] + part[hit], 0, limit))
        return codes
