"""Merge the smooth parts of the photos at several scales for OpenFocus B.

Method B changes from photo to photo within a few pixels. Where the photos differ in
brightness, because one of them is far out of focus there, a change that quick shows
as a thin line across the subject. Here coarse structure changes over a longer
distance than fine structure, which hides the change without softening detail.

A dark background next to a bright subject would come out darker than in any photo.
So the result stays within what the photos that take part show at each cell.

The longer distance also softens the rim of an object that is in front. There the
object's own edge hides the change of photo, so the quick change stays. What decides
is how much the photos that meet disagree, compared with the edges they show. A quick
change that draws a line never stays. It gives itself away by a slope that no photo
shows and that turns back within a few cells.

It all works on the cell grid of :mod:`_openfocus_blend`, one photo at a time. Sums are
whole numbers, so the order of the photos does not change the result.
"""
from __future__ import annotations

from threading import Lock

import cv2
import numpy as np

_SCALES = 4                 # each scale is half the size of the one before
_TAKES_PART = 0.02          # share at the coarsest scale from which a photo counts for the limits
_UNIT = 256                 # whole-number unit of a sum
_FINE = 4096                # the same for sums of squares and edges
_LEVEL = 257                # 16-bit codes of an 8-bit level
_MARGIN = 48                # cells around a photo's own area that its share spreads over and that its scales are made of
_ALIGN = 1 << (_SCALES - 1)
_MEET = 1.5                 # cells over which the photos that meet are compared, and texture averages out
_NEAR = 3.0                 # cells over which one decision holds
_HIDDEN = (0.22, 0.33)      # disagreement over edge strength from which a change starts to show, and shows fully
_FLAT = 2.0                 # edge strength that every place is taken to have at least, in 8-bit levels
_AGREE = 0.5                # disagreement, in 8-bit levels, too small to decide anything
_EDGE = np.ones((5, 5), np.uint8)
_SLOPE = 64                 # whole-number unit of a slope of one 8-bit level per cell
_AROUND = 16                # cells around a photo's own area that the comparison reads
_BACK = 2.0                 # cells within which the slope of a line turns back
_LINE = (0.3, 0.8)          # slope that turns back, in 8-bit levels per cell, from which a line starts to show, and shows fully
_ROWS = 64                  # cell rows in one area


class ScaleMerge:
    """Smooth picture on the cell grid, merged from the photos that ``codes`` names."""

    def __init__(self, grid_shape, cell, codes, step):
        self.cell, self.step, self.codes = int(cell), int(step), codes
        self.shapes = [tuple(int(side) for side in grid_shape)]
        for _ in range(_SCALES - 1):
            self.shapes.append(tuple((side + 1) // 2 for side in self.shapes[-1]))
        self._lock, self._device = Lock(), None
        self.reset()

    def areas(self, shown):
        """Areas of cells that cover the 2x2 blocks where a photo is ``shown``."""
        areas = []
        for first in range(0, len(shown), _ROWS // 2):
            part = shown[first:first + _ROWS // 2]
            rows, columns = (np.flatnonzero(part.any(axis=axis)) for axis in (1, 0))
            if len(rows):
                areas.append((slice(2 * (first + int(rows[0])), 2 * (first + int(rows[-1])) + 2),
                              slice(2 * int(columns[0]), 2 * int(columns[-1]) + 2)))
        return areas

    def around(self, areas):
        """Cells that a photo has to be read at when it shows in ``areas``."""
        return tuple(slice(max(0, min(area[axis].start for area in areas) - _MARGIN) // _ALIGN * _ALIGN,
                           min(size, -(-(max(area[axis].stop for area in areas) + _MARGIN) // _ALIGN) * _ALIGN))
                     for axis, size in enumerate(self.shapes[0]))

    @property
    def nbytes(self):
        """Bytes held for three channels."""
        return 12 * sum(rows * columns for rows, columns in self.shapes) + 76 * self.shapes[0][0] * self.shapes[0][1]

    def reset(self, use_gpu=False):
        """Forget all photos; with ``use_gpu`` the next ones are summed up on the GPU if it has room."""
        if self._device is not None:
            self._device.close()
        self._device, self._use_gpu = None, use_gpu
        self._sums = self._least = self._most = self._direct = self._mean = self._square = self._edges = None
        self._gentlest = self._steepest = None

    def close(self):
        """Stop the GPU and give its memory back; photos added later are refused."""
        self._use_gpu = False
        if self._device is not None:
            self._device.close()

    def _prepare(self, channels):
        with self._lock:
            if self._use_gpu:
                self._use_gpu = False
                from fusion_methods._openfocus_gpu_base import GpuError, log_fallback
                from fusion_methods._openfocus_scales_gpu import DeviceSums
                try:
                    self._device = DeviceSums(self.shapes, channels)
                except GpuError as exc:
                    log_fallback(exc)
            if self._sums is None and self._device is None:
                self._least = np.full((*self.shapes[0], *channels), 65535, np.uint16)
                self._most = np.zeros((*self.shapes[0], *channels), np.uint16)
                self._direct, self._mean, self._square = (np.zeros((*self.shapes[0], *channels), np.int32) for _ in range(3))
                self._edges = np.zeros(self.shapes[0], np.int32)
                self._gentlest = [np.full((*self.shapes[0], *channels), 32767, np.int16) for _ in range(2)]
                self._steepest = [np.full((*self.shapes[0], *channels), -32768, np.int16) for _ in range(2)]
                self._sums = [np.zeros((*shape, *channels), np.int32) for shape in self.shapes]

    def _share(self, index, areas, box):
        """How much of each cell in ``box`` shows photo ``index``, which shows in ``areas`` only."""
        share = np.zeros([side.stop - side.start for side in box], np.float32)
        for area in areas:
            codes = self.codes[tuple(slice(side.start * self.cell, side.stop * self.cell) for side in area)]
            part = cv2.absdiff(codes, float(index * self.step)).astype(np.float32)
            part /= np.float32(-self.step)
            part += 1
            np.maximum(part, 0, out=part)
            rows, columns = (slice(side.start - outer.start, side.stop - outer.start) for side, outer in zip(area, box))
            share[rows, columns] = cv2.resize(part, (columns.stop - columns.start, rows.stop - rows.start), interpolation=cv2.INTER_AREA)
        return share

    def add(self, index, smooth, areas, box):
        """Add the cells ``smooth`` of one photo at ``box``, which is :meth:`around` its ``areas``."""
        channels = smooth.shape[2:]
        self._prepare(channels)
        shares = [self._share(index, areas, box)]
        inner = tuple(slice(max(side.start, min(area[axis].start for area in areas) - _AROUND),
                            min(side.stop, max(area[axis].stop for area in areas) + _AROUND)) for axis, side in enumerate(box))
        if self._device is not None:
            self._device.add(smooth, shares[0], box, inner)
            return
        for _ in range(_SCALES - 1):
            shares.append(cv2.pyrDown(shares[-1]))
        reach = shares[-1]
        for share in shares[-2::-1]:
            reach = cv2.pyrUp(reach, dstsize=share.shape[::-1])
        takes_part = spread(np.where(reach > _TAKES_PART, np.uint16(65535), np.uint16(0)), channels)
        # A photo that takes no part offers limits that change nothing.
        lowest, highest = cv2.max(smooth, cv2.bitwise_not(takes_part)), cv2.min(smooth, takes_part)
        with self._lock:
            for grid, limits, change in ((self._least, lowest, cv2.min), (self._most, highest, cv2.max)):
                grid[box] = change(grid[box], limits).reshape(smooth.shape)
        level = smooth.astype(np.float32)
        local = tuple(slice(side.start - outer.start, side.stop - outer.start) for side, outer in zip(inner, box))
        self._compare(level[local], shares[0][local], inner, channels)
        for scale, share in enumerate(shares):
            finer, level = level, None if scale == _SCALES - 1 else cv2.pyrDown(level).reshape(*shares[scale + 1].shape, *channels)
            if level is not None:
                finer -= cv2.pyrUp(level, dstsize=share.shape[::-1]).reshape(finer.shape)
            finer *= spread(share * np.float32(_UNIT), channels)
            part = np.rint(finer, out=finer).astype(np.int32)
            place = tuple(slice(side.start >> scale, (side.start >> scale) + size) for side, size in zip(box, share.shape))
            with self._lock:
                self._sums[scale][place] += part

    def _compare(self, smooth, share, box, channels):
        """Collect the quick change itself, and what tells how much the photos that meet disagree."""
        near = cv2.GaussianBlur(share, (0, 0), _MEET)
        wide, value = spread(near, channels), smooth / np.float32(_LEVEL)
        # Fine texture does not hide a long, even step, so it does not count as an edge.
        outline = cv2.GaussianBlur(value, (0, 0), _MEET).reshape(value.shape)
        edges = (cv2.dilate(outline, _EDGE) - cv2.erode(outline, _EDGE)).reshape(value.shape)
        edges = strongest(edges)
        parts = (smooth * spread(share * np.float32(_UNIT), channels), smooth * (wide * np.float32(_UNIT)),
                 value * value * (wide * np.float32(_FINE)), edges * near * np.float32(_FINE))
        parts = [np.rint(part, out=part).astype(np.int32) for part in parts]
        takes_part = spread((near > _TAKES_PART).astype(np.uint8), channels).astype(bool)
        limits = [(np.where(takes_part, slope, np.int16(32767)), np.where(takes_part, slope, np.int16(-32768)))
                  for slope in (np.rint(slope).astype(np.int16) for slope in slopes(value))]
        with self._lock:
            for total, part in zip((self._direct, self._mean, self._square, self._edges), parts):
                total[box] += part
            for gentlest, steepest, (low, high) in zip(self._gentlest, self._steepest, limits):
                np.minimum(gentlest[box], low, out=gentlest[box])
                np.maximum(steepest[box], high, out=steepest[box])

    def _shows(self):
        """How much a quick change of photo would show around each cell, from 0 to 1."""
        mean = self._mean / (_UNIT * _LEVEL)
        differs = np.sqrt(np.maximum(self._square / _FINE - mean * mean, 0)).astype(np.float32)
        differs = strongest(differs)
        shows = differs / (self._edges.astype(np.float32) / np.float32(_FINE) + np.float32(_FLAT))
        shows = np.clip((shows - np.float32(_HIDDEN[0])) / np.float32(_HIDDEN[1] - _HIDDEN[0]), 0, 1)
        shows *= shows * (3 - 2 * shows)
        total = cv2.GaussianBlur(differs, (0, 0), _NEAR) + np.float32(_AGREE)
        return (cv2.GaussianBlur(differs * shows, (0, 0), _NEAR) + np.float32(_AGREE)) / total

    def _lines(self, direct):
        """Where the quick change draws a line that no photo shows, from 0 to 1."""
        lines = np.zeros(self.shapes[0], np.float32)
        for slope, gentlest, steepest in zip(slopes(direct / np.float32(_LEVEL)), self._gentlest, self._steepest):
            beyond = slope - np.clip(slope, gentlest, np.maximum(gentlest, steepest))
            beyond[gentlest > steepest] = 0
            back = cv2.GaussianBlur(np.abs(beyond), (0, 0), _BACK) - np.abs(cv2.GaussianBlur(beyond, (0, 0), _BACK))
            np.maximum(lines, strongest(back), out=lines)
        lines = np.clip((lines / np.float32(_SLOPE) - np.float32(_LINE[0])) / np.float32(_LINE[1] - _LINE[0]), 0, 1)
        lines *= lines * (3 - 2 * lines)
        return cv2.GaussianBlur(cv2.dilate(lines, _EDGE), (0, 0), _MEET)

    def collect(self):
        """Fetch the sums from the GPU, if that has them; raises ``GpuError`` when it lost them."""
        device, self._device = self._device, None
        if device is not None:
            try:
                found = device.collect()
            finally:
                device.close()
            for name in ('least', 'most', 'direct', 'mean', 'square', 'edges', 'gentlest', 'steepest'):
                setattr(self, f'_{name}', found[name])
            self._sums = [found[f'sum{scale}'] for scale in range(_SCALES)]

    def result(self):
        """The merged cells as 16-bit codes in float32."""
        self.collect()
        merged = None
        for total in reversed(self._sums):
            level = total.astype(np.float32)
            level /= np.float32(_UNIT)
            if merged is not None:
                level += cv2.pyrUp(merged, dstsize=level.shape[1::-1]).reshape(level.shape)
            merged = level
        # Cells without limits are beyond the photos' reach and stay as they are.
        known = self._least <= self._most
        np.maximum(merged, self._least, out=merged, where=known)
        np.minimum(merged, self._most, out=merged, where=known)
        direct = self._direct.astype(np.float32) / np.float32(_UNIT)
        merged -= direct
        merged *= spread(np.maximum(self._shows(), self._lines(direct)), merged.shape[2:])
        return np.add(merged, direct, out=merged)


def spread(grid, channels):
    """``grid`` repeated for every color channel, which multiplies much faster than a grid without channels."""
    return cv2.merge([grid] * channels[0]).reshape(*grid.shape, *channels) if channels else grid


def strongest(picture):
    """The highest value of the color channels at every cell."""
    channels = cv2.split(picture)
    for channel in channels[1:]:
        cv2.max(channels[0], channel, dst=channels[0])
    return channels[0]


def slopes(picture):
    """Slope of every cell of ``picture`` (8-bit levels) across and down, in units of ``1 / _SLOPE`` level per cell."""
    return [cv2.Scharr(picture, cv2.CV_32F, *way, scale=_SLOPE / 32).reshape(picture.shape) for way in ((1, 0), (0, 1))]
