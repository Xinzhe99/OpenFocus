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

from core.frame_storage import create_transient_frame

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
        self.cell, self.step, self.codes, self.spill = int(cell), int(step), codes, False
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
                whole = (*self.shapes[0], *channels)
                self._least, self._most = (filled(whole, np.uint16, first, self.spill) for first in (65535, 0))
                self._direct, self._mean, self._square = (filled(whole, np.int32, 0, self.spill) for _ in range(3))
                self._edges = filled(self.shapes[0], np.int32, 0, self.spill)
                self._gentlest, self._steepest = ([filled(whole, np.int16, first, self.spill) for _ in range(2)] for first in (32767, -32768))
                self._sums = [filled((*shape, *channels), np.int32, 0, self.spill) for shape in self.shapes]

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
        del reach
        # A photo that takes no part offers limits that change nothing.
        limits = cv2.max(smooth, cv2.bitwise_not(takes_part))
        with self._lock:
            self._least[box] = cv2.min(self._least[box], limits).reshape(smooth.shape)
        limits = cv2.min(smooth, takes_part)
        with self._lock:
            self._most[box] = cv2.max(self._most[box], limits).reshape(smooth.shape)
        del limits, takes_part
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
        def collect(total, part, *factors):
            # In place and one sum at a time, because several photos do this at once.
            for factor in factors:
                part *= factor
            part = np.rint(part, out=part).astype(np.int32)
            with self._lock:
                total[box] += part

        near, value = cv2.GaussianBlur(share, (0, 0), _MEET), smooth / np.float32(_LEVEL)
        # Fine texture does not hide a long, even step, so it does not count as an edge.
        outline = cv2.GaussianBlur(value, (0, 0), _MEET).reshape(value.shape)
        edges = cv2.dilate(outline, _EDGE)
        edges -= cv2.erode(outline, _EDGE)
        del outline
        edges = strongest(edges.reshape(value.shape))
        collect(self._edges, edges, near, np.float32(_FINE))
        del edges
        collect(self._direct, spread(share * np.float32(_UNIT), channels), smooth)
        wide = spread(near, channels)
        collect(self._mean, wide * np.float32(_UNIT), smooth)
        collect(self._square, value * value, wide, np.float32(_FINE))
        del wide
        takes_part = spread((near > _TAKES_PART).astype(np.uint8), channels).astype(bool)
        for gentlest, steepest, slope in zip(self._gentlest, self._steepest, slopes(value)):
            slope = np.rint(slope, out=slope).astype(np.int16)
            for grid, change, first in ((gentlest, np.minimum, 32767), (steepest, np.maximum, -32768)):
                limits = np.where(takes_part, slope, np.int16(first))
                with self._lock:
                    change(grid[box], limits, out=grid[box])

    def _shows(self):
        """How much a quick change of photo would show around each cell, from 0 to 1."""
        differs = np.empty(self._mean.shape, np.float32)
        for first in range(0, len(differs), _ROWS):         # in double precision, which takes much memory
            rows = slice(first, first + _ROWS)
            mean = self._mean[rows] / (_UNIT * _LEVEL)
            differs[rows] = np.sqrt(np.maximum(self._square[rows] / _FINE - mean * mean, 0))
        differs = strongest(differs)
        shows = differs / (self._edges.astype(np.float32) / np.float32(_FINE) + np.float32(_FLAT))
        shows = np.clip((shows - np.float32(_HIDDEN[0])) / np.float32(_HIDDEN[1] - _HIDDEN[0]), 0, 1)
        shows *= shows * (3 - 2 * shows)
        total = cv2.GaussianBlur(differs, (0, 0), _NEAR) + np.float32(_AGREE)
        return (cv2.GaussianBlur(differs * shows, (0, 0), _NEAR) + np.float32(_AGREE)) / total

    def _lines(self, direct):
        """Where the quick change draws a line that no photo shows, from 0 to 1."""
        lines = np.zeros(self.shapes[0], np.float32)
        limits = zip(self._gentlest, self._steepest)
        for beyond in slopes(direct / np.float32(_LEVEL)):
            gentlest, steepest = next(limits)
            beyond -= np.clip(beyond, gentlest, np.maximum(gentlest, steepest))
            beyond[gentlest > steepest] = 0
            back, beyond = cv2.GaussianBlur(np.abs(beyond), (0, 0), _BACK), cv2.GaussianBlur(beyond, (0, 0), _BACK)
            back -= np.abs(beyond, out=beyond)
            del beyond
            np.maximum(lines, strongest(back), out=lines)
        lines = np.clip((lines / np.float32(_SLOPE) - np.float32(_LINE[0])) / np.float32(_LINE[1] - _LINE[0]), 0, 1)
        lines *= lines * (3 - 2 * lines)
        return cv2.GaussianBlur(cv2.dilate(lines, _EDGE), (0, 0), _MEET)

    def collect(self):
        """Fetch the sums from the GPU, if that has them; raises ``GpuError`` when it lost them."""
        device, self._device = self._device, None
        if device is not None:
            try:
                found = device.collect(
                    (lambda shape, kind: np.asarray(create_transient_frame(shape, kind))) if self.spill else np.empty)
            finally:
                device.close()
            for name in ('least', 'most', 'direct', 'mean', 'square', 'edges', 'gentlest', 'steepest'):
                setattr(self, f'_{name}', found[name])
            self._sums = [found[f'sum{scale}'] for scale in range(_SCALES)]

    def result(self):
        """The merged cells as 16-bit codes in float32."""
        self.collect()
        direct = self._direct.astype(np.float32)
        direct /= np.float32(_UNIT)
        wide = np.maximum(self._shows(), self._lines(direct))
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
        merged -= direct
        merged *= spread(wide, merged.shape[2:])
        return np.add(merged, direct, out=merged)


def filled(shape, kind, first, spill):
    """A new grid of ``first``; with ``spill`` it counts against the shared RAM cap and goes to scratch storage beyond that."""
    if not spill:
        return np.full(shape, first, kind) if first else np.zeros(shape, kind)
    grid = np.asarray(create_transient_frame(shape, kind))
    grid[...] = first
    return grid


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
    return (cv2.Scharr(picture, cv2.CV_32F, *way, scale=_SLOPE / 32).reshape(picture.shape) for way in ((1, 0), (0, 1)))
