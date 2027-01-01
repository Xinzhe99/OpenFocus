"""Pick the source photo for out-of-focus areas in OpenFocus B.

Where nothing is in focus, fine detail is mostly sensor noise, so the sharpest
photo by that measure changes from spot to spot and leaves patches and rings.
Medium-size contrast still tells the photos apart there. This module keeps a
small fine/medium contrast and brightness grid for every photo, finds the areas where the photo
with the most medium contrast has no less fine detail than any other, and moves
the finished depth codes to that photo. In-focus areas keep their codes.

Lengths are in working pixels: the half-size gray plane reduced to about
``_WORKING_EXTENT`` pixels on its long side.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
import os

import cv2
import numpy as np

from constants import FRAME_RAM_BUDGET_BYTES
from core.frame_storage import create_transient_frame

_WORKING_EXTENT = 1296
_MIN_PLANE_SIDE = 96        # smaller planes hold too few pixels for these windows
_MIN_FRAMES = 3             # "typical" contrast needs a median that is not the minimum
_GRID = 4                   # working pixels per grid cell
_LEVEL = 257.0              # one 8-bit level in 16-bit codes
_FINE_FLOOR = (0.30 * _LEVEL) ** 2
_MEDIUM_FLOOR = (0.15 * _LEVEL) ** 2
_FINE_WINDOW, _MEDIUM_WINDOW = 4.0, 10.0
_WIDE_WINDOW = 8.0          # steadier noise estimate for the "keeps its detail" test
_EDGE_MARGIN = 10.0         # distance kept from in-focus detail
_REGION_BLEND, _PICK_BLEND, _FINAL_BLEND, _FILL_BLEND = 6.0, 6.0, 5.0, 40.0
_ISLAND_AREA = 0.01         # share of the picture; larger enclosed areas are real surfaces
_ISLAND_DEPTH = 1.5         # photos an enclosed area must differ by
_ISLAND_DETAIL = 3.0        # fine contrast over the typical photo that counts as real detail
_ISLAND_LOSS = 4.0          # fine contrast given up that noise alone never explains
_ISLAND_GAIN = 1.2          # medium contrast the surrounding photo must add
_MIN_ALPHA = 0.004
_BAND = 64


def _native_kernel(name):
    try:
        from core._native import load_native
        native = load_native()
    except (ImportError, OSError, RuntimeError, AttributeError):
        return None
    return getattr(native, name, None) if native is not None else None


def worker_count(limit, most=8, each=0):
    """Threads for one step: up to ``most`` or half the cores, within the render's ``limit`` and the RAM left at ``each`` bytes a thread."""
    count = max(1, min(most, (os.cpu_count() or 1) // 2))
    if limit is not None and limit > 0:
        count = min(count, int(limit))
    if each and count > 1:
        from core.multi_focus_fusion import memory_budget_bytes
        count = max(1, min(count, memory_budget_bytes() // each))
    return count


def run_each(function, items, threads):
    """Results of ``function`` for every item, in order; one thread means the caller's own."""
    if threads <= 1:
        yield from map(function, items)
        return
    with ThreadPoolExecutor(threads) as pool:
        yield from pool.map(function, items)


def _blur(image, sigma):
    return cv2.GaussianBlur(image, (0, 0), max(0.3, float(sigma)), borderType=cv2.BORDER_REFLECT_101)


def _ramp(value, low, high):
    return np.clip((value - np.float32(low)) / np.float32(high - low), 0, 1).astype(np.float32, copy=False)


def _close_dips(depth, count, area, cancel=lambda: None):
    """Raise enclosed areas smaller than ``area`` cells to the lowest level that opens them."""
    kernel = _native_kernel('of_b_bg_close_dips_f32')
    if kernel is not None and depth.ndim == 2 and depth.size > 0:
        cancel()
        depth_c = np.ascontiguousarray(depth, dtype=np.float32)
        out = np.empty(depth_c.shape, dtype=np.float32)
        kernel(depth_c, int(count), int(area), out)
        return out
    cells = depth.ravel()
    order, first = np.argsort(cells, kind="stable"), int(np.floor(depth.min()))
    ends = np.searchsorted(cells, np.arange(first, count, dtype=np.float32), side="right", sorter=order)
    closed, waiting, start = cells.copy(), order[:0], 0
    for level, end in enumerate(ends, first):
        if end == start:
            continue
        cancel()
        waiting, start = np.concatenate((waiting, order[start:end])), end
        _, labels, stats, _ = cv2.connectedComponentsWithStats((depth <= level).view(np.uint8), connectivity=8)
        large = stats[labels.ravel()[waiting], cv2.CC_STAT_AREA] >= area
        opened, waiting = waiting[large], waiting[~large]
        closed[opened] = np.maximum(cells[opened], level - 1)
    return closed.reshape(depth.shape)


class BackgroundPick:
    """Contrast grids of one stack and the depth correction derived from them."""

    def __init__(self, count, plane_shape, *, scale=1.0):
        height, width = int(plane_shape[0]), int(plane_shape[1])
        self.count, self.plane_shape = int(count), (height, width)
        self._scale = float(scale)
        self._reduce = max(1, round(max(height, width) / _WORKING_EXTENT))
        self._cell = max(1, round(_GRID * self._scale))
        # Whole cells only: the few pixels left over at the far edges use the last cell.
        size = self._reduce * self._cell
        self.grid_shape = height // size, width // size
        self._covered = self.grid_shape[0] * size, self.grid_shape[1] * size
        self._fine = self._medium = self._gray = None
        self._pool, self._pending = None, deque()
        self._evidence = {}
        self.surfaces = self.blend = None       # other grids measured from the same planes
        self.look = None        # for camera-linear photos: how bright each 16-bit value of a plane looks

    @classmethod
    def for_stack(cls, count, plane_shape, *, scale=1.0):
        """Return a picker, or ``None`` when the stack is too small to judge."""
        # A long strip is reduced by its long side, which can leave too little of the short one.
        reduce = max(1, round(max(plane_shape[:2]) / _WORKING_EXTENT))
        if count < _MIN_FRAMES or min(plane_shape[:2]) // reduce < _MIN_PLANE_SIDE * min(1.0, scale):
            return None
        return cls(count, plane_shape, scale=scale)

    @classmethod
    def for_preview(cls, count, plane_shape, source_shape):
        """Return a picker for a small proxy whose lengths match the full-size render."""
        half = max(source_shape[:2]) / 2
        working = half / max(1, round(half / _WORKING_EXTENT))
        return cls.for_stack(count, plane_shape, scale=min(1.0, max(plane_shape[:2]) / max(1.0, working)))

    @property
    def companions(self):
        return tuple(grids for grids in (self.surfaces, self.blend) if grids is not None)

    @property
    def nbytes(self):
        """Bytes held in RAM for the whole stack; past the shared cap the grids move to scratch storage."""
        return min(6 * self.count * self.grid_shape[0] * self.grid_shape[1]
                   + sum(companion.nbytes for companion in self.companions), FRAME_RAM_BUDGET_BYTES)

    @property
    def arrays(self):
        """The stored grids, for cache accounting."""
        return () if self._fine is None else (self._fine, self._medium, self._gray)

    @property
    def measure_bytes(self):
        """Temporary bytes of one ``measure`` call."""
        return (12 + 8 * len(self.companions)) * self.plane_shape[0] * self.plane_shape[1]

    @property
    def host_bytes(self):
        """Peak host bytes when the planes are read back from a GPU."""
        return self.nbytes + (self._reader_count() * (14 + 8 * len(self.companions)) + 4) * self.plane_shape[0] * self.plane_shape[1]

    @staticmethod
    def _reader_count():
        return max(1, min(6, (os.cpu_count() or 1) // 3))

    def _sigma(self, length):
        """Blur width in grid cells for a length in working pixels."""
        return length * self._scale / self._cell

    def _allocate(self):
        if self._fine is None:
            shape = (self.count, *self.grid_shape)
            self._fine = create_transient_frame(shape, np.float16)
            self._medium = create_transient_frame(shape, np.float16)
            self._gray = create_transient_frame(shape, np.uint16)

    def begin(self):
        """Prepare storage; call before measuring from several threads."""
        self._allocate()
        for companion in self.companions:
            companion.begin()
        self._evidence.clear()

    def measure(self, index, plane):
        """Store the contrast grids of one gray plane in 16-bit codes. Thread-safe per index."""
        plane = np.asarray(plane)
        if plane.shape != self.plane_shape:
            raise ValueError('OpenFocus background planes must have matching shapes')
        source_type = plane.dtype
        rows, columns = self._covered
        grid_h, grid_w = self.grid_shape
        reduce = self._reduce
        rh = rows // reduce if reduce > 0 else 0
        rw = columns // reduce if reduce > 0 else 0
        # The C++ kernel keeps the planes that the companions measure to itself.
        if (not self.companions and reduce > 0 and rows % reduce == 0 and columns % reduce == 0
                and rh % grid_h == 0 and rw % grid_w == 0
                and rh // grid_h == rw // grid_w and rh // grid_h > 0):
            cell = rh // grid_h
            kernel = _native_kernel('of_b_bg_measure_plane')
            if kernel is not None:
                is_u16 = source_type == np.uint16
                source = (np.ascontiguousarray(plane) if is_u16 else
                          np.ascontiguousarray(plane, dtype=np.float32))
                look = (None if self.look is None else
                        np.ascontiguousarray(self.look, dtype=np.float32))
                fine = np.empty(self.grid_shape, np.float32)
                medium = np.empty(self.grid_shape, np.float32)
                gray = np.empty(self.grid_shape, np.uint16)
                threads = 1 if self._pool is not None else 0
                kernel(source, is_u16, look, grid_h, grid_w,
                       reduce, cell, float(self._scale),
                       float(self._sigma(_FINE_WINDOW)),
                       float(self._sigma(_MEDIUM_WINDOW)), fine, medium, gray, threads)
                self._gray[index] = gray
                self._fine[index] = fine
                self._medium[index] = medium
                return
        if self.look is None:
            plane = plane.astype(np.float32)
            if source_type != np.uint16:        # NaN in a float photo becomes a huge code
                np.clip(plane, 0, 65535, out=plane)
        else:
            # Linear values hold little contrast in dark places, so detail there would pass for noise.
            if plane.dtype != np.uint16:
                plane = np.rint(np.clip(plane, 0, 65535)).astype(np.uint16)
            plane = self.look[plane]
        rows, columns = self._covered
        grid, reduce = (self.grid_shape[1], self.grid_shape[0]), self._reduce
        reduced = plane if reduce == 1 else cv2.resize(
            plane[:rows, :columns], (columns // reduce, rows // reduce), interpolation=cv2.INTER_AREA)
        medium, wide = _blur(reduced, 1.5 * self._scale), _blur(reduced, 3.0 * self._scale)
        medium -= wide
        np.multiply(medium, medium, out=medium)
        medium = cv2.resize(medium[:rows // reduce, :columns // reduce], grid, interpolation=cv2.INTER_AREA)
        self._gray[index] = np.rint(cv2.resize(reduced[:rows // reduce, :columns // reduce], grid, interpolation=cv2.INTER_AREA))
        fine = _blur(plane, 1.0)
        np.subtract(plane, fine, out=fine)
        np.multiply(fine, fine, out=fine)
        if self.companions:
            # They cover the plane to the last even working pixel, which can lie past the grid measured here.
            height, width = (side // (2 * reduce) * 2 for side in self.plane_shape)
            if reduced.shape[0] < height or reduced.shape[1] < width:
                reduced = cv2.resize(plane[:height * reduce, :width * reduce], (width, height), interpolation=cv2.INTER_AREA)
                wide = _blur(reduced, 3.0 * self._scale)
            for companion in self.companions:
                companion.measure(index, plane, fine, reduced, wide)
        del plane, reduced, wide
        fine = cv2.resize(fine[:rows, :columns], grid, interpolation=cv2.INTER_AREA)
        self._fine[index] = np.sqrt(_blur(fine, self._sigma(_FINE_WINDOW)))
        self._medium[index] = np.sqrt(_blur(medium, self._sigma(_MEDIUM_WINDOW)))

    def read(self, cl, queue, buffer, index):
        """Copy a finished GPU plane to the host and measure it without holding up the queue."""
        if self._pool is None:
            self.begin()
            self._pool = ThreadPoolExecutor(self._reader_count(), thread_name_prefix='openfocus-background')
        while len(self._pending) >= self._reader_count() + 2:
            self._finish_oldest()
        host = np.empty(self.plane_shape, np.uint16)
        event = cl.enqueue_copy(queue, host, buffer, is_blocking=False)

        def finish():
            if event is not None:
                event.wait()
            self.measure(index, host)

        queue.flush()       # another thread waits for the copy
        self._pending.append((self._pool.submit(finish), event, host))

    def _finish_oldest(self):
        self._pending[0][0].result()
        self._pending.popleft()

    def settle(self, cancel=lambda: None):
        """Wait for planes still being measured and raise the first failure."""
        try:
            while self._pending:
                cancel()
                self._finish_oldest()
        finally:
            self.close()

    def close(self):
        """Stop reading; safe to call at any time."""
        pool, self._pool = self._pool, None
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
        while self._pending:        # the GPU may still write into the planes of cancelled reads
            _future, event, _host = self._pending.popleft()
            if event is not None:
                with suppress(Exception):       # a lost device has already been reported
                    event.wait()

    def _median(self, stack, start, stop, cancel):
        """Lower median over photos, a few grid rows at a time."""
        rows, columns = self.grid_shape
        result = np.empty((rows, columns), np.float32)
        kernel = _native_kernel('of_b_bg_median_sq_f16')
        if kernel is not None and stop > start:
            cancel()
            sl = stack[start:stop]
            if isinstance(sl, np.ndarray) and sl.dtype == np.float16 and sl.flags.c_contiguous:
                kernel(sl.view(np.uint16), result, 0)
                return result
        middle = (stop - start - 1) // 2
        band = max(1, (1 << 22) // max(1, (stop - start) * columns))
        for top in range(0, rows, band):
            cancel()
            values = np.asarray(stack[start:stop, top:top + band], np.float32)
            result[top:top + band] = np.partition(values, middle, axis=0)[middle]
        return np.square(result)

    def _gather(self, start, stop, cancel):
        """Everything that depends on the photos but not on the current picks."""
        key = (start, stop)
        if (found := self._evidence.get(key)) is not None:
            return found
        shape = self.grid_shape
        best = np.full(shape, -1, np.float32)
        winner = np.zeros(shape, np.float32)
        top, top_wide = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
        fine_at, wide_at = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
        for index in range(start, stop):
            cancel()
            medium = np.square(np.asarray(self._medium[index], np.float32))
            fine = np.square(np.asarray(self._fine[index], np.float32)) + np.float32(_FINE_FLOOR)
            wide = _blur(fine, self._sigma(_WIDE_WINDOW))
            better = medium > best
            for target, value in ((best, medium), (fine_at, fine), (wide_at, wide)):
                np.copyto(target, value, where=better)
            winner[better] = index - start
            np.maximum(top, fine, out=top)
            np.maximum(top_wide, wide, out=top_wide)
        cancel()
        typical_fine = self._median(self._fine, start, stop, cancel) + np.float32(_FINE_FLOOR)
        typical_medium = self._median(self._medium, start, stop, cancel)

        # How far the sharpest photo rises above the typical one. Near 1 is only noise.
        contrast = top / typical_fine
        kept = fine_at / top
        soft = np.minimum(_ramp(wide_at / top_wide, .78, .88), _ramp(kept, .5, .75))
        np.maximum(soft, 1 - _ramp(contrast, 1.25, 1.5), out=soft)
        sharp = np.maximum(_ramp(contrast, 2.5, 4.), _ramp(contrast, 1.6, 2.4) * (1 - _ramp(kept, .55, .75)))
        soft *= 1 - sharp
        reach = 2 * max(1, round(self._sigma(_EDGE_MARGIN))) + 1
        near = cv2.dilate(sharp, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (reach, reach)),
                          borderType=cv2.BORDER_REPLICATE)
        region = _ramp(_blur(soft, self._sigma(_REGION_BLEND)), .35, .8)
        region *= 1 - _blur(near, self._sigma(_EDGE_MARGIN / 2))
        region = np.clip(_blur(region, self._sigma(_REGION_BLEND)), 0, 1)

        # Average the winning photo over its surroundings, trusting spots where one photo
        # clearly stands out. Spots without evidence take the pick of a wider area.
        floor = np.float32(_MEDIUM_FLOOR)
        trust = np.clip((best + floor) / (typical_medium + floor) - np.float32(1.1), 0, 1)
        trust *= np.sqrt(best) / np.float32(_LEVEL) * (soft + np.float32(1e-3))
        trust += np.float32(1e-7)
        near_sigma, far_sigma = self._sigma(_PICK_BLEND), self._sigma(_FILL_BLEND)
        near_trust, far_trust = _blur(trust, near_sigma), _blur(trust, far_sigma)
        share = near_trust / (near_trust + np.float32(.1) * far_trust + np.float32(1e-6))
        winner *= trust
        pick = share * (_blur(winner, near_sigma) / near_trust) + (1 - share) * (_blur(winner, far_sigma) / far_trust)
        if len(self._evidence) >= 4:
            self._evidence.pop(next(iter(self._evidence)))
        self._evidence[key] = region, pick, top, contrast, best
        return self._evidence[key]

    def _medium_at(self, picks, start, stop):
        return self._at(self._medium, picks, start, stop)

    def _at(self, grids, picks, start, stop):
        index = np.clip(np.rint(picks), 0, stop - start - 1).astype(np.intp) + start
        rows, columns = np.ogrid[:self.grid_shape[0], :self.grid_shape[1]]
        return np.square(np.asarray(grids[index, rows, columns], np.float32))

    def decide(self, current, start=0, stop=None, cancel=lambda: None):
        """Return ``(weight, pick)`` grids for the picks ``current``, counted from ``start``."""
        from fusion_methods._openfocus_settle import settle
        stop = self.count if stop is None else stop
        region, pick, top, contrast, best = self._gather(start, stop, cancel)
        floor = np.float32(_MEDIUM_FLOOR)
        gain = (self._medium_at(pick, start, stop) + floor) / (self._medium_at(current, start, stop) + floor)
        # A shift of about one photo stays out unless it clearly gains contrast.
        use = np.maximum(_ramp(gain, 1.1, 1.4), _ramp(np.abs(pick - current), 1., 2.)) * _ramp(gain, .9, 1.1)
        target = current + _blur(use, self._sigma(_PICK_BLEND)) * (pick - current)
        weight, sigma = region + np.float32(1e-4), self._sigma(_FINAL_BLEND)
        target = np.clip(_blur(target * weight, sigma) / _blur(weight, sigma), 0, stop - start - 1)
        weight, target = self._fill_islands(current, region, target, top, contrast, start, stop, cancel)
        return settle(self, current, weight, target, best, start, stop, cancel)

    def _fill_islands(self, current, region, target, top, contrast, start, stop, cancel):
        """Level small enclosed areas whose photo won by noise.

        The depth crosses every photo on the way in and out of such an area, and each one
        leaves a closed ring. An area is filled whole or not at all: part of it would only
        move the rings.
        """
        settled = current + region * (target - current)
        area, count, floor = max(4, round(_ISLAND_AREA * settled.size)), stop - start, np.float32(_MEDIUM_FLOOR)
        medium = self._medium_at(settled, start, stop) + floor
        typical = top / contrast
        filled = np.zeros(settled.shape, np.uint8)
        level = settled.copy()
        for flip in (False, True):      # dips, then bumps
            cancel()
            depth = count - 1 - settled if flip else settled
            flat = _close_dips(depth, count, area, cancel)
            inside = flat - depth > .5
            found, labels = cv2.connectedComponents(inside.view(np.uint8), connectivity=8)
            if found < 2:
                continue
            # The search steps by whole photos: end at the lowest point of the actual rim.
            rim, around = np.full(found, np.inf, np.float32), np.pad(labels, 1)
            for row, column in np.ndindex(3, 3):        # a rim cell can lie between two areas and belongs to both
                beside = around[row:row + labels.shape[0], column:column + labels.shape[1]]
                edge = ~inside & (beside > 0)
                np.minimum.at(rim, beside[edge], depth[edge])
            flat = np.where(inside, np.clip(rim[labels], flat, flat + 1), flat).astype(np.float32)
            deepest = np.zeros(found, np.float32)
            np.maximum.at(deepest, labels.ravel(), (flat - depth).ravel())
            flat = count - 1 - flat if flip else flat
            tally = lambda values: np.bincount(labels.ravel(), np.ravel(values), found)  # noqa: B023, E731
            gain = tally(self._medium_at(flat, start, stop) + floor) / tally(medium)
            # Real detail in any photo on the island's side keeps the whole area. Its own depth is
            # no guide to that photo: a cell averages a small sharp spot with its surroundings.
            cells = np.nonzero(inside)
            edge, sharpest = flat[cells], np.zeros(len(cells[0]), np.float32)
            for index in range(count):
                there = index >= edge + .5 if flip else index <= edge - .5
                if there.any():
                    value = np.square(np.asarray(self._fine[start + index][cells], np.float32))
                    np.maximum(sharpest, value, out=sharpest, where=there)
            sharpest += np.float32(_FINE_FLOOR)
            beyond = np.rint(edge).astype(np.intp) + start
            ratio = sharpest / (np.square(np.asarray(self._fine[(beyond, *cells)], np.float32)) + np.float32(_FINE_FLOOR))
            lost = np.zeros(inside.shape, bool)
            lost[cells] = (ratio > _ISLAND_LOSS) | ((ratio > 1.25) & (sharpest > _ISLAND_DETAIL * typical[cells]))
            chosen = (deepest >= _ISLAND_DEPTH) & (gain >= _ISLAND_GAIN) & (tally(lost) == 0)
            chosen[0] = False
            chosen = chosen[labels]
            level[chosen] = flat[chosen]
            filled |= chosen.view(np.uint8)
        if not filled.any():
            return region, target
        # Smooth the whole-photo steps, and join the fill to the blurry cells around it. Cells
        # with detail keep their own depth, so focused parts may touch an island.
        inside, sigma = filled.astype(np.float32), self._sigma(_FINAL_BLEND)
        smooth = _blur(level * inside, sigma) / np.maximum(_blur(inside, sigma), np.float32(1e-6))
        level = np.where(filled > 0, smooth, settled)
        beside = (cv2.dilate(filled, np.ones((5, 5), np.uint8)) > 0) & (filled == 0)
        plain = beside & (contrast < 2)
        inside[plain] = 1
        level[plain] = _blur(level, .7)[plain]
        target = np.where((filled > 0) | beside, level, target).astype(np.float32)
        return np.maximum(region, inside), target

    def adjust(self, depth, start, stop, cancel=lambda: None):
        """Return a preview depth plane, in photos from ``start``, with its background settled."""
        size = depth.shape[1], depth.shape[0]
        current = cv2.resize(depth, self.grid_shape[::-1], interpolation=cv2.INTER_AREA)
        weight, pick = self.decide(current, start, stop, cancel)
        weight, pick = (cv2.resize(grid, size, interpolation=cv2.INTER_LINEAR) for grid in (weight, pick))
        return np.clip(depth + weight * (pick - depth), 0, stop - start - 1).astype(np.float32, copy=False)

    def apply(self, codes, step, cancel=lambda: None):
        """Move out-of-focus depth codes to their background photo; returns the codes."""
        from fusion_methods._openfocus_execution import run_bands
        self.settle(cancel)
        cancel()
        height, width = codes.shape
        covered = [max(1, round(size * full / plane)) for size, full, plane in
                   zip(self._covered, codes.shape, self.plane_shape)]
        current = cv2.resize(np.asarray(codes)[:covered[0], :covered[1]], self.grid_shape[::-1],
                             interpolation=cv2.INTER_AREA).astype(np.float32)
        weight, pick = self.decide(current / np.float32(step), cancel=cancel)
        if not (weight >= _MIN_ALPHA).any():
            return codes
        if not codes.flags.writeable:
            codes = np.array(codes)

        kernel = _native_kernel('of_b_bg_apply_codes_u16')
        if kernel is not None and codes.dtype == np.uint16 and codes.flags.c_contiguous:
            kernel(codes, np.ascontiguousarray(weight, dtype=np.float32),
                   np.ascontiguousarray(pick, dtype=np.float32),
                   self.grid_shape[0], self.grid_shape[1], covered[0], covered[1],
                   float(np.float32(step)), float(np.float32((self.count - 1) * step)),
                   float(_MIN_ALPHA), 0)
            return codes

        def places(length, extent, cells):
            position = np.clip((np.arange(length) + .5) * (cells / extent) - .5, 0, cells - 1)
            first = position.astype(np.intp)
            return first, np.minimum(first + 1, cells - 1), (position - first).astype(np.float32)

        left, right, across = places(width, covered[1], self.grid_shape[1])
        widen = lambda grid: grid[:, left] + across * (grid[:, right] - grid[:, left])  # noqa: E731
        weight, target = widen(weight), widen(pick * np.float32(step))
        above, below, part = places(height, covered[0], self.grid_shape[0])
        part = part[:, None]
        limit = np.float32((self.count - 1) * step)

        def blend(first, last):
            cancel()
            here, a, b = part[first:last], above[first:last], below[first:last]
            alpha = weight[a] + here * (weight[b] - weight[a])
            alpha[alpha < _MIN_ALPHA] = 0
            if not alpha.any():
                return
            wanted = target[a] + here * (target[b] - target[a])
            block = codes[first:last].astype(np.float32)
            wanted -= block
            wanted *= alpha
            block += wanted
            codes[first:last] = np.rint(np.clip(block, 0, limit, out=block), out=block)

        run_bands(height, _BAND, blend, scratch_bytes=_BAND * width * 24)
        return codes
