"""Blend the photos of blurry areas over a wider distance in OpenFocus B.

Method B switches from photo to photo within a few pixels. Where nothing is in
focus the photos differ in brightness and blur, so each switch shows as a line,
a ring or a halo. This module keeps small grids of every photo, finds the blurry
areas where photos far apart in the stack meet, and blends them there over about
``_REACH`` cells. Everywhere else the smooth part of the picture is merged at several
scales (:mod:`_openfocus_scales`). The result is a smooth correction on a coarse grid
that is added to the merged picture, so grain and fine detail stay as they were.

A cell is ``cell`` output pixels wide; the picture's long side has about
``_WORKING_EXTENT`` of them. Photo weights live on blocks of 2x2 cells.
"""
from __future__ import annotations

from threading import BoundedSemaphore, Lock

import cv2
import numpy as np

from core.frame_storage import create_transient_frame, frame_region
from fusion_methods._openfocus_background import (
    _LEVEL, _MIN_FRAMES, _MIN_PLANE_SIDE, _WORKING_EXTENT, _blur, _ramp, run_each, worker_count)
from fusion_methods._openfocus_scales import ScaleMerge, filled, spread

_REACH = 4.0                # blend width, in blocks
_DETAIL = (10.5, 25.0)      # fine contrast over the noise that starts and completes protection
_MEDIUM = (1.2, 2.4)        # medium contrast, in 8-bit levels, that does the same
_APART = (0.8, 1.6)         # spread of the photos that meet, in photos
_LIGHT = 8.0                # brightness difference, in 8-bit levels, that halves a photo's weight
_NOISE_FLOOR = 0.04         # least noise energy, in squared 8-bit levels
_MIN_WEIGHT = 0.004
_COMPLETE = 0.98            # share from which the grain comes from one photo
_SHARE = 32768              # whole-number unit of a photo's weight
_TILE = 64                  # cells worked on at once
_STRIP = 32                 # cell rows averaged at once
_GROUP = 8                  # photos that one thread looks at together
_THREADS = 4                # for many short array steps: more only wait for the interpreter and for memory


def depth_and_plan(photos, files, parameters, should_cancel, **options):
    """Depth codes for a merge in tiles, and the plan to blend its blurry areas or ``None``."""
    from fusion_methods.openfocus_ab import _check_cancel
    from fusion_methods.openfocus_depth import depth_map, openfocus_b_use_half_depth
    half, grids = openfocus_b_use_half_depth(*photos[0].shape[:2]), []
    depth = depth_map(photos, None, 2 * parameters.get('radius', 8) + 1, parameters.get('smoothing', 4.) * .24 * (5.0 / 1.2),
                      should_cancel, half_resolution=half, preserve_detail=half, feather=parameters.get('feather', 3),
                      return_codes=True, _background=True, _files=files, _blend=grids, **options)
    if not grids or grids[0] is None:
        return depth, None
    return depth, grids[0].plan(depth, 65535 // (len(photos) - 1), lambda: _check_cancel(should_cancel))


def sums_bytes(cells, channels=3):
    """Bytes of the sums that a merge keeps for ``cells`` cells. They can go to scratch storage."""
    return cells * (38 * channels + 16)


def photo_bytes(cells, channels=3):
    """RAM to add one photo that is read at ``cells`` cells, or to work out the correction of as many at the end."""
    return cells * (22 * channels + 16) + 4 * 1024 * 1024


def least_bytes(shape, count=_MIN_FRAMES):
    """RAM that blending ``count`` color photos of this ``shape`` cannot do without; everything else can go to scratch storage."""
    blend = WideBlend.for_stack(count, (shape[0] // 2, shape[1] // 2))
    return 0 if blend is None else photo_bytes(blend.cells)


class WideBlend:
    """Grids of one stack, measured from its half-size gray planes. ``threads`` is the most a step may use."""

    def __init__(self, count, plane_shape, threads=None):
        self.count, self.plane_shape = int(count), (int(plane_shape[0]), int(plane_shape[1]))
        self._reduce = max(1, round(max(self.plane_shape) / _WORKING_EXTENT))
        size = 2 * self._reduce
        self.grid_shape = self.plane_shape[0] // size, self.plane_shape[1] // size
        self.cell, self.threads = 2 * self._reduce, threads
        self._gray = self._fine = self._medium = None

    @classmethod
    def for_stack(cls, count, plane_shape, threads=None):
        """Return a blend, or ``None`` when the stack is too small to judge."""
        return None if count < _MIN_FRAMES or min(plane_shape[:2]) < _MIN_PLANE_SIDE else cls(count, plane_shape, threads)

    @property
    def cells(self):
        """Cells of the plan that :meth:`plan` returns."""
        return 4 * self.grid_shape[0] * self.grid_shape[1]

    @property
    def nbytes(self):
        return 6 * self.count * self.grid_shape[0] * self.grid_shape[1]

    def _each(self, function, needed=0):
        """Results of ``function`` for the first photo of every group, in order; each call needs ``needed`` bytes."""
        return run_each(function, range(0, self.count, _GROUP), worker_count(self.threads, _THREADS, needed))

    def begin(self):
        if self._gray is None:
            shape = (self.count, *self.grid_shape)
            self._gray, self._fine, self._medium = (create_transient_frame(shape, kind)
                                                    for kind in (np.uint16, np.float16, np.float16))

    def measure(self, index, plane, fine, reduced, wide):
        """Store one photo: its gray plane, fine energy, reduced plane and that plane blurred by 3."""
        rows, columns = (2 * self._reduce * side for side in self.grid_shape)
        grid = self.grid_shape[::-1]
        self._gray[index] = np.rint(cv2.resize(plane[:rows, :columns], grid, interpolation=cv2.INTER_AREA))
        energy = cv2.resize(fine[:rows, :columns], grid, interpolation=cv2.INTER_AREA)
        self._fine[index] = np.sqrt(_blur(energy, 1.0 / self._reduce)) / np.float32(_LEVEL)
        medium = _blur(reduced, .75) - wide
        np.multiply(medium, medium, out=medium)
        medium = cv2.resize(medium[:rows // self._reduce, :columns // self._reduce], grid, interpolation=cv2.INTER_AREA)
        self._medium[index] = np.sqrt(_blur(medium, 1.5)) / np.float32(_LEVEL)

    def plan(self, codes, step, cancel=lambda: None):
        """Return the :class:`BlendPlan` for finished depth codes, or ``None`` when the picture has no blurry areas to blend."""
        depth, low, high = self._depth_grids(codes, step)
        keep = self._protected(depth, low, high, cancel)
        if keep.min() > 1 - _MIN_WEIGHT:
            return None
        lend = np.maximum(1 - keep, np.float32(1e-3))
        light = _LightLimit(lend, self._shown(codes, step))
        weights, total = {}, np.full(self.grid_shape, 1e-9, np.float32)
        strongest, top = np.zeros(self.grid_shape, np.float32), np.zeros(self.grid_shape, np.uint16)
        moment, second = np.zeros(self.grid_shape, np.float32), np.zeros(self.grid_shape, np.float32)
        for index in range(max(0, int(depth.min())), min(self.count, int(np.ceil(depth.max())) + 1)):
            cancel()
            share = 1 - np.abs(depth - np.float32(index))
            if share.max() <= 0:
                continue
            weight = _blur(np.maximum(share, 0, out=share) * lend, _REACH)
            weight *= light.share(np.asarray(self._gray[index], np.float32) / np.float32(_LEVEL))
            weights[index] = create_transient_frame(self.grid_shape, np.float32)
            weights[index][:] = weight
            top[weight > strongest] = index
            np.maximum(strongest, weight, out=strongest)
            total += weight
            moment += index * weight
            second += np.float32(index * index) * weight
        moment /= total
        spread = np.sqrt(np.maximum(second / total - moment * moment, 0))
        gate = _ramp(spread, *_APART)
        alpha = (1 - keep) * _blur(gate * gate * (3 - 2 * gate), 1.)
        alpha[alpha < _MIN_WEIGHT] = 0
        return BlendPlan(self, codes, step, weights, total, alpha, top) if alpha.any() else None

    def _depth_grids(self, codes, step):
        """Mean, lowest and highest photo around each block."""
        codes, size = np.asarray(codes), 2 * self.cell
        rows, columns = (side * size for side in self.grid_shape)
        mean = cv2.resize(codes[:rows, :columns], self.grid_shape[::-1], interpolation=cv2.INTER_AREA)
        window = np.ones((size + 1, size + 1), np.uint8)
        middles = [np.arange(side) * size + size // 2 for side in self.grid_shape]
        # The last blocks also stand for the few pixels left over at the edge of the picture.
        ends = [middle.copy() for middle in middles]
        for end, side, whole in zip(ends, codes.shape, (rows, columns)):
            end[-1] += side - whole

        def extreme(change, pick):
            grid = change(codes, window)
            return pick.reduce([grid[np.ix_(down, across)] for down in (middles[0], ends[0]) for across in (middles[1], ends[1])])

        low, high = extreme(cv2.erode, np.minimum), extreme(cv2.dilate, np.maximum)
        return tuple(grid.astype(np.float32) / np.float32(step) for grid in (mean, low, high))

    def _shown(self, codes, step):
        """Brightness of the merged picture per block, in 8-bit levels."""
        size, half = 2 * self.cell, self.cell // 2
        total = np.zeros(self.grid_shape, np.float32)
        rows, columns = np.ogrid[:self.grid_shape[0], :self.grid_shape[1]]
        for down in (half, half + self.cell):
            for across in (half, half + self.cell):
                here = np.asarray(codes[down::size, across::size])[:self.grid_shape[0], :self.grid_shape[1]] / np.float32(step)
                first = np.minimum(here.astype(np.intp), self.count - 1)
                part = here - first
                total += (1 - part) * self._gray[first, rows, columns] + part * self._gray[np.minimum(first + 1, self.count - 1), rows, columns]
        return total.astype(np.float32) / np.float32(4 * _LEVEL)

    def _noise(self):
        """Noise energy by brightness: the quietest readings of all photos in each step."""
        kinds = 1 << 15                     # a positive half-precision number, read as a whole number, keeps its order

        def count(first):
            seen = np.zeros(32 * kinds, np.int64)
            for index in range(first, min(first + _GROUP, self.count)):
                place = np.asarray(self._gray[index] >> 11, np.int32) * kinds
                place |= np.asarray(self._fine[index]).view(np.uint16) & (kinds - 1)
                seen += np.bincount(place.ravel(), minlength=len(seen))
            return seen

        level = np.full(32, np.nan, np.float32)
        for index, seen in enumerate(sum(self._each(count, 3 * 8 * 32 * kinds)).reshape(32, kinds)):
            below = np.cumsum(seen)
            if below[-1] > 500:
                place = .15 * (below[-1] - 1)
                pair = np.searchsorted(below, (int(place), int(place) + 1), side='right').astype(np.uint16).view(np.float16)
                level[index] = np.interp(place % 1, (0, 1), pair) ** 2
        known = np.flatnonzero(~np.isnan(level))
        if not len(known):
            return np.full(32, _NOISE_FLOOR, np.float32)
        return np.maximum(np.interp(np.arange(32), known, level[known]), _NOISE_FLOOR).astype(np.float32)

    def _protected(self, depth, low, high, cancel):
        """0 where a block may be blended, 1 where it shows detail."""
        noise = self._noise()

        def sharpest(first):
            shown = np.zeros(self.grid_shape, np.float32)
            for index in range(first, min(first + _GROUP, self.count)):
                used = (index >= low - 1) & (index <= high + 1)
                if used.any():
                    fine = np.square(np.asarray(self._fine[index], np.float32)) / noise[np.minimum(self._gray[index] >> 11, 31)]
                    np.maximum(shown, fine, out=shown, where=used)
            return shown

        shown = np.zeros(self.grid_shape, np.float32)
        for group in self._each(sharpest):
            cancel()
            np.maximum(shown, group, out=shown)
        detail = cv2.dilate(_ramp(shown, *_DETAIL), np.ones((3, 3), np.uint8))
        keep = np.clip(np.float32(1.6) * _blur(detail, 1.), 0, 1)
        nearest = np.clip(np.rint(depth), 0, self.count - 1).astype(np.intp)
        rows, columns = np.ogrid[:self.grid_shape[0], :self.grid_shape[1]]
        medium = _ramp(cv2.medianBlur(np.asarray(self._medium[nearest, rows, columns], np.float32), 5), *_MEDIUM)
        return np.maximum(keep, _blur(medium * medium * (3 - 2 * medium), 1.))


class _LightLimit:
    """Weights photos by how close their brightness is to what the picture shows there."""

    def __init__(self, lend, shown):
        self._lend, self._scale = lend, np.maximum(_blur(lend, 2.), np.float32(1e-4))
        self._shown = self._around(shown)

    def _around(self, gray):
        return _blur(gray * self._lend, 2.) / self._scale

    def share(self, gray):
        away = (self._around(gray) - self._shown) / np.float32(_LIGHT)
        away *= away
        return 1 / (1 + away * away)


class BlendPlan:
    """Photo weights of one merge and the correction they add up to.

    ``codes`` is the depth to merge with: where blending is complete it names the
    strongest photo alone, so the grain comes from one photo. While the photos pass
    by, :meth:`add` collects their weighted smooth parts and the smooth part that the
    merge itself shows; :meth:`apply` swaps the second for the first, which outside the
    blended areas is the merge at several scales. Sums are whole
    numbers, so neither the order of the photos nor the backend changes the result.
    """

    def __init__(self, grids, codes, step, weights, total, alpha, top):
        self.cell, self.count, self.step, self.threads = grids.cell, grids.count, int(step), grids.threads
        self.grid_shape = 2 * alpha.shape[0], 2 * alpha.shape[1]
        self.shape = codes.shape
        self._alpha = cv2.resize(alpha, self.grid_shape[::-1], interpolation=cv2.INTER_LINEAR)
        self._tiles = np.ones([-(-side // _TILE) for side in self.grid_shape], bool)
        self._scales = ScaleMerge(self.grid_shape, self.cell, np.asarray(codes), step)
        near = cv2.dilate((alpha > 0).view(np.uint8), np.ones((3, 3), np.uint8)) > 0
        self.codes = self._settled(codes, top)
        shown, merged = (grids._depth_grids(kind, step)[1:] for kind in (self.codes, self._scales.codes))
        self._parts, self._areas = {}, {}
        for index in range(self.count):
            used, own = ((index > low - 1) & (index < high + 1) for low, high in (shown, merged))
            weight = weights.pop(index, None)
            if weight is not None:
                weight /= total
                weight[~near | (weight < _MIN_WEIGHT)] = 0
            runs = self._part(used, weight)
            if runs or own.any():
                self._parts[index], self._areas[index] = self._stored(runs), self._area(own, runs)
        self._turns = BoundedSemaphore(_THREADS)
        self._lock, self._tile_locks = Lock(), {tile: Lock() for tile in np.ndindex(self._tiles.shape)}
        self._sum = self._weight = self._shown = self._started = None

    def _area(self, own, runs):
        """Areas where a photo takes part in the merge at several scales, the cells that needs, and all cells to read it at."""
        areas = self._scales.areas(own)
        around = self._scales.around(areas) if areas else None
        box = around or [slice(size, 0) for size in self.grid_shape]
        for run, _, _ in runs:
            box = [slice(min(side.start, max(0, part.start - 1)), max(side.stop, min(size, part.stop + 1)))
                   for side, part, size in zip(box, run, self.grid_shape)]
        return areas, around, tuple(box)

    def _part(self, used, weight):
        """What one photo gives: areas in runs of tiles to read, with their weights and the tiles it shows in."""
        shown = self._any_in_tiles(used, _TILE // 2) & self._tiles
        needed = shown
        if weight is not None:
            needed = shown | self._any_in_tiles(cv2.dilate((weight > 0).view(np.uint8), np.ones((3, 3), np.uint8)), _TILE // 2)
        runs = []
        for row in np.flatnonzero(needed.any(axis=1)):
            edges = np.flatnonzero(np.diff(needed[row].astype(np.int8), prepend=0, append=0))
            for first, last in edges.reshape(-1, 2):
                run = tuple(slice(int(start) * _TILE, min(int(stop) * _TILE, size))
                            for start, stop, size in zip((row, first), (row + 1, last), self.grid_shape))
                read = np.repeat(np.repeat(used[tuple(slice(side.start // 2, side.stop // 2) for side in run)], 2, axis=0), 2, axis=1)
                shares = None if weight is None else self._shares(weight, run)
                if shares is not None:
                    read |= shares > 0
                hits = [np.flatnonzero(read.any(axis=axis)) for axis in (1, 0)]
                if not len(hits[0]):
                    continue
                # Only the part of the run that the photo is needed for.
                inner = tuple(slice(int(hit[0]), int(hit[-1]) + 1) for hit in hits)
                run = tuple(slice(side.start + part.start, side.start + part.stop) for side, part in zip(run, inner))
                shares = shares[inner].copy() if shares is not None and shares[inner].any() else None
                runs.append((run, shares, [(row, column) for column in range(first, last) if shown[row, column]]))
        return runs

    @staticmethod
    def _shares(weight, run):
        """A photo's weight at the cells of ``run`` in whole numbers, from its weight on blocks."""
        blocks = tuple(slice(max(0, side.start // 2 - 1), min(size, side.stop // 2 + 1)) for side, size in zip(run, weight.shape))
        near = weight[blocks]
        if not near.any():
            return None
        cells = cv2.resize(near, (2 * near.shape[1], 2 * near.shape[0]), interpolation=cv2.INTER_LINEAR)
        cells = cells[tuple(slice(side.start - 2 * block.start, side.stop - 2 * block.start) for side, block in zip(run, blocks))]
        return np.rint(cells * np.float32(_SHARE)).astype(np.uint16)

    @staticmethod
    def _stored(runs):
        """The same runs with a photo's weights in one piece, which goes to scratch storage when the shared RAM is used up."""
        sizes = [0 if shares is None else shares.size for _, shares, _ in runs]
        if not any(sizes):
            return runs
        room = np.asarray(create_transient_frame((sum(sizes),), np.uint16))
        pieces = np.split(room, np.cumsum(sizes)[:-1])
        for piece, (_, shares, _) in zip(pieces, runs):
            if shares is not None:
                piece[:] = shares.ravel()
        return [(run, None if shares is None else piece.reshape(shares.shape), tiles)
                for piece, (run, shares, tiles) in zip(pieces, runs)]

    def _any_in_tiles(self, cells, tile=_TILE):
        rows, columns = (np.arange(0, side, tile) for side in cells.shape)
        return np.logical_or.reduceat(np.logical_or.reduceat(cells > 0, rows, axis=0), columns, axis=1)

    def _tile(self, row, column):
        """Output pixels of a tile. The last ones reach to the edge of the picture."""
        size = _TILE * self.cell
        last = self._tiles.shape[0] - 1, self._tiles.shape[1] - 1
        return (slice(row * size, self.shape[0] if row == last[0] else (row + 1) * size),
                slice(column * size, self.shape[1] if column == last[1] else (column + 1) * size))

    def _enlarge(self, grid, area, origin=(0, 0), out=None):
        """Values of a cell grid at the output pixels of ``area``."""
        size, middle = self.cell, self.cell / 2 - .5
        rows, columns = area
        place = np.float32([[size, 0, middle + origin[1] * size - columns.start],
                            [0, size, middle + origin[0] * size - rows.start]])
        return cv2.warpAffine(grid, place, (columns.stop - columns.start, rows.stop - rows.start), dst=out,
                              flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def _settled(self, codes, top):
        given, codes = codes, create_transient_frame(codes.shape, codes.dtype)
        codes[...] = given
        top = np.repeat(np.repeat(top, 2, axis=0), 2, axis=1).astype(codes.dtype) * codes.dtype.type(self.step)

        def settle(tile):
            area = self._tile(*tile)
            full = self._enlarge(self._alpha, area) >= _COMPLETE
            if full.any():
                rows, columns = (np.minimum(np.arange(side.start, side.stop) // self.cell, size - 1)
                                 for side, size in zip(area, self.grid_shape))
                block = codes[area]
                block[full] = top[rows[:, None], columns][full]

        list(run_each(settle, np.argwhere(self._tiles), worker_count(self.threads)))
        return codes

    def admit(self, room, channels, ahead=lambda _used: 1):
        """Fit the blend into ``room`` bytes of RAM and return how many photos to read ahead.

        ``ahead(used)`` tells how many that can be when the blend uses ``used`` bytes. When RAM is short, fewer
        photos are added at once, and the sums go to scratch storage. Call it before the first photo is added.
        """
        channels = int(np.prod(channels, dtype=int))
        sums = sums_bytes(self.grid_shape[0] * self.grid_shape[1], channels)
        # The smooth part that the merge shows takes RAM as well, unless it is in scratch storage already.
        held = sums + 2 * self.shape[0] * self.shape[1] * channels
        photo = max((photo_bytes((rows.stop - rows.start) * (columns.stop - columns.start), channels)
                     for _, _, (rows, columns) in self._areas.values()), default=0)
        self._scales.spill = held + photo > room
        if self._scales.spill:
            held = max(0, room - photo)
        turns = max(1, min(_THREADS, ahead(held + photo)))
        while turns > 1 and ahead(held + turns * photo) < turns:
            turns -= 1
        self._turns = BoundedSemaphore(turns)
        return ahead(held + turns * photo)

    def widen(self, active, spans=None, tiles=None, tile=1):
        """Add what the plan reads to the photos, row spans and tiles the merge reads."""
        for index, (_, _, box) in self._areas.items():
            active[index] = True
            # One cell more, because a photo that is still to be aligned is read between its cells.
            rows, columns = (slice(max(0, (side.start - 1) * self.cell), min(size, (side.stop + 1) * self.cell))
                             for side, size in zip(box, self.shape))
            if spans is not None and index:
                known = spans[index]
                spans[index] = min(known[0], rows.start), max(known[1], rows.stop)
            if tiles is not None:
                tiles[rows.start // tile:(rows.stop + tile - 1) // tile,
                      columns.start // tile:(columns.stop + tile - 1) // tile, index] = True

    def finish(self, output, photo, should_cancel=None):
        """Correct a picture merged in tiles; ``photo(index)`` gives a photo with its exposure matched."""
        from core.multi_focus_fusion import memory_budget_bytes
        from fusion_methods.openfocus_ab import _check_cancel
        from fusion_methods.openfocus_bc import _source_codes
        # The other half is for reading the photos.
        self.admit(memory_budget_bytes() // 2, output.shape[2:])
        for index in self._parts:
            pixels, scale = _source_codes(photo(index), None, should_cancel)
            with frame_region(pixels) as view:
                # A merged gray picture has no color axis, even where the photos have one.
                self.add(index, view[..., 0] if view.ndim > output.ndim else view[..., :3] if view.ndim == 3 else view, scale)
                del view
        return self.apply(output, 256 if output.dtype == np.uint8 else 257, lambda: _check_cancel(should_cancel))

    def reset(self, use_gpu=False):
        """Forget the photos seen so far; a merge that starts over adds them again.

        With ``use_gpu`` the GPU does part of the work. Then :meth:`add` and :meth:`collect`
        raise ``GpuError`` when it fails, and the merge has to start over without it.
        """
        self._sum = self._weight = self._shown = self._started = None
        self._scales.reset(use_gpu)

    def collect(self):
        """Finish the work of the GPU, once all photos are added."""
        self._scales.collect()

    def close(self):
        """Stop the GPU when a merge ends early; nothing is left to stop after :meth:`collect`."""
        self._scales.close()

    def add(self, index, pixels, scale, first_row=0, warp=None):
        """Collect one photo. ``pixels`` start at row ``first_row``; with ``warp`` set they are not aligned yet.

        ``scale`` turns pixel values into 16-bit codes. Safe to call from several threads.
        """
        with self._turns:
            self._add(index, pixels, scale, first_row, cell_means if warp is None else warp)

    def _add(self, index, pixels, scale, first_row, read):
        if index not in self._areas:
            return
        room, (own, around, whole_box) = None, self._areas[index]
        cells = read(pixels, scale, self.cell, whole_box, first_row)
        # Two halves of full white may both round up.
        np.minimum(cells, 65534, out=cells)
        channels = cells.shape[2:]
        self._prepare(channels)
        if own:
            self._scales.add(index, cells[tuple(slice(side.start - outer.start, side.stop - outer.start)
                                                for side, outer in zip(around, whole_box))], own, around)
        for run, shares, tiles in self._parts[index]:
            box = tuple(slice(max(0, side.start - 1), min(size, side.stop + 1)) for side, size in zip(run, self.grid_shape))
            smooth = cells[tuple(slice(side.start - outer.start, side.stop - outer.start) for side, outer in zip(box, whole_box))]
            if shares is not None:
                inside = tuple(slice(side.start - outer.start, side.stop - outer.start) for side, outer in zip(run, box))
                weighted = smooth[inside].astype(np.uint32)     # 65534 times a full weight fits
                weighted *= spread(shares, channels)
                with self._tile_locks[run[0].start // _TILE, 0]:
                    self._sum[run] += weighted
                    self._weight[run] += shares
            smooth = smooth.astype(np.float32) if tiles else None
            # The last cells reach to the edge of the picture.
            reach = [(side.start * self.cell, whole if side.stop == size else side.stop * self.cell)
                     for side, size, whole in zip(run, self.grid_shape, self.shape)]
            for tile in tiles:
                area = tuple(slice(max(side.start, first), min(side.stop, last))
                             for side, (first, last) in zip(self._tile(*tile), reach))
                if any(side.stop <= side.start for side in area):
                    continue
                height, width = (side.stop - side.start for side in area)
                if room is None or room[0].shape[0] < height or room[0].shape[1] < width:
                    # Fresh memory for every tile would make the threads wait for each other.
                    room = np.empty((height, width), np.uint16), np.empty((height, width, *channels), np.float32)
                away, seen = (space[:height, :width] for space in room)
                cv2.absdiff(self.codes[area], float(index * self.step), dst=away)
                # Work on the part of the tile that shows this photo.
                hits = away < self.step
                rows, columns = np.flatnonzero(hits.any(axis=1)), np.flatnonzero(hits.any(axis=0))
                if not len(rows):
                    continue
                inner = slice(rows[0], rows[-1] + 1), slice(columns[0], columns[-1] + 1)
                area = tuple(slice(side.start + int(hit.start), side.start + int(hit.stop)) for side, hit in zip(area, inner))
                part, seen = away[inner].astype(np.float32), seen[inner]
                part /= np.float32(-self.step)
                part += 1
                np.maximum(part, 0, out=part)
                self._enlarge(smooth, area, (box[0].start, box[1].start), seen)
                seen *= spread(part, channels)
                seen = np.rint(seen, out=seen).astype(np.uint16)
                with self._tile_locks[tile]:
                    if not self._started[tile]:
                        self._shown[self._tile(*tile)] = 0
                        self._started[tile] = True
                    self._shown[area] += seen

    def _prepare(self, channels):
        with self._lock:
            if self._sum is None:
                self._sum = filled((*self.grid_shape, *channels), np.int64, 0, self._scales.spill)
                self._weight = filled(self.grid_shape, np.int64, 0, self._scales.spill)
                self._shown = create_transient_frame((*self.shape, *channels), np.uint16)
                self._started = np.zeros(self._tiles.shape, bool)

    def apply(self, output, level, cancel=lambda: None):
        """Add the correction to the merged picture; ``level`` is the code of one output unit."""
        if self._sum is None:
            return output
        extra = (1,) * (self._sum.ndim - 2)
        smooth, known = self._scales.result(), self._weight > 0
        if known.any():
            blended = (self._sum / np.maximum(self._weight, 1).reshape(*self.grid_shape, *extra)).astype(np.float32)
            blended -= smooth
            blended *= np.where(known, self._alpha, np.float32(0)).reshape(*self.grid_shape, *extra)
            smooth += blended

        def correct(tile):
            cancel()
            if not self._started[tuple(tile)]:
                return
            area = self._tile(*tile)
            shift = self._enlarge(smooth, area).reshape(self._shown[area].shape)
            shift -= self._shown[area]
            shift /= np.float32(level)
            shift += output[area]
            if output.dtype == np.uint8:
                np.rint(shift, out=shift)
            output[area] = np.clip(shift, 0, 255, out=shift)

        list(run_each(correct, np.argwhere(self._tiles), worker_count(self.threads)))
        self.reset()
        return output


def _outside(inverse, rows, columns, size, shape):
    """Where the centres of ``size``-pixel cells come from beyond a photo of this shape, which leaves them black."""
    across = np.arange(columns.start, columns.stop) * size + (size - 1) / 2
    down = (np.arange(rows.start, rows.stop) * size + (size - 1) / 2)[:, None]
    x, y, z = (line[0] * across + line[1] * down + line[2] for line in inverse)
    return (x < -.5 * z) | (y < -.5 * z) | (x > (shape[1] - .5) * z) | (y > (shape[0] - .5) * z)


def raw_cells(ingest, index, raw_shape):
    """Reader of :func:`cell_means` for raw pixels that the GPU aligns itself.

    ``raw_shape`` is the whole photo's; its ``first_row`` is the raw row that the pixels
    start at when only a band was decoded.
    """
    matrix, gain = ingest.matrix(index), ingest.gain(index)

    def read(pixels, scale, cell, box, first_row=0):
        # Halfway down first, then the warp, then the rest: accurate and cheap.
        size = max(1, cell // 2)
        rest = cell // size
        rows, columns = (slice(side.start * rest, side.stop * rest) for side in box)
        inverse = np.eye(3) if matrix is None else np.asarray(matrix, np.float64)
        corners = np.array([[x * size, y * size, 1.] for y in (rows.start, rows.stop) for x in (columns.start, columns.stop)]).T
        x, y, z = inverse @ corners
        margin = 4 * size
        left, top = (max(0, int(np.floor((v / z).min() - margin)) // size * size) for v in (x, y))
        right, bottom = (int(np.ceil((v / z).max() + margin)) for v in (x, y))
        top = max(top, -(-first_row // size) * size)
        block = np.asarray(pixels)[top - first_row:max(top + size, bottom) - first_row, left:max(left + size, right)]
        height, width = block.shape[0] // size, block.shape[1] // size
        if height < 1 or width < 1:
            return np.zeros((box[0].stop - box[0].start, box[1].stop - box[1].start, *block.shape[2:]), np.uint16)
        white, largest = None, np.iinfo(block.dtype).max
        if gain is not None and np.max(gain) > 1 and float(block.max()) * np.max(gain) > largest:
            # The gain takes some highlights beyond white, where each pixel ends for itself.
            white = scale * largest / np.maximum(np.asarray(gain, np.float64), 1)
            if block.shape[2:] == (4,):
                white = np.append(np.broadcast_to(white, 3), scale * largest)
        small = cell_means(block, scale, size, (slice(0, height), slice(0, width)), white=white)
        to_full = lambda x0, y0: np.array([[size, 0, x0 + (size - 1) / 2], [0, size, y0 + (size - 1) / 2], [0, 0, 1.]])  # noqa: E731
        place = np.linalg.inv(to_full(left, top)) @ inverse @ to_full(columns.start * size, rows.start * size)
        moved = cv2.warpPerspective(small, place, (columns.stop - columns.start, rows.stop - rows.start),
                                    flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        del small
        moved = moved.reshape(*moved.shape[:2], *block.shape[2:])
        if not ingest.border_replicate and ((x / z).min() < 0 or (y / z).min() < 0 or (x / z).max() > raw_shape[1]
                                            or (y / z).max() > raw_shape[0]):
            for first in range(0, len(moved), _STRIP):      # in double precision, which takes much memory
                strip = slice(rows.start + first, min(rows.start + first + _STRIP, rows.stop))
                moved[first:first + _STRIP][_outside(inverse, strip, columns, size, raw_shape)] = 0
        if gain is not None and np.any(np.asarray(gain) != 1):
            limit = scale * np.iinfo(np.asarray(pixels).dtype).max
            factor = np.asarray(gain, np.float32)
            if moved.shape[2:] == (4,):                 # transparency has no brightness
                factor = np.append(np.broadcast_to(factor, 3), np.float32(1))
            moved = moved * factor
            moved = np.rint(np.clip(moved, 0, limit, out=moved), out=moved).astype(np.uint16)
        return cell_means(moved, 1, rest, (slice(0, moved.shape[0] // rest), slice(0, moved.shape[1] // rest)))

    return read


def cell_means(pixels, scale, cell, box, first_row=0, white=None):
    """Mean 16-bit code of the cells in ``box``, for pixels that start at row ``first_row`` and end at ``white``."""
    rows, columns = box
    pixels = np.asarray(pixels)
    height, width = rows.stop - rows.start, columns.stop - columns.start
    result = np.empty((height, width, *pixels.shape[2:]), np.uint16)
    # Whole numbers give the same means and are faster to average.
    whole = pixels.dtype.kind == 'u' and scale == int(scale) and scale * np.iinfo(pixels.dtype).max <= 65535
    room = np.empty((min(_STRIP, height) * cell, width * cell, *pixels.shape[2:]), np.uint16 if whole else np.float32)
    for first in range(0, height, _STRIP):
        last = min(first + _STRIP, height)
        block = pixels[(rows.start + first) * cell - first_row:(rows.start + last) * cell - first_row,
                       columns.start * cell:columns.stop * cell]
        block = np.multiply(block, room.dtype.type(scale), out=room[:len(block)], casting='unsafe')
        if white is not None:
            np.minimum(block, np.rint(white).astype(room.dtype), out=block)
        mean = cv2.resize(block, (width, last - first), interpolation=cv2.INTER_AREA)
        result[first:last] = (mean if whole else np.rint(mean, out=mean)).reshape(result[first:last].shape)
    return result
