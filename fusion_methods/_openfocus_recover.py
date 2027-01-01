"""Bring back background detail beside near objects in OpenFocus B.

In the photos that are focused on the background, a near object is a wide blur that
covers the background beside it. Method B shows the near photo there, so the object
gets a band around it where the background is only blurry. That blur is smooth, though:
the far photos still show the background's fine detail through it, only weaker.

This step keeps the color and brightness of the merged picture. In that band it adds the
fine detail of the far photos, strengthened by how much the blur hides of it. Detail
counts only when neighboring photos show it too, and a photo is left out where the near
object's own outline crosses the band. A strong piece that stands alone is dropped,
because it looks like a stray mark.

It needs the photos a second time, a few at once: first the near ones, which tell what
covers the band, and then the far ones. Wide blurs work on a grid of cells and the
weights on half-size pictures, so the cost follows the area of the bands.
"""
from __future__ import annotations

from contextlib import nullcontext
from itertools import product
from math import prod

import cv2
import numpy as np

from core.frame_storage import create_transient_frame, frame_region
from fusion_methods._openfocus_execution import _current, native_execution_scope
from fusion_methods._openfocus_recover_photos import AtOnce, admit
from utils.logging_setup import get_logger

logger = get_logger(__name__)

_WORKING_EXTENT = 1296      # cells along the long side of the grid that a picture is judged on
_MIN_SIDE = 96              # smaller half-size pictures hold too few pixels for these areas
_MIN_FRAMES = 3

# Lengths in cells; a cell is about 1/1300 of the picture's long side.
_REACH = 17                 # how far from a near object the photo may jump
_JUMP = (8.0, 0.2, 1.8)     # jump in photos that counts, the same as a share of the stack, and where it counts fully
_AROUND = 6.25              # over which the colors of object and background are averaged
_BACKDROP = 3.0             # the same for the background right beside the object
_COVER = 2.5                # blur at which the cover of a photo is judged
_COARSE = 2.75              # structure coarser than this is not detail
_EVEN = 4.0                 # length along a rim over which the added detail has to change
_ALONE = 6.25               # area in which a piece counts as standing alone
# Lengths in pixels of the picture.
_FINE = (0.7, 1.5)          # blurs whose difference is fine detail
_LOCAL, _WIDER = 4.0, 8.0   # areas over which the strength and the agreement of detail are judged
_OUTLINE = 4.0              # blur at which a photo's outlines are judged
_PATCH = 5.0                # area whose mean the added detail must not change
_BAND, _BANDS = 1.5, 24     # width and number of the bands along a rim
# Limits.
_APART = (25., 60.)         # color difference of object and background, in 8-bit levels, that is enough to tell them apart
_SUBJECT = (.12, .45)       # share of the object's color from which a place starts to belong to it, and fully does
_GAIN = 3.0                 # most that hidden detail is strengthened
_OPEN = (.12, .35)          # share of the background that has to show through a photo
_NOISE = 0.5                # fine detail in 8-bit levels that may be noise
_AGREE = (.22, .42)         # share of the detail that both neighboring photos have to show as well
_STEEP = (.035, .06)        # change of the object's color per pixel that is its own outline
_CLEAR = (4., 7.)           # the same in 8-bit levels
_SAME = (.8, .93)           # how much of a change has to follow the object's color to be its outline
_STRONGER = (1., 1.6)       # detail over what the picture has there already
_ALONG = (.45, .7)          # share of the detail that has to be left without what is constant along the rim
_LONE = (54., 64.)          # strength in 8-bit levels from which a piece that stands alone is dropped
_FILLED = (.25, .4)         # share of the surroundings that has to be filled for a piece not to stand alone
_PEAK = 4                   # how strongly the photo with the clearest detail wins

_TILE = 512
_BLOCK = 128                # the same where the near photos are put together; few of them reach into one block
_PAD = 40                   # pixels around a tile that its weights depend on
_RIM_PAD = 104              # the same for the steps along a rim
_STRIP = 64                 # rows of cells that are worked out together
_UNIT = 32                  # whole-number unit of the correction


def _blur(image, sigma):
    return cv2.GaussianBlur(image, (0, 0), sigma, borderType=cv2.BORDER_REFLECT_101)


def _ramp(value, limits):
    share = np.clip((value - np.float32(limits[0])) / np.float32(limits[1] - limits[0]), 0, 1)
    return share * share * (3 - 2 * share)


def _halved(picture):
    return cv2.resize(picture, (picture.shape[1] // 2, picture.shape[0] // 2), interpolation=cv2.INTER_AREA)


def _dot(first, second):
    return cv2.transform(first * second, np.ones((1, first.shape[2]), np.float32))


def _color(picture):
    """Color channels of a picture as its last axis, without transparency."""
    return picture[..., None] if picture.ndim == 2 else picture[..., :3]


def _times(picture, share):
    # The same as with share[..., None], but several times as fast.
    return picture * cv2.merge((share,) * picture.shape[2]).reshape(picture.shape)


def _with(picture, last):
    """``picture`` with one more channel."""
    return cv2.merge((*cv2.split(picture), last))


def cell_size(height, width):
    """Pixels per cell of the grid that a picture is judged on."""
    return 2 * max(1, round(max(height, width) / 2 / _WORKING_EXTENT))


class DetailRecovery(AtOnce):
    """Adds hidden background detail to one merged picture.

    ``codes`` is the depth the picture was merged from and ``photo(index)`` returns a photo's
    pixels with the factor that turns them into 16-bit codes. ``near_last`` tells whether the
    last photo has the nearest focus. When the files do not tell, the first one is taken to be.
    For one area of a picture, ``whole`` is the size of the picture; the area starts on a cell.
    """

    _judged = None
    keeps_setting = False       # whether what was found out about the area is kept for a second look
    setting = None

    def __init__(self, codes, step, count, near_last=False, whole=None):
        self.count, self._step, self._flip = int(count), float(step), bool(near_last)
        self._codes, self.shape = np.asarray(codes), tuple(int(side) for side in codes.shape)
        self.cell = cell_size(*(whole or self.shape))
        # The last cells also stand for the few pixels left over at the edge of the picture.
        self.grid_shape = tuple(-(-side // self.cell) for side in self.shape)
        super().__init__()

    @classmethod
    def for_stack(cls, codes, step, count, near_last=False):
        """Return a recovery, or ``None`` when the stack is too small to judge."""
        return cls(codes, step, count, near_last) if cls.can_judge(count, codes.shape) else None

    @staticmethod
    def can_judge(count, shape):
        return count >= _MIN_FRAMES and min(shape[:2]) // 2 >= _MIN_SIDE

    # -- grids ---------------------------------------------------------------------------------

    def _cells(self, picture):
        """Mean of every cell."""
        picture, (rows, columns), size = np.asarray(picture), self.grid_shape, self.cell
        short = [count * size - side for count, side in zip(self.grid_shape, picture.shape)]
        if not any(short):
            return cv2.resize(picture, (columns, rows), interpolation=cv2.INTER_AREA)
        cells = np.empty((rows, columns, *picture.shape[2:]), picture.dtype)
        for first in range(0, rows, _STRIP):        # a larger copy of the whole picture would take much memory
            strip = cells[first:first + _STRIP]
            part = picture[first * size:(first + _STRIP) * size]
            part = cv2.copyMakeBorder(part, 0, len(strip) * size - len(part), 0, short[1], cv2.BORDER_REPLICATE)
            strip[...] = cv2.resize(part, (columns, len(strip)), interpolation=cv2.INTER_AREA).reshape(strip.shape)
        return cells

    def _enlarge(self, grid, area, size=None):
        """Values of a cell grid at the pixels of ``area``, or at pixels of ``cell / size`` of a cell."""
        size = size or self.cell
        shrink = self.cell // size
        rows, columns = (slice(side.start // shrink, side.stop // shrink) for side in area)
        place = np.float32([[size, 0, size / 2 - .5 - columns.start], [0, size, size / 2 - .5 - rows.start]])
        wide = cv2.warpAffine(grid, place, (columns.stop - columns.start, rows.stop - rows.start),
                              flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return wide.reshape(*wide.shape[:2], *grid.shape[2:])

    def _part(self, grid, area):
        """Cells that the pixels of ``area`` take their values from."""
        return grid[tuple(slice(max(0, side.start // self.cell - 1), side.stop // self.cell + 2) for side in area)]

    def _around(self, area, pad):
        """``area`` with ``pad`` more pixels around it, and where the area lies in that. Sides stay even."""
        wide = tuple(slice(max(0, side.start - pad), min(size // 2 * 2, side.stop + pad)) for side, size in zip(area, self.shape))
        return wide, tuple(slice(side.start - outer.start, side.stop - outer.start) for side, outer in zip(area, wide))

    def _tiles(self, wanted):
        """Areas that hold the cells where ``wanted`` is set, at most ``_TILE`` pixels wide, with even sides."""
        size, areas = max(1, _TILE // self.cell), []
        for row in range(0, self.grid_shape[0], size):
            for column in range(0, self.grid_shape[1], size):
                part = wanted[row:row + size, column:column + size]
                if part.any():
                    hits = [np.flatnonzero(part.any(axis=axis)) for axis in (1, 0)]
                    area = tuple(slice((first + int(hit[0])) * self.cell, min((first + int(hit[-1]) + 1) * self.cell, side // 2 * 2))
                                 for first, hit, side in zip((row, column), hits, self.shape))
                    if all(side.stop > side.start for side in area):
                        areas.append(area)
        return areas

    def _jumps(self):
        """Nearest and farthest photo around every cell, and how much the photo jumps there."""
        depth = self._cells(self._codes).astype(np.float32) / np.float32(self._step)
        if self._flip:
            depth = self.count - 1 - depth
        reach = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * _REACH + 1,) * 2)
        far, near = _blur(cv2.dilate(depth, reach), 5.), _blur(cv2.erode(depth, reach), 5.)
        least = min(_JUMP[0], _JUMP[1] * self.count)
        jump = _ramp(far - near, (least, least * _JUMP[2]))
        far, near = (np.clip(grid, 0, self.count - 1) for grid in (far, near))
        middle = (near + far) / 2
        # The depth beside the band goes on behind it: the nearest far places count most.
        beyond = (depth > middle + .25 * (far - middle)).astype(np.float32)
        total, weight = np.zeros_like(depth), np.full_like(depth, 1e-6)
        for sigma, share in ((2., 1.), (5., .05), (12., .002)):
            total += np.float32(share) * _blur(depth * beyond, sigma)
            weight += np.float32(share) * _blur(beyond, sigma)
        return depth, near, middle, np.maximum(total / weight, near), jump

    # -- photos --------------------------------------------------------------------------------

    def _levels(self, held, area):
        """One area of a photo in 8-bit levels."""
        with frame_region(held[0]) as view:
            return self._in_levels(view[area], held[1])

    @staticmethod
    def _in_levels(pixels, scale):
        part = _color(np.asarray(pixels)).astype(np.float32)
        if scale != 256:
            part *= np.float32(scale / 257)
        return part

    def _covering(self, near, wanted, photos, cancel, progress=lambda share: None):
        """The picture as the near photos show it."""
        shown = create_transient_frame((*self.shape, self._channels), np.uint8)
        shown[...] = 0              # places that no photo is read for are looked at next to the others
        # Whole tiles are filled, not only the wanted blocks, because blurs reach a little beyond those. The depth of
        # a block is cut out of its tile's: worked out from another start, it would be rounded differently.
        tiles = self._tiles(wanted)
        blocks = [(tuple(slice(side.start + start, min(side.start + start + _BLOCK, side.stop)) for side, start in zip(tile, corner)),
                   wide[corner[0]:corner[0] + _BLOCK, corner[1]:corner[1] + _BLOCK])
                  for tile, wide in zip(tiles, self._each(lambda tile: self._enlarge(near, tile), tiles))
                  for corner in product(*(range(0, side, _BLOCK) for side in wide.shape))]
        spans, sums = [(int(np.floor(part.min())), int(np.ceil(part.max()))) for part in (self._part(near, area) for area, _ in blocks)], {}
        needed = sorted({index for low, high in spans for index in range(low, high + 1)})
        most = max((sum(wide.size for (low, high), (_, wide) in zip(spans, blocks) if low <= index < high) for index in needed), default=0)
        store = create_transient_frame(shown.shape, np.float32) if most * self._channels * 4 > self._spare else None

        def add(index, held, done):
            def some(places):
                with frame_region(held[0]) as view:
                    for place in places:
                        (low, high), (area, wide) = spans[place], blocks[place]
                        part = self._in_levels(view[area], held[1])
                        if low < high:
                            part = _times(part, np.maximum(1 - np.abs(wide - np.float32(index)), 0))
                            part += sums.pop(place, 0)
                            if index < high:
                                if store is not None:
                                    store[area] = part
                                    part = store[area]
                                sums[place] = part
                                continue
                        shown[area] = np.clip(np.rint(part, out=part), 0, 255, out=part)

            places = [place for place, (low, high) in enumerate(spans) if low <= index <= high]
            self._each(some, [places[start::self._workers] for start in range(self._workers)])
            progress(done / len(needed))

        photos.in_turn(needed, cancel, add)
        # Tiles have even sides, so an odd last row or column is still missing.
        if self.shape[0] % 2:
            shown[-1] = shown[-2]
        if self.shape[1] % 2:
            shown[:, -1] = shown[:, -2]
        return shown

    # -- the step ------------------------------------------------------------------------------

    def apply(self, output, photo, cancel=lambda: None, progress=lambda share: None):
        """Add the hidden detail to ``output``, in place, and return it."""
        cancel()
        depth, near, middle, far, jump = self._jumps()
        if not (jump > 0).any():
            return output
        self._channels = _color(output[:1, :1]).shape[2]
        near_by = cv2.dilate((jump > 0).view(np.uint8), np.ones((2 * int(4 * _AROUND) + 1,) * 2, np.uint8)) > 0
        photos = self.photos(photo, int(min((self._part(middle, area).min() for area in self._tiles(near_by)), default=0)) - 1)
        cover = self._covering(near, near_by, photos, cancel, lambda share: progress(.3 * share))
        progress(.3)
        setting = self._setting(cover, depth, near, middle, far, jump, near_by)
        del cover
        if setting is None:
            return output
        self._judged = {name: setting[name] for name in ('band', 'differ', 'square', 'backdrop', 'away')}
        if self.keeps_setting:
            self.setting = setting
        total, weight, strength = self._collect(setting, photos, output, cancel, progress)
        correction, share = self._finish(setting, output, total, weight, strength, cancel)
        del total, photos
        self._drop_lone(correction, share, setting)
        cancel()
        self.add(output, correction, share, setting)
        return output

    def from_near(self, index):
        """A photo's number counted from the near end, or back."""
        return self.count - 1 - index if self._flip else index

    def add(self, output, correction, share, setting):
        """Add a correction to ``output``, in place."""
        def one(area):
            if share[area].any():
                part = _color(output[area])
                sum_ = correction[area].astype(np.float32) / np.float32(_UNIT) + part
                if output.dtype == np.uint8:
                    np.rint(sum_, out=sum_)
                part[...] = np.clip(sum_, 0, 255, out=sum_)

        self._each(one, setting['tiles'])

    def _setting(self, cover, depth, near, middle, far, jump, near_by):
        """What covers the background where, and in which tiles there is something to look for."""
        cells = self._cells(cover)
        cells = cells.reshape(*self.grid_shape, self._channels).astype(np.float32)
        inside = (depth < near + .25 * (far - near)).astype(np.float32)
        outside = (depth > middle).astype(np.float32)
        core = cv2.erode(inside, np.ones((7, 7), np.uint8))

        def mean(values, weights, sigma):
            known = _blur(weights, sigma)
            return _times(_blur(_times(values, weights), sigma).reshape(values.shape), 1 / np.maximum(known, 1e-4)), known

        object_, seen = mean(cells, core, _AROUND)
        behind, seen_too = mean(cells, outside, _AROUND)
        differ = object_ - behind
        square = _dot(differ, differ)
        trust = _ramp(np.sqrt(square), _APART) * _ramp(np.minimum(seen, seen_too), (.002, .02))
        square = np.maximum(square, 1)
        worth = cv2.dilate((jump * trust > .01).view(np.uint8), np.ones((3, 3), np.uint8)) > 0
        if not worth.any():
            return None
        subject = np.full(self.shape, 255, np.uint8)
        free_cells = np.zeros((*self.grid_shape, self._channels + 1), np.float32)
        areas = self._tiles(near_by)

        def judge(area):
            wide, inner = self._around(area, 4)
            part = _color(np.asarray(cover[wide])).astype(np.float32) - self._enlarge(behind, wide)
            share = _dot(part, self._enlarge(differ, wide)) / self._enlarge(square, wide)
            share = np.maximum(_blur(cv2.dilate(_ramp(share, _SUBJECT), np.ones((3, 3), np.uint8)), .8), 0)[inner]
            subject[area] = np.rint(share * 255)
            free = (1 - share) ** 2 + np.float32(1e-4)
            size = self.cell
            block = [(side.stop - side.start) // size * size for side in area]
            if min(block):
                grid = tuple(slice(side.start // size, side.start // size + length // size) for side, length in zip(area, block))
                both = _with(_times(_color(np.asarray(cover[area])).astype(np.float32), free), free)[:block[0], :block[1]]
                free_cells[grid] = cv2.resize(both, (block[1] // size, block[0] // size), interpolation=cv2.INTER_AREA)

        self._each(judge, areas)
        smooth = _blur(free_cells, _BACKDROP)
        backdrop = smooth[..., :-1] / np.maximum(smooth[..., -1:], np.float32(1e-4))
        clear = 1 - self._cells(subject).astype(np.float32) / 255
        band = jump * trust
        tiles = self._tiles((band * cv2.dilate(clear, np.ones((3, 3), np.uint8)) > .01) & worth)
        if not tiles:
            return None
        # Which way leads away from the rim, on the half-size picture.
        half = _halved(subject[:self.shape[0] // 2 * 2, :self.shape[1] // 2 * 2])
        away = _blur(cv2.distanceTransform((half < 128).view(np.uint8), cv2.DIST_L2, 5), _LOCAL / 2)
        return dict(tiles=tiles, depth=depth, middle=middle, band=band, differ=differ, square=square, backdrop=backdrop,
                    subject=subject, away=away)

    def _collect(self, setting, photos, output, cancel, progress):
        """Weighted sum of the photos' hidden detail, the weights and the strongest detail of every place."""
        half_shape = tuple(side // 2 for side in self.shape)
        total = create_transient_frame((*self.shape, self._channels), np.float32)
        weight, strength = (np.zeros(half_shape, np.float32) for _ in range(2))
        for area in setting['tiles']:
            total[area] = 0
        middle, square, cell = setting['middle'], setting['square'], self.cell
        lowest = [float(self._part(middle, area).min()) for area in setting['tiles']]
        first = max(0, int(np.floor(min(lowest))))
        frame_bytes = output.size * 2

        def search(place, group, held, views):
            area = setting['tiles'][place]
            start = max(group.start, int(np.floor(lowest[place])))
            if start >= group.stop:
                return
            wide, inner = self._around(area, _PAD)
            small = tuple(slice(side.start // 2, side.stop // 2) for side in wide)
            small_inner = tuple(slice(side.start // 2, side.stop // 2) for side in inner)
            free = (1 - setting['subject'][wide].astype(np.float32) / 255) ** 2
            free_small = _halved(free)
            near_all, wide_all = (np.maximum(_blur(free_small, sigma / 2), 1e-3) for sigma in (_LOCAL, _WIDER))
            wanted = self._enlarge(setting['band'], wide, cell // 2) * free_small > 1e-4
            wanted[small_inner] |= self._enlarge(setting['band'], area, cell // 2) * free_small[small_inner] > 1e-4
            depth = self._enlarge(middle, wide, cell // 2)
            differ, backdrop = (self._enlarge(setting[name], wide, cell // 2) for name in ('differ', 'backdrop'))
            power = self._enlarge(square, wide, cell // 2)
            across, down = self._outward(setting['away'], small)
            detail, shared = {}, {}

            def fine(index):
                if index not in detail:
                    part = self._levels(held[index], wide)
                    detail[index] = part, _blur(part, _FINE[0]).reshape(part.shape) - _blur(part, _FINE[1]).reshape(part.shape)
                return detail[index][1]

            def common(one, other):
                """Detail that two photos share, over a small and over a wider area; for one photo only the wider one is needed."""
                key = min(one, other), max(one, other)
                if key not in shared:
                    product = _halved(_dot(fine(one), fine(other)) * free)
                    small_area = None if one == other else _blur(product, _LOCAL / 2) / near_all
                    shared[key] = small_area, _blur(product, _WIDER / 2) / wide_all
                return shared[key]

            for index in range(start, group.stop):
                cancel()
                for old in [key for key in detail if key < index - 1]:
                    del detail[old]
                for old in [key for key in shared if key[0] < index - 1]:
                    del shared[old]
                beyond = _ramp(index - depth, (0., 2.))
                if not (beyond[wanted] > 0).any():
                    continue
                around = [other for other in (index - 1, index + 1) if 0 <= other < self.count]
                pairs = [common(index, other) for other in around]
                shows = np.minimum.reduce([pair[0] for pair in pairs]) - np.float32(_NOISE ** 2)
                if shows.max() <= 0:
                    continue
                agrees = np.minimum.reduce([pair[1] for pair in pairs]) / (common(index, index)[1] + np.float32(.05))
                cover = self._enlarge(views[index][0], wide, cell // 2)
                gain = np.minimum(1 / (1 - cover), np.float32(_GAIN)) * _ramp(1 - cover, _OPEN)
                clear = np.maximum(shows, 0) * _ramp(agrees, _AGREE) * gain * gain * beyond
                if clear[small_inner].max() <= 0:
                    continue
                clear *= 1 - self._outline(detail[index][0], differ, backdrop, power, across, down)
                clear = clear[small_inner]
                chosen = (clear / 100) ** _PEAK
                if chosen.max() <= 0:
                    continue
                part = detail[index][0][inner] - self._enlarge(views[index][1], area)
                share = cv2.resize(chosen * gain[small_inner], part.shape[1::-1], interpolation=cv2.INTER_LINEAR)
                total[area] += _times(part, share)
                here = tuple(slice(side.start // 2, side.stop // 2) for side in area)
                weight[here] += chosen
                np.maximum(strength[here], clear, out=strength[here])

        latest = [.3]

        def reached(count):
            """``count`` photos are done; reading one counts as half of it."""
            latest[0] = max(latest[0], .3 + .6 * min(1, max(0, count - first) / (self.count - first)))
            progress(latest[0])

        done = first
        for group, held in photos.groups(first, frame_bytes, lambda index: reached((done + index + 1) / 2)):
            cancel()
            views = dict(zip(group, self._each(lambda index: self._view(held[index], setting), group)))
            self._each(lambda place: search(place, group, held, views), range(len(lowest)),
                       lambda places: reached(group.stop - (len(group) - len(group) * places / len(lowest)) / 2))
            views, done = None, group.stop
            reached(done)
        return total, weight, strength

    def _view(self, held, setting):
        """Cover and coarse structure of a photo on the cell grid."""
        pixels, scale = held
        with frame_region(pixels) as whole:
            cells = self._cells(_color(np.asarray(whole))).reshape(*self.grid_shape, self._channels).astype(np.float32)
        if scale != 256:
            cells *= np.float32(scale / 257)
        cover = _dot(_blur(cells, _COVER).reshape(cells.shape) - setting['backdrop'], setting['differ']) / setting['square']
        return np.clip(cover, 0, .95), _blur(cells, _COARSE).reshape(cells.shape)

    @staticmethod
    def _outward(away, small):
        """Direction that leads away from the rim."""
        part = away[small]
        across, down = (cv2.Sobel(part, cv2.CV_32F, *way) for way in ((1, 0), (0, 1)))
        length = np.maximum(cv2.magnitude(across, down), 1e-3)
        return across / length, down / length

    @staticmethod
    def _outline(photo, differ, backdrop, power, across, down):
        """Where a photo shows the near object's own outline, from 0 to 1.

        A blurred object is smooth, so a sharp step between its color and the background's is its
        outline. Edges of things in the background change color in another way or lead elsewhere.
        """
        soft = _blur(_halved(photo).reshape(differ.shape), _OUTLINE / 2).reshape(differ.shape)
        level = _dot(soft - backdrop, differ) / power
        slope = [cv2.Sobel(level, cv2.CV_32F, *way, scale=1 / 16) for way in ((1, 0), (0, 1))]
        color = [cv2.Sobel(soft, cv2.CV_32F, *way, scale=1 / 16).reshape(soft.shape) for way in ((1, 0), (0, 1))]
        follows = sum(_dot(part, differ) ** 2 for part in color) / power
        follows /= sum(_dot(part, part) for part in color) + np.float32(.01)
        steep = np.maximum(-(slope[0] * across + slope[1] * down), cv2.magnitude(*slope) * _ramp(follows, _SAME))
        steep = _blur(cv2.dilate(steep, np.ones((5, 5), np.uint8)), 1.)
        return _ramp(steep, _STEEP) * _ramp(steep * np.sqrt(power), _CLEAR)

    def outlines(self, photo):
        """How surely a photo, in 8-bit levels, shows a near object's own outline at every pixel; 0 where nothing tells."""
        if self._judged is None:
            return np.float32(0)
        area = tuple(slice(0, side // 2 * 2) for side in self.shape)
        band, differ, square, backdrop = (self._enlarge(self._judged[name], area, self.cell // 2)
                                          for name in ('band', 'differ', 'square', 'backdrop'))
        across, down = self._outward(self._judged['away'], tuple(slice(0, side // 2) for side in self.shape))
        found = self._outline(photo[area], differ, backdrop, square, across, down) * np.minimum(band * 4, 1)
        return np.clip(cv2.resize(found, self.shape[::-1], interpolation=cv2.INTER_LINEAR), 0, 1)

    def _finish(self, setting, output, total, weight, strength, cancel):
        """The correction in units of ``1 / _UNIT`` level, and how much of it every place gets."""
        correction = create_transient_frame((*self.shape, self._channels), np.int16)
        share_all = np.zeros(self.shape, np.uint8)
        # The picture without its detail, from places that are free of the object.
        subject = setting['subject']
        plain = np.zeros((*self.grid_shape, self._channels + 1), np.float32)

        def reduce(area):
            free = (1 - subject[area].astype(np.float32) / 255) ** 2 + np.float32(1e-3)
            both = _with(_times(_color(np.asarray(output[area])).astype(np.float32), free), free)
            size = self.cell
            block = [side // size * size for side in both.shape[:2]]
            if min(block):
                grid = tuple(slice(side.start // size, side.start // size + length // size) for side, length in zip(area, block))
                plain[grid] = cv2.resize(both[:block[0], :block[1]], (block[1] // size, block[0] // size), interpolation=cv2.INTER_AREA)

        reach = cv2.dilate((setting['band'] > 0).view(np.uint8), np.ones((2 * int(4 * _COARSE) + 1,) * 2, np.uint8)) > 0
        self._each(reduce, self._tiles(reach))
        plain = _blur(plain, _COARSE)
        plain = plain[..., :-1] / np.maximum(plain[..., -1:], np.float32(1e-4))
        known = np.zeros(self.shape, bool)
        for area in setting['tiles']:
            known[area] = True

        def one(area):
            cancel()
            here = tuple(slice(side.start // 2, side.stop // 2) for side in area)
            if strength[here].max() <= 0:
                return
            wide, inner = self._around(area, _RIM_PAD)
            small = tuple(slice(side.start // 2, side.stop // 2) for side in wide)
            size = tuple(side.stop - side.start for side in wide)[::-1]
            large = lambda picture: cv2.resize(picture, size, interpolation=cv2.INTER_LINEAR)  # noqa: E731
            taken = subject[wide].astype(np.float32) / 255
            free = (1 - taken) ** 2
            free_all = np.maximum(_blur(free, _LOCAL), 1e-3)
            added = np.where(known[wide][..., None], total[wide], np.float32(0))
            added /= np.maximum(large(weight[small]), np.float32(1e-12))[..., None]
            added, left = self._without_even(added, taken, free, free_all)
            shown = _color(np.asarray(output[wide])).astype(np.float32)
            own = _times(shown - self._enlarge(plain, wide), _ramp(1 - taken, (.7, 1.)))
            weights = free + np.float32(1e-3)
            soft = [_times(_blur(_times(shown, weights), sigma).reshape(shown.shape), 1 / _blur(weights, sigma)) for sigma in _FINE]
            has = np.sqrt(np.maximum(_blur(_dot(soft[0] - soft[1], soft[0] - soft[1]) * free, _LOCAL), 0) / free_all)
            share = _ramp(np.sqrt(large(strength[small])) * left / (has + np.float32(.6)), _STRONGER) * _ramp(left, _ALONG)
            share *= self._enlarge(setting['band'], wide) * (1 - taken)
            added -= own
            # Added detail must not make its whole patch darker or lighter. A few strong lines hardly count.
            around = np.maximum(_blur(share, _PATCH), np.float32(1e-3))
            added -= _times(_blur(_times(np.clip(added, -10, 10), share), _PATCH).reshape(added.shape), 1 / around)
            added = _times(added, share)[inner]
            correction[area] = np.clip(np.rint(added * _UNIT), -32767, 32767)
            share_all[area] = np.rint(share[inner] * 255)

        self._each(one, setting['tiles'])
        return correction, share_all

    def _without_even(self, added, taken, free, free_all, even_over=_EVEN):
        """Added detail without what stays the same along the rim, and the share of its fine part that is left."""
        def energy(picture):
            fine = _blur(picture, _FINE[0]) - _blur(picture, _FINE[1])
            fine = fine.reshape(picture.shape)
            return _blur(_dot(fine, fine) * free, _LOCAL) / free_all

        away = cv2.distanceTransform((taken < .5).astype(np.uint8), cv2.DIST_L2, 5) / np.float32(_BAND)
        even, counted = np.zeros_like(added), _with(added, np.ones(added.shape[:2], np.float32))
        small = (added.shape[1] // self.cell, added.shape[0] // self.cell)
        for band in range(_BANDS):
            near = np.maximum(1 - np.abs(away - band), 0)
            if not near.any():
                continue
            weights = near * free
            if band == 0:
                weights = np.where(away < 1, weights, 0)
            both = _blur(cv2.resize(_times(counted, weights), small, interpolation=cv2.INTER_AREA), even_over)
            mean = both[..., :-1] / np.maximum(both[..., -1:], np.float32(1e-4))
            even += _times(cv2.resize(mean, added.shape[1::-1], interpolation=cv2.INTER_LINEAR).reshape(added.shape), near)
        rest = added - _times(even, _ramp(_BANDS * _BAND - away * _BAND, (0., 8.)))
        return rest, np.sqrt(np.clip(energy(rest) / (energy(added) + np.float32(.05)), 0, 1))

    def _drop_lone(self, correction, share, setting):
        """Take out strong pieces that stand alone."""
        found, labels, places, _ = cv2.connectedComponentsWithStats((share > 89).view(np.uint8), connectivity=8)
        if found < 2:
            return
        filled = self._cells(share).astype(np.float32) / 255
        open_ = np.maximum(setting['band'] * (1 - self._cells(setting['subject']).astype(np.float32) / 255), filled)
        filled = _blur(filled, _ALONE) / np.maximum(_blur(open_, _ALONE), np.float32(1e-3))
        for index in range(1, found):
            x, y, width, height, size = places[index]
            if size < 4:
                continue
            area = slice(max(0, y - 14), y + height + 14), slice(max(0, x - 14), x + width + 14)
            # A piece can go through the whole picture, so this is done in strips.
            strips = [slice(top, min(top + _TILE, area[0].stop)) for top in range(area[0].start, area[0].stop, _TILE)]
            most = [np.abs(correction[rows, area[1]][labels[rows, area[1]] == index]).max(axis=1) for rows in strips]
            peak = np.percentile(np.concatenate(most).astype(np.float32) / _UNIT, 95)
            drop = float(_ramp(np.float32(peak), _LONE))
            if drop <= 0:
                continue
            area = tuple(slice(side.start // 2 * 2, min(side.stop, limit)) for side, limit in zip(area, self.shape))
            piece = labels[area] == index
            drop *= 1 - float(_ramp(self._enlarge(filled, area)[piece].mean(), _FILLED))
            if drop <= 0:
                continue
            for top in range(0, len(piece), _TILE):
                above = min(top, 16)            # rows that the next ones depend on
                near = cv2.dilate(piece[top - above:top + _TILE + 16].astype(np.float32), np.ones((13, 13), np.uint8))
                keep = 1 - np.float32(drop) * np.clip(_blur(near, 2.)[above:above + _TILE], 0, 1)
                part = correction[area][top:top + _TILE]
                part[...] = np.rint(_times(part.astype(np.float32), keep))


def check_memory(frames, shape):
    """Raise an error before a merge when this step will not have the memory that it needs after it."""
    if DetailRecovery.can_judge(len(frames), shape):
        admit(frames, shape, prod(shape) * 10)      # the result, as it is stored and as it is seen, and its depth


def recover_detail(output, codes, frames, photo, cancel=lambda: None, progress=None, threads=None):
    """Add hidden background detail to ``output``, merged from ``frames`` by the depth ``codes``."""
    count = len(frames)
    if count < 2:
        return output
    if codes.dtype != np.uint16:            # a depth that was handed in
        codes = np.clip(codes, 0, 65535).astype(np.uint16)
    from core.focus_order import frames_near_last
    from utils._linear_tones import LinearTones, linear_metadata

    def stopped():
        cancel()                            # raises when the render was canceled
        return False

    def photo_codes(index):
        pixels, scale = photo(index)
        if pixels.dtype in (np.uint8, np.uint16):
            return pixels, scale
        with frame_region(pixels) as whole:     # resized photos and those in floating point come as wider codes
            return np.asarray(whole).astype(np.uint16), scale

    near_last = frames_near_last(frames, cancelled=stopped)
    recovery = DetailRecovery.for_stack(codes, 65535 // (count - 1), count, bool(near_last))
    if recovery is None:
        return output
    metadata = linear_metadata(frames[0]) if output.dtype != np.uint8 and output.ndim == 3 else None
    recovery.fit(*admit(frames, output.shape, 0 if metadata is None else output.nbytes), 1 if output.ndim == 2 else 3,
                 threads or getattr(_current.get(), 'thread_count', None))
    if near_last is None:
        logger.info('Detail recovery: the files do not tell which end of the stack is near, so the first photo is taken to be the nearest')
    more = () if progress is None else (progress,)
    if metadata is None:
        return recovery.apply(output, photo_codes, cancel, *more)
    # What counts as visible detail is judged in the brightness in which camera-linear photos are seen.
    tones, strips = LinearTones(metadata), [slice(top, top + 256) for top in range(0, len(output), 256)]

    def as_seen(rows):
        return tones.shown(np.rint(np.clip(output[rows], 0, 255) * np.float32(257)).astype(np.uint16))

    def seen_photo(index):
        pixels, scale = photo_codes(index)
        if pixels.dtype != np.uint16 or scale != 1:
            return pixels, scale
        shown = create_transient_frame(pixels.shape, np.uint16)
        for rows in strips:
            with frame_region(pixels, rows) as part:
                shown[rows] = tones.shown_codes(np.asarray(part))
        return shown, scale

    seen = create_transient_frame(output.shape, np.float32)
    for rows in strips:
        seen[rows] = as_seen(rows)
    recovery.apply(seen, seen_photo, cancel, *more)
    for rows in strips:
        cancel()
        output[rows] = np.clip(output[rows] + (tones.stored(seen[rows]) - tones.stored(as_seen(rows))), 0, 255)
    return output


def recover_tiled(output, codes, frames, photo, should_cancel, threads=None):
    """The same after a merge in tiles; ``photo(index)`` gives a photo with its exposure matched."""
    from core.source_frames import without_source_cache_growth, without_storing_resolved_frames
    from fusion_methods.openfocus_ab import _check_cancel
    from fusion_methods.openfocus_bc import _source_codes

    def photo_codes(index):
        with without_source_cache_growth(), without_storing_resolved_frames():
            return _source_codes(photo(index), None, should_cancel)

    with native_execution_scope() if threads else nullcontext():        # without a limit, OpenCV may use all processors
        return recover_detail(output, codes, frames, photo_codes, lambda: _check_cancel(should_cancel), threads=threads)
