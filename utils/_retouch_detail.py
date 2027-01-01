"""Detail Brush of the retouch window: adds the fine detail of one photo to the result.

Beside a near object the result is often blurry, because the photo that shows the object
sharply does not show the background sharply. Photos focused on the background still show
its fine detail, sometimes through the blur of the near object. Copying such a photo would
bring that blur along, so this brush copies only its detail. The result keeps its color
and brightness.

Only what is missing is added. In each size of detail it counts how much of the photo's
detail the result shows already, so painting a place twice does not double anything. Places
that were sharp before any retouching stay as they are, and so do places where the photo is
blurrier than the result. Detail counts when a neighboring photo shows it too, which noise
and dust do not. Camera-linear photos are compared in the brightness in which they are seen.
"""
from __future__ import annotations

import os
from collections import OrderedDict
from math import isqrt
from threading import Lock

import cv2
import numpy as np

DEFAULT_STRENGTH = 100          # percent
STRENGTH_RANGE = (25, 300)

_FINE = (0.7, 1.5)              # blurs in pixels whose difference is fine detail
_AREA = 4.0                     # area in pixels over which detail is compared
_SIZES = (1.5, 4.0)             # blurs that part the added detail by size; the coarsest one follows the picture
_COARSE = (900.0, 5.0, 8.0)     # long sides of a picture per pixel of the coarsest blur, and its limits
_FAINT = 0.05                   # squared 8-bit levels that count as nothing
_NOISE = 0.9                    # 8-bit levels of detail that may be noise
_STRONGER = (1.0, 1.6)          # detail over what else the result has there
_SHARP = (0.4, 0.85)            # share of the photo's detail in the untouched result from which a place counts as sharp
_AGREE = (0.15, 0.35)           # share of the detail that the neighboring photo has to show as well
_HIDDEN = 8.0                   # blur in pixels at which a photo's color is compared with the result's
_MOST = 3.0                     # most that hidden detail is strengthened
_SPOT = (24, 96)                # limits of the radius in which photos are compared
_SEARCH_PAD = 34                # pixels around that spot that its detail depends on
_KEPT_BYTES = (128 << 20, 1 << 30)  # least and most for the areas of all photos that are kept
_KEPT_SIDE = 2048               # most pixels of an area's side
_AT_ONCE = 8                    # photos that are read at the same time at most


def _blur(image, sigma):
    return cv2.GaussianBlur(image, (0, 0), sigma, borderType=cv2.BORDER_REFLECT_101).reshape(image.shape)


def _dot(first, second):
    return (first * second).sum(axis=2)


def _ramp(value, limits):
    share = np.clip((value - np.float32(limits[0])) / np.float32(limits[1] - limits[0]), 0, 1)
    return share * share * (3 - 2 * share)


def _fine(image):
    return _blur(image, _FINE[0]) - _blur(image, _FINE[1])


def coarsest(height, width):
    """Blur in pixels above which structure is not detail."""
    per_side, least, most = _COARSE
    return float(np.clip(max(height, width) / per_side, least, most))


def reach(coarse):
    """Pixels around an area that its added detail depends on."""
    return int(np.ceil(4 * max(coarse + 2 * _AREA, _HIDDEN))) + 2


def _hidden(picture, photo):
    """How many times weaker a photo shows the detail, judged by the haze over it; a low estimate.

    A blurred object in front mixes its own color into the photo and weakens the detail by the
    same share. The change of color tells the least share that makes such a change possible.
    """
    clear, hazy = _blur(picture, _HIDDEN), _blur(photo, _HIDDEN)
    room = np.where(hazy > clear, 255 - clear, clear) + np.float32(12)
    share = (np.abs(hazy - clear) / room).max(axis=2)
    return np.minimum(1 / (1 - np.minimum(share, np.float32(.95))), np.float32(_MOST))


def _wanted(picture, photo, strength, before, neighbors, fine=None):
    """How strongly the photo's detail should show at every place, and its fine detail there."""
    faint = np.float32(_FAINT)
    gain = _hidden(before, photo) * np.float32(strength)
    seen, own = fine or (_fine(photo), _fine(picture))
    power, both = _blur(_dot(seen, seen), _AREA), _blur(_dot(seen, own), _AREA)
    other = np.maximum(_blur(_dot(own, own), _AREA) - both * both / (power + faint), 0)
    clear = _ramp(np.sqrt(np.maximum(power, 0)) * gain / (np.sqrt(other) + np.float32(_NOISE)), _STRONGER)
    if before is not picture:
        both = _blur(_dot(seen, _fine(before)), _AREA)
    clear *= 1 - _ramp(both / (power + faint), _SHARP)
    if neighbors:
        shared = np.maximum.reduce([_blur(_dot(seen, near), _AREA) for near in neighbors])
        clear *= _ramp(shared / (power + faint), _AGREE)
    return gain * clear


def with_detail(picture, photo, strength, coarse, *, untouched=None, neighbors=()):
    """``picture`` with the detail of ``photo`` that it lacks; float32 colors in 8-bit levels.

    ``untouched`` is the result before any retouching and ``neighbors`` are the photos next to ``photo``.
    """
    wanted = _wanted(picture, photo, strength, picture if untouched is None else untouched,
                     [_fine(near) for near in neighbors])
    result = picture.copy()
    if not wanted.any():
        return result
    smooth = photo, picture
    for sigma in (*_SIZES, coarse):
        softer = _blur(photo, sigma), _blur(picture, sigma)
        seen, own = smooth[0] - softer[0], smooth[1] - softer[1]
        area = min(2 * sigma + 1, 2 * _AREA)
        have = _blur(_dot(seen, own), area) / (_blur(_dot(seen, seen), area) + np.float32(_FAINT))
        result += seen * np.maximum(wanted - np.maximum(have, 0), 0)[..., None]
        smooth = softer
    return np.clip(result, 0, 255, out=result)


class PhotoAreas:
    """Reads areas of a document's photos and keeps the last wide one of each.

    Photos are often read from their files, so even a small area can mean decoding a whole photo.
    Areas are given in pixels of the photo. The document owns this, so nothing here refers to it.
    """

    def __init__(self):
        self._kept, self._bytes, self._side, self._most, self._tones = OrderedDict(), 0, 0, 0, None
        self._lock = Lock()

    @staticmethod
    def measure(document, cancelled=None):
        """Find how much brighter the merge made every photo. Mostly small versions of the photos are read for it."""
        from core.registration import RegistrationCancelled
        try:
            document.photo_gains.measure_all(cancelled)
        except RegistrationCancelled:
            raise InterruptedError("Detail search cancelled") from None

    @staticmethod
    def matched(document, index, pixels):
        """Pixels of a photo in the brightness in which it was merged."""
        gain = document.photo_gains.gain(index)
        if gain == 1:
            return pixels
        from utils.image_utils import apply_exposure_gain
        return apply_exposure_gain(np.asarray(pixels), gain)

    def tones(self, document):
        """How the document's pixels are turned into what is seen; ``None`` when they are stored that way."""
        metadata = getattr(document.context, "linear_dng_metadata", None)
        if metadata is None or document.working.dtype != np.uint16 or document.working.ndim != 3:
            return None
        if self._tones is None:
            from utils._linear_tones import LinearTones
            self._tones = LinearTones(metadata)
        return self._tones

    def _find(self, index, rows, columns):
        kept = self._kept.get(index)
        if kept is not None:
            top, left, pixels = kept
            place = slice(rows.start - top, rows.stop - top), slice(columns.start - left, columns.stop - left)
            if (min(place[0].start, place[1].start) >= 0 and place[0].stop <= pixels.shape[0]
                    and place[1].stop <= pixels.shape[1]):
                return pixels[place]
        return None

    def has(self, index, rows, columns):
        return self._find(index, rows, columns) is not None

    def read(self, document, index, rows, columns):
        part = self._find(index, rows, columns)
        return self.matched(document, index, document._source_reader(index)[rows, columns]) if part is None else part

    def _limits(self, document):
        """Bytes that may be kept, and how long the sides of the areas are made when all photos get the same."""
        image = document.frames[0].image
        pixel = int(np.prod(image.shape[2:], dtype=int)) * np.dtype(image.dtype).itemsize
        if not self._most:
            self._most = int(np.clip(_free_memory() // 8, *_KEPT_BYTES))
        if not self._side:
            self._side = min(_KEPT_SIDE, isqrt(self._most // max(1, document.frame_count) // pixel))
        return self._most, self._side, pixel

    def holds(self, document, rows, columns):
        """Of how many photos an area of this size is kept at the same time."""
        most, side, pixel = self._limits(document)
        return max(1, most // (max(side, rows.stop - rows.start) * max(side, columns.stop - columns.start) * pixel))

    def read_wide(self, document, index, rows, columns, cancelled=None, *, soon=None):
        """The same, but reads and keeps more around the area, with the area ``soon`` that is needed next if both fit."""
        from core.frame_resolution_cache import borrow_retained_frame
        from core.source_frames import borrow_frame_region
        if (part := self._find(index, rows, columns)) is not None:
            return part
        self.measure(document, cancelled)
        frame = document.frames[index]
        most, side, _pixel = self._limits(document)
        areas = [(rows, frame.height), (columns, frame.width)]
        if soon is not None:
            both = [slice(max(0, min(area.start, other.start)), min(limit, max(area.stop, other.stop)))
                    for (area, limit), other in zip(areas, soon)]
            areas = [(whole if whole.stop - whole.start <= side else area, limit)
                     for (area, limit), whole in zip(areas, both)]
        wide = tuple(_widened(area, side, limit) for area, limit in areas)
        with borrow_frame_region(borrow_retained_frame(frame.image), wide, should_cancel=cancelled) as region:
            pixels = self.matched(document, index, np.array(region))
        with self._lock:
            if (old := self._kept.pop(index, None)) is not None:
                self._bytes -= old[2].nbytes
            self._kept[index] = wide[0].start, wide[1].start, pixels
            self._bytes += pixels.nbytes
            while self._bytes > most and len(self._kept) > 1:
                self._bytes -= self._kept.popitem(last=False)[1][2].nbytes
        return pixels[rows.start - wide[0].start:rows.stop - wide[0].start, columns.start - wide[1].start:columns.stop - wide[1].start]


class _AreaReader:
    def __init__(self, document, index):
        self._document, self._index = document, index

    def __getitem__(self, key):
        return self._document.photo_areas.read(self._document, self._index, *key)


def _free_memory():
    from core.resource_policy import probe_memory, ram_budget
    return ram_budget(probe_memory())


def _readers(document):
    """How many photos may be decoded at the same time."""
    photo = max((int(np.prod(frame.image.shape, dtype=np.int64)) * np.dtype(frame.image.dtype).itemsize
                 for frame in document.frames), default=1)
    return int(np.clip(_free_memory() // (4 * photo), 2, max(2, min(_AT_ONCE, (os.cpu_count() or 4) - 2))))


def _widened(area, size, limit):
    """``area`` made at least ``size`` long, within ``limit``."""
    start = max(0, min(area.start, (area.start + area.stop - size) // 2))
    return slice(start, min(limit, max(area.stop, start + size)))


class _Tiles:
    """The result with detail added everywhere, worked out tile by tile where a stroke goes.

    It reads the result as it was at the start of the stroke, so overlapping dabs do not add up.
    """

    def __init__(self, document):
        self._document, self._tiles, self._coarse = document, {}, coarsest(document.height, document.width)
        self.shape, self.dtype, self.ndim = document.working.shape, np.dtype(np.float32), document.working.ndim

    def __getitem__(self, key):
        from utils.retouch import TILE
        rows, columns = key
        out = np.empty((rows.stop - rows.start, columns.stop - columns.start, *self.shape[2:]), np.float32)
        for ty in range(rows.start // TILE, (rows.stop - 1) // TILE + 1):
            for tx in range(columns.start // TILE, (columns.stop - 1) // TILE + 1):
                if (tx, ty) not in self._tiles:
                    self._tiles[tx, ty] = self._tile(tx * TILE, ty * TILE, TILE)
                tile = self._tiles[tx, ty]
                top, left = max(rows.start, ty * TILE), max(columns.start, tx * TILE)
                bottom, right = min(rows.stop, ty * TILE + tile.shape[0]), min(columns.stop, tx * TILE + tile.shape[1])
                out[top - rows.start:bottom - rows.start, left - columns.start:right - columns.start] = (
                    tile[top - ty * TILE:bottom - ty * TILE, left - tx * TILE:right - tx * TILE])
        return out

    def _tile(self, x, y, size):
        raise NotImplementedError

    def _cut(self, start, picture, full, rows, columns, x, y, size):
        """One tile of ``full``, which was ``start`` as stored and ``picture`` as seen, in the stored brightness."""
        tones, (height, width) = self._document.photo_areas.tones(self._document), self.shape[:2]
        if tones is not None:
            full = _levels(start, None) + (tones.stored(full) - tones.stored(picture))
        tile = slice(y - rows.start, min(height, y + size) - rows.start), slice(x - columns.start, min(width, x + size) - columns.start)
        part = full[tile]
        if self.shape[2:] == (4,):
            from utils.retouch import _to_dtype
            part = np.concatenate([part, _to_dtype(np.asarray(start)[tile][..., 3:], np.uint8)], axis=2)
        return part.reshape(*part.shape[:2], *self.shape[2:])


class DetailSource(_Tiles):
    """Adds the detail of one chosen photo."""

    def __init__(self, document, index, strength, valid):
        super().__init__(document)
        self._index, self._strength, self._valid = index, strength / 100., valid
        self._readers = {other: _AreaReader(document, other) for other in _with_neighbors(document, index)}

    def _tile(self, x, y, size):
        height, width = self.shape[:2]
        pad = reach(self._coarse)
        rows = slice(max(0, y - pad), min(height, y + size + pad))
        columns = slice(max(0, x - pad), min(width, x + size + pad))
        document, tones = self._document, self._document.photo_areas.tones(self._document)
        start, frame = stroke_start(document, rows, columns), document.frames[self._index]
        picture = _levels(start, None, tones)
        photo = _photo_levels(frame, self._readers[self._index], self._valid, rows, columns, picture, tones)
        if photo is None:
            full = picture
        else:
            near = [_photo_levels(document.frames[index], reader, None, rows, columns, picture, tones)
                    for index, reader in self._readers.items() if index != self._index]
            full = with_detail(picture, photo, self._strength, self._coarse,
                               untouched=_levels(document.base[rows, columns], None, tones),
                               neighbors=[image for image in near if image is not None])
            if (counts := _counts(frame, self._valid, rows, columns, self._coarse)) is not None:
                full = picture + (full - picture) * counts[..., None]
        return self._cut(start, picture, full, rows, columns, x, y, size)


def _with_neighbors(document, index):
    return [other for other in (index, index - 1, index + 1) if 0 <= other < document.frame_count]


def stroke_start(document, rows, columns):
    from utils.retouch import _stroke_original_patch
    return _stroke_original_patch(document.working, document.history, columns.start, rows.start, columns.stop, rows.stop)


def _levels(pixels, channels, tones=None):
    """Colors as the last axis, float32, in 8-bit levels; with ``tones`` as they are seen."""
    from utils.retouch import _to_dtype
    if tones is not None:
        return tones.shown(np.asarray(pixels))
    pixels = _to_dtype(np.asarray(pixels), np.uint8)
    pixels = pixels[..., None] if pixels.ndim == 2 else pixels[..., :3]
    if channels is None or pixels.shape[2] == channels:
        return pixels
    return (cv2.cvtColor(np.ascontiguousarray(pixels), cv2.COLOR_BGR2GRAY)[..., None] if channels == 1
            else np.repeat(pixels, channels, axis=2))


def _overlap(frame, rows, columns):
    """The part of an area that a photo reaches, in pixels of the photo and of the area; ``None`` when there is none."""
    left, top = max(columns.start, frame.offset_x), max(rows.start, frame.offset_y)
    right, bottom = min(columns.stop, frame.offset_x + frame.width), min(rows.stop, frame.offset_y + frame.height)
    if left >= right or top >= bottom:
        return None
    return ((slice(top - frame.offset_y, bottom - frame.offset_y), slice(left - frame.offset_x, right - frame.offset_x)),
            (slice(top - rows.start, bottom - rows.start), slice(left - columns.start, right - columns.start)))


def _mirrored(part, place, shape):
    """``part`` of an area with its mirror image around it, as pictures go on when they are blurred."""
    if part.shape[:2] == tuple(shape):
        return part
    rows, columns = place
    return cv2.copyMakeBorder(part, rows.start, shape[0] - rows.stop, columns.start, shape[1] - columns.stop,
                              cv2.BORDER_REFLECT_101).reshape(*shape, *part.shape[2:])


def _photo_levels(frame, reader, valid, rows, columns, picture, tones=None):
    """One area of a photo, mirrored where the photo ends. ``None`` when it has nothing there."""
    if (overlap := _overlap(frame, rows, columns)) is None:
        return None
    inside, place = overlap
    part = _levels(reader[inside], picture.shape[2], tones)
    if valid is not None and not (known := np.asarray(valid[inside], bool)).all():
        if not known.any():
            return None
        part = np.where(known[..., None], part, picture[place])
    return _mirrored(part, place, picture.shape[:2])


def _counts(frame, valid, rows, columns, coarse):
    """Where the detail of a photo counts in one area; ``None`` for all of it.

    It does not count outside the photo, nor near places that alignment left empty, which have an edge that is not detail.
    """
    shape = rows.stop - rows.start, columns.stop - columns.start
    if (overlap := _overlap(frame, rows, columns)) is None:
        return np.zeros(shape, np.float32)
    inside, place = overlap
    counts = None
    if valid is not None and not (known := np.asarray(valid[inside], bool)).all():
        size = 2 * int(3 * coarse) + 1
        counts = cv2.erode(known.astype(np.uint8), np.ones((size, size), np.uint8), borderValue=1).astype(np.float32)
    if counts is not None and counts.shape == shape:
        return counts
    everywhere = np.zeros(shape, np.float32)
    everywhere[place] = 1 if counts is None else counts
    return None if everywhere.all() else everywhere


def _runs_out(part):
    """Whether alignment left an empty border in one area of a photo."""
    empty = ~part.any(axis=2) if part.ndim == 3 else part == 0
    corners = (empty[y, x] for y in (slice(0, 8), slice(-8, None)) for x in (slice(0, 8), slice(-8, None)))
    return any(corner.all() for corner in corners)


def _around(document, x, y):
    """The radius in which photos are compared around ``(x, y)``, and the rows and columns this takes."""
    radius = int(np.clip(document.diameter // 2, *_SPOT))
    pad = radius + _SEARCH_PAD
    return (radius, slice(max(0, int(y) - pad), min(document.height, int(y) + pad + 1)),
            slice(max(0, int(x) - pad), min(document.width, int(x) + pad + 1)))


def load_photo(document, x, y, index, *, cancelled=None):
    """Read what a stroke with one photo needs around ``(x, y)``, so that the stroke itself starts at once."""
    _radius, rows, columns = _around(document, x, y)
    for other in _with_neighbors(document, index):
        frame = document.frames[other]
        top, bottom = (min(frame.height, max(0, side - frame.offset_y)) for side in (rows.start, rows.stop))
        left, right = (min(frame.width, max(0, side - frame.offset_x)) for side in (columns.start, columns.stop))
        if top < bottom and left < right and not (cancelled is not None and cancelled()):
            document.photo_areas.read_wide(document, other, slice(top, bottom), slice(left, right), cancelled)
