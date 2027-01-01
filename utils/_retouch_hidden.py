"""What the Detail Brush adds when it chooses the photos itself.

Every place takes its detail from the photos that show it best. This is worked out in two steps.
The first adds what "Recover hidden detail" of OpenFocus B adds there. The second adds softer and
fainter detail beside near objects, and elsewhere what the clearest photos show beyond that. It
finds more, but also pieces that look out of place, so a stroke only uses it where the first step
has nothing left to add.

Both steps start from the result before any retouching. They are worked out for whole blocks and
kept, so what a stroke adds does not depend on where other strokes began.
"""
from __future__ import annotations

from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass, field
from functools import partial
from math import ceil, hypot
from threading import Lock

import numpy as np

from utils._retouch_changes import change_amount
from utils._retouch_detail import (
    _AREA, _AT_ONCE, _FAINT, _NOISE, _SIZES, _AreaReader, _blur, _counts, _dot, _fine, _free_memory, _levels, _mirrored, _overlap,
    _photo_levels, _ramp, _readers, _runs_out, _SPOT, _wanted, _Tiles, coarsest, reach, stroke_start,
)

RECOVERED, CLEAREST = STEPS = 1, 2

_BLOCK = 512                # pixels; whole tiles of a stroke
_PAD = 64                   # least number of pixels around a block that its detail depends on
_MARGIN = 40                # pixels around a block that are kept with it
_KEPT_BLOCKS = 32
_KEPT_MASKED = 256 << 20    # bytes kept for the second step where masks left photos out
_WIDER, _AGREE = 8.0, (0.2, 0.4)    # area over which neighboring photos have to agree as well, and the share of the detail
_PEAK = 4                   # how strongly the photo with the clearest detail wins
_VISIBLE = 1.0              # squared levels of fine detail at the start of a stroke that make the first step worth it
_LEAST = 0.3                # the same for the second step; grain stays below
_SOFT = (1.5, 4.)           # blurs whose difference is softer detail; hardly any grain is left in it
_NEAR = 100                 # pixels around the start of a stroke in which missing detail counts as well
_NEAR_AREA, _MORE = 6.0, 4  # area over which it is judged there, and how many times more of it is needed
_LEFT = 0.25                # share of the first step that has to be left for painting it again
_BARELY = 0.25              # levels below which nothing is added in the whole picture
_OTHER = (1.0, 2.0)         # detail painted there before, over what would be added, from which nothing is added


@dataclass
class _Block:
    top: int
    left: int
    added: list = field(default_factory=list)       # what each step adds, with the margin
    recovery: object = None                         # what the second step needs from the first
    recovered: object = None
    masked: dict = field(default_factory=dict)      # the same from fewer photos, where masks left the others out

    def masked_bytes(self):
        """Memory that is kept for the second step where masks left photos out."""
        def size(held):
            if isinstance(held, dict):
                return sum(map(size, held.values()))
            return sum(map(size, held)) if isinstance(held, (list, tuple)) else getattr(held, 'nbytes', 0)
        return sum(size([block.added, block.recovered, getattr(block.recovery, '__dict__', None)])
                   for block in self.masked.values() if block is not None)


def _stopped(cancelled):
    if cancelled is not None and cancelled():
        raise InterruptedError('Detail search cancelled')


def _still_missing(picture, before, parts, strength, coarse):
    """What is left to add to ``picture``; it was ``before`` when the ``parts`` were worked out for it."""
    change = picture - before
    if not change.any():
        return sum(parts[1:], parts[0]) * np.float32(strength)
    added = np.zeros_like(picture)
    change -= _blur(change, coarse)
    for part in parts:
        have = np.maximum(_blur(_dot(change, part), _AREA) / (_blur(_dot(part, part), _AREA) + np.float32(_FAINT)), 0)
        added += part * np.maximum(np.float32(strength) - have, 0)[..., None]
        change = change - part * have[..., None]
    other, new = (np.sqrt(np.maximum(_blur(_dot(fine, fine), _AREA), 0)) for fine in (_fine(change), _fine(added)))
    return added * (1 - _ramp(other / (new + np.float32(_NOISE)), _OTHER))[..., None]


def _clearest(picture, photos, count, coarse, doubt, cancelled):
    """The detail that ``picture`` lacks, at every place from the photos that show it best.

    ``photos(index)`` gives a photo and where it counts, and
    ``doubt(index, photo, fine)`` how surely what it shows does not belong there, from 0 to 1.
    """
    own, smooth, layers = _fine(picture), picture, []
    for sigma in (*_SIZES, coarse):
        softer = _blur(picture, sigma)
        layers.append((sigma, min(2 * sigma + 1, 2 * _AREA), smooth - softer))
        smooth = softer
    total, weight = np.zeros_like(picture), np.zeros(picture.shape[:2], np.float32)
    held, scope = {}, copy_context()

    def read(index):
        photo, counts = photos(index)
        return photo, counts, None if photo is None else _fine(photo)

    def one(index):
        photo, counts, seen = held[index]
        if photo is None or (cancelled is not None and cancelled()):
            return None
        near = [held[other][2] for other in (index - 1, index + 1) if other in held and held[other][0] is not None]
        wanted = _wanted(picture, photo, 1., picture, near, (seen, own))
        if counts is not None:
            wanted = wanted * counts
        if wanted.max() <= 0:
            return None
        if near:        # the clearest of many photos may be the one whose noise is like its neighbor's by chance
            shared = np.maximum.reduce([_blur(_dot(seen, other), _WIDER) for other in near])
            wanted = wanted * _ramp(shared / (_blur(_dot(seen, seen), _WIDER) + np.float32(_FAINT)), _AGREE)
        wanted = wanted * (1 - doubt(index, photo, seen))
        share = (np.maximum(_blur(_dot(seen, seen), _AREA), 0) * wanted * wanted / 100) ** _PEAK
        added, smooth = np.zeros_like(picture), photo
        for sigma, area, has in layers:
            softer = _blur(photo, sigma)
            shows = smooth - softer
            have = _blur(_dot(shows, has), area) / (_blur(_dot(shows, shows), area) + np.float32(_FAINT))
            added += shows * np.maximum(wanted - np.maximum(have, 0), 0)[..., None]
            smooth = softer
        return added * share[..., None], share

    with ThreadPoolExecutor(_AT_ONCE) as pool:
        for start in range(0, count, _AT_ONCE):
            _stopped(cancelled)
            stop = min(start + _AT_ONCE, count)
            wanted = range(max(0, start - 1), min(count, stop + 1))
            held = {index: held[index] for index in wanted if index in held}
            missing = [index for index in wanted if index not in held]
            held.update(zip(missing, pool.map(lambda index: scope.copy().run(read, index), missing)))
            for found in pool.map(one, range(start, stop)):
                if found is not None:
                    total += found[0]
                    weight += found[1]
    _stopped(cancelled)
    return total / np.maximum(weight, np.float32(1e-20))[..., None]


class HiddenDetail:
    """The hidden detail of a document, block by block. The document owns this, so nothing here refers to it."""

    changed_share = 0.          # of the picture, by the last step for the whole of it

    def __init__(self):
        self._blocks, self._near_last, self._lock = OrderedDict(), None, Lock()
        self._in_vain = deque(maxlen=32)        # points of the latest strokes for which the first step had nothing

    # -- which blocks -----------------------------------------------------------------------------

    @staticmethod
    def _under(document, x, y, radius):
        """Blocks that a dab touches."""
        rows, columns = (range(max(0, int(side - radius) - 1) // _BLOCK, min(limit - 1, int(side + radius) + 2) // _BLOCK + 1)
                         for side, limit in ((y, document.height), (x, document.width)))
        return [(row, column) for row in rows for column in columns]

    def along(self, document, *points):
        """Blocks that a stroke through ``points`` touches."""
        radius, blocks = document.diameter / 2, dict.fromkeys(self._under(document, *points[0], document.diameter / 2))
        for (x, y), (to_x, to_y) in zip(points, points[1:]):
            parts = max(1, ceil(hypot(to_x - x, to_y - y) / 64))
            for part in range(1, parts + 1):
                blocks.update(dict.fromkeys(self._under(
                    document, x + (to_x - x) * part / parts, y + (to_y - y) * part / parts, radius)))
        return list(blocks)

    def ready(self, step, blocks):
        return all(block in self._blocks and len(self._blocks[block].added) >= step for block in blocks)

    def added_nothing(self, stroke):
        """Take note of a stroke that changed nothing, so that the next one there uses the second step."""
        if stroke.get('detail_step') == RECOVERED:
            self._in_vain.append(np.array(stroke['points'], np.float32))

    def in_vain(self, x, y, radius):
        """Whether a stroke by the first step changed nothing around this place."""
        return any((np.hypot(*(points - (x, y)).T) <= radius).any() for points in self._in_vain)

    # -- working them out -------------------------------------------------------------------------

    @staticmethod
    def has_recovery(document, photos=None):
        """Whether the first step can be used: it needs the depth that OpenFocus B merged the photos by."""
        from fusion_methods._openfocus_recover import DetailRecovery
        depth = getattr(document.context, 'rendered_depth', None)
        return (depth is not None and document.context.algorithm == 'openfocus_b'
                and DetailRecovery.can_judge(document.frame_count if photos is None else photos, depth.index.shape))

    def near_last(self, document, cancelled=None):
        """Whether the last photo has the nearest focus. Where the files do not tell, it is the end that the merge began with."""
        if self._near_last is None:
            from core.focus_order import frames_near_last
            told = frames_near_last([frame.image for frame in document.context.frames], cancelled=cancelled)
            self._near_last = bool(document.context.rendered_depth.reverse_order if told is None else told)
        return self._near_last

    def restore_near_last(self, value):
        """Take over what was found before the document was saved; its photos may not tell any more."""
        self._near_last = value

    def _recovery(self, document, rows, columns, cancelled=None, allowed=None):
        """The first step for one area, and the photos that it needs; ``allowed`` are the only ones it may use."""
        from fusion_methods._openfocus_recover import DetailRecovery
        depth, count, first = document.context.rendered_depth, document.frame_count, document.frames[0]
        near_last = self.near_last(document, cancelled)
        left, top, width, height = depth.valid_rect
        inside = np.ix_(np.clip(np.arange(rows.start, rows.stop) - first.offset_y, top, top + height - 1),
                        np.clip(np.arange(columns.start, columns.stop) - first.offset_x, left, left + width - 1))
        share = np.clip(np.asarray(depth.index[inside], np.float32), 0, 1)
        place = (1 - share if depth.reverse_order else share) * (count - 1)
        if allowed is not None:         # places between two photos that it may use, as the masked part was merged
            count = len(allowed)
            place = np.interp(place, allowed, np.arange(count, dtype=np.float32)).astype(np.float32)
        step = 65535 // (count - 1)
        codes = np.rint(place * step).astype(np.uint16)
        used = codes // step
        needed = range(min(count, int(used.max()) + 2)) if near_last else range(max(0, int(used.min()) - 1), count)
        return DetailRecovery(codes, step, count, near_last, (document.height, document.width)), needed

    def prepare(self, document, step, blocks, cancelled=None, progress=None, *, soon=()):
        """Work out ``blocks``; raises ``InterruptedError`` when it is cancelled.

        The photos are read once for all of them and for the blocks that may follow ``soon``.
        """
        together = [*soon, *(block for block in blocks if not self.ready(step, [block]))]
        for block in blocks:
            _stopped(cancelled)
            with self._lock:
                if self.ready(step, [block]):
                    self._blocks.move_to_end(block)
                    continue
            made = self._worked_out(document, step, *block, cancelled, progress, together, self._blocks.get(block))
            self._leave_out(document, step, block, made, cancelled, progress, together)
            _stopped(cancelled)         # a search that was given up must not push out what the next one needs
            with self._lock:
                self._blocks[block] = made
                self._blocks.move_to_end(block)
                while len(self._blocks) > max(_KEPT_BLOCKS, len(blocks)):
                    self._blocks.popitem(last=False)
                left = _KEPT_MASKED
                for kept in reversed(self._blocks.values()):
                    if (left := left - kept.masked_bytes()) < 0:
                        kept.masked = {}        # worked out again if the second step is used there

    def _leave_out(self, document, step, place, made, cancelled, progress, together):
        """Where masks kept photos out of the result, take only what the others add there."""
        rows, columns = (slice(start, start + side) for start, side in zip((made.top, made.left), made.added[0].shape))
        for allowed, where in left_out(document, rows, columns):
            inside = _bounds(where)
            fewer = made.masked[allowed] = (None if len(allowed) < 2 else self._worked_out(
                document, step, *place, cancelled, progress, together, made.masked.get(allowed), allowed, _moved(inside, made.top, made.left)))
            for added, part in zip(made.added, made.added if fewer is None else fewer.added):
                added[inside][where[inside]] = 0 if fewer is None else part[where[inside]]
        if step == CLEAREST:
            made.masked = {}            # no later step needs it

    def _worked_out(self, document, step, row, column, cancelled, progress, together, block=None, allowed=None, only=None):
        """One block, from what it has of the steps before, or the part ``only`` of it; ``allowed`` are the only photos that it may use."""
        from fusion_methods._openfocus_recover import cell_size
        coarse, cell = coarsest(document.height, document.width), cell_size(document.height, document.width)
        pad = max(_PAD, reach(coarse))
        rows, columns = (slice(max(0, place * _BLOCK - pad) // cell * cell, min(limit, (place + 1) * _BLOCK + pad))
                         for place, limit in ((row, document.height), (column, document.width)))
        if only is not None:
            rows, columns = (slice(max(side.start, (part.start - pad) // cell * cell), min(side.stop, part.stop + pad))
                             for side, part in zip((rows, columns), only))
        soon = [slice(max(0, min(places) * _BLOCK - pad - cell), (max(places) + 1) * _BLOCK + pad) for places in zip(*together)]
        areas, scope = document.photo_areas, copy_context()
        areas.measure(document, cancelled)
        tones = areas.tones(document)
        picture = _levels(np.array(document.base[rows, columns]), None, tones)
        which = range(document.frame_count) if allowed is None else allowed

        def load(photos):
            """Read the photos that are needed, as many as can be kept; this takes most of the time."""
            photos = [which[index] for index in photos[:areas.holds(document, rows, columns)]]

            def one(index):
                if cancelled is None or not cancelled():
                    frame = document.frames[index]
                    inside = [slice(max(0, side.start - offset), min(size, side.stop - offset)) for side, offset, size in (
                        (rows, frame.offset_y, frame.height), (columns, frame.offset_x, frame.width))]
                    if all(side.stop > side.start for side in inside):
                        areas.read_wide(document, index, *inside, cancelled, soon=[
                            slice(side.start - offset, side.stop - offset) for side, offset in zip(soon, (frame.offset_y, frame.offset_x))])
            with ThreadPoolExecutor(_readers(document)) as pool:
                for done, _ in enumerate(pool.map(lambda index: scope.copy().run(one, index), photos), 1):
                    if progress is not None and (cancelled is None or not cancelled()):
                        progress(done, len(photos))
            _stopped(cancelled)

        def photo(index):
            index = which[index]
            part = _photo_levels(document.frames[index], _AreaReader(document, index), _known(document.frames[index]),
                                 rows, columns, picture, tones)
            return picture if part is None else part

        def photo_and_worth(index):
            """A photo, and where it counts: away from the places that alignment left empty."""
            index = which[index]
            frame = document.frames[index]
            valid = _known(frame)
            part = _photo_levels(frame, _AreaReader(document, index), valid, rows, columns, picture, tones)
            if part is None or (valid is None and frame.aligned and _runs_out(part)):
                return None, None
            return part, _counts(frame, valid, rows, columns, coarse)

        if block is None:
            block = (_Block(max(0, row * _BLOCK - _MARGIN), max(0, column * _BLOCK - _MARGIN)) if only is None
                     else _Block(only[0].start, only[1].start))
            block.recovered = np.zeros_like(picture)
            if self.has_recovery(document, len(which)):
                block.recovery, needed = self._recovery(document, rows, columns, cancelled, allowed)
                load(needed)
                block.recovery.keeps_setting = True
                full = block.recovery.apply(picture.copy(), lambda index: (photo(index), 256), lambda: _stopped(cancelled))
                block.recovered = full - picture
                if (counts := _reached(document, [which[index] for index in needed], rows, columns, coarse)) is not None:
                    block.recovered *= counts[..., None]
            block.added = [self._kept(block, block.recovered, rows, columns, only)]
        else:
            block = _Block(block.top, block.left, list(block.added), block.recovery, block.recovered, dict(block.masked))
        if step == CLEAREST:
            load(range(len(which)))
            start, softer, doubt = picture + block.recovered, 0, lambda *_: 0
            if block.recovery is not None:
                from fusion_methods._openfocus_recover_soft import add_softer, doubtful
                softer = add_softer(block.recovery, start.copy(), picture, lambda index: (photo(index), 256), lambda: _stopped(cancelled)) - start
                if (counts := _reached(document, which, rows, columns, coarse)) is not None:
                    softer *= counts[..., None]
                start, doubt = start + softer, partial(doubtful, block.recovery)
            more = _clearest(start, photo_and_worth, len(which), coarse, doubt, cancelled)
            block.added.append(self._kept(block, more + softer, rows, columns, only))
            block.recovery = block.recovered = None
        return block

    @staticmethod
    def _kept(block, added, rows, columns, only=None):
        height, width = (_BLOCK + 2 * _MARGIN,) * 2 if only is None else (side.stop - side.start for side in only)
        top, left = block.top - rows.start, block.left - columns.start
        return added[top:top + height, left:left + width].astype(np.float16)

    # -- using them -------------------------------------------------------------------------------

    def added(self, document, step, rows, columns, block):
        """What each step up to ``step`` adds in one area that ``block`` covers."""
        while (kept := self._blocks.get(block)) is None or len(kept.added) < step:
            self.prepare(document, step, [block])
        return [part[rows.start - kept.top:rows.stop - kept.top, columns.start - kept.left:columns.stop - kept.left].astype(np.float32)
                for part in kept.added[:step]]


class _Known:
    """Reads where a photo has pixels like an image of them."""

    def __init__(self, coverage):
        self._coverage = coverage

    def __getitem__(self, key):
        return self._coverage.area(*key)


def _known(frame):
    """Where alignment left the photo pixels; ``None`` when that is everywhere or not known."""
    return None if frame.coverage is None else _Known(frame.coverage)


def left_out(document, rows, columns):
    """``(photos that may be used, where)`` for the places of an area from which masks kept photos out."""
    if (excluded := document.context.source_exclusions) is None:
        return []
    first = document.frames[0]
    return [(tuple(index for index in range(document.frame_count) if index not in photos), where) for photos, where in excluded.within(
        slice(rows.start - first.offset_y, rows.stop - first.offset_y), slice(columns.start - first.offset_x, columns.stop - first.offset_x))]


def _bounds(where):
    """The smallest area that holds every place ``where``."""
    return tuple(slice(int(found[0]), int(found[-1]) + 1) for found in (np.flatnonzero(where.any(axis=axis)) for axis in (1, 0)))


def _moved(area, top, left):
    return tuple(slice(side.start + by, side.stop + by) for side, by in zip(area, (top, left)))


def _reached(document, photos, rows, columns, coarse):
    """Where the detail of all these photos counts in one area; ``None`` for all of it."""
    counts = None
    for frame in (document.frames[index] for index in photos):
        if (one := _counts(frame, _known(frame), rows, columns, coarse)) is not None:
            counts = one if counts is None else np.minimum(counts, one, out=counts)
    return counts


class HiddenSource(_Tiles):
    """The result with its hidden detail added everywhere, worked out tile by tile where a stroke goes."""

    def __init__(self, document, step, strength, everywhere=None):
        super().__init__(document)
        self._step, self._strength, self._everywhere = step, strength / 100., everywhere

    def missing(self, x, y, size, *, untouched=False):
        """One tile with a margin: its area, the result there as it is seen, and what is left to add, or was at first."""
        document, tones = self._document, self._document.photo_areas.tones(self._document)
        rows, columns = (slice(max(0, side - _MARGIN), min(limit, side + size + _MARGIN))
                         for side, limit in ((y, document.height), (x, document.width)))
        parts = (document.hidden_detail.added(document, self._step, rows, columns, (y // _BLOCK, x // _BLOCK))
                 if self._everywhere is None else [self._everywhere[rows, columns].astype(np.float32)])
        start = document.base[rows, columns] if untouched else stroke_start(document, rows, columns)
        picture = _levels(np.array(start), None, tones)
        before = _levels(np.array(document.base[rows, columns]), None, tones)
        return rows, columns, start, picture, _still_missing(picture, before, parts, self._strength, self._coarse)

    def _tile(self, x, y, size):
        rows, columns, start, picture, added = self.missing(x, y, size)
        return self._cut(start, picture, np.clip(picture + added, 0, 255), rows, columns, x, y, size)


def _soft(picture):
    return _blur(picture, _SOFT[0]) - _blur(picture, _SOFT[1])


def _fine_missing(source, rows, columns, size=_fine, **options):
    """Fine part of what is left to add in one area, or its part of another ``size``."""
    from utils.retouch import TILE
    fine = np.zeros((rows.stop - rows.start, columns.stop - columns.start, 1), np.float32)
    for y in range(rows.start // TILE * TILE, rows.stop, TILE):
        for x in range(columns.start // TILE * TILE, columns.stop, TILE):
            down, across, _start, _picture, added = source.missing(x, y, TILE, **options)
            part = size(added)
            if fine.shape[2] != part.shape[2]:
                fine = np.zeros((*fine.shape[:2], part.shape[2]), np.float32)
            top, bottom = max(rows.start, y), min(rows.stop, y + TILE)
            left, right = max(columns.start, x), min(columns.stop, x + TILE)
            fine[top - rows.start:bottom - rows.start, left - columns.start:right - columns.start] = (
                part[top - down.start:bottom - down.start, left - across.start:right - across.start])
    return fine


def find_detail(document, x, y, cancelled=None, progress=None):
    """What a stroke from ``(x, y)`` should use: the photo it takes most from, and the step.

    ``None`` means that nothing is left to add there or near it, so that a stroke may also begin on
    the sharp object beside a blurry place. The second step is used where the first has been painted,
    with or without an effect, or has nothing to add. A blurry place that the first has nothing for gets the second right away,
    even when the first has something to add near it.
    """
    hidden = document.hidden_detail
    radius = int(np.clip(document.diameter // 2, *_SPOT))

    def around(distance):
        return tuple(slice(max(0, int(side) - distance), min(limit, int(side) + distance + 1))
                     for side, limit in ((y, document.height), (x, document.width)))

    dab, wide = around(radius), around(max(radius, _NEAR))
    down, across = np.ogrid[dab]
    edge = np.clip((np.hypot(across - x, down - y) / radius - document.hardness) / max(1 - document.hardness, .01), 0, 1)
    under = ((1 + np.cos(np.pi * edge)) / 2).astype(np.float32)
    under *= under / max(float(np.square(under).sum()), 1e-6)
    painted = hidden.in_vain(x, y, radius) or not np.array_equal(document.working[dab], document.base[dab])
    steps = STEPS if hidden.has_recovery(document) else (CLEAREST,)

    def lacking(source):
        """Softer detail that is left to add, where the picture itself shows less than that."""
        tones = document.photo_areas.tones(document)
        added, own = _fine_missing(source, *dab, size=_soft), _soft(_levels(np.array(document.working[dab]), None, tones))
        added, own = (_blur(_dot(part, part), _AREA) for part in (added, own))
        return float((added * (added > own) * under).sum())

    def found(step, place, blurry=False):
        near = hidden._under(document, x, y, max(radius, _NEAR))
        hidden.prepare(document, step, hidden._under(document, x, y, radius) if place is dab else near, cancelled, progress, soon=near)
        source = HiddenSource(document, step, document.detail_strength)
        fine = _fine_missing(source, *place)
        power, least = _dot(fine, fine), _VISIBLE if step == RECOVERED else _LEAST
        if place is dab:
            weights, left = under, float((power * under).sum())
            enough = left >= least and not blurry or step == CLEAREST and lacking(source) >= least
            if enough and painted and step == RECOVERED:        # a little is always left where a stroke ended
                fresh = _fine_missing(source, *place, untouched=True)
                enough = left >= _LEFT * float((_dot(fresh, fresh) * under).sum())
        else:
            power = _blur(power, _NEAR_AREA)
            weights, enough = power / max(float(power.sum()), 1e-6), power.max() >= _MORE * least
        if not enough:
            return None
        hidden.prepare(document, step, hidden.along(document, (x, y)), cancelled, progress)
        return _main_photo(document, *place, fine, weights), step

    try:
        first = [(RECOVERED, dab)] if painted else [(RECOVERED, dab), (RECOVERED, wide)]
        for step, place in (*(first if RECOVERED in steps else ()), (CLEAREST, dab), (CLEAREST, wide)):
            if (choice := found(step, place)) is not None:
                here = found(CLEAREST, dab, True) if step == RECOVERED and place is wide else None
                return here or choice
    except InterruptedError:
        pass
    return None


def _recovered_everywhere(document, cancelled, progress):
    """What the first step adds in the whole picture, or ``None`` when that is nothing."""
    from core.frame_resolution_cache import borrow_retained_frame
    from core.source_frames import borrow_frame_region
    height, width = document.height, document.width
    everything, areas = (slice(0, height), slice(0, width)), document.photo_areas
    areas.measure(document, cancelled)
    tones, own_scale = areas.tones(document), 1 if document.base.dtype == np.uint16 else 256
    strips = [slice(top, min(height, top + _BLOCK)) for top in range(0, height, _BLOCK)]
    recovery, needed = document.hidden_detail._recovery(document, *everything, cancelled)
    recovery.fit(_free_memory() - height * width * 18, *_photo_bytes(document), 1 if document.base.ndim == 2 else 3)

    def seen(rows):
        return _levels(np.array(document.base[rows]), None, tones)

    def photo(index):
        """A photo as it is seen, with the factor that turns it into 16-bit codes; it is mirrored where it ends."""
        frame = document.frames[index]
        if (overlap := _overlap(frame, *everything)) is None:
            return np.array(document.base), own_scale
        inside, place = overlap
        with borrow_frame_region(borrow_retained_frame(frame.image), inside, should_cancel=cancelled) as region:
            pixels = areas.matched(document, index, np.array(region))
        if pixels.dtype != document.base.dtype or pixels.shape[2:] != document.base.shape[2:]:
            picture = np.concatenate([seen(rows) for rows in strips])
            return _photo_levels(frame, _AreaReader(document, index), _known(frame), *everything, picture, tones), 256
        if (known := _known(frame)) is not None and not (known := np.asarray(known[inside], bool)).all():
            pixels = np.where(known.reshape(*known.shape, *(1,) * (pixels.ndim - 2)), pixels, document.base[place])
        pixels = _mirrored(pixels, place, (height, width))
        if tones is not None:
            for strip in strips:
                pixels[strip] = tones.shown_codes(pixels[strip])
        return pixels, own_scale

    picture = np.concatenate([seen(rows) for rows in strips])
    recovery.apply(picture, photo, lambda: _stopped(cancelled), progress or (lambda _share: None))
    added = np.empty(picture.shape, np.float16)
    for rows in strips:
        added[rows] = picture[rows] - seen(rows)
    if (counts := _reached(document, needed, *everything, coarsest(height, width))) is not None:
        added *= counts[..., None]
    _leave_out_everywhere(document, added, cancelled, progress)
    return added if added.any() else None


def _leave_out_everywhere(document, added, cancelled, progress):
    """Where masks kept photos out of the result, take only what the others add there, as a stroke would."""
    if document.context.source_exclusions is None:
        return
    hidden = document.hidden_detail
    blocks = [(row, column) for row in range(ceil(document.height / _BLOCK)) for column in range(ceil(document.width / _BLOCK))]
    areas = [tuple(slice(place * _BLOCK, min(limit, (place + 1) * _BLOCK)) for place, limit in zip(block, added.shape)) for block in blocks]
    masked = [(block, area) for block, area in zip(blocks, areas) if left_out(document, *area)]
    for done, (block, area) in enumerate(masked, 1):
        for allowed, where in left_out(document, *area):
            _stopped(cancelled)
            inside, part = _bounds(where), 0
            if hidden.has_recovery(document, len(allowed)):
                part = hidden._worked_out(document, RECOVERED, *block, cancelled, None, [other[0] for other in masked], None, allowed,
                                          _moved(inside, area[0].start, area[1].start)).added[0][where[inside]]
            added[area][inside][where[inside]] = part
        if progress is not None:
            progress(done / len(masked))


def _photo_bytes(document):
    """Memory that one photo takes, which is always a copy, and that reading it takes."""
    from fusion_methods._openfocus_recover_photos import photo_bytes
    held, read = photo_bytes([frame.image for frame in document.frames], document.base.shape)
    held = max(held, document.base.nbytes)
    return held, read + 2 * held            # it may be made as bright as the others


def _working_bytes(document):
    """Least memory that the first step takes in the whole picture."""
    from fusion_methods._openfocus_recover_photos import needs
    (held, read), shape = _photo_bytes(document), document.base.shape
    return needs(shape, 1 if len(shape) == 2 else 3)[0] + 2 * held + read + document.height * document.width * 18


def recover_everywhere(document, cancelled=None, progress=None):
    """Add what the first step adds in the whole picture, as one step that can be undone; returns the status."""
    from core.registration import RegistrationCancelled
    from core.resource_policy import heavy_job, require_memory
    from utils.retouch import TILE, _dtype_max
    if not document.hidden_detail.has_recovery(document):
        return 'unsupported'
    if document._cursor >= 100000:
        document.last_status = 'record_limit'
        return 'record_limit'
    height, width, strength = document.height, document.width, document.detail_strength
    try:
        with heavy_job(cancelled):
            require_memory(_working_bytes(document))
            added = _recovered_everywhere(document, cancelled, progress)
        if added is None:
            return 'empty'
        source = HiddenSource(document, RECOVERED, strength, added)
        most, whole_numbers = np.float32(_dtype_max(document.working.dtype) / 255), document.working.dtype.kind in 'iu'
        tones, changed = document.photo_areas.tones(document), [0]

        def tile(area, now):
            if np.abs(added[area]).max() * strength / 100 < _BARELY:
                return now
            new = source._tile(area[1].start, area[0].start, TILE)
            new = np.clip(new * most, 0, 255 * most)
            new = (np.rint(new) if whole_numbers else new).astype(now.dtype)
            seen = (np.ascontiguousarray(np.rint(_levels(picture, None, tones)).astype(np.uint8)) for picture in (now, new))
            if (amount := change_amount(*seen)) is not None:
                changed[0] += np.count_nonzero(amount > .5)
            return new
        status = document._run_tile_transaction(tile, {'type': 'recover_detail', 'strength': strength}, cancelled=cancelled,
                                                progress=None if progress is None else lambda share, _text: progress(share))
        document.hidden_detail.changed_share = changed[0] / (height * width) if status == 'committed' else 0.
        return status
    except (InterruptedError, RegistrationCancelled):
        return 'cancelled'


def _main_photo(document, rows, columns, fine, spot):
    """The photo whose detail is most like what is added."""
    tones, best, masked = document.photo_areas.tones(document), (0., document.frame_index), left_out(document, rows, columns)
    for index in range(document.frame_count):
        counts = spot * ~np.logical_or.reduce([where & (index not in allowed) for allowed, where in masked]) if masked else spot
        if masked and not counts.any():
            continue
        frame = document.frames[index]
        inside = (slice(rows.start - frame.offset_y, rows.stop - frame.offset_y),
                  slice(columns.start - frame.offset_x, columns.stop - frame.offset_x))
        if document.photo_areas.has(index, *inside):
            seen = _fine(_levels(document.photo_areas.read(document, index, *inside), fine.shape[2], tones))
            like = float((_dot(seen, fine) * counts).sum()) / (float((_dot(seen, seen) * counts).sum()) + _FAINT) ** .5
            best = max(best, (like, index))
    return best[1]
