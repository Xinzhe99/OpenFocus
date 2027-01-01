"""A gentler look for background detail beside near objects, for painting a place a second time.

``DetailRecovery`` only adds detail that both neighboring photos show and that clearly stands out
from noise. In a dark place behind a wide blur little passes that: the background may only be
sharp in the last photo of the stack, which has a single neighbor, and what shows through is weak.

Here detail is split into three sizes, and each size counts as far as one neighboring photo shares
it. That lets softer detail through, and would let through more that is not detail:

* Noise, which is stronger where a photo is brighter. The brightness of the blur sets how much
  detail may be noise, and photos have to agree over a wider area too.
* Shapes in the blur itself. They look the same in neighboring photos, but only their coarse part
  does. So coarse detail needs fine detail in the same place that the photos agree on.
"""
from __future__ import annotations

import cv2
import numpy as np

from core.frame_storage import create_transient_frame
from fusion_methods._openfocus_recover import (
    _LOCAL, _OPEN, _PAD, _PEAK, _REACH, _RIM_PAD, _UNIT, _blur, _color, _dot, _halved, _ramp, _times,
)

# Each of these has a value for fine, middle and coarse detail.
_AREA = (3., 5., 8.)        # pixels over which detail is compared
_WIDER = (16., 12., 12.)    # pixels over which the photos have to agree as well
_NOISE = (.8, .4, .3)       # detail in 8-bit levels that may be noise in a dark place
_AGREE_WIDELY = ((.08, .18), (.12, .3), (.2, .4))   # share that a neighboring photo has to show over the wider area
_WORTH = (1., 1., .5)       # how much it counts in the strength of detail
_PICK = (4., 1., 0.)        # how much it counts in the choice of the photo

_SPLIT = (1.1, 3.)          # blurs in pixels that divide the sizes
_COARSE = 1.6               # cells; structure coarser than this is not detail
_BRIGHT = 60.               # level of the blur at which noise may be twice as strong
_CERTAIN = (1., 3.)         # fine detail of a photo over what may be noise, from which it is taken as it is
_AGREE = (.02, .15)         # share that a neighboring photo has to show in the place itself
_LEAD = 3.                  # times the shared detail that a photo's own detail counts in the choice of the photo
_SHARP = (.02, .06)         # shared fine detail over shared coarse detail; the shapes of a blur stay below
_CALM = 2.                  # half pixels over which the outline of a near object is left out gradually
_GAIN = 3.                  # most that hidden detail is strengthened
_EVEN = 6.                  # cells along a rim over which the added detail has to change
_SPREAD = 5.                # pixels over which the strength is compared with what the picture has
_FAINT, _HAS = .25, .35     # squared strength that is too little, and levels added to what the picture has
_STRONGER = (.6, 1.1)       # detail over what the picture has there already
_DARKER = .5                # most that a place gets darker, as a share of the brightness around it
_ALONG = (.3, .55)          # share of the detail that has to be left without what is constant along the rim


def _noise(light):
    """How many times more noise a photo has where it has this brightness, in squared levels."""
    return (1 + (light / np.float32(_BRIGHT)) ** 2) ** 2


def _sizes(picture, coarse):
    """Fine, middle and coarse detail of a picture; ``coarse`` is the picture without detail."""
    softer = [_blur(picture, sigma).reshape(picture.shape) for sigma in _SPLIT]
    return picture - softer[0], softer[0] - softer[1], softer[1] - coarse


def doubtful(recovery, index, photo, fine):
    """How surely what a photo, in 8-bit levels, shows at every pixel does not belong there, from 0 to 1.

    It may be a near object's own outline. On the object, a photo that is focused behind it shows the
    background shining through its blur. Beside the object, faint detail may be noise, which the
    bright blur makes stronger. ``fine`` is the photo's fine detail.
    """
    setting = recovery.setting
    if setting is None:
        return np.float32(0)
    everywhere = tuple(slice(0, side) for side in recovery.shape)
    light = recovery._cells(photo).reshape(*recovery.grid_shape, photo.shape[2]).max(axis=2)
    noise = _noise(recovery._enlarge(_blur(light, _COARSE), everywhere)) * np.float32(_NOISE[0] ** 2)
    weak = 1 - _ramp(np.maximum(_blur(_dot(fine, fine), _AREA[0]), 0) / noise, _CERTAIN)
    around = cv2.dilate(setting['band'], cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * _REACH + 1,) * 2))
    on_object = around * (setting['depth'] < setting['middle']) * _ramp(recovery.from_near(index) - setting['middle'], (0., 2.))
    on_object, beside = (np.clip(recovery._enlarge(grid, everywhere) * 2, 0, 1) for grid in (on_object, setting['band']))
    taken = setting['subject'].astype(np.float32) / 255
    return np.maximum(recovery.outlines(photo), taken * on_object + (1 - taken) * beside * weak)


def add_softer(recovery, output, before, photo, cancel=lambda: None):
    """Add what ``recovery`` left out to ``output``, in place, and return it.

    ``recovery`` has been applied to ``before``, with its setting kept, and that gave ``output``.
    """
    setting = recovery.setting
    if setting is None:
        return output
    total, weight, strength = _collect(recovery, setting, recovery.photos(photo), output, cancel)
    correction, share = _finish(recovery, setting, output, before, total, weight, strength, cancel)
    recovery._drop_lone(correction, share, setting)
    recovery.add(output, correction, share, setting)
    return output


def _collect(recovery, setting, photos, output, cancel):
    """Weighted sum of the photos' softer detail, the weights and the strongest detail of every place."""
    cell, count = recovery.cell, recovery.count
    channels = _color(output[:1, :1]).shape[2]
    total = create_transient_frame((*recovery.shape, channels), np.float32)
    total[...] = 0
    weight, strength = (np.zeros(tuple(side // 2 for side in recovery.shape), np.float32) for _ in range(2))
    lowest = [float(recovery._part(setting['middle'], area).min()) for area in setting['tiles']]

    def search(place, group, held, views):
        area = setting['tiles'][place]
        start = max(group.start, int(np.floor(lowest[place])))
        if start >= group.stop:
            return
        wide, inner = recovery._around(area, _PAD)
        small, small_inner, here = (tuple(slice(side.start // 2, side.stop // 2) for side in part) for part in (wide, inner, area))
        size = tuple(side.stop - side.start for side in area)[::-1]
        free = (1 - setting['subject'][wide].astype(np.float32) / 255) ** 2
        free_small = _halved(free)
        known = [np.maximum(_blur(free_small, sigma / 2), 1e-3) for sigma in _AREA]

        def grid(name):
            return recovery._enlarge(setting[name], wide, cell // 2)

        depth, band, differ, backdrop, power = (grid(name) for name in ('middle', 'band', 'differ', 'backdrop', 'square'))
        across, down = recovery._outward(setting['away'], small)
        detail = {}

        def sizes(index):
            if index not in detail:
                part = recovery._levels(held[index], wide)
                cells = cv2.resize(part, None, fx=1 / cell, fy=1 / cell, interpolation=cv2.INTER_AREA)
                coarse = cv2.resize(_blur(cells, _COARSE), part.shape[1::-1], interpolation=cv2.INTER_LINEAR)
                detail[index] = part, _sizes(part, coarse.reshape(part.shape))
            return detail[index]

        for index in range(start, group.stop):
            for old in [key for key in detail if key < index - 1]:
                del detail[old]
            beyond = _ramp(index - depth, (0., 2.))
            if not (beyond * band > 0).any():
                continue
            part, own = sizes(index)
            others = [sizes(other)[1] for other in (index - 1, index + 1) if 0 <= other < count]
            cover, light = (recovery._enlarge(grid_, wide, cell // 2) for grid_ in views[index])
            gain = np.minimum(1 / (1 - cover), np.float32(_GAIN)) * _ramp(1 - cover, _OPEN)
            noise = _noise(light)
            power_own = [_halved(_dot(size_, size_) * free) for size_ in own]
            power_both = [[_halved(_dot(size_, other[at]) * free) for other in others] for at, size_ in enumerate(own)]

            def most(at, sigma):
                return np.maximum.reduce([_blur(both, sigma / 2) for both in power_both[at]])

            sharp = _ramp(most(0, _WIDER[0]) / (np.maximum(most(2, _WIDER[0]), 0) + np.float32(.05)), _SHARP)
            clear, pick, shares = 0, 0, []
            for at in range(3):
                has, least = _blur(power_own[at], _AREA[at] / 2) / known[at], np.float32(_NOISE[at] ** 2) * noise
                agrees = _ramp(most(at, _WIDER[at]) / (_blur(power_own[at], _WIDER[at] / 2) + np.float32(.05)), _AGREE_WIDELY[at])
                if at == 0:
                    sharp = sharp * agrees
                real = np.maximum(most(at, _AREA[at]) / known[at] - least, 0) * agrees * sharp
                shares.append(_ramp(real / (has + np.float32(.05)), _AGREE))
                clear = clear + real * np.float32(_WORTH[at])
                pick = pick + np.minimum(np.maximum(has - least, 0), np.float32(_LEAD) * real) * np.float32(_PICK[at])
            worth = gain * gain * beyond * _blur(1 - recovery._outline(part, differ, backdrop, power, across, down), _CALM)
            chosen = ((pick * worth / 100) ** _PEAK)[small_inner]
            if chosen.max() <= 0:
                continue

            def large(picture):
                return cv2.resize(picture, size, interpolation=cv2.INTER_LINEAR)

            added = sum(_times(size_[inner], large(share[small_inner])) for size_, share in zip(own, shares))
            total[area] += _times(added, large(chosen * gain[small_inner]))
            weight[here] += chosen
            np.maximum(strength[here], (clear * worth)[small_inner], out=strength[here])

    def view(index, held):
        cover, coarse = recovery._view(held[index], setting)
        return cover, _blur(coarse.max(axis=2), 1.)

    for group, held in photos.groups(max(0, int(np.floor(min(lowest)))), output.size * 2):
        cancel()
        views = dict(zip(group, recovery._each(lambda index: view(index, held), group)))
        recovery._each(lambda place: search(place, group, held, views), range(len(lowest)))
        views = None
    return total, weight, strength


def _finish(recovery, setting, output, before, total, weight, strength, cancel):
    """The correction in units of ``1 / _UNIT`` level, and how much of it every place gets."""
    correction = create_transient_frame(total.shape, np.int16)
    share_all, subject = np.zeros(recovery.shape, np.uint8), setting['subject']

    def one(area):
        cancel()
        if strength[tuple(slice(side.start // 2, side.stop // 2) for side in area)].max() <= 0:
            return
        wide, inner = recovery._around(area, _RIM_PAD)
        small = tuple(slice(side.start // 2, side.stop // 2) for side in wide)
        size = tuple(side.stop - side.start for side in wide)[::-1]
        taken = subject[wide].astype(np.float32) / 255
        free = (1 - taken) ** 2
        weights, off = free + np.float32(1e-3), _ramp(1 - taken, (.7, 1.))

        def soft(picture, sigma):
            return _times(_blur(_times(picture, weights), sigma).reshape(picture.shape), 1 / _blur(weights, sigma))

        def split(picture):
            shown = _color(np.asarray(picture[wide])).astype(np.float32)
            fine, middle, coarse = (soft(shown, sigma) for sigma in (*_SPLIT, _COARSE * recovery.cell))
            return (shown - fine, fine - middle, middle - coarse), coarse

        near = np.maximum(_blur(free, _SPREAD), 1e-3)
        found = _blur(cv2.resize(strength[small], size, interpolation=cv2.INTER_LINEAR) * free, _SPREAD) / near
        found = np.sqrt(np.maximum(found - np.float32(_FAINT), 0))
        added = total[wide] / np.maximum(cv2.resize(weight[small], size, interpolation=cv2.INTER_LINEAR), np.float32(1e-12))[..., None]
        added, left = recovery._without_even(added, taken, free, np.maximum(_blur(free, _LOCAL), 1e-3), _EVEN)
        there = recovery._enlarge(setting['band'], wide) * (1 - taken)

        def missing(sizes):
            """How much of the detail a picture with ``sizes`` gets."""
            has = sum(np.maximum(_blur(_dot(size_, size_) * free, _SPREAD), 0) / near * np.float32(worth) for size_, worth in zip(sizes, _WORTH))
            share = _ramp(found / (np.sqrt(has) + np.float32(_HAS)), _STRONGER) * _ramp(left, _ALONG)
            return _blur(_blur(share * free, _SPREAD) / near, 1.) * there

        # Sharp detail that the picture got before stays. Its coarse part is worked out anew,
        # because a strong piece in an empty place got a dark ring around it.
        now, level = split(output)
        fine_share = missing(now)
        share = np.maximum(missing(split(before)[0]), fine_share)
        coarse = soft(added, _SPLIT[1])
        added = _times(added - coarse - _times(now[0] + now[1], off), fine_share) + _times(coarse - _times(now[2], off), share)
        # Where the background has the color of the object, it is taken for its blur and strengthened too much.
        most = np.maximum(level * np.float32(_DARKER), np.float32(1e-3))
        added = np.where(added < 0, most * np.tanh(added / most), added)
        correction[area] = np.clip(np.rint(added[inner] * _UNIT), -32767, 32767)
        share_all[area] = np.rint(share[inner] * 255)

    recovery._each(one, setting['tiles'])
    return correction, share_all
