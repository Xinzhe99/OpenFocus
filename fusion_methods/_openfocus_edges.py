"""Sharper surroundings of near objects in OpenFocus B, with detail from OpenFocus C.

Method B shows one photo at each place. Beside a near object that is the near photo, in
which the background is blurry, and the object's own tips and hairs can fall between two
photos. Method C chooses the photos separately for fine and coarse structure, so it keeps
that detail, but it also spreads gray halos and loses contrast.

This step starts from the picture of Method B and takes only fine detail from the picture
of Method C, only where C clearly shows more of it. Color, brightness and everything
coarse stay as B merged them. Two rules keep C's faults out. Real detail shows at several
neighboring scales, while a halo is coarse and grain is fine, so a place counts only when
C shows more at both middle scales. And where C is much brighter than B, in any color, its
detail is part of a halo and is weakened in the same proportion.

Each place depends only on its surroundings (``_PAD`` pixels), so the picture is worked
out in tiles and does not depend on how it is divided.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import chain
import os

import cv2
import numpy as np

# Lengths in pixels of the picture.
_SCALES = (.8, 1.6, 3.2, 6.4)   # blurs that divide the picture into scales
_WINDOW = 1.5                   # area over which the strength of detail is judged, in blurs of its scale
_REACH, _SOFT = 9, 3.           # how far around such a place all scales may change
_TILE = 640
_PAD = 128                      # more than all blurs of a place add up to
_MIN_SIDE = 64
_AT_ONCE = 12                   # tiles worked on together
_ROWS_AHEAD = 3                 # rows of tiles begun before the first of them is written
_TILE_BYTES = 210               # most that a tile needs per pixel, with its surroundings

_MORE = (1.05, 1.35)            # strength over B's from which C's detail starts to count, and fully does
_NEAR = (.15, .6)
_NOISE = 2.4                    # limit for noise, over the strength that a tenth of the places of a brightness stay below
_NOISE_CAP = (1.5, .9, .525, .375)  # most that this limit can be, in 8-bit levels, for pictures with detail everywhere
_BRIGHTNESS = np.float32([0, 16, 32, 56, 88, 128, 176, 256])
_ENOUGH = 2000                  # samples of a brightness from which its limit is measured
_SAMPLES, _SAMPLE = (6, 8), 192     # number and side of the patches that the limit is measured on
_VEIL, _DARK = 1.25, 4.         # how much brighter C may be, and brightness below which that does not matter


def _blur(image, sigma):
    return cv2.GaussianBlur(image, (0, 0), sigma, borderType=cv2.BORDER_REFLECT_101)


def _ramp(value, limits):
    share = np.clip((value - np.float32(limits[0])) / np.float32(limits[1] - limits[0]), 0, 1)
    return share * share * (3 - 2 * share)


def _gray(image):
    """Mean of the colors, which OpenCV works out about ten times faster than NumPy."""
    return image if image.ndim == 2 else cv2.transform(image, np.full((1, image.shape[2]), 1 / image.shape[2], np.float32))


def _strength(detail, sigma):
    return np.sqrt(_blur(_gray(detail * detail), sigma * _WINDOW))


def _around(top, left, height, width, shape):
    """The tile with its surroundings, and where the tile lies in them."""
    y0, x0 = max(0, top - _PAD), max(0, left - _PAD)
    y1, x1 = min(shape[0], top + height + _PAD), min(shape[1], left + width + _PAD)
    inner = np.s_[top - y0:min(shape[0], top + height) - y0, left - x0:min(shape[1], left + width) - x0]
    return np.s_[y0:y1, x0:x1], inner


def _noise_limits(read, shape, cancel, run):
    """For each scale and brightness, the strength up to which detail in C's picture may be noise."""
    tops = np.unique(np.linspace(0, max(0, shape[0] - _SAMPLE), _SAMPLES[0]).astype(int))
    lefts = np.unique(np.linspace(0, max(0, shape[1] - _SAMPLE), _SAMPLES[1]).astype(int))

    def measure(place):
        cancel()
        outer, inner = _around(*place, _SAMPLE, _SAMPLE, shape)
        current, found = read(outer), []
        for sigma in _SCALES:
            smooth = _blur(current, sigma)
            found.append((_gray(smooth)[inner][::2, ::2].ravel(), _strength(current - smooth, sigma)[inner][::2, ::2].ravel()))
            current = smooth
        return found

    patches = list(run(measure, [(int(top), int(left)) for top in tops for left in lefts]))
    limits = np.empty((len(_SCALES), len(_BRIGHTNESS) - 1), np.float32)
    for scale, cap in enumerate(_NOISE_CAP):
        level, strength = (np.concatenate([patch[scale][part] for patch in patches]) for part in (0, 1))
        for step, (low, high) in enumerate(zip(_BRIGHTNESS, _BRIGHTNESS[1:])):
            values = strength[(level >= low) & (level < high)]
            limits[scale, step] = min(cap, _NOISE * float(np.percentile(values, 10))) if len(values) > _ENOUGH else cap
    return limits


def _added(merged, sharp, limits):
    """What to add to the tile ``merged`` of B, given the same tile of C; ``None`` for nothing."""
    middle = (_BRIGHTNESS[:-1] + _BRIGHTNESS[1:]) / 2
    differences, shares, near = [], [], None
    for scale, sigma in enumerate(_SCALES):
        smooth, sharp_smooth = _blur(merged, sigma), _blur(sharp, sigma)
        detail, sharp_detail = merged - smooth, sharp - sharp_smooth
        noise = np.interp(_gray(sharp_smooth), middle, limits[scale]).astype(np.float32)
        clear = np.sqrt(np.maximum(_strength(sharp_detail, sigma) ** 2 - noise * noise, 0))
        shares.append(_ramp(clear / np.maximum(_strength(detail, sigma) + noise / 2, np.float32(1e-6)), _MORE))    # clipped areas have neither
        differences.append(sharp_detail - detail)
        merged, sharp = smooth, sharp_smooth
        if scale == 2:
            both = np.minimum(shares[1], shares[2])
            if not both.any():
                return None
            near = _ramp(_blur(cv2.dilate(both, np.ones((_REACH, _REACH), np.uint8)), _SOFT), _NEAR)
    veil = np.float32(_VEIL) * (merged + np.float32(_DARK)) / (sharp + np.float32(_DARK))
    near *= np.minimum(1, np.minimum.reduce(cv2.split(veil)))
    total = None
    for sigma, share, difference in zip(_SCALES, shares, differences):
        share = _blur(share * near, sigma)
        part = difference * (share if difference.ndim == 2 else share[..., None])
        total = part if total is None else total + part
    return total


def _workers(shape, limit=None):
    tiles = -(-shape[0] // _TILE) * -(-shape[1] // _TILE)
    return max(1, min(_AT_ONCE, tiles, limit or os.cpu_count() or 1))


def _tile_bytes(height, width):
    side = _TILE + 2 * _PAD
    return min(side, height) * min(side, width) * _TILE_BYTES


def _held_bytes(height, width):
    """Bytes of the rows of tiles that are worked out and not written yet."""
    return (_ROWS_AHEAD + 1) * min(_TILE, height) * width * 3 * 4


def estimate(height, width):
    """Bytes that the tiles need, besides the two pictures. With less memory fewer tiles are in work."""
    return _workers((height, width)) * _tile_bytes(height, width) + _held_bytes(height, width)


def add_edge_detail(output, sharp, tones=None, cancel=lambda: None, workers=None):
    """Add to B's picture ``output`` the detail that C's picture ``sharp`` shows more of.

    Both are in 8-bit levels, ``uint8`` or ``float32``. ``tones`` tells how the values of
    camera-linear photos look; detail is judged and added in that brightness.
    """
    if sharp.ndim > output.ndim and sharp.shape[2] == 1:       # merged in tiles, a gray picture has no color axis
        sharp = sharp[..., 0]
    if output.shape != sharp.shape or min(output.shape[:2]) < _MIN_SIDE:
        return output
    colors = np.s_[...] if output.ndim == 2 else np.s_[..., :3]

    def seen(picture, where):
        part = np.asarray(picture[where][colors], np.float32)
        if part.ndim == 3 and part.shape[2] == 1:
            part = part[..., 0]
        return part if tones is None else tones.shown(np.rint(np.clip(part, 0, 255) * np.float32(257)).astype(np.uint16))

    from core.multi_focus_fusion import memory_budget_bytes
    height, width = output.shape[:2]
    room = memory_budget_bytes() - _held_bytes(height, width)
    workers = max(1, min(_workers(output.shape, workers), room // _tile_bytes(height, width)))
    with ThreadPoolExecutor(workers, thread_name_prefix='of_b_edges') as pool:
        limits = _noise_limits(lambda where: seen(sharp, where), output.shape, cancel, pool.map)

        def work(place):
            cancel()
            outer, inner = _around(*place, _TILE, _TILE, output.shape)
            before = seen(output, outer)
            added = _added(before, seen(sharp, outer), limits)
            if added is None or not (added := added[inner]).any():
                return None
            if tones is None:
                return place, added.copy()      # without its surroundings
            before = before[inner]
            return place, tones.stored(before + added) - tones.stored(before)

        # Tiles read their surroundings, so a row is written once the row below it is worked out.
        rows = [[(top, left) for left in range(0, width, _TILE)] for top in range(0, height, _TILE)]
        held, begun = [], deque()

        def write(tiles):
            for place, added in filter(None, tiles):
                target = output[place[0]:place[0] + _TILE, place[1]:place[1] + _TILE][colors]
                value = target + added.reshape(target.shape)
                value = np.clip(np.rint(value) if output.dtype == np.uint8 else value, 0, 255)
                changed = added.reshape(target.shape) != 0
                target[changed] = value.astype(output.dtype)[changed]

        try:
            for index in range(len(rows)):
                while len(begun) < min(_ROWS_AHEAD, len(rows) - index):     # no thread waits for the end of a row
                    begun.append([pool.submit(work, place) for place in rows[index + len(begun)]])
                done = [tile.result() for tile in begun[0]]
                begun.popleft()             # only now, so that a failure drops the rest of this row too
                write(held)
                held = done
        finally:
            for tile in chain.from_iterable(begun):
                tile.cancel()
        write(held)
    return output
