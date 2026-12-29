"""Find smooth parts of the subject, which show too little fine detail to pass as sharp."""
from __future__ import annotations

import cv2
import numpy as np

from core import _native

#: Neighbors on a surface are sharpest in nearly the same photo; in empty background the sharpest photo is random.
_SPREAD_SHARE, _SPREAD_MIN = 0.05, 1.0
#: A surface must be this much of the stack nearer than the far end to be told apart from the background.
_NEARER_SHARE, _NEARER_MIN = 0.05, 2.0
#: A surface must have this much more broad detail (log10 of energy) in its sharpest photo than in the far one.
_MIN_GAIN = 0.3
#: Below this window the sharpest photo looks steady by chance.
_MIN_SIGMA = 3.0
#: How far, in windows, the steady area reaches past a sharp outline.
_SPILL = 4.0
#: An area lies in front when most of it is this much (log10 of energy) sharper in the near photo, and hardly any in the far.
_MIN_LEAD, _NEAR_VOTES, _FAR_VOTES, _AREA_SHARE = 0.3, 0.5, 0.05, 0.005
#: In windows: how far a featureless part may be from that evidence, and the least picture height or width to judge.
_MAX_REACH, _MIN_SPAN = 10, 30
#: Automatic uses the far photo when a soft one would cut off more than this share of the subject's surroundings.
MAX_DROP = 0.2
#: Growing by color: a pixel joins when it is this many times closer to the smooth area than to the background.
_GROW_SCALE, _GROW_STEPS, _GROW_CLOSENESS = 4, 12, 0.5
#: The two colors must differ by this share of the background's, or color cannot tell them apart.
_GROW_CONTRAST = 0.2
#: Places darker than this (white is 1) do not tell how bright a photo is. In 8 bits they are 0 to 5 of 255.
DARK, DARK_8_BIT = 0.001, 0.02
#: Share of a picture's places that must tell it.
_ENOUGH = 0.02


def _places_size(height, width):
    step = min(16, max(1, min(height, width) // 64))
    return width // step, height // step


def places(gray):
    """Mean brightness of small squares of a photo, for ``brightness_level``."""
    return cv2.resize(np.asarray(gray, np.float32), _places_size(*gray.shape), interpolation=cv2.INTER_AREA)


def places_bytes(height, width):
    """Memory that the ``places`` of a photo of this size take: as much as the photo itself when it is small."""
    columns, rows = _places_size(height, width)
    return columns * rows * np.dtype(np.float32).itemsize


def brightness_level(own, other, dark=DARK_8_BIT):
    """How many times brighter a photo is than another, from the ``places`` of both, or 1 where that cannot be told.

    The usual ratio of the same place in both. A photo's own median also changes with a border that alignment left
    empty, and when a large bright or dark part goes out of focus.
    """
    known = (own >= dark) & (other >= dark)
    return float(np.median(own[known] / other[known])) if known.sum() > _ENOUGH * known.size else 1.0


def brightness_levels(G, reference, dark=DARK_8_BIT):
    other = places(G[reference])
    return [brightness_level(places(gray), other, dark) for gray in G]


def add_offsets(image, fill, fill_offset, real_offset, stack_low, dist, width, reach, rows=512, threads=0):
    """Match the rebuilt zone and the photo's own background beyond it to the stack's shading, each by itself.

    The rebuilt zone takes its color (``fill``) from far away and can be much too bright or dark. An offset that makes
    up for that must not reach the real background next to it, which already matches. It also has to be right before
    the two meet, or their border shows as a line: near the subject it follows the stack's own blurred color.
    """
    size, small = image.shape[1::-1], stack_low.shape[1::-1]
    near = 1 - _smoothstep(cv2.resize(np.asarray(dist, np.float32), small) / np.maximum(cv2.resize(reach, small), 1))
    fill_low = cv2.resize(fill, small, interpolation=cv2.INTER_AREA)
    coarse = fill_offset + near[..., None] * (stack_low - fill_low - fill_offset)
    kernel = _native.misc_kernel("background_add_offsets")
    if kernel is not None and image.ndim == 3 and image.shape[2] == 3:
        out = np.empty(image.shape, np.float32)
        kernel(np.ascontiguousarray(image, np.float32),
               np.ascontiguousarray(coarse, np.float32),
               np.ascontiguousarray(real_offset, np.float32),
               np.ascontiguousarray(dist, np.float32),
               np.ascontiguousarray(width, np.float32),
               out, int(threads))
        return out
    shift = cv2.resize(coarse.astype(np.float32), size, interpolation=cv2.INTER_LINEAR)
    real_h = cv2.resize(np.asarray(real_offset, np.float32), (size[0], real_offset.shape[0]),
                        interpolation=cv2.INTER_LINEAR)
    sh, height = real_h.shape[0], image.shape[0]
    for top in range(0, height, rows):
        stop = min(height, top + rows)
        part = slice(top, stop)
        sy = np.clip((np.arange(top, stop, dtype=np.float32) + 0.5) * (sh / height) - 0.5, 0.0, max(sh - 1, 0))
        y0 = np.floor(sy).astype(np.intp)
        y1 = np.minimum(y0 + 1, sh - 1)
        wy = (sy - y0)[:, None, None]
        real_part = real_h[y0] * (1.0 - wy) + real_h[y1] * wy
        keep = _smoothstep((dist[part] - 0.6 * width[part]) / (0.4 * width[part])).astype(np.float32)
        shift[part] += (real_part - shift[part]) * keep[..., None]
    shift += image
    return shift


def _smoothstep(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def near_areas(subject, near, far, size, valid=None):
    """Areas beside the subject that lie in front of it and are out of focus even in the nearest photo.

    They hold no fine detail, and their middle may hold none at all. So each area that the subject's outline cuts off
    is judged as a whole: whether its broad shapes (about ``size`` pixels) are sharper in the near photo or the far one.
    """
    size = max(size, 4.0)
    height, width = subject.shape
    if min(height, width) < _MIN_SPAN * size:  # one window would cover too much of the picture to tell its parts apart
        return np.zeros(subject.shape, bool)
    step = max(1, int(size // 4))
    small, s = (max(1, width // step), max(1, height // step)), size / step
    # The step to a border that alignment left empty in one photo is stronger than any detail, so it is left out.
    share = None if valid is None or valid.all() else valid.astype(np.float32)
    weight = None if share is None else cv2.resize(share, small, interpolation=cv2.INTER_AREA)

    def blur(weighted, sigma):
        blurred = cv2.GaussianBlur(weighted, (0, 0), sigma)
        return blurred if weight is None else blurred / np.maximum(cv2.GaussianBlur(weight, (0, 0), sigma), 1e-6)

    def energy(gray):
        gray = np.asarray(gray, np.float32)
        gray = cv2.resize(gray if share is None else gray * share, small, interpolation=cv2.INTER_AREA)
        band = blur(gray, s / 2) - blur(gray, s)
        return blur(band * band if weight is None else band * band * weight, 2.5 * s)

    lead = cv2.resize(np.log10((energy(near) + 1e-12) / (energy(far) + 1e-12)), (width, height))
    # Close small gaps in the outline, up to the picture's border, so that it separates what is on its two sides.
    pad = int(round(size)) + 1
    around = cv2.copyMakeBorder(subject.astype(np.uint8), pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad - 1, 2 * pad - 1))
    closed = cv2.morphologyEx(around, cv2.MORPH_CLOSE, kernel)[pad:-pad, pad:-pad]
    count, labels, stats, _ = cv2.connectedComponentsWithStats(1 - closed, connectivity=4)
    # Next to the subject the measure sees the subject's own edge.
    votes = cv2.distanceTransform((~subject).astype(np.uint8), cv2.DIST_L2, 5) > 2 * size
    if valid is not None:
        votes &= valid
    tally = lambda mask: np.bincount(labels[votes & mask], minlength=count)
    total = np.maximum(tally(True), 1)
    front = ((stats[:, cv2.CC_STAT_AREA] >= _AREA_SHARE * subject.size) & (total > size * size)
             & (tally(lead > _MIN_LEAD) >= _NEAR_VOTES * total) & (tally(lead < -_MIN_LEAD) <= _FAR_VOTES * total))
    front[0] = False
    if front.any():
        # Foreground and open background can share an area. A part far from any evidence speaks against taking it whole.
        remote = cv2.distanceTransform((~(votes & (lead > _MIN_LEAD))).astype(np.uint8), cv2.DIST_L2, 5) > _MAX_REACH * size
        front &= tally(remote) <= 0.01 * total
    if not front.any():
        return np.zeros(subject.shape, bool)
    found = front[labels]
    # The strip that closing took from the area belongs to it as well, but not a hole on the subject's other side.
    region = found | ((cv2.dilate(found.astype(np.uint8), kernel) > 0) & (labels == 0) & ~subject)
    count, labels = cv2.connectedComponents(region.astype(np.uint8), connectivity=4)
    joined = np.zeros(count, bool)
    joined[np.unique(labels[found])] = True
    return joined[labels]


def outline_drop(subject, idx, soft, far, far_end, count, unit=1.0):
    """Share of the subject's surroundings where a soft background would end the subject abruptly.

    Where the stack ends before the subject does, the subject carries on behind its outline, a little out of focus in
    the far photo. A softer photo blurs that part strongly, right beside parts that are sharp.
    """
    if not subject.any() or subject.all():
        return 0.0
    dist, labels = cv2.distanceTransformWithLabels((~subject).astype(np.uint8), cv2.DIST_L2, 5,
                                                   labelType=cv2.DIST_LABEL_PIXEL)
    late = np.zeros(int(labels.max()) + 1, bool)
    late[labels[subject]] = np.abs(idx[subject].astype(np.float32) - far_end) <= 0.1 * (count - 1)
    ring = (dist > 8 * unit) & (dist < 60 * unit)
    if not ring.any():
        return 0.0

    def energy(gray):
        band = cv2.GaussianBlur(gray, (0, 0), 3 * unit) - cv2.GaussianBlur(gray, (0, 0), 6 * unit)
        return cv2.GaussianBlur(band * band, (0, 0), 12 * unit)

    in_far, in_soft = energy(np.asarray(far, np.float32)), energy(np.asarray(soft, np.float32))
    floor = max(float(np.median(in_soft[ring])), 1e-12)
    return float((late[labels] & (in_far > 4 * np.maximum(in_soft, floor)))[ring].mean())


def broad_detail_gain(G, far_end, sigma, check=lambda: None, levels=None):
    """Log10 of the most mid-scale detail in any photo over that in the far one; smooth skin shows it, blur does not.

    With the photos' brightness ``levels``, one that is only brighter than the far one does not pass for a sharper one.
    """
    height, width = G.shape[1:]
    step = 2 if sigma >= 2 * _MIN_SIGMA and min(height, width) > 64 else 1
    size, s = (width // step, height // step), sigma / step

    def energy(index):
        gray = np.asarray(G[index], np.float32)
        gray = gray if step == 1 else cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
        band = cv2.GaussianBlur(gray, (0, 0), s / 4) - cv2.GaussianBlur(gray, (0, 0), s * 2 / 3)
        if levels is not None:
            band *= np.float32(levels[far_end] / levels[index])
        return cv2.GaussianBlur(band * band, (0, 0), s * 5 / 3)

    far = energy(far_end)
    peak = far.copy()
    for index in range(len(G)):
        check()
        if index != far_end:
            np.maximum(peak, energy(index), out=peak)
    gain = np.log10((peak + 1e-10) / (far + 1e-10))
    return gain if step == 1 else cv2.resize(gain, (width, height), interpolation=cv2.INTER_LINEAR)


def smooth_subject(sub_half, G, idx, far_end, sigma, min_area, color=None, limit=1.0,
                   check=lambda: None, levels=None):
    """Add areas that touch the subject and whose sharpest photo is steady and nearer than the far end.

    With ``color`` they also continue into even smoother parts, where no photo is sharpest, as far as their color goes.
    """
    if sub_half.mean() > limit:  # the picture will be left as stacked
        return sub_half
    count, sigma = len(G), max(sigma, _MIN_SIGMA)
    depth = np.abs(idx.astype(np.float32) - far_end)
    mean = cv2.GaussianBlur(depth, (0, 0), sigma)
    spread = cv2.GaussianBlur(depth * depth, (0, 0), sigma) - mean * mean
    steady = ((spread < max(_SPREAD_MIN, _SPREAD_SHARE * count) ** 2)
              & (mean > max(_NEARER_MIN, _NEARER_SHARE * count))
              & (broad_detail_gain(G, far_end, sigma, check, levels) > _MIN_GAIN)).astype(np.uint8)
    size = 2 * int(round(sigma)) + 1
    steady = cv2.morphologyEx(steady, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    # The spread is high within about sigma of an outline, so grow back to it, but only over depths like those inside.
    grown = cv2.dilate(steady, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * size + 1, 2 * size + 1))) > 0
    inside = cv2.dilate(np.where(steady > 0, depth, 0).astype(np.float32), np.ones((2 * size + 1,) * 2, np.uint8))
    tolerance = max(_SPREAD_MIN, _SPREAD_SHARE * count)
    grown &= (np.abs(depth - inside) <= 2 * tolerance) | (steady > 0)
    candidate = cv2.morphologyEx(grown.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    total, labels, stats, _ = cv2.connectedComponentsWithStats(candidate, connectivity=8)
    keep = np.zeros(total, bool)
    keep[np.unique(labels[sub_half])] = True
    keep &= stats[:, cv2.CC_STAT_AREA] >= min_area
    keep[0] = False
    found = _peel(sub_half | keep[labels], sub_half, int(round(_SPILL * sigma)))
    if color is not None:
        found = _continue_by_color(found & ~sub_half, sub_half | found, color, sigma)
    return _fill_small_holes(sub_half | found, (6 * sigma) ** 2)


def _peel(mask, known, depth):
    """Take ``depth`` pixels off the mask from outside, but nothing of or behind the known subject.

    Focus is measured over a window, so what looks steady and sharp reaches past an outline. Left there, it would keep
    the halo around an outline that was already right.
    """
    native = _native.misc_kernel("background_peel")
    if native is not None:
        mask_u8 = (mask.view(np.uint8) if mask.dtype == np.bool_ and mask.flags.c_contiguous
                   else np.ascontiguousarray(mask, np.uint8))
        known_u8 = (known.view(np.uint8) if known.dtype == np.bool_ and known.flags.c_contiguous
                    else np.ascontiguousarray(known, np.uint8))
        out = np.empty(mask_u8.shape, np.uint8)
        native(mask_u8, known_u8, out, int(depth))
        return out.view(bool)
    outside, open_area, kernel = (~mask).astype(np.uint8), (~known).astype(np.uint8), np.ones((3, 3), np.uint8)
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    for step in range(depth):
        outside = cv2.dilate(outside, cross if step % 2 else kernel) & open_area
    return outside == 0


def _local_mean(color, weight, sigma):
    total = cv2.GaussianBlur(weight, (0, 0), sigma)
    return cv2.GaussianBlur(color * weight[..., None], (0, 0), sigma) / np.maximum(total, 1e-6)[..., None], total


def _continue_by_color(found, subject, color, sigma):
    """Grow smooth areas over neighbors that are much closer to their color than to the background's."""
    shape, small = found.shape, (max(1, found.shape[1] // _GROW_SCALE), max(1, found.shape[0] // _GROW_SCALE))
    shrink = lambda mask: cv2.resize(mask.astype(np.float32), small, interpolation=cv2.INTER_AREA) > 0.5
    # The rim of a found area can lie outside the outline, on the background, so only its solid inside may grow.
    solid = cv2.distanceTransform(np.pad(subject, 1, mode="edge").astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1] > 3 * sigma
    seeds, blocked = shrink(found & solid), shrink(subject)
    if not seeds.any():
        return found
    tone = cv2.resize(color, small, interpolation=cv2.INTER_AREA)
    chroma = tone / np.maximum(tone.sum(axis=2, keepdims=True), 1e-4)
    reach, near, grown = 6 * sigma / _GROW_SCALE, 3 * sigma / _GROW_SCALE, seeds.copy()
    for _ in range(_GROW_STEPS):
        close = np.ones(seeds.shape, bool)
        for values in (tone, chroma):
            own, support = _local_mean(values, grown.astype(np.float32), near)
            other, around = _local_mean(values, (~(grown | blocked)).astype(np.float32), 4 * reach)
            distance = np.linalg.norm(values - own, axis=2)
            close &= ((distance < _GROW_CLOSENESS * np.linalg.norm(values - other, axis=2)) & (support > 1e-3) & (around > 1e-3)
                      & (np.linalg.norm(own - other, axis=2) > _GROW_CONTRAST * np.linalg.norm(other, axis=2)))
        close = cv2.morphologyEx((close | grown).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        count, labels = cv2.connectedComponents(close | grown.astype(np.uint8), connectivity=4)
        touching = np.zeros(count, bool)
        touching[np.unique(labels[seeds])] = True
        touching[0] = False
        following = touching[labels]
        if np.array_equal(following, grown):
            break
        grown = following
    added = cv2.resize((grown & ~seeds).astype(np.float32), shape[::-1], interpolation=cv2.INTER_LINEAR) > 0.5
    return found | added


def _fill_small_holes(mask, max_area):
    """Fill small holes, but not background that only the picture's border cuts off."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats((~mask).astype(np.uint8), connectivity=4)
    small = stats[:, cv2.CC_STAT_AREA] <= max_area
    small[0] = False
    for edge in (labels[0], labels[-1], labels[:, 0], labels[:, -1]):
        small[edge] = False
    return mask | small[labels]
