"""Hot and dead pixels that the camera has already smeared into small soft marks.

Demosaicing, sharpening and JPEG turn one bad photosite into a mark a few pixels
wide without the hard edge that :mod:`utils.sensor_cleanup` looks for. Such a mark
keeps its place and sharpness while focus and framing change, which real detail
does not. Alignment would drag it across the result as a row of dots.
"""
from contextlib import ExitStack, contextmanager
from functools import partial
import hashlib
import sys
from threading import Lock
import weakref

import cv2
import numpy as np

from utils.sensor_cleanup import (
    _check_cancel, _defect_sample_workers, _map_sample_indices, _open_frame_3d, _sensor_channels,
)

_SAMPLES = 9
_FEWEST = 5                 # photos needed to tell a mark from detail
_SMALLEST = 64              # shortest picture side
_BAND = 512
_REACH = 8                  # half the side of the patch around a mark
_HALO = 4                   # farthest a mark spreads from its centre
_FAINT = 5                  # least mean contrast of a candidate, in 8-bit levels
_HINT = 3.                  # least mean contrast of a candidate over the mean detail around it
_CLEAR = 10.                # least contrast of a mark
_STEADY = .4                # share of its usual contrast that a mark shows in most photos
_ALIKE = .88                # likeness of its shape there to its usual shape
_ALONE = 2.75               # least contrast over the detail around it
_FAR_ALONE = 12.            # contrast over it that needs no likeness: lens correction resamples a mark
_WIDEST = 16                # most pixels above half its contrast
_STRONG = 12                # contrast of detail that shows whether the picture moves
_STILL, _STILL_NEAR = .1, .002      # share of it that may stay put, in the picture and near a mark
_CELL, _NEAR = 16, 13       # size of a cell of that comparison, and cells across
_BATCH, _FEW = 1024, 128     # most marks worked on at a time, and as many where memory is short
_PART = 8192                # marks worth reading the photos once more for
_FILL = 6                   # half the side of the window that fills a site

_GRID = np.mgrid[-_REACH:_REACH + 1, -_REACH:_REACH + 1].reshape(2, -1)
_APART = np.abs(_GRID).max(axis=0)
_RING = _APART > _HALO
_PLANE = np.column_stack((_GRID.T, np.ones(_GRID.shape[1]))).astype(np.float32)
_LEVEL = (_PLANE @ np.linalg.pinv(_PLANE[_RING])).astype(np.float32)
_RING_MASK = _RING.astype(np.uint8)
_NEAR_MASK = (_APART <= 2).astype(np.uint8)


def _high_bytes(pixels):
    return pixels if pixels.dtype == np.uint8 else np.right_shift(pixels, 8).astype(np.uint8)


def _largest(planes):
    """The largest channel of each pixel."""
    result = planes[..., 0]
    for index in range(1, planes.shape[2]):
        result = cv2.max(result, planes[..., index])
    return result


class _Survey:
    """Mean contrast of every pixel over the sampled photos, and how much strong detail stays put."""

    def __init__(self, height, width, channels):
        self.total = np.zeros((height, width, channels), np.int16)
        self.votes = np.zeros((height, width), np.uint8)
        self._lock = Lock()

    def add(self, image, should_cancel):
        height, _width, channels = self.total.shape
        for top in range(0, height, _BAND):
            _check_cancel(should_cancel)
            bottom = min(top + _BAND, height)
            first = max(0, top - 4)
            band = np.ascontiguousarray(_high_bytes(image[first:min(height, bottom + 4), :, :channels]))
            inner = slice(top - first, bottom - first)
            blurred = cv2.medianBlur(band, 9).reshape(band.shape)[inner]
            band = band[inner]
            contrast = cv2.subtract(band, blurred, dtype=cv2.CV_16S).reshape(band.shape)
            strong = _largest(cv2.absdiff(band, blurred).reshape(band.shape))
            strong = cv2.threshold(strong, _STRONG - 1, 1, cv2.THRESH_BINARY)[1]
            with self._lock:
                for part, new in ((self.total[top:bottom], contrast), (self.votes[top:bottom], strong)):
                    cv2.add(part, new, dst=part)

    def candidates(self, count, should_cancel):
        """Small peaks of the mean contrast that stand out from their neighbourhood.

        Only where the picture holds the whole of it: the edge leaves too little to judge by.
        """
        height, width = self.votes.shape
        found = []
        for top in range(0, height, _BAND):
            _check_cancel(should_cancel)
            bottom = min(top + _BAND, height)
            first = max(0, top - _REACH)
            mean = _largest(np.abs(self.total[first:min(height, bottom + _REACH)])).astype(np.float32)
            peak = mean == cv2.dilate(mean, np.ones((5, 5), np.uint8))
            peak &= (mean >= _FAINT * count) & (mean >= 4 * cv2.blur(mean, (2 * _REACH + 1,) * 2))
            rows, cols = np.nonzero(peak[top - first:bottom - first, _REACH:width - _REACH])
            rows, cols = rows + top, cols + _REACH
            whole = (rows >= _REACH) & (rows < height - _REACH)
            found.append(np.column_stack((rows[whole], cols[whole])))
        found = np.concatenate(found)
        # Most peaks lie in detail that the photos share only in part; the mean already shows them.
        kept = [np.zeros((0, 2), np.intp)]
        for start in range(0, len(found), _BATCH):
            _check_cancel(should_cancel)
            part = found[start:start + _BATCH]
            values = np.abs(_level(_cut(self.total, part, self.total.shape[2])))
            clear = values[..., _APART <= 1].max(axis=2) >= _HINT * np.percentile(values[..., _RING], 95, axis=2)
            kept.append(part[clear.any(axis=1)])
        return np.concatenate(kept)

    def still(self, centres, sites, need):
        """Which centres lie where other strong detail keeps its place too, so that a mark may be real."""
        votes = self.votes      # needed no more after this
        votes.ravel()[sites] = 0
        kept = np.where(votes >= need, votes, 0).astype(np.uint8)
        # Without other detail that moves, nothing tells a mark on the sensor from a small spot in the scene.
        if votes.sum() < need * len(sites) or kept.sum() > _STILL * votes.sum():
            return np.ones(len(centres), bool)
        rows, cols = (centres // _CELL).T
        grid = [cv2.boxFilter(np.add.reduceat(np.add.reduceat(
            part, np.arange(0, part.shape[0], _CELL), axis=0, dtype=np.float32), np.arange(0, part.shape[1], _CELL), axis=1),
            -1, (_NEAR, _NEAR), normalize=False, borderType=cv2.BORDER_CONSTANT)[rows, cols] for part in (votes, kept)]
        return (grid[1] >= 2 * need) & (grid[1] > _STILL_NEAR * grid[0])


def _cut(image, centres, channels):
    """Patches around the centres as (mark, pixel, channel)."""
    return image[centres[:, :1] + _GRID[0], centres[:, 1:] + _GRID[1], :channels]


def _level(patches):
    """Patches less the slope of their surroundings, as (..., mark, channel, pixel)."""
    values = np.swapaxes(patches, -1, -2).astype(np.float32)
    return values - values[..., _RING] @ _LEVEL.T


def _judge(patches, need):
    """Which marks are sensor defects, and the pixels each covers. ``patches``: (photo, mark, pixel, channel)."""
    if (patches.dtype == np.uint8 and patches.ndim == 4
            and patches.shape[2] == _LEVEL.shape[0]):
        import core._native
        native = getattr(core._native.load_native(), 'of_fixed_marks_judge_u8', None)
        if native is not None:
            contiguous = np.ascontiguousarray(patches)
            count, marks, pixels, _channels = contiguous.shape
            good = np.empty(marks, np.uint8)
            cover = np.empty((marks, pixels), np.uint8)
            native(contiguous, _LEVEL, _RING_MASK, _NEAR_MASK, int(need),
                   _CLEAR, _STEADY, _ALIKE, _ALONE, _FAR_ALONE, _WIDEST,
                   good, cover, 0)
            return good.view(np.bool_), cover.view(np.bool_)
    patches, near = _level(patches), _APART <= 2
    sign = np.where(np.median(patches[..., near].max(axis=3), axis=0)
                    >= -np.median(patches[..., near].min(axis=3), axis=0), 1, -1)
    contrast = (patches[..., near] * sign[None, ..., None]).max(axis=3)
    usual = np.median(contrast, axis=0)
    marks = np.arange(patches.shape[1])
    channel = usual.argmax(axis=1)
    usual, contrast = usual[marks, channel], contrast[:, marks, channel]
    main = patches[:, marks, channel] * sign[marks, channel][None, :, None]
    around = np.percentile(np.abs(main[..., _RING]), 95, axis=2)
    alone = contrast / np.maximum(around, 1)
    wide = (np.median(main, axis=0) >= .5 * usual[:, None]) & ~_RING
    shape = np.median(main, axis=0)[:, near]
    alike = np.einsum('ijk,jk->ij', main[..., near], shape) / np.maximum(
        np.linalg.norm(main[..., near], axis=2) * np.linalg.norm(shape, axis=1), 1e-3)
    same = (contrast >= _STEADY * usual) & ((alike >= _ALIKE) | (alone >= _FAR_ALONE))
    good = ((usual >= _CLEAR) & (same.sum(axis=0) >= need) & (np.median(alone, axis=0) >= _ALONE)
            & (wide.sum(axis=1) <= _WIDEST))
    # The dark rim that sharpening leaves belongs to the mark. Two photos are enough:
    # lens correction can move a mark by a pixel or two within a stack.
    limit = np.maximum(3, .08 * usual)[None, :, None]
    cover = (np.abs(patches).max(axis=2) >= np.maximum(limit, 1.5 * around[..., None])).sum(axis=0) >= 2
    return good, cover & ~_RING


def _covered_sites(centres, cover, width):
    """Pixel indices of the marks: the part joined to each centre, and one pixel around it."""
    side, sites = 2 * _REACH + 1, []
    grow = np.ones((3, 3), np.uint8)
    middle = np.zeros((side, side), np.uint8)
    middle[_REACH - 1:_REACH + 2, _REACH - 1:_REACH + 2] = 1
    for (row, col), part in zip(centres, cover.reshape(-1, side, side)):
        part = part.astype(np.uint8) | middle
        labels = cv2.connectedComponents(part, connectivity=8)[1]
        rows, cols = np.nonzero(cv2.dilate((labels == labels[_REACH, _REACH]).view(np.uint8), grow))
        sites.append((rows + row - _REACH) * width + cols + col - _REACH)
    return np.unique(np.concatenate(sites)).astype(np.intp)


@contextmanager
def samples_decoded(frames, should_cancel):
    """``frames`` with the photos that both searches look at decoded once for the two, where memory allows."""
    from core.frame_storage import frame_region
    from core.resource_policy import frame_ram_budget, probe_memory
    from core.source_frames import frame_resolution_bytes, resolve_frame
    count = min(len(frames), _SAMPLES)
    if len(frames) < _FEWEST or any(frame.shape[:2] != frames[0].shape[:2] for frame in frames):
        yield frames                # only one search looks at so few, and neither at photos of several sizes
        return
    picks = [i * (len(frames) - 1) // (count - 1) for i in range(count)]
    picks = [index for index in picks if frame_resolution_bytes(frames[index])]
    height, width = frames[0].shape[:2]
    size = sum(frames[index].nbytes for index in picks)
    if not picks or size + 7 * height * width > frame_ram_budget(probe_memory()):
        yield frames
        return
    opened, lock = ExitStack(), Lock()

    def decode(index):
        region = frame_region(resolve_frame(frames[index], should_cancel=should_cancel))
        image = region.__enter__()
        with lock:
            opened.push(region.__exit__)
        return index, image

    with opened:
        shared = list(frames)
        workers = _defect_sample_workers([frames[index] for index in picks], len(picks), held=size)
        for index, image in _map_sample_indices(picks, frames, decode, should_cancel, 'openfocus-defects', workers):
            shared[index] = image
        yield shared


def find_fixed_marks(frames, should_cancel=None):
    """Sorted pixel indices of small marks that stay in place through the stack, or ``None``."""
    _check_cancel(should_cancel)
    if len(frames) < _FEWEST:
        return None
    height, width = frames[0].shape[:2]
    if min(height, width) < _SMALLEST:
        return None
    from core.resource_policy import frame_ram_budget, probe_memory, require_memory
    count = min(len(frames), _SAMPLES)
    samples = [frames[i * (len(frames) - 1) // (count - 1)] for i in range(count)]
    if any(frame.shape[:2] != (height, width) for frame in samples):
        return None
    channels = min(_sensor_channels(frame) for frame in samples)
    need = -(-3 * count // 4)
    survey_bytes = height * width * (2 * channels + 1)
    band_bytes = 16 * channels * _BAND * width
    require_memory(survey_bytes + band_bytes)       # enough for one worker; more only where they fit
    held, held_lock, photo_bytes = {}, Lock(), sum(frame.nbytes for frame in samples)
    hold = survey_bytes + photo_bytes <= frame_ram_budget(probe_memory())
    workers = _defect_sample_workers(samples, count, survey_bytes + hold * photo_bytes, band_bytes)
    survey = _Survey(height, width, channels)

    @contextmanager
    def photo(index):
        """One photo, kept open for the second look where memory allows."""
        if not hold:
            with _open_frame_3d(samples[index], should_cancel) as image:
                yield image
            return
        with held_lock:
            image = held.get(index)
        if image is None:
            cm = _open_frame_3d(samples[index], should_cancel)
            image = cm.__enter__()
            duplicate = False
            try:
                with held_lock:
                    existing = held.get(index)
                    if existing is None:
                        opened.callback(cm.__exit__, None, None, None)
                        held[index] = image
                    else:
                        image = existing
                        duplicate = True
            except BaseException:
                cm.__exit__(*sys.exc_info())
                raise
            if duplicate:
                cm.__exit__(None, None, None)
        yield image

    def measure(index):
        with photo(index) as image:
            survey.add(image, should_cancel)

    def look(index):
        with photo(index) as image:
            for start in range(0, len(part), _BATCH):
                _check_cancel(should_cancel)
                some = slice(start, start + _BATCH)
                patches[index, some] = _high_bytes(_cut(image, part[some], channels))

    kept, covers = [], []
    with ExitStack() as opened:
        for _done in _map_sample_indices(range(count), samples, measure, should_cancel, 'openfocus-marks', workers):
            pass
        centres = survey.candidates(count, should_cancel)
        survey.total = None
        if not len(centres) or len(centres) > height * width // 200:
            return None
        # Rich detail that keeps still gives very many candidates. Reading the photos more often is better than failing.
        size = count * channels * _GRID.shape[1]
        judging = count * _GRID.shape[1] * (27 + 4 * channels)      # measured bytes for each mark in ``_judge``
        budget = frame_ram_budget(probe_memory())
        batch = min(_BATCH, max(_FEW, budget // (4 * judging)))
        step = max(_PART, (budget - batch * judging) // size)
        for first in range(0, len(centres), step):
            part = centres[first:first + step]
            require_memory(len(part) * size + min(len(part), batch) * judging)
            readers = min(workers, _defect_sample_workers(samples, count, len(part) * size))
            patches = np.empty((count, len(part), _GRID.shape[1], channels), np.uint8)
            for _done in _map_sample_indices(range(count), samples, look, should_cancel, 'openfocus-marks', readers):
                pass
            if first + step >= len(centres):        # the photos are needed no more
                held.clear()
                opened.close()
            for start in range(0, len(part), batch):
                _check_cancel(should_cancel)
                good, cover = _judge(patches[:, start:start + batch], need)
                kept.append(part[start:start + batch][good])
                covers.append(cover[good])
            patches = None
    kept, covers = np.concatenate(kept), np.concatenate(covers)
    if not len(kept):
        return None
    moving = ~survey.still(kept, _covered_sites(kept, covers, width), need)
    if not moving.any():
        return None
    sites = _covered_sites(kept[moving], covers[moving], width)
    sites.flags.writeable = False
    return sites


def fill_marks(source, output, sites, bad, should_cancel=None):
    """Replace ``sites`` in ``output`` by the distance-weighted mean of the sound pixels around them."""
    import core._native
    native = getattr(core._native.load_native(), 'sensor_fill_marks_cpp', None)
    if (native is not None and source.dtype == output.dtype
            and (source.dtype == np.uint8 or source.dtype == np.uint16)
            and source.flags.c_contiguous and output.flags.c_contiguous):
        _check_cancel(should_cancel)
        bad_u8 = (bad.view(np.uint8) if bad.dtype == np.bool_ and bad.flags.c_contiguous
                  else np.ascontiguousarray(bad, np.uint8))
        native(source, output, np.ascontiguousarray(sites, np.int64), bad_u8, _FILL, 0)
        return
    height, width = source.shape[:2]
    channels, top = _sensor_channels(source), np.iinfo(source.dtype).max
    offsets = np.mgrid[-_FILL:_FILL + 1, -_FILL:_FILL + 1].reshape(2, -1)
    weights = (1 / np.maximum(1, (offsets ** 2).sum(axis=0)) ** 2).astype(np.float32)
    for start in range(0, sites.size, _BATCH):
        _check_cancel(should_cancel)
        rows, cols = np.divmod(sites[start:start + _BATCH], width)
        y, x = rows[:, None] + offsets[0], cols[:, None] + offsets[1]
        inside = (y >= 0) & (y < height) & (x >= 0) & (x < width)
        np.clip(y, 0, height - 1, out=y)
        np.clip(x, 0, width - 1, out=x)
        share = weights * (inside & (bad[y, x] == 0))
        total = share.sum(axis=1)
        known = total > 0
        mean = np.einsum('ij,ijk->ik', share[known], source[y[known], x[known], :channels].astype(np.float32))
        output[rows[known], cols[known], :channels] = np.clip(np.rint(mean / total[known, None]), 0, top)


def _repair_and_fill(image, *, repair, marks, bad, should_cancel):
    result = image.copy() if repair is None else repair(image)
    flat = image.ndim == 2
    fill_marks(image[..., None] if flat else image, result[..., None] if flat else result, marks, bad, should_cancel)
    return result


def add_marks(repair, marks, sites, pixels, shape, should_cancel=None):
    """Extend a repair of single sites by the marks.

    ``sites`` or ``pixels`` holds what ``repair`` already covers. Returns the new
    repair, the same two with the marks added, the site count and working memory.
    """
    from core.resource_policy import require_memory
    require_memory(shape[0] * shape[1])
    bad = np.zeros(shape, np.uint8) if pixels is None else (pixels != 0).astype(np.uint8)
    if sites is not None:
        bad.ravel()[sites] = 1
    bad.ravel()[marks] = 1
    bad.flags.writeable = False
    if pixels is None:
        sites = marks if sites is None else np.union1d(sites, marks)
    else:
        pixels = bad
    joined = partial(_repair_and_fill, repair=repair, marks=marks, bad=bad, should_cancel=should_cancel)
    return joined, sites, pixels, int(np.count_nonzero(bad)), _BATCH * (2 * _FILL + 1) ** 2 * 64


def is_sensor_repair(processor):
    """True for the per-photo step of the automatic defect repair, which changes values but moves nothing."""
    from utils.sensor_cleanup import _repair_persistent_sites
    return isinstance(processor, partial) and processor.func in (_repair_persistent_sites, _repair_and_fill)


_IDENTITIES = weakref.WeakKeyDictionary()      # one repair serves the whole stack, and its mask is large


def repair_identity(processor):
    """A digest of what an automatic defect repair does, or ``None`` for any other step."""
    if not is_sensor_repair(processor):
        return None
    if (known := _IDENTITIES.get(processor)) is None:
        digest = hashlib.sha256()

        def add(value):
            value = getattr(value, '_pixels', value)
            if isinstance(value, partial):
                digest.update(value.func.__name__.encode())
                for name, item in sorted(value.keywords.items()):
                    if name != 'should_cancel':
                        digest.update(name.encode())
                        add(item)
            elif isinstance(value, np.ndarray):
                digest.update(f'{value.dtype.str}{value.shape}'.encode())
                digest.update(np.ascontiguousarray(value).data)
            else:
                digest.update(repr(value).encode())

        add(processor)
        known = _IDENTITIES[processor] = digest.hexdigest()
    return known
