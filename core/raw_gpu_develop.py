"""RAW photos developed on the GPU during a render, where that gives LibRaw's picture.

The demosaic is most of the work of reading a RAW photo, and a render reads each photo two or
three times. The GPU does it in a fraction of the time, and it only reads the unpacked sensor
data, which therefore stays at hand for the next time the photo is needed.

The first photo of each camera and kind of picture is developed by LibRaw too. The GPU is used
for the others only when the two pictures differ in no more than rounding: AHD picks one of two
directions for each pixel, and a tie can fall to the other side.
"""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from functools import partial
import os
from threading import Lock

import numpy as np

from utils.logging_setup import get_logger

logger = get_logger(__name__)

_DIFFERENT, _VISIBLE = 1e-3, 1e-4   # most of the pixels that may differ by more than 16-bit rounding, and by over one 8-bit level
_ZEROS = 1e-5                       # and most samples of 0, which LibRaw takes for missing ones with some cameras
_BLACK = 16                         # codes by which black levels may differ and still share a comparison

_KEPT_SHARE = 3                     # part of the spare RAM that developed pictures may fill between passes
_LEFT_FREE = 8 << 30                # and the bytes of it that they leave for the steps of the fusion

_lock = Lock()
_engine = _failed = None
_verdicts, _checks, _blacks = {}, {}, {}


def reset():
    """Forget the device and all comparisons with LibRaw."""
    global _engine, _failed
    with _lock:
        _engine = _failed = None
        _verdicts.clear()
        _checks.clear()
        _blacks.clear()


def enabled():
    """Whether the fusion now running in this render may develop on the GPU."""
    from core.frame_resolution_cache import current
    return (_failed is None and bool(getattr(current(), 'develop_on_gpu', False))
            and os.environ.get('OPENFOCUS_GPU_RAW', '').strip() != '0')


class DevelopedPhotos:
    """Pictures developed on the GPU that one fusion keeps for its next pass, from spare RAM only.

    They are read-only. A memory admission that would fail gives them back first, because
    developing one again takes less time than unpacking a file.
    """

    def __init__(self):
        self._pictures, self._lock = OrderedDict(), Lock()
        self._bytes, self._cap, self._closed = 0, None, False

    @property
    def kept_bytes(self):
        with self._lock:
            return self._bytes

    def get(self, key):
        with self._lock:
            return self._pictures.get(key)

    def offer(self, key, picture):
        """Keep ``picture`` if there is room; it must own its memory and is read-only from then on."""
        from core.resource_policy import probe_memory, ram_budget
        owner = picture if picture.base is None else picture.base
        if type(owner) is not np.ndarray or not owner.flags.owndata or owner.nbytes > picture.nbytes:
            return False                # mapped from a file, lent by someone else, or a part of more
        spare = ram_budget(snapshot) if (snapshot := probe_memory()).ram_known else 0
        with self._lock:
            if self._cap is None:
                self._cap = max(0, min(spare // _KEPT_SHARE, spare - _LEFT_FREE))
            # Pictures kept so far lower the reading; when it falls further, something else needs the memory.
            if (self._closed or key in self._pictures or self._bytes + picture.nbytes > self._cap
                    or spare < max(self._cap, _LEFT_FREE) + picture.nbytes):
                return False
            picture.flags.writeable = False
            self._pictures[key] = picture
            self._bytes += picture.nbytes
        return True

    def release_last(self):
        """Forget the picture kept last, which the next pass needs last; ``False`` if there is none."""
        with self._lock:
            if not self._pictures:
                return False
            _key, picture = self._pictures.popitem(last=True)
            self._bytes -= picture.nbytes
        return True

    def close(self):
        with self._lock:
            self._closed = True
            self._pictures.clear()
            self._bytes = 0


def developed_photos():
    """The pictures that the fusion now running keeps, or ``None`` when it does not develop on the GPU."""
    from core.frame_resolution_cache import current
    return getattr(current(), 'developed_photos', None) if enabled() else None


def _needs_exact_pixels(frame):
    """Whether an alignment of ``frame`` compares the pixels it gets with those it was measured on."""
    from core.source_frames import ProcessedFrame
    while isinstance(frame, ProcessedFrame):
        # Whole frames, regions and translations carry a transform; a perspective warp is one.
        warp = frame.processor.keywords.get('transform') if isinstance(frame.processor, partial) else frame.processor
        measured = getattr(warp, 'source', None)
        if measured is not None and getattr(measured, 'digest_kind', 'pixel') == 'pixel':
            return True
        frame = frame.source
    return False


@contextmanager
def developing_for(frames):
    """Let one fusion develop the RAW photos behind ``frames``, those of a fusion that uses the GPU, there.

    Only that fusion: a render can run several, and what it reads between them may need exact pixels.
    """
    from core.frame_resolution_cache import ScopedCache, current
    if not isinstance(scope := current(), ScopedCache):
        yield
        return
    before = scope.develop_on_gpu
    scope.develop_on_gpu = len(frames) > 0 and not any(map(_needs_exact_pixels, frames))
    if scope.develop_on_gpu and scope.developed_photos is None:
        scope.developed_photos = kept = DevelopedPhotos()
    else:
        kept = None                     # an outer fusion keeps them
    try:
        yield
    finally:
        if kept is not None:
            scope.developed_photos = None
            kept.close()
        developed, scope.develop_on_gpu = scope.develop_on_gpu, before
        if developed and not before:
            release()


def release():
    """Give the device memory back; the programs stay."""
    engine = _engine
    if engine is not None:
        try:
            engine.release()
        except Exception as exc:  # noqa: BLE001 - the render is done; only later ones need the device
            _give_up(exc)


def _device_engine():
    global _engine, _failed
    with _lock:
        if _engine is None and _failed is None:
            from core.raw_native_demosaic import cube_root_table
            try:
                from core._raw_develop_gpu import RawGpu
                if (table := cube_root_table()) is None:
                    raise RuntimeError('no cube roots')
                _engine = RawGpu(table)
            except Exception as exc:  # noqa: BLE001 - any device trouble means LibRaw
                _failed = repr(exc)         # the exception itself would keep the render's photos
                logger.info('RAW photos are developed by LibRaw: %s', _failed)
        return _engine


def _give_up(exc):
    global _failed
    _failed = repr(exc)
    logger.warning('RAW develop on the GPU failed; LibRaw takes over: %s', _failed)


def _same_picture(expected, found):
    if expected.shape != found.shape or expected.dtype != found.dtype:
        return False
    different = visible = 0
    for start in range(0, len(found), 256):
        one, two = expected[start:start + 256], found[start:start + 256]
        apart = np.where(one > two, one - two, two - one).max(axis=2)
        different += int(np.count_nonzero(apart > 1))
        visible += int(np.count_nonzero(apart > 257))
    pixels = found.shape[0] * found.shape[1]
    logger.info('RAW develop on the GPU against LibRaw: %d of %d pixels differ, %d by more than one level', different, pixels, visible)
    return different <= _DIFFERENT * pixels and visible <= _VISIBLE * pixels


def _tone_curve(power, slope):
    """LibRaw's curve for the exponent 1 / ``power`` with a straight part of ``slope`` at the dark end."""
    power, low, high = 1 / power, 0., 1.
    if slope < 1:
        return None
    for _ in range(48):
        join = (low + high) / 2
        if ((join / slope) ** -power - 1) / power - 1 / join > -1:
            high = join
        else:
            low = join
    offset, share = join * (1 / power - 1), np.arange(65536) / 65536
    codes = 65536 * np.where(share < join / slope, share * slope, share ** power * (1 + offset) - offset)
    return np.clip(codes, 0, 65535).astype(np.uint16)


def _sensor(raw, path, rawpy_module):
    """Mosaic, pattern, colors, black levels, camera matrix and orientation; ``None`` for other kinds of RAW."""
    from core.raw_native_demosaic import _bayer_layout, libraw_probe
    if raw.raw_type != rawpy_module.RawType.Flat or raw.num_colors != 3 or float((sizes := raw.sizes).pixel_aspect) != 1.0:
        return None
    flip = {270: 5, 180: 3, 90: 6}.get((int(sizes.flip) + 3600) % 360, int(sizes.flip))
    if not 0 <= flip <= 7 or (layout := _bayer_layout(raw)) is None:
        return None
    mosaic = raw.raw_image_visible
    if (not isinstance(mosaic, np.ndarray) or mosaic.dtype != np.uint16 or mosaic.shape != (sizes.height, sizes.width)
            or min(mosaic.shape) < 16 or mosaic.strides[1] != 2
            or mosaic.size - np.count_nonzero(mosaic) > _ZEROS * mosaic.size):
        return None
    pattern = np.asarray(raw.raw_pattern)
    if (probe := libraw_probe(path, rawpy_module)) is None or not np.array_equal(probe[1], pattern):
        return None
    return mosaic, pattern, *layout, probe[0], flip


def _linear_recipe(raw, path, post_kwargs, balance, white, rawpy_module):
    from core._raw_develop_gpu import Recipe
    from core.raw_develop import undo_linear_balance
    from core.raw_native_demosaic import _linear_ahd_kwargs, _mosaic_scale
    if not _linear_ahd_kwargs(post_kwargs, rawpy_module) or (sensor := _sensor(raw, path, rawpy_module)) is None:
        return None
    mosaic, _pattern, color, black, camera, flip = sensor
    codes = np.repeat(np.arange(65536, dtype=np.uint16)[None, :, None], 3, axis=2)
    scale = None
    if balance is not None:
        if (scale := _mosaic_scale(raw, color, balance)) is None:
            return None
        # Exchanged and back: the rounding of a tie depends on the order of the channels.
        codes = undo_linear_balance(codes, balance, bgr=True)[..., ::-1]
    elif white != 65535:
        from utils.linear_dng import _build_linear_lut
        codes = _build_linear_lut(0.0, white)[codes]
    return mosaic, Recipe(color, black, scale, camera, np.ascontiguousarray(codes[0].T), flip=flip)


def _display_recipe(raw, path, post_kwargs, rawpy_module):
    from core._raw_develop_gpu import Recipe
    from core.raw_native_demosaic import _wide_black_pattern
    plain = {'output_bps': 16, 'no_auto_bright': True, 'half_size': False, 'use_camera_wb': True, 'use_auto_wb': False,
             'highlight_mode': rawpy_module.HighlightMode.Clip, 'demosaic_algorithm': rawpy_module.DemosaicAlgorithm.AHD,
             'output_color': rawpy_module.ColorSpace.sRGB, 'gamma': (2.4, 12.92)}
    if set(post_kwargs) != set(plain) or any(post_kwargs[key] != value for key, value in plain.items()):
        return None
    if (os.path.splitext(os.fspath(path))[1].lower() == '.dng' and _wide_black_pattern(path)
            or (sensor := _sensor(raw, path, rawpy_module)) is None):
        return None
    mosaic, pattern, color, black, camera, flip = sensor
    gains = np.array(raw.camera_whitebalance, np.float32)
    if gains.shape != (4,) or not np.isfinite(gains).all() or np.any(gains[:3] <= 0):
        return None
    if gains[3] <= 0:
        gains[3] = gains[1]
    top = int(raw.white_level) - int(min(raw.black_level_per_channel))
    if top <= 0 or (curve := _tone_curve(*post_kwargs['gamma'])) is None:
        return None
    # LibRaw takes the brightest sample of the photo for white when that is not far below the camera's.
    brightest = max(int(mosaic[y::2, x::2].max()) - int(black[y, x]) for y in (0, 1) for x in (0, 1))
    if .75 * top < brightest < top:
        top = brightest
    scale = (gains / gains.min() * np.float32(65535) / np.float32(top))[pattern]
    return mosaic, Recipe(color, black, scale, camera, np.ascontiguousarray(np.broadcast_to(curve, (3, 65536))), camera, flip)


def _known_black(camera, black):
    """The black levels that stand for ``black`` in comparisons with LibRaw.

    Some cameras measure them for every photo, and they then vary by a code or two within a
    stack. Each photo is developed with its own; they are only subtracted, so a comparison
    holds for its neighbors.
    """
    black = np.asarray(black, np.int64)
    with _lock:
        for known in (levels := _blacks.setdefault(camera, [])):
            if known.shape == black.shape and np.abs(known - black).max() <= _BLACK and np.array_equal(known == 0, black == 0):
                return known
        levels.append(black)
    return black


def _develop(kind, path, recipe, reference, retain, should_cancel):
    from core.raw_develop import _check_develop_cancel
    from core.resource_policy import ResourceLimitError, require_memory
    if recipe is None or (engine := _device_engine()) is None:
        return None
    mosaic, recipe = recipe
    try:
        if not engine.fits(mosaic):
            return None
    except Exception as exc:  # noqa: BLE001 - LibRaw can always do it
        _give_up(exc)
        return None
    cancel = lambda: _check_develop_cancel(should_cancel)  # noqa: E731
    # The camera matrix stands for the camera.
    key = (kind, os.path.splitext(os.fspath(path))[1].lower(), mosaic.shape, recipe.flip, recipe.color.tobytes(),
           recipe.camera.tobytes())
    key += (_known_black(key, recipe.black).tobytes(),)

    def picture():
        try:
            return engine.develop(mosaic, recipe, cancel)
        except InterruptedError:
            raise
        except Exception as exc:  # noqa: BLE001 - LibRaw can always do it
            _give_up(exc)
            return None

    if (verdict := _verdicts.get(key)) is None:
        with _lock:
            check = _checks.setdefault(key, Lock())
        with check:         # the others wait for the first photo
            cancel()
            if (verdict := _verdicts.get(key)) is None:
                try:
                    require_memory(mosaic.size * 6)
                except ResourceLimitError:
                    return None
                if (found := picture()) is None:
                    return None
                expected = reference()
                _verdicts[key] = _same_picture(expected, found)
                if not _verdicts[key]:
                    logger.warning('RAW photos of this camera stay with LibRaw')
                # The same photo must look the same every time, whichever came first.
                return found if _verdicts[key] else expected
    if not verdict or (found := picture()) is None:
        return None
    retain()        # only the sensor data was read, so the next pass can start from it
    return found


def develop_linear(raw, path, post_kwargs, balance, white, reference, retain, *, rawpy_module, should_cancel=None):
    """Camera-linear BGR codes of the unpacked ``raw``, or ``None`` when LibRaw has to do it.

    ``reference()`` gives LibRaw's picture; ``retain()`` keeps ``raw`` for later, if that was not needed.
    """
    if not enabled():
        return None
    return _develop('linear', path, _linear_recipe(raw, path, post_kwargs, balance, white, rawpy_module),
                    reference, retain, should_cancel)


def develop_display(raw, path, post_kwargs, retain, *, rawpy_module, should_cancel=None):
    """Like ``develop_linear``, for a photo with white balance, output colors and tone curve."""
    if not enabled():
        return None
    return _develop('display', path, _display_recipe(raw, path, post_kwargs, rawpy_module),
                    lambda: np.ascontiguousarray(raw.postprocess(**post_kwargs)[..., ::-1]), retain, should_cancel)
