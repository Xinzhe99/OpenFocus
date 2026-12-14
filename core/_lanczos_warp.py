"""Lanczos4 coefficients and verified native warps for packed RGB images."""
import threading
from math import isfinite, ulp
from numbers import Real

import cv2
import numpy as np

from core._native import load_native
from utils.logging_setup import get_logger

_log = get_logger(__name__)
_lock, _state = threading.Lock(), {}
_FLAGS = (cv2.INTER_LANCZOS4, cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP)

def _native():
    mod = load_native()
    return mod if mod is not None and hasattr(mod, 'of_lanczos4_warp_rows') else None

def weight_table(dtype=np.uint16):
    """OpenCV's 32×32 phases of 8×8 taps, in float32 or signed Q15."""
    key = ('table', np.dtype(dtype))
    if (table := _state.get(key)) is None:
        impulse = np.zeros((25, 25), np.float32)
        impulse[12, 12] = 1
        coords = np.empty((32, 8, 2), np.int16)
        coords[..., 0], coords[..., 1] = np.arange(15, 7, -1), 12
        taps = cv2.remap(impulse, coords, np.broadcast_to(np.arange(32, dtype=np.uint16)[:, None], (32, 8)).copy(),
                         cv2.INTER_LANCZOS4)
        table = (taps[:, None, :, None] * taps[None, :, None, :]).reshape(1024, 64)
        if dtype == np.uint8:
            # OpenCV corrects rounding at one central tap so each phase sums to 32768.
            table = np.rint(table * 32768).clip(-32768, 32767).astype(np.int16)
            delta = 32768 - table.sum(axis=1)
            center = np.array([36, 37, 44, 45])
            taps = table[:, center]
            index = np.where(delta > 0, taps.argmax(axis=1), taps.argmin(axis=1))
            table[np.arange(len(table)), center[index]] += delta.astype(np.int16)
        _state[key] = table
    return table

def _inverse(M, flags):
    M = np.asarray(M)
    if M.shape not in ((3, 3), (9,)) or M.dtype not in (np.float32, np.float64):
        return None
    M = M.reshape(3, 3).astype(np.float64)
    if not flags & cv2.WARP_INVERSE_MAP:
        ok, M = cv2.invert(M, flags=cv2.DECOMP_LU)
        if not ok:
            return None
    return np.ascontiguousarray(M.reshape(9), np.float64) if np.isfinite(M).all() else None

def _finite_coordinates(M, width, height):
    a, b, c, d, e, f, p, q, r = map(float, M)
    x, y = width - 1, height - 1
    num_bound = 2.0 * max(abs(a) * x + abs(b) * y + abs(c), abs(d) * x + abs(e) * y + abs(f))
    denom_var = 2.0 * (abs(p) * x + abs(q) * y)
    if not isfinite(num_bound) or not isfinite(denom_bound := denom_var + 2.0 * abs(r)):
        return False
    if denom_bound == 0.0:
        return True
    scale = 32.0 / max(min(ulp(coef) for coef in (p, q, r) if coef), 0.5 * abs(r) - denom_var)
    return isfinite(scale) and isfinite(num_bound * scale)

def _run(mod, src, out, minv, start, stop, allow_simd=True, tile_mask=None):
    mask, size = tile_mask if tile_mask is not None else (None, 0)
    mod.of_lanczos4_warp_rows(src, out, minv, weight_table(src.dtype), int(start), int(stop),
                              bool(allow_simd), mask, size)

def native_warp(src, M, dsize, flags, *, allow_simd=True):
    """Run the native kernel on a whole image, ungated (tests and self-check)."""
    w, h = dsize
    out = np.empty((h, w) + src.shape[2:], src.dtype)
    _run(_native(), np.ascontiguousarray(src), out, _inverse(M, flags), 0, h, allow_simd)
    return out

def _probes(dtype):
    rng = np.random.default_rng(20261129)
    high = np.iinfo(dtype).max + 1
    yield (rng.integers(0, high, (61, 67, 3), dtype=dtype),
           np.array(((33 / 32, 0.0, 0.0), (0.0, 33 / 32, 0.0), (0.0, 0.0, 1.0))),
           (60, 56), cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP)
    img = rng.integers(0, high, (97, 83, 3), dtype=dtype)
    for M in (np.array(((1.002, -.004, 5.37), (.003, .998, -3.81), (1e-5, -2e-5, 1))),
              np.array(((.94, .08, -7.4), (-.06, 1.05, 6.7), (4e-4, -3e-4, 1))),
              np.array(((1.0, 0.0, -40.3), (0.0, 1.0, 51.7), (0.0, 0.0, 1.0)))):
        for matrix_dtype in (np.float64, np.float32):
            yield img, M.astype(matrix_dtype), (83, 97), cv2.INTER_LANCZOS4
    yield img[:13], np.array(((0.97, 0.02, 1.25), (-0.01, 1.01, 0.5), (0, 0, 1.0))), (83, 7), cv2.INTER_LANCZOS4

def self_check(dtype=np.uint16):
    """Enable each precision independently after byte-exact comparison with cv2."""
    key = ('ok', np.dtype(dtype))
    if (ok := _state.get(key)) is not None:
        return ok
    with _lock:
        if (ok := _state.get(key)) is None:
            ok = False
            try:
                if _native() is not None:
                    ok = all(np.array_equal(
                        native_warp(s, M, dsize, f),
                        cv2.warpPerspective(s, M, dsize, flags=f, borderMode=cv2.BORDER_CONSTANT))
                        for s, M, dsize, f in _probes(dtype))
                    if not ok:
                        _log.warning('Native Lanczos4 warp disagreed with cv2 %s; using cv2', cv2.__version__)
            except Exception:
                _log.warning('Native Lanczos4 warp self-check failed; using cv2', exc_info=True)
                ok = False
            _state[key] = ok
    return ok

def _eligible(src, dsize, flags, destination):
    if (flags not in _FLAGS or not isinstance(src, np.ndarray) or src.dtype not in (np.uint8, np.uint16)
            or src.ndim != 3 or src.shape[2] != 3 or not src.flags.aligned
            or src.strides[2] != src.itemsize or src.strides[1] != 3 * src.itemsize
            or src.strides[0] < 3 * src.itemsize * src.shape[1]):
        return False
    w, h = (int(v) for v in dsize)
    if not (0 < w < 32767 and 0 < h < 32767 and 0 < src.shape[0] < 32767 and 0 < src.shape[1] < 32767):
        return False
    if destination is not None and (
            not isinstance(destination, np.ndarray) or destination.dtype != src.dtype
            or destination.shape != (h, w, 3) or not destination.flags.aligned
            or destination.strides != (3 * src.itemsize * w, 3 * src.itemsize, src.itemsize)
            or not destination.flags.writeable or np.may_share_memory(destination, src)):
        return False
    return (mod := _native()) is not None and 'AVX2' in mod.simd_info() and self_check(src.dtype)

def normalize_exposure_gain(exposure_gain):
    """Validate a ``None``/scalar/BGR 3-tuple gain into ``None``, ``float`` or tuple.

    ``None`` and an all-ones request mean "no gain", so callers keep their
    untouched zero-overhead path.
    """
    if exposure_gain is None:
        return None
    if isinstance(exposure_gain, Real):
        gains = (float(exposure_gain),) * 3
    elif isinstance(exposure_gain, (tuple, list)) and len(exposure_gain) == 3:
        gains = tuple(float(value) for value in exposure_gain)
    else:
        raise ValueError('exposure_gain must be a scalar or a 3-tuple of BGR gains')
    if not all(isfinite(gain) for gain in gains):
        raise ValueError('exposure_gain must be finite')
    if all(gain == 1.0 for gain in gains):
        return None
    return gains[0] if len(set(gains)) == 1 else gains


def _warp_rows(src, M, dsize, flags, threads, destination, should_cancel, tile_mask):
    if not _eligible(src, dsize, flags, destination):
        return None
    w, h = (int(v) for v in dsize)
    if (minv := _inverse(M, flags)) is None or not _finite_coordinates(minv, w, h):
        return None
    out, mod = destination if destination is not None else np.empty((h, w, 3), src.dtype), _native()

    def run(start, stop):
        _run(mod, src, out, minv, start, stop, tile_mask=tile_mask)

    if threads <= 1 and should_cancel is None:
        run(0, h)
        return out
    from core.openfocus_alignment import _run_row_bands
    # Each pixel requires 64 taps per channel, even on small previews.
    _run_row_bands(h, 64, should_cancel, run, parallel_pixels=h * w, workers=max(1, int(threads)),
                   min_pixels=128 * 128)
    return out


def warp(src, M, dsize, flags, *, threads=1, destination=None, should_cancel=None, tile_mask=None, exposure_gain=None):
    """cv2's Lanczos4 warp result computed natively, or None when cv2 should do it.

    ``exposure_gain`` (``None``, a scalar, or BGR 3-tuple gains) folds the
    exposure multiply into the returned pixels: the warp runs exactly as before
    and the gain is applied to its result, so an exposure-matched caller never
    pays for a second full-image pass of its own. With a gain the function
    always answers (cv2 when the native kernel is not eligible); without one it
    keeps returning ``None`` for cv2 to do.
    """
    gain = normalize_exposure_gain(exposure_gain)
    if gain is None:
        return _warp_rows(src, M, dsize, flags, threads, destination, should_cancel, tile_mask)
    if src.dtype not in (np.uint8, np.uint16):
        raise ValueError('exposure_gain is supported for uint8 and uint16 warps only')
    if isinstance(gain, tuple) and not (src.ndim == 3 and src.shape[2] == 3):
        raise ValueError('BGR 3-tuple exposure_gain requires a 3-channel image')
    from utils.image_utils import apply_exposure_gain
    warped = _warp_rows(src, M, dsize, flags, threads, None, should_cancel, tile_mask)
    if warped is None:
        warped = cv2.warpPerspective(src, M, dsize, flags=flags, borderMode=cv2.BORDER_CONSTANT)
    if destination is not None:
        apply_exposure_gain(warped, gain, out=destination)
        return destination
    return apply_exposure_gain(warped, gain)
