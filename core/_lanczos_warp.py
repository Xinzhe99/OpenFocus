"""Native Lanczos4 perspective warp producing OpenCV's exact uint16 bytes for 3-channel AVX2 paths."""
import threading
from math import isfinite, ulp

import cv2
import numpy as np

from core._native import load_native
from utils.logging_setup import get_logger

_log = get_logger(__name__)
_lock, _state = threading.Lock(), {}
_FLAGS = (cv2.INTER_LANCZOS4, cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP)

def _native():
    mod = load_native()
    return mod if mod is not None and hasattr(mod, 'of_lanczos4_warp_u16_rows') else None

def weight_table():
    """OpenCV's Lanczos4 weights (32x32 phases of 8x8 taps) read from the installed cv2."""
    if (table := _state.get('table')) is None:
        impulse = np.zeros((25, 25), np.float32)
        impulse[12, 12] = 1
        coords = np.empty((32, 8, 2), np.int16)
        coords[..., 0], coords[..., 1] = np.arange(15, 7, -1), 12
        taps = cv2.remap(impulse, coords, np.broadcast_to(np.arange(32, dtype=np.uint16)[:, None], (32, 8)).copy(),
                         cv2.INTER_LANCZOS4)
        table = np.ascontiguousarray(
            (taps[:, None, :, None] * taps[None, :, None, :]).astype(np.float32).reshape(1024, 64))
        _state['table'] = table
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

def _run(mod, src, out, minv, start, stop, allow_simd=True):
    mod.of_lanczos4_warp_u16_rows(src, out, minv, weight_table(), int(start), int(stop), bool(allow_simd))

def native_warp(src, M, dsize, flags, *, allow_simd=True):
    """Run the native kernel on a whole image, ungated (tests and self-check)."""
    w, h = dsize
    out = np.empty((h, w) + src.shape[2:], np.uint16)
    _run(_native(), np.ascontiguousarray(src), out, _inverse(M, flags), 0, h, allow_simd)
    return out

def _probes():
    rng = np.random.default_rng(20261129)
    yield (rng.integers(0, 65536, (61, 67, 3), dtype=np.uint16),
           np.array(((33 / 32, 0.0, 0.0), (0.0, 33 / 32, 0.0), (0.0, 0.0, 1.0))),
           (60, 56), cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP)
    img = rng.integers(0, 65536, (97, 83, 3), dtype=np.uint16)
    for M in (np.array(((1.002, -.004, 5.37), (.003, .998, -3.81), (1e-5, -2e-5, 1))),
              np.array(((.94, .08, -7.4), (-.06, 1.05, 6.7), (4e-4, -3e-4, 1))),
              np.array(((1.0, 0.0, -40.3), (0.0, 1.0, 51.7), (0.0, 0.0, 1.0)))):
        for dtype in (np.float64, np.float32):
            yield img, M.astype(dtype), (83, 97), cv2.INTER_LANCZOS4
    yield img[:13], np.array(((0.97, 0.02, 1.25), (-0.01, 1.01, 0.5), (0, 0, 1.0))), (83, 7), cv2.INTER_LANCZOS4

def self_check():
    """True once the native kernel has reproduced cv2 on the probe warps in this process."""
    if (ok := _state.get('ok')) is not None:
        return ok
    with _lock:
        if (ok := _state.get('ok')) is None:
            ok = False
            try:
                if _native() is not None:
                    ok = all(np.array_equal(
                        native_warp(s, M, dsize, f),
                        cv2.warpPerspective(s, M, dsize, flags=f, borderMode=cv2.BORDER_CONSTANT))
                        for s, M, dsize, f in _probes())
                    if not ok:
                        _log.warning('Native Lanczos4 warp disagreed with cv2 %s; using cv2', cv2.__version__)
            except Exception:
                _log.warning('Native Lanczos4 warp self-check failed; using cv2', exc_info=True)
                ok = False
            _state['ok'] = ok
    return ok

def _eligible(src, dsize, flags, destination):
    if (flags not in _FLAGS or not isinstance(src, np.ndarray) or src.dtype != np.uint16 or src.ndim != 3
            or src.shape[2] != 3 or not src.flags.aligned or src.strides[2] != 2 or src.strides[1] != 6
            or src.strides[0] < 6 * src.shape[1]):
        return False
    w, h = (int(v) for v in dsize)
    if not (0 < w < 32767 and 0 < h < 32767 and 0 < src.shape[0] < 32767 and 0 < src.shape[1] < 32767):
        return False
    if destination is not None and (
            not isinstance(destination, np.ndarray) or destination.dtype != np.uint16
            or destination.shape != (h, w, 3) or not destination.flags.aligned
            or not destination.flags.c_contiguous or destination.strides != (6 * w, 6, 2)
            or not destination.flags.writeable or np.may_share_memory(destination, src)):
        return False
    return (mod := _native()) is not None and 'AVX2' in mod.simd_info() and self_check()

def warp(src, M, dsize, flags, *, threads=1, destination=None, should_cancel=None):
    """cv2's Lanczos4 warp result computed natively, or None when cv2 should do it."""
    if not _eligible(src, dsize, flags, destination):
        return None
    w, h = (int(v) for v in dsize)
    if (minv := _inverse(M, flags)) is None or not _finite_coordinates(minv, w, h):
        return None
    out, mod = destination if destination is not None else np.empty((h, w, 3), np.uint16), _native()
    if threads <= 1 and should_cancel is None:
        _run(mod, src, out, minv, 0, h)
        return out
    from core.openfocus_alignment import _run_row_bands
    _run_row_bands(h, 64, should_cancel, lambda start, stop: _run(mod, src, out, minv, start, stop),
                   parallel_pixels=h * w, workers=max(1, int(threads)))
    return out
