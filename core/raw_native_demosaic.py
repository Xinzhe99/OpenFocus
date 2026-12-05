"""Native AHD demosaic for camera-linear RAW develops.

``load_linear_raw`` develops Bayer RAWs with LibRaw's adaptive homogeneity-directed (AHD)
demosaic in raw colour, unit white balance, no scaling and gamma 1. The native kernel
(``bayer_ahd_linear_u16``) computes the same samples, byte for byte, in a fraction of the
CPU time and without LibRaw's four-channel working image.

The kernel is used only when the result is provably LibRaw's:

* the develop asks for exactly the linear AHD settings, LibRaw is a tested version, and
  the mosaic is a full-size, three-colour, square-pixel 2x2 Bayer that is not a DNG;
* the session must be undeveloped (a develop rewrites the pattern rawpy reports, and the
  black level per channel with it): its pattern must equal the one a fresh LibRaw open
  reports. That open, through LibRaw's C API, also supplies ``rgb_cam``, which steers the
  homogeneity test but which rawpy does not expose;
* a mosaic holding a zero sample falls back, because LibRaw repairs zeros before
  demosaicing for some cameras;
* the first frame of each camera and size is developed both ways and compared; a
  mismatch keeps that camera on LibRaw for the rest of the process.

``OPENFOCUS_NATIVE_AHD=0`` turns the kernel off.
"""
from __future__ import annotations

import contextvars
import ctypes
import ctypes.util
import glob
import os
import platform
import sys
import threading
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Optional

import numpy as np

from utils.logging_setup import get_logger

logger = get_logger(__name__)

# The identity load_linear_raw reports when no make or model can be read.
UNIDENTIFIED_CAMERAS = frozenset({("OpenFocus", "Linear RAW")})
# LibRaw versions whose linear AHD develop the kernel reproduces.
TESTED_LIBRAW_VERSIONS = frozenset({(0, 22)})
# rawpy's arm64 LibRaw fuses the CIELab multiply-adds; the kernel keeps them separate, as
# LibRaw's x86-64 builds do.
TESTED_MACHINES = frozenset({"x86_64", "amd64"})


def supported_platform(rawpy_module) -> bool:
    return (platform.machine().lower() in TESTED_MACHINES
            and tuple(getattr(rawpy_module, "libraw_version", ())[:2]) in TESTED_LIBRAW_VERSIONS)

_decode_threads: contextvars.ContextVar[Optional[int]] = contextvars.ContextVar(
    "openfocus_raw_decode_threads", default=None)
_MAX_THREADS = 64


@contextmanager
def native_decode_threads(threads: int) -> Iterator[None]:
    """Let native demosaics in this context use ``threads`` threads, as LibRaw's OpenMP may."""
    token = _decode_threads.set(max(1, int(threads)))
    try:
        yield
    finally:
        _decode_threads.reset(token)


def decode_threads() -> int:
    """Threads for a native demosaic on this thread.

    Inside a decode scope, the scope's budget. Outside one, the team LibRaw's own OpenMP
    develop would start from this thread (which follows any OpenMP limit in force), or 1
    when rawpy's LibRaw has no OpenMP.
    """
    threads = _decode_threads.get()
    if threads is None:
        threads = _libraw_openmp_threads()
    return max(1, min(_MAX_THREADS, int(threads)))


_omp_lock = threading.Lock()
_omp_loaded = False
_omp_max_threads = None


def _libraw_openmp_threads() -> int:
    global _omp_loaded, _omp_max_threads
    with _omp_lock:
        if not _omp_loaded:
            _omp_loaded = True
            _omp_max_threads = _find_libraw_openmp()
    if _omp_max_threads is None:
        return 1
    return int(_omp_max_threads())


def _find_libraw_openmp():
    """``omp_get_max_threads`` of the OpenMP runtime bundled with rawpy, or None."""
    try:
        import rawpy
        from threadpoolctl import ThreadpoolController

        site = os.path.dirname(os.path.dirname(os.path.abspath(rawpy.__file__)))
        prefixes = tuple(os.path.normcase(os.path.join(site, name)) for name in
                         ("rawpy", "rawpy.libs", ".dylibs"))
        for info in ThreadpoolController().select(user_api="openmp").info():
            path = os.path.normcase(os.path.abspath(info.get("filepath", "")))
            if path.startswith(prefixes):
                function = ctypes.CDLL(info["filepath"]).omp_get_max_threads
                function.restype = ctypes.c_int
                function.argtypes = []
                return function
    except Exception:
        logger.debug("rawpy's OpenMP runtime not found", exc_info=True)
    return None


# --- LibRaw C API (rawpy's bundled library) -------------------------------------------

_capi_lock = threading.Lock()
_capi_loaded = False
_capi: Any = None


def _libraw_library_candidates(rawpy_module) -> list[str]:
    base = os.path.dirname(os.path.abspath(rawpy_module.__file__))
    patterns = ("libraw*.so*", "libraw*.dylib", "libraw*.dll", "raw*.dll")
    folders = (base, os.path.join(base, ".dylibs"), base + ".libs",
               os.path.join(os.path.dirname(base), "rawpy.libs"))
    found: list[str] = []
    for folder in folders:
        for pattern in patterns:
            for path in sorted(glob.glob(os.path.join(folder, pattern))):
                if os.path.isfile(path) and path not in found:
                    found.append(path)
    return found


def _load_libraw_capi(rawpy_module):
    """rawpy's own LibRaw, opened for its C API, or None."""
    global _capi_loaded, _capi
    if _capi_loaded:
        return _capi
    with _capi_lock:
        if _capi_loaded:
            return _capi
        lib = None
        for path in _libraw_library_candidates(rawpy_module):
            try:
                candidate = ctypes.CDLL(path)
                candidate.libraw_init
                candidate.libraw_open_file
                candidate.libraw_get_rgb_cam
                candidate.libraw_COLOR
                candidate.libraw_close
            except (OSError, AttributeError):
                continue
            lib = candidate
            break
        if lib is not None:
            lib.libraw_init.restype = ctypes.c_void_p
            lib.libraw_init.argtypes = [ctypes.c_uint]
            lib.libraw_open_file.restype = ctypes.c_int
            lib.libraw_open_file.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            lib.libraw_get_rgb_cam.restype = ctypes.c_float
            lib.libraw_get_rgb_cam.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
            lib.libraw_COLOR.restype = ctypes.c_int
            lib.libraw_COLOR.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
            lib.libraw_close.restype = None
            lib.libraw_close.argtypes = [ctypes.c_void_p]
            wide = getattr(lib, "libraw_open_wfile", None)
            if wide is not None:
                wide.restype = ctypes.c_int
                wide.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
        _capi = lib
        _capi_loaded = True
        return _capi


def libraw_probe(path, rawpy_module) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """LibRaw's ``rgb_cam`` (3x3 float32) and 2x2 colour pattern for ``path``, or None.

    The file is opened afresh through the C API, which only identifies it (about 2 ms);
    nothing is unpacked. The pattern is the undeveloped one, with the second green as 3.
    """
    lib = _load_libraw_capi(rawpy_module)
    if lib is None:
        return None
    handle = lib.libraw_init(0)
    if not handle:
        return None
    try:
        fspath = os.fspath(path)
        if sys.platform == "win32" and getattr(lib, "libraw_open_wfile", None) is not None:
            status = lib.libraw_open_wfile(handle, fspath)
        else:
            status = lib.libraw_open_file(handle, os.fsencode(fspath))
        if status != 0:
            return None
        cam = np.array([[lib.libraw_get_rgb_cam(handle, i, j) for j in range(3)]
                        for i in range(3)], dtype=np.float32)
        pattern = np.array([[lib.libraw_COLOR(handle, i, j) for j in range(2)]
                            for i in range(2)], dtype=np.int64)
    finally:
        lib.libraw_close(handle)
    return (cam, pattern) if np.isfinite(cam).all() else None


# --- CIELab cube-root table -----------------------------------------------------------

_table_lock = threading.Lock()
_table: Optional[np.ndarray] = None
_table_loaded = False


def _c_runtime_powf():
    """``powf`` from the C runtime LibRaw links against, or None."""
    names = (["ucrtbase", "msvcrt"] if sys.platform == "win32"
             else [ctypes.util.find_library("m") or "", "libm.so.6"])
    for name in names:
        if not name:
            continue
        try:
            powf = ctypes.CDLL(name).powf
        except (OSError, AttributeError):
            continue
        powf.restype = ctypes.c_float
        powf.argtypes = [ctypes.c_float, ctypes.c_float]
        return powf
    return None


def cube_root_table() -> Optional[np.ndarray]:
    """LibRaw's CIE f(t) table for t = i / 65535, built with the C runtime's own ``powf``.

    Single-precision throughout, as LibRaw computes it: the cube root above the 0.008856
    knee, 7.787 t + 16/116 below. Taking powf from the runtime rather than the compiler's
    math library keeps the table equal to LibRaw's wherever both use that runtime.
    """
    global _table, _table_loaded
    if _table_loaded:
        return _table
    with _table_lock:
        if _table_loaded:
            return _table
        powf = _c_runtime_powf()
        table = None
        if powf is not None:
            t = np.arange(65536, dtype=np.float32) / np.float32(65535.0)
            table = t * np.float32(7.787) + np.float32(16.0) / np.float32(116.0)
            third = float(np.float32(1.0) / np.float32(3.0))
            above = np.flatnonzero(t > np.float32(0.008856))
            table[above] = [powf(float(v), third) for v in t[above]]
            table = np.ascontiguousarray(table, dtype=np.float32)
            table.setflags(write=False)
        _table = table
        _table_loaded = True
        return _table


# --- Gates ----------------------------------------------------------------------------

def _same_setting(value, expected) -> bool:
    if isinstance(expected, (list, tuple)):
        return isinstance(value, (list, tuple)) and list(value) == list(expected)
    return value == expected


def _linear_ahd_kwargs(post_kwargs: dict, rawpy_module) -> bool:
    """True when ``post_kwargs`` asks for exactly LibRaw's full-size linear AHD develop."""
    required = {
        "user_wb": [1, 1, 1, 1],
        "no_auto_scale": True,
        "no_auto_bright": True,
        "gamma": (1, 1),
        "output_bps": 16,
        "half_size": False,
        "output_color": rawpy_module.ColorSpace.raw,
    }
    allowed = dict(required, demosaic_algorithm=rawpy_module.DemosaicAlgorithm.AHD)
    return (all(key in post_kwargs for key in required)
            and all(key in allowed and _same_setting(value, allowed[key])
                    for key, value in post_kwargs.items()))


def _bayer_layout(raw) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """(colour, black) per 2x2 position from a session LibRaw has not developed yet."""
    pattern = np.asarray(raw.raw_pattern)
    if pattern.shape != (2, 2) or not np.isin(pattern, (0, 1, 2, 3)).all():
        return None
    color = np.where(pattern == 3, 1, pattern).astype(np.int32)
    greens_main = color[0, 0] == 1 == color[1, 1] and {color[0, 1], color[1, 0]} == {0, 2}
    greens_anti = color[0, 1] == 1 == color[1, 0] and {color[0, 0], color[1, 1]} == {0, 2}
    if not (greens_main or greens_anti):
        return None
    black = np.asarray(raw.black_level_per_channel, dtype=np.int64)
    if black.shape != (4,) or np.any(black < 0) or np.any(black > 65535):
        return None
    return color, black[pattern].astype(np.uint16)


def _native_kernel():
    from core._native import load_native

    native = load_native()
    return getattr(native, "bayer_ahd_linear_u16", None) if native is not None else None


# --- First-frame check per camera -----------------------------------------------------

_verdict_lock = threading.Lock()
_verdicts: dict[tuple, bool] = {}
# Cameras that produced a frame with zero samples: their frames are scanned (about 2 ms)
# before the kernel runs, so a frame LibRaw must repair is not developed twice.
_zero_prone: set[tuple] = set()


def reset_verdicts() -> None:
    with _verdict_lock:
        _verdicts.clear()
        _zero_prone.clear()


def develop_linear_ahd(raw, path, post_kwargs: dict, libraw_develop: Callable[[], np.ndarray], *,
                       camera: tuple[str, str], is_dng: bool, rawpy_module,
                       admit_check: Callable[[int], Any]) -> np.ndarray:
    """LibRaw's linear develop of the unpacked session ``raw``, natively when provably identical.

    ``libraw_develop`` runs LibRaw's own develop; it is used whenever a gate fails, and on
    the first frame of each camera to check the kernel against it. That check keeps the
    native output while LibRaw develops: ``admit_check(extra_bytes)`` must admit LibRaw's
    develop plus that much more, raising ``ResourceLimitError`` when it cannot.
    """
    # Unidentified cameras share one placeholder name, so a verdict could not be trusted
    # across them.
    make, model = (str(part).strip() for part in camera)
    if not make or not model or (make, model) in UNIDENTIFIED_CAMERAS:
        return libraw_develop()
    native = _plan_native(raw, path, post_kwargs, is_dng=is_dng, rawpy_module=rawpy_module)
    if native is None:
        return libraw_develop()
    kernel, color, black, cam, table, flip, mosaic = native
    height, width = mosaic.shape
    key = (make, model, os.path.splitext(os.fspath(path))[1].lower(),
           height, width)
    with _verdict_lock:
        verdict = _verdicts.get(key)
        zero_prone = key in _zero_prone
    if verdict is False or (zero_prone and not mosaic.all()):
        return libraw_develop()
    shape = (width, height, 3) if flip & 4 else (height, width, 3)
    if verdict is None:
        from core.resource_policy import ResourceLimitError

        # Checking holds the native output through LibRaw's develop; without room for
        # both, stay on LibRaw.
        try:
            admit_check(int(np.prod(shape)) * 2)
        except ResourceLimitError:
            return libraw_develop()
    out = np.empty(shape, dtype=np.uint16)
    try:
        saw_zero = kernel(mosaic, color, black, cam, table, flip, out, decode_threads())
    except (TypeError, ValueError) as exc:
        logger.warning("Native AHD demosaic refused %s: %s", os.fspath(path), exc)
        return libraw_develop()
    if saw_zero:
        with _verdict_lock:
            _zero_prone.add(key)
        del out
        return libraw_develop()
    if verdict:
        return out
    reference = libraw_develop()
    same = reference.shape == out.shape and reference.dtype == out.dtype and np.array_equal(reference, out)
    with _verdict_lock:
        # A mismatch wins over a match recorded by a concurrent first frame.
        if same:
            _verdicts.setdefault(key, True)
        else:
            _verdicts[key] = False
    if same:
        logger.info("Native AHD demosaic matches LibRaw for %s %s (%dx%d); using it",
                    key[0], key[1], width, height)
    else:
        differing = (int(np.any(reference != out, axis=-1).sum())
                     if reference.shape == out.shape else -1)
        logger.warning("Native AHD demosaic differs from LibRaw for %s %s (%dx%d, %d pixels); "
                       "keeping LibRaw for this camera", key[0], key[1], width, height, differing)
    return reference


def _plan_native(raw, path, post_kwargs, *, is_dng, rawpy_module):
    if (os.environ.get("OPENFOCUS_NATIVE_AHD", "").strip() == "0" or is_dng
            or os.path.splitext(os.fspath(path))[1].lower() == ".dng"):
        return None
    if not supported_platform(rawpy_module):
        return None
    if not _linear_ahd_kwargs(post_kwargs, rawpy_module):
        return None
    kernel = _native_kernel()
    table = cube_root_table() if kernel is not None else None
    if table is None:
        return None
    try:
        if raw.raw_type != rawpy_module.RawType.Flat or raw.num_colors != 3:
            return None
        sizes = raw.sizes
        if float(sizes.pixel_aspect) != 1.0:
            return None
        # LibRaw keeps some orientations in degrees until it develops; map them as it does.
        flip = {270: 5, 180: 3, 90: 6}.get((int(sizes.flip) + 3600) % 360, int(sizes.flip))
        if not 0 <= flip <= 7:
            return None
        layout = _bayer_layout(raw)
        if layout is None:
            return None
        mosaic = raw.raw_image_visible
    except Exception:
        logger.debug("Native AHD demosaic: session not readable", exc_info=True)
        return None
    if (not isinstance(mosaic, np.ndarray) or mosaic.dtype != np.uint16 or mosaic.ndim != 2
            or mosaic.shape != (sizes.height, sizes.width) or min(mosaic.shape) < 16
            or mosaic.strides[1] != mosaic.itemsize):
        return None
    probe = libraw_probe(path, rawpy_module)
    if probe is None:
        return None
    cam, fresh_pattern = probe
    # A session LibRaw already developed reports a rewritten pattern, and with it the
    # wrong black level for the second green; only an undeveloped one qualifies.
    if not np.array_equal(fresh_pattern, np.asarray(raw.raw_pattern)):
        return None
    color, black = layout
    return kernel, color, black, cam, table, flip, mosaic
