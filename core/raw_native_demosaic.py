"""Native AHD demosaic for camera-linear RAW develops."""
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
import tifffile

from utils.logging_setup import get_logger

logger = get_logger(__name__)
UNIDENTIFIED_CAMERAS = frozenset({("OpenFocus", "Linear RAW")})
TESTED_LIBRAW_VERSIONS = frozenset({(0, 21), (0, 22), (0, 23)})
TESTED_MACHINES = frozenset({"x86_64", "amd64", "arm64", "aarch64"})
# One matching frame does not prove the next where only some frames differ: LibRaw 0.21 steers AHD slightly
# differently, and its ARM builds fuse multiply and add, which tips ties between directions.
BALANCED_LIBRAW_VERSIONS = TESTED_LIBRAW_VERSIONS - {(0, 21)}
BALANCED_MACHINES = frozenset({"x86_64", "amd64"})
_decode_threads: contextvars.ContextVar[Optional[int]] = contextvars.ContextVar(
    "openfocus_raw_decode_threads", default=None)
_MAX_THREADS = 64
_omp_lock, _omp_loaded, _omp_max_threads = threading.Lock(), False, None
_capi_lock, _capi_loaded, _capi = threading.Lock(), False, None
_table_lock, _table, _table_loaded = threading.Lock(), None, False
_verdict_lock, _verdicts, _zero_prone = threading.Lock(), {}, set()

_LIBRAW_SIGS = (
    ("libraw_init", ctypes.c_void_p, [ctypes.c_uint]),
    ("libraw_open_file", ctypes.c_int, [ctypes.c_void_p, ctypes.c_char_p]),
    ("libraw_get_rgb_cam", ctypes.c_float, [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]),
    ("libraw_COLOR", ctypes.c_int, [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]),
    ("libraw_close", None, [ctypes.c_void_p]),
)

def supported_platform(rawpy_module) -> bool:
    return (platform.machine().lower() in TESTED_MACHINES
            and tuple(getattr(rawpy_module, "libraw_version", ())[:2]) in TESTED_LIBRAW_VERSIONS)

def supports_balance(rawpy_module) -> bool:
    """Whether the native kernel also matches LibRaw on a mosaic scaled before the demosaic."""
    return (platform.machine().lower() in BALANCED_MACHINES
            and tuple(getattr(rawpy_module, "libraw_version", ())[:2]) in BALANCED_LIBRAW_VERSIONS)

@contextmanager
def native_decode_threads(threads: int) -> Iterator[None]:
    """Let native demosaics in this context use ``threads`` threads, as LibRaw's OpenMP may."""
    token = _decode_threads.set(max(1, int(threads)))
    try:
        yield
    finally:
        _decode_threads.reset(token)

def decode_threads() -> int:
    """Threads for a native demosaic on this thread."""
    threads = _decode_threads.get()
    return max(1, min(_MAX_THREADS, int(_libraw_openmp_threads() if threads is None else threads)))

def _libraw_openmp_threads() -> int:
    global _omp_loaded, _omp_max_threads
    with _omp_lock:
        if not _omp_loaded:
            _omp_loaded, _omp_max_threads = True, _find_libraw_openmp()
    return 1 if _omp_max_threads is None else int(_omp_max_threads())

def _find_libraw_openmp():
    try:
        import rawpy
        from threadpoolctl import ThreadpoolController
        site = os.path.dirname(os.path.dirname(os.path.abspath(rawpy.__file__)))
        prefixes = tuple(os.path.normcase(os.path.join(site, n)) for n in ("rawpy", "rawpy.libs", ".dylibs"))
        for info in ThreadpoolController().select(user_api="openmp").info():
            if os.path.normcase(os.path.abspath(info.get("filepath", ""))).startswith(prefixes):
                fn = ctypes.CDLL(info["filepath"]).omp_get_max_threads
                fn.restype, fn.argtypes = ctypes.c_int, []
                return fn
    except Exception:
        logger.debug("rawpy's OpenMP runtime not found", exc_info=True)
    return None

def _libraw_library_candidates(rawpy_module) -> list[str]:
    base = os.path.dirname(os.path.abspath(rawpy_module.__file__))
    folders = (base, os.path.join(base, ".dylibs"), base + ".libs", os.path.join(os.path.dirname(base), "rawpy.libs"))
    found: list[str] = []
    for folder in folders:
        for pattern in ("libraw*.so*", "libraw*.dylib", "libraw*.dll", "raw*.dll"):
            for path in sorted(glob.glob(os.path.join(folder, pattern))):
                if os.path.isfile(path) and path not in found:
                    found.append(path)
    return found

def _load_libraw_capi(rawpy_module):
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
                for attr, _, _ in _LIBRAW_SIGS:
                    getattr(candidate, attr)
                lib = candidate
                break
            except (OSError, AttributeError):
                continue
        if lib is not None:
            for attr, restype, argtypes in _LIBRAW_SIGS:
                fn = getattr(lib, attr)
                fn.restype, fn.argtypes = restype, argtypes
            if (wide := getattr(lib, "libraw_open_wfile", None)) is not None:
                wide.restype, wide.argtypes = ctypes.c_int, [ctypes.c_void_p, ctypes.c_wchar_p]
        _capi, _capi_loaded = lib, True
        return _capi

def libraw_probe(path, rawpy_module) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """LibRaw's ``rgb_cam`` (3x3 float32) and 2x2 colour pattern for ``path``, or None."""
    if (lib := _load_libraw_capi(rawpy_module)) is None or not (handle := lib.libraw_init(0)):
        return None
    try:
        fspath = os.fspath(path)
        status = (lib.libraw_open_wfile(handle, fspath)
                  if sys.platform == "win32" and getattr(lib, "libraw_open_wfile", None) is not None
                  else lib.libraw_open_file(handle, os.fsencode(fspath)))
        if status != 0:
            return None
        cam = np.array([[lib.libraw_get_rgb_cam(handle, i, j) for j in range(3)] for i in range(3)], dtype=np.float32)
        pattern = np.array([[lib.libraw_COLOR(handle, i, j) for j in range(2)] for i in range(2)], dtype=np.int64)
    finally:
        lib.libraw_close(handle)
    return (cam, pattern) if np.isfinite(cam).all() else None

def _c_runtime_powf():
    names = (["ucrtbase", "msvcrt"] if sys.platform == "win32"
             else [ctypes.util.find_library("m") or "", "libm.so.6"])
    for name in names:
        if not name:
            continue
        try:
            powf = ctypes.CDLL(name).powf
        except (OSError, AttributeError):
            continue
        powf.restype, powf.argtypes = ctypes.c_float, [ctypes.c_float, ctypes.c_float]
        return powf
    return None

def cube_root_table() -> Optional[np.ndarray]:
    """LibRaw's CIE f(t) table for t = i / 65535, built with the C runtime's own ``powf``."""
    global _table, _table_loaded
    if _table_loaded:
        return _table
    with _table_lock:
        if _table_loaded:
            return _table
        table = None
        if (powf := _c_runtime_powf()) is not None:
            t = np.arange(65536, dtype=np.float32) / np.float32(65535.0)
            table = t * np.float32(7.787) + np.float32(16.0) / np.float32(116.0)
            third = float(np.float32(1.0) / np.float32(3.0))
            above = np.flatnonzero(t > np.float32(0.008856))
            table[above] = [powf(float(v), third) for v in t[above]]
            table = np.ascontiguousarray(table, dtype=np.float32)
            table.setflags(write=False)
        _table, _table_loaded = table, True
        return _table

def _same_setting(value, expected) -> bool:
    if isinstance(expected, (list, tuple)):
        return isinstance(value, (list, tuple)) and list(value) == list(expected)
    return value == expected

def _linear_ahd_kwargs(post_kwargs: dict, rawpy_module) -> bool:
    required = {
        "user_wb": [1, 1, 1, 1], "no_auto_scale": True, "no_auto_bright": True,
        "gamma": (1, 1), "output_bps": 16, "half_size": False, "output_color": rawpy_module.ColorSpace.raw,
    }
    allowed = dict(required, demosaic_algorithm=rawpy_module.DemosaicAlgorithm.AHD)
    return (all(k in post_kwargs for k in required)
            and all(k in allowed and _same_setting(v, allowed[k]) for k, v in post_kwargs.items()))

def _bayer_layout(raw) -> Optional[tuple[np.ndarray, np.ndarray]]:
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

def reset_verdicts() -> None:
    with _verdict_lock:
        _verdicts.clear()
        _zero_prone.clear()

def develop_linear_ahd(raw, path, post_kwargs: dict, libraw_develop: Callable[[], np.ndarray], *,
                       camera: tuple[str, str], is_dng: bool, rawpy_module,
                       admit_check: Callable[[int], Any], balance=None) -> np.ndarray:
    """LibRaw's linear develop of ``raw``, using the native kernel once verified identical.

    ``balance`` holds the RGB factors that ``libraw_develop`` scales the mosaic by
    (see ``raw_develop.balanced_linear_kwargs``); ``post_kwargs`` are the ones without them.
    """
    make, model = (str(part).strip() for part in camera)
    if (not make or not model or (make, model) in UNIDENTIFIED_CAMERAS
            or (native := _plan_native(raw, path, post_kwargs, is_dng=is_dng, rawpy_module=rawpy_module)) is None):
        return libraw_develop()
    kernel, color, black, cam, table, flip, mosaic = native
    height, width = mosaic.shape
    key = (make, model, os.path.splitext(os.fspath(path))[1].lower(), height, width)
    scaling = {}
    if balance is not None:
        if (not supports_balance(rawpy_module) or (is_dng and _wide_black_pattern(path))
                or (scale := _mosaic_scale(raw, color, balance)) is None):
            return libraw_develop()
        key, scaling = (*key, 'balanced'), {'scale': scale}
    with _verdict_lock:
        verdict, zero_prone = _verdicts.get(key), key in _zero_prone
    if verdict is False or (zero_prone and not mosaic.all()):
        return libraw_develop()
    shape = (width, height, 3) if flip & 4 else (height, width, 3)
    if verdict is None:
        from core.resource_policy import ResourceLimitError
        try:
            admit_check(int(np.prod(shape)) * 2)
        except ResourceLimitError:
            return libraw_develop()
    out = np.empty(shape, dtype=np.uint16)
    try:
        saw_zero = kernel(mosaic, color, black, cam, table, flip, out, decode_threads(), **scaling)
    except (TypeError, ValueError) as exc:
        logger.warning("Native AHD demosaic refused %s: %s", os.fspath(path), exc)
        del out
        if isinstance(exc, TypeError):      # an older native library, which would refuse every frame
            with _verdict_lock:
                _verdicts[key] = False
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
        _verdicts.setdefault(key, True) if same else _verdicts.__setitem__(key, False)
    if same:
        logger.info("Native AHD demosaic matches LibRaw for %s %s (%dx%d); using it", key[0], key[1], width, height)
    else:
        differing = int(np.any(reference != out, axis=-1).sum()) if reference.shape == out.shape else -1
        logger.warning("Native AHD demosaic differs from LibRaw for %s %s (%dx%d, %d pixels); "
                       "keeping LibRaw for this camera", key[0], key[1], width, height, differing)
    return reference

def _wide_black_pattern(path) -> bool:
    """Whether a DNG may repeat its black level over more than 2x2 sites, which RawPy does not report."""
    try:
        with tifffile.TiffFile(path) as tif:
            pages = [page for top in tif.pages for page in (top, *(getattr(top, "pages", None) or ()))]
            repeats = [page.tags.get(50713) for page in pages]
            return any(tag is not None and max(np.atleast_1d(tag.value)) > 2 for tag in repeats)
    except Exception:
        logger.debug("Native AHD demosaic: black level pattern not readable", exc_info=True)
        return True

def _mosaic_scale(raw, color, balance) -> Optional[np.ndarray]:
    """LibRaw's scale of each site of the 2x2 pattern, rounded the way ``scale_colors`` rounds it."""
    maximum = int(raw.white_level) - int(min(raw.black_level_per_channel))
    if maximum <= 0:
        return None
    # Single precision, as in LibRaw 0.22: a different last digit would change samples that land on a whole code.
    return (np.asarray(balance, np.float32) * np.float32(65535) / np.float32(maximum))[color]

def _plan_native(raw, path, post_kwargs, *, is_dng, rawpy_module):
    if (os.environ.get("OPENFOCUS_NATIVE_AHD", "").strip() == "0"
            or not supported_platform(rawpy_module) or not _linear_ahd_kwargs(post_kwargs, rawpy_module)):
        return None
    kernel = _native_kernel()
    if (table := cube_root_table() if kernel is not None else None) is None:
        return None
    try:
        if raw.raw_type != rawpy_module.RawType.Flat or raw.num_colors != 3 or float((sizes := raw.sizes).pixel_aspect) != 1.0:
            return None
        flip = {270: 5, 180: 3, 90: 6}.get((int(sizes.flip) + 3600) % 360, int(sizes.flip))
        if (layout := _bayer_layout(raw) if 0 <= flip <= 7 else None) is None:
            return None
        mosaic = raw.raw_image_visible
    except Exception:
        logger.debug("Native AHD demosaic: session not readable", exc_info=True)
        return None
    if (not isinstance(mosaic, np.ndarray) or mosaic.dtype != np.uint16 or mosaic.ndim != 2
            or mosaic.shape != (sizes.height, sizes.width) or min(mosaic.shape) < 16
            or mosaic.strides[1] != mosaic.itemsize):
        return None
    if (probe := libraw_probe(path, rawpy_module)) is None:
        return None
    cam, fresh_pattern = probe
    if not np.array_equal(fresh_pattern, np.asarray(raw.raw_pattern)):
        return None
    return kernel, layout[0], layout[1], cam, table, flip, mosaic
