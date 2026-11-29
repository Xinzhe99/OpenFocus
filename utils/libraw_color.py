"""Read a RAW file's color calibration without unpacking its sensor.

LibRaw parses the camera white balance (``cam_mul``), daylight multipliers
(``pre_mul``) and camera-to-sRGB matrix (``rgb_cam``) when a file is opened.
rawpy exposes them only after ``unpack()``, which decodes the whole sensor
(about 0.5 s for a 20 MP frame). LibRaw's C API has getters for these three
values but not for the camera-to-XYZ matrix (``cam_xyz``) that OpenFocus
stores. That matrix comes from LibRaw's per-model calibration, so it is
learned once through rawpy and reused for files whose pre-unpack values
match exactly.

Only the LibRaw library bundled with rawpy is used, so the values come from
the same parser rawpy uses. Anything unexpected returns ``None`` and the
caller keeps the rawpy path.
"""

import ctypes
import glob
import math
import os
import sys
import threading

import numpy as np

_lock = threading.Lock()
_library = None
_library_loaded = False
_matrices = {}
_MAX_MATRICES = 64


class _ColorCalibration:
    __slots__ = ('camera_wb', 'key')

    def __init__(self, camera_wb, key):
        self.camera_wb = camera_wb
        self.key = key


def _library_candidates():
    import rawpy
    package = os.path.dirname(os.path.abspath(rawpy.__file__))
    names = ('libraw_r*.so*', 'libraw*.so*', 'libraw_r*.dylib', 'libraw*.dylib',
             'libraw_r*.dll', 'libraw*.dll', 'raw_r*.dll', 'raw*.dll')
    folders = (package, os.path.join(package, '.dylibs'), package + '.libs',
               os.path.join(os.path.dirname(package), 'rawpy.libs'))
    seen = set()
    for folder in folders:
        for name in names:
            for path in sorted(glob.glob(os.path.join(folder, name))):
                if path not in seen and os.path.isfile(path):
                    seen.add(path)
                    yield path


def _load_library():
    """rawpy's bundled LibRaw with typed C getters, or None."""
    for path in _library_candidates():
        try:
            lib = ctypes.CDLL(path)
            lib.libraw_init.argtypes = [ctypes.c_uint]
            lib.libraw_init.restype = ctypes.c_void_p
            lib.libraw_close.argtypes = [ctypes.c_void_p]
            lib.libraw_close.restype = None
            wide = sys.platform == 'win32' and hasattr(lib, 'libraw_open_wfile')
            if wide:
                lib.libraw_open_wfile.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
                lib.libraw_open_wfile.restype = ctypes.c_int
            lib.libraw_open_file.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            lib.libraw_open_file.restype = ctypes.c_int
            for name in ('libraw_get_cam_mul', 'libraw_get_pre_mul'):
                getter = getattr(lib, name)
                getter.argtypes = [ctypes.c_void_p, ctypes.c_int]
                getter.restype = ctypes.c_float
            lib.libraw_get_rgb_cam.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
            lib.libraw_get_rgb_cam.restype = ctypes.c_float
            lib._openfocus_wide_open = wide
            return lib
        except (OSError, AttributeError):
            continue
    return None


def _get_library():
    global _library, _library_loaded
    with _lock:
        if not _library_loaded:
            try:
                _library = _load_library()
            except ImportError:
                _library = None
            _library_loaded = True
        return _library


def read_color_calibration(path, identity):
    """Pre-unpack color values of ``path``, or None when they cannot be read.

    ``identity`` (make, model) is part of the cache key, so two cameras never
    share a learned matrix.
    """
    lib = _get_library()
    if lib is None:
        return None
    path = os.fspath(path)
    handle = lib.libraw_init(0)
    if not handle:
        return None
    try:
        if lib._openfocus_wide_open:
            status = lib.libraw_open_wfile(handle, path)
        else:
            try:
                encoded = os.fsencode(path)
                if sys.platform == 'win32':
                    encoded = path.encode('ascii')
            except (UnicodeError, ValueError):
                return None
            status = lib.libraw_open_file(handle, encoded)
        if status != 0:
            return None
        cam_mul = np.array([lib.libraw_get_cam_mul(handle, i) for i in range(4)], np.float32)
        pre_mul = np.array([lib.libraw_get_pre_mul(handle, i) for i in range(4)], np.float32)
        rgb_cam = np.array([[lib.libraw_get_rgb_cam(handle, i, j) for j in range(4)]
                            for i in range(3)], np.float32)
    finally:
        lib.libraw_close(handle)
    values = np.concatenate((cam_mul, pre_mul, rgb_cam.ravel()))
    if (not np.all(np.isfinite(values)) or not np.all(cam_mul[:3] > 0)
            or not np.all(pre_mul[:3] > 0) or not np.any(rgb_cam)):
        return None
    key = (tuple(identity), pre_mul.tobytes(), rgb_cam.tobytes())
    return _ColorCalibration(cam_mul, key)


def learned_matrix(calibration):
    """The camera-to-XYZ matrix learned for this calibration key, or None."""
    if calibration is None:
        return None
    with _lock:
        return _matrices.get(calibration.key)


def learn_matrix(calibration, rgb_xyz_matrix, camera_wb):
    """Remember rawpy's unpacked matrix when its white balance agrees.

    ``camera_wb`` is rawpy's ``camera_whitebalance`` read after unpack. A
    disagreement means the pre-unpack values cannot stand in for rawpy's on
    this camera, so nothing is learned and later files keep the rawpy path.
    """
    if calibration is None:
        return
    unpacked_wb = np.asarray(camera_wb, np.float32)
    if unpacked_wb.shape != calibration.camera_wb.shape or not np.array_equal(
            unpacked_wb, calibration.camera_wb):
        return
    matrix = np.array(rgb_xyz_matrix, np.float32, copy=True)
    if not all(math.isfinite(float(v)) for v in matrix.ravel()):
        return
    with _lock:
        if calibration.key not in _matrices and len(_matrices) >= _MAX_MATRICES:
            _matrices.pop(next(iter(_matrices)))
        _matrices[calibration.key] = matrix


def _reset_for_tests():
    global _library, _library_loaded
    with _lock:
        _matrices.clear()
        _library = None
        _library_loaded = False
