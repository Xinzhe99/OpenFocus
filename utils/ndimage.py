"""Native C++17 2-D spatial filters replacing ``scipy.ndimage`` with NumPy fallback."""
from __future__ import annotations

import numpy as np

from core._native import load_native

_SUPPORTED_MEDIAN_DTYPES = (np.uint8, np.uint16, np.int32, np.int64, np.float32, np.float64)


def _median_filter_numpy(arr: np.ndarray, ksize: int) -> np.ndarray:
    """Exact edge-replicated (mode='nearest') 2-D median filter matching scipy.ndimage."""
    h, w = arr.shape
    if ksize <= 1 or h == 0 or w == 0:
        return arr.copy()
    lo = ksize >> 1
    hi = ksize - 1 - lo
    padded = np.pad(arr, ((lo, hi), (lo, hi)), mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(padded, (ksize, ksize))
    flat = win.reshape(h, w, ksize * ksize)
    mid = (ksize * ksize - 1) >> 1
    part = np.partition(flat, mid, axis=-1)
    return np.ascontiguousarray(part[..., mid], dtype=arr.dtype)


def median_filter_nearest(arr: np.ndarray, size: int | tuple[int, int], *, num_threads: int = 0) -> np.ndarray:
    """2-D edge-replicated median filter matching ``scipy.ndimage.median_filter(..., mode='nearest')``."""
    src = np.asarray(arr)
    if src.ndim != 2:
        raise ValueError("median_filter_nearest expects a 2-D array")
    ksize = int(size[0]) if isinstance(size, (tuple, list)) else int(size)
    if isinstance(size, (tuple, list)) and (len(size) != 2 or int(size[0]) != int(size[1])):
        raise ValueError("median_filter_nearest expects a square 2-D window")
    if ksize <= 1 or src.size == 0:
        return src.copy()
    native = load_native()
    fn = getattr(native, "of_median_filter_2d_nearest", None) if native is not None else None
    if fn is not None and src.dtype in _SUPPORTED_MEDIAN_DTYPES:
        out = np.empty_like(src, order="C")
        fn(src, out, ksize, int(num_threads))
        return out
    return _median_filter_numpy(src, ksize)


def maximum_filter_3x3_reflect(arr: np.ndarray, *, num_threads: int = 0) -> np.ndarray:
    """3x3 reflect-mode maximum filter matching ``scipy.ndimage.maximum_filter(..., size=3, mode='reflect')``."""
    src = np.asarray(arr)
    if src.ndim != 2:
        raise ValueError("maximum_filter_3x3_reflect expects a 2-D array")
    h, w = src.shape
    if h == 0 or w == 0:
        return src.copy()
    native = load_native()
    fn = getattr(native, "of_maximum_filter_3x3_reflect", None) if native is not None else None
    if fn is not None and src.dtype in (np.float32, np.float64):
        out = np.empty_like(src, order="C")
        fn(src, out, int(num_threads))
        return out
    padded = np.pad(src, ((1, 1), (1, 1)), mode="edge")
    hmax = np.maximum(np.maximum(padded[:, :-2], padded[:, 1:-1]), padded[:, 2:])
    return np.ascontiguousarray(np.maximum(np.maximum(hmax[:-2], hmax[1:-1]), hmax[2:]), dtype=src.dtype)


def convolve_2d(arr: np.ndarray, weights: np.ndarray, mode: str = "nearest", *,
                num_threads: int = 0) -> np.ndarray:
    """2-D convolution matching ``scipy.ndimage.convolve`` for common border modes."""
    src = np.asarray(arr)
    border = {"nearest": 0, "reflect": 1, "mirror": 2, "constant": 3}.get(mode)
    if border is None:
        raise ValueError(f"unsupported convolve border mode: {mode}")
    native = load_native()
    fn = getattr(native, "of_convolve_2d", None) if native is not None else None
    if fn is not None and src.ndim == 2 and src.dtype in (np.uint8, np.uint16, np.float32, np.float64):
        kernel = np.ascontiguousarray(np.asarray(weights, dtype=np.float64))
        src_c = np.ascontiguousarray(src)
        out = np.empty_like(src_c, order="C")
        fn(src_c, kernel, out, border, int(num_threads))
        return out
    kernel = np.asarray(weights, dtype=np.float64)[::-1, ::-1]
    kh, kw = kernel.shape
    py0, px0 = kh >> 1, kw >> 1
    py1, px1 = kh - 1 - py0, kw - 1 - px0
    pad_mode = {0: "edge", 1: "symmetric", 2: "reflect", 3: "constant"}[border]
    padded = np.pad(src.astype(np.float64, copy=False), ((py0, py1), (px0, px1)), mode=pad_mode)
    win = np.lib.stride_tricks.sliding_window_view(padded, (kh, kw))
    return np.einsum("ijkl,kl->ij", win, kernel).astype(src.dtype, copy=False)
