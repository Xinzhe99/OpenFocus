"""Native C++17 kernels and bounded band execution for image pipeline utilities.

Every public kernel dispatches to ``core._openfocus_native`` when built and
falls back to a pure-NumPy implementation otherwise.
"""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import os
from threading import Event

import numpy as np

from core import _native
from utils.memory import _ACTIVE_EXECUTION

_BAND_ROWS = 128
_MIN_PARALLEL_ELEMENTS = 500_000
_JIT_ENABLED = _native.native_available()
_KERNEL_ERRORS = (OSError, RuntimeError)


def _make_sum_u64(is_3ch):
    def dispatch(arr, start, stop):
        region = arr[start:stop]
        if is_3ch:
            vals = region[:, :, 0].astype(np.uint64) + region[:, :, 1] + region[:, :, 2]
        else:
            vals = region.astype(np.uint64)
        return np.uint64(vals.sum())
    return dispatch


sum_u16_2d_u64 = _make_sum_u64(False)
sum_u8_2d_u64 = _make_sum_u64(False)
sum_u16_3ch_u64 = _make_sum_u64(True)
sum_u8_3ch_u64 = _make_sum_u64(True)


def _seq_sum_f64(lane):
    return float(np.add.accumulate(lane)[-1]) if lane.size else 0.0


def _np_sum_u16_2d_norm(arr, start, stop):
    scale = np.float32(255.0 / 65535.0)
    prods = (arr[start:stop].astype(np.float32) * scale).astype(np.float64)
    width = prods.shape[1]
    width4 = width & ~3
    total = np.float64(0.0)
    for y in range(prods.shape[0]):
        row = prods[y]
        s0 = _seq_sum_f64(row[0:width4:4])
        s1 = _seq_sum_f64(row[1:width4:4])
        s2 = _seq_sum_f64(row[2:width4:4])
        s3 = _seq_sum_f64(row[3:width4:4])
        row_sum = (s0 + s1) + (s2 + s3)
        for x in range(width4, width):
            row_sum += float(row[x])
        total += row_sum
    return total


def _np_sum_u16_3ch_norm(arr, start, stop):
    scale = np.float32(255.0 / 65535.0)
    prods = (arr[start:stop].astype(np.float32) * scale).astype(np.float64)
    total = np.float64(0.0)
    for y in range(prods.shape[0]):
        row = prods[y].reshape(-1)
        s0 = _seq_sum_f64(row[0::3])
        s1 = _seq_sum_f64(row[1::3])
        s2 = _seq_sum_f64(row[2::3])
        total += (s0 + s1) + s2
    return total


def sum_u16_2d_norm_f64(arr, start, stop):
    if arr.dtype.itemsize in (1, 2) and arr.ndim == 2:
        native = _native.misc_kernel('of_sum_u16_2d_norm_f64')
        if native is not None:
            return native(arr, start, stop)
    return _np_sum_u16_2d_norm(arr, start, stop)


def sum_u16_3ch_norm_f64(arr, start, stop):
    if arr.dtype.itemsize in (1, 2) and arr.ndim == 3:
        native = _native.misc_kernel('of_sum_u16_3ch_norm_f64')
        if native is not None:
            return native(arr, start, stop)
    return _np_sum_u16_3ch_norm(arr, start, stop)


def _apply_lut_rows(src, lut, dst, start, stop):
    dst[start:stop] = lut[src[start:stop]]


apply_lut_2d_rows = _apply_lut_rows
apply_lut_3d_rows = _apply_lut_rows


def apply_lut_bgr_rev_rows(rgb_src, lut, bgr_dst, start, stop):
    if (rgb_src.dtype.itemsize in (1, 2) and rgb_src.ndim == 3
            and lut.dtype.itemsize == rgb_src.dtype.itemsize
            and bgr_dst.dtype.itemsize == rgb_src.dtype.itemsize):
        native = _native.misc_kernel('of_apply_lut_bgr_rev_rows')
        if native is not None:
            native(rgb_src, lut, bgr_dst, start, stop)
            return
    band = rgb_src[start:stop]
    bgr_dst[start:stop, :, 0] = lut[band[:, :, 2]]
    bgr_dst[start:stop, :, 1] = lut[band[:, :, 1]]
    bgr_dst[start:stop, :, 2] = lut[band[:, :, 0]]


def apply_lut_exchange_red_blue_rows(image, lut, start, stop):
    """Map RGB samples through ``lut`` in place, storing them as BGR."""
    if (image.dtype.itemsize in (1, 2) and image.ndim == 3
            and lut.dtype.itemsize == image.dtype.itemsize):
        native = _native.misc_kernel('of_apply_lut_exchange_red_blue_rows')
        if native is not None:
            native(image, lut, start, stop)
            return
    band = image[start:stop]
    red = band[:, :, 0].copy()
    band[:, :, 0] = lut[band[:, :, 2]]
    band[:, :, 1] = lut[band[:, :, 1]]
    band[:, :, 2] = lut[red]


def apply_lut_bgra_rows(src, lut, dst, start, stop):
    if (src.dtype.itemsize in (1, 2) and src.ndim == 3
            and lut.dtype.itemsize == src.dtype.itemsize
            and dst.dtype.itemsize == src.dtype.itemsize):
        native = _native.misc_kernel('of_apply_lut_bgra_rows')
        if native is not None:
            native(src, lut, dst, start, stop)
            return
    band = src[start:stop]
    dst[start:stop, :, :3] = lut[band[:, :, :3]]
    dst[start:stop, :, 3] = band[:, :, 3]


def _make_scale_clip_f32(is_bgra):
    def dispatch(src, gain, limit, dst, start, stop):
        zero, gain32, limit32 = np.float32(0.0), np.float32(gain), np.float32(limit)
        band = src[start:stop]
        if is_bgra:
            v = band[:, :, :3] * gain32
            v = np.where(v < zero, zero, np.where(v > limit32, limit32, v))
            dst[start:stop, :, :3] = v
            dst[start:stop, :, 3] = band[:, :, 3]
        else:
            v = band * gain32
            dst[start:stop] = np.where(v < zero, zero, np.where(v > limit32, limit32, v))
    return dispatch


scale_clip_f32_2d_rows = _make_scale_clip_f32(False)
scale_clip_f32_bgra_rows = _make_scale_clip_f32(True)


def _make_quantize(is_f64, to_u16):
    ftype = np.float64 if is_f64 else np.float32
    dtype, hi_int = (np.uint16, 65535) if to_u16 else (np.uint8, 255)
    zero, hi, scale = ftype(0.0), ftype(255.0), ftype(65535.0 / 255.0)

    def dispatch(src, dst, start, stop):
        v = src[start:stop]
        val = v * scale if to_u16 else v
        out = np.zeros(v.shape, dtype=dtype)
        zero_mask = (v <= zero) | (v != v)
        hi_mask = ~zero_mask & (v >= hi)
        mid_mask = ~zero_mask & ~hi_mask
        out[hi_mask] = hi_int
        out[mid_mask] = np.rint(val[mid_mask]).astype(dtype)
        dst[start:stop] = out
    return dispatch


quantize_f32_to_u16_2d = _make_quantize(False, True)
quantize_f32_to_u16_3d = _make_quantize(False, True)
quantize_f32_to_u8_2d = _make_quantize(False, False)
quantize_f32_to_u8_3d = _make_quantize(False, False)
quantize_f64_to_u16_2d = _make_quantize(True, True)
quantize_f64_to_u16_3d = _make_quantize(True, True)
quantize_f64_to_u8_2d = _make_quantize(True, False)
quantize_f64_to_u8_3d = _make_quantize(True, False)


def _u16_to_display_u8_rows(src, dst, start, stop):
    dst[start:stop] = ((src[start:stop].astype(np.uint32) + np.uint32(128))
                       // np.uint32(257)).astype(np.uint8)


u16_to_display_u8_2d = _u16_to_display_u8_rows
u16_to_display_u8_3d = _u16_to_display_u8_rows


def float_to_display_u8(img, out) -> bool:
    if (img.ndim not in (2, 3) or img.dtype.kind != "f" or not img.dtype.isnative
            or img.dtype.itemsize not in (4, 8) or not img.flags.c_contiguous):
        return False
    native = _native.misc_kernel('of_float_to_display_u8')
    if native is None:
        return False
    try:
        native(img, out, worker_count(img.size, img.shape[0], 128, 8))
    except (_KERNEL_ERRORS + (ValueError, TypeError)):
        return False
    return True


def u16_bgr_rev_to_display_u8(rgb_src, bgr_dst, start, stop):
    if rgb_src.dtype.itemsize == 2 and bgr_dst.dtype.itemsize == 1 and rgb_src.ndim == 3:
        native = _native.misc_kernel('of_u16_bgr_rev_to_display_u8')
        if native is not None:
            native(rgb_src, bgr_dst, start, stop)
            return
    band = rgb_src[start:stop]
    for dst_c, src_c in ((0, 2), (1, 1), (2, 0)):
        bgr_dst[start:stop, :, dst_c] = (
            (band[:, :, src_c].astype(np.uint32) + np.uint32(128)) // np.uint32(257)).astype(np.uint8)


def worker_count(elements: int, height: int, band: int = _BAND_ROWS,
                 max_workers: int = 4, min_elements: int = _MIN_PARALLEL_ELEMENTS) -> int:
    """Choose worker count while respecting active serial/row execution scopes."""
    bands = (height + band - 1) // band
    if bands <= 1 or elements < min_elements:
        return 1
    if (job := _ACTIVE_EXECUTION.get()) is not None:
        return max(1, min(max_workers, int(job.workers), bands)) if job.row_mode else 1
    try:
        from utils.platform_utils import cpu_limits
        physical, logical = cpu_limits()[:2]
        cap = physical or max(1, (logical or 1) // 2)
    except Exception:
        cap = max(1, (os.cpu_count() or 1) // 2)
    return max(1, min(max_workers, cap, bands))


def run_image_bands(height: int, band: int, fn, *args, workers: int = 1, should_cancel=None):
    """Run native bands in row order, or return None if a kernel is unavailable."""
    def check():
        if should_cancel is not None and should_cancel():
            from core.registration import RegistrationCancelled
            raise RegistrationCancelled()

    def run(index):
        start = index * band
        try:
            results[index] = fn(*args, start, min(height, start + band))
        except _KERNEL_ERRORS as exc:
            raise _KernelUnavailable() from exc

    check()
    results = [None] * ((height + band - 1) // band)
    try:
        if workers <= 1:
            for index in range(len(results)):
                check()
                run(index)
        else:
            stop = Event()

            def work(slot):
                for index in range(slot, len(results), workers):
                    if stop.is_set():
                        break
                    run(index)

            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = []
                try:
                    for slot in range(workers):
                        check()
                        futures.append(pool.submit(work, slot))
                    pending = set(futures)
                    while pending:
                        check()
                        done, pending = wait(pending, timeout=0.05, return_when=FIRST_COMPLETED)
                        for future in done:
                            future.result()
                finally:
                    stop.set()
                    for future in futures:
                        future.cancel()
    except _KernelUnavailable:
        check()
        return None
    check()
    return results


class _KernelUnavailable(Exception):
    """A native kernel could not be loaded or executed."""
