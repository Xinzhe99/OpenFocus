"""Native kernels and bounded band execution for image pipeline utilities.

Every public kernel dispatches to the C++ ``core._openfocus_native`` misc
kernels when built, then to Numba ``@njit`` kernels when numba is importable,
and otherwise to a pure-NumPy fallback, so the module imports cleanly without
numba installed. Import lazily after memory admission; callers keep a
pure-NumPy/OpenCV fallback when compilation or startup memory cannot be
admitted, and ``run_image_bands`` still returns None when a kernel is
unavailable.
"""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import os
from threading import Event

import numpy as np

from core import _native
from utils.memory import _ACTIVE_EXECUTION

try:
    from llvmlite import ir
    from numba import config, njit as _numba_njit, types
    from numba.core.errors import NumbaError
    from numba.extending import intrinsic
    _HAS_NUMBA = True
except ImportError:
    _HAS_NUMBA = False


_BAND_ROWS = 128
_MIN_PARALLEL_ELEMENTS = 500_000
_JIT_ENABLED = (not config.DISABLE_JIT) if _HAS_NUMBA else _native.native_available()
_KERNEL_ERRORS = (NumbaError, OSError, RuntimeError) if _HAS_NUMBA else (OSError, RuntimeError)


if _HAS_NUMBA:

    def _njit(*args, cache=True, **kwargs):
        """Compile with optional on-disk caching, falling back to in-memory JIT."""
        def decorate(function):
            if cache:
                try:
                    return _numba_njit(*args, cache=True, **kwargs)(function)
                except (RuntimeError, OSError):
                    pass
            return _numba_njit(*args, **kwargs)(function)
        return decorate

    def _make_rint(nb_type, make_ir):
        @intrinsic
        def _rint(typing_context, value):
            if value != nb_type:
                return None

            def codegen(context, builder, sig, arguments):
                ir_type = make_ir()
                fn = builder.module.declare_intrinsic('llvm.rint', [ir_type], ir.FunctionType(ir_type, [ir_type]))
                return builder.call(fn, arguments)

            return nb_type(nb_type), codegen

        return _rint

    _rint_f32 = _make_rint(types.float32, ir.FloatType)
    _rint_f64 = _make_rint(types.float64, ir.DoubleType)

    @_njit(nogil=True, fastmath=False)
    def _njit_sum_u16_2d_norm_f64(arr, start, stop):
        scale, total, width = np.float32(255.0 / 65535.0), np.float64(0.0), arr.shape[1]
        width4 = width & ~3
        for y in range(start, stop):
            row = arr[y]
            s0 = s1 = s2 = s3 = np.float64(0.0)
            for x in range(0, width4, 4):
                s0 += np.float64(np.float32(row[x]) * scale)
                s1 += np.float64(np.float32(row[x + 1]) * scale)
                s2 += np.float64(np.float32(row[x + 2]) * scale)
                s3 += np.float64(np.float32(row[x + 3]) * scale)
            row_sum = (s0 + s1) + (s2 + s3)
            for x in range(width4, width):
                row_sum += np.float64(np.float32(row[x]) * scale)
            total += row_sum
        return total

    @_njit(nogil=True, fastmath=False)
    def _njit_sum_u16_3ch_norm_f64(arr, start, stop):
        scale, total, width = np.float32(255.0 / 65535.0), np.float64(0.0), arr.shape[1]
        for y in range(start, stop):
            row = arr[y]
            s0 = s1 = s2 = np.float64(0.0)
            for x in range(width):
                s0 += np.float64(np.float32(row[x, 0]) * scale)
                s1 += np.float64(np.float32(row[x, 1]) * scale)
                s2 += np.float64(np.float32(row[x, 2]) * scale)
            total += (s0 + s1) + s2
        return total

    @_njit(nogil=True, fastmath=False)
    def _njit_apply_lut_bgr_rev_rows(rgb_src, lut, bgr_dst, start, stop):
        for y in range(start, stop):
            srow, drow = rgb_src[y], bgr_dst[y]
            for x in range(rgb_src.shape[1]):
                drow[x, 0], drow[x, 1], drow[x, 2] = lut[srow[x, 2]], lut[srow[x, 1]], lut[srow[x, 0]]

    @_njit(nogil=True, fastmath=False)
    def _njit_apply_lut_exchange_red_blue_rows(image, lut, start, stop):
        """Map RGB samples through ``lut`` in place, storing them as BGR."""
        for y in range(start, stop):
            row = image[y]
            for x in range(image.shape[1]):
                red, blue = row[x, 0], row[x, 2]
                row[x, 0], row[x, 1], row[x, 2] = lut[blue], lut[row[x, 1]], lut[red]

    @_njit(nogil=True, fastmath=False)
    def _njit_apply_lut_bgra_rows(src, lut, dst, start, stop):
        for y in range(start, stop):
            srow, drow = src[y], dst[y]
            for x in range(src.shape[1]):
                for c in range(3):
                    drow[x, c] = lut[srow[x, c]]
                drow[x, 3] = srow[x, 3]

    @_njit(nogil=True, fastmath=False)
    def _njit_u16_bgr_rev_to_display_u8(rgb_src, bgr_dst, start, stop):
        for y in range(start, stop):
            srow, drow = rgb_src[y], bgr_dst[y]
            for x in range(rgb_src.shape[1]):
                for dst_c, src_c in ((0, 2), (1, 1), (2, 0)):
                    drow[x, dst_c] = np.uint8((np.uint32(srow[x, src_c]) + np.uint32(128)) // np.uint32(257))


def _make_sum_u64(max_width, chunk, is_3ch):
    if _HAS_NUMBA:
        def kernel(arr, start, stop):
            total = np.uint64(0)
            width = arr.shape[1]
            for y in range(start, stop):
                row = arr[y]
                if width <= max_width:
                    part = np.uint32(0)
                    for x in range(width):
                        val = (np.uint32(row[x, 0]) + np.uint32(row[x, 1]) + np.uint32(row[x, 2])) if is_3ch else np.uint32(row[x])
                        part = np.uint32(part + val)
                    total = np.uint64(total + np.uint64(part))
                else:
                    for base in range(0, width, chunk):
                        sub = row[base:min(base + chunk, width)]
                        part = np.uint32(0)
                        for x in range(sub.shape[0]):
                            val = (np.uint32(sub[x, 0]) + np.uint32(sub[x, 1]) + np.uint32(sub[x, 2])) if is_3ch else np.uint32(sub[x])
                            part = np.uint32(part + val)
                        total = np.uint64(total + np.uint64(part))
            return total

        njit_fn = _njit(nogil=True, fastmath=False, cache=False)(kernel)
    else:
        njit_fn = None

    def dispatch(arr, start, stop):
        if njit_fn is not None:
            return njit_fn(arr, start, stop)
        region = arr[start:stop]
        if is_3ch:
            vals = region[:, :, 0].astype(np.uint64) + region[:, :, 1] + region[:, :, 2]
        else:
            vals = region.astype(np.uint64)
        return np.uint64(vals.sum())

    return dispatch


sum_u16_2d_u64 = _make_sum_u64(65535, 32768, False)
sum_u8_2d_u64 = _make_sum_u64(16777215, 65536, False)
sum_u16_3ch_u64 = _make_sum_u64(21845, 10922, True)
sum_u8_3ch_u64 = _make_sum_u64(5592405, 32768, True)


def _seq_sum_f64(lane):
    """Sequential float64 prefix sum, matching the Numba lane accumulation."""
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
    if _HAS_NUMBA:
        return _njit_sum_u16_2d_norm_f64(arr, start, stop)
    return _np_sum_u16_2d_norm(arr, start, stop)


def sum_u16_3ch_norm_f64(arr, start, stop):
    if arr.dtype.itemsize in (1, 2) and arr.ndim == 3:
        native = _native.misc_kernel('of_sum_u16_3ch_norm_f64')
        if native is not None:
            return native(arr, start, stop)
    if _HAS_NUMBA:
        return _njit_sum_u16_3ch_norm_f64(arr, start, stop)
    return _np_sum_u16_3ch_norm(arr, start, stop)


def _make_apply_lut(is_3d):
    if _HAS_NUMBA:
        def kernel(src, lut, dst, start, stop):
            width, channels = src.shape[1], (src.shape[2] if is_3d else 1)
            for y in range(start, stop):
                srow, drow = src[y], dst[y]
                for x in range(width):
                    if is_3d:
                        for c in range(channels):
                            drow[x, c] = lut[srow[x, c]]
                    else:
                        drow[x] = lut[srow[x]]

        njit_fn = _njit(nogil=True, fastmath=False, cache=False)(kernel)
    else:
        njit_fn = None

    def dispatch(src, lut, dst, start, stop):
        if njit_fn is not None:
            return njit_fn(src, lut, dst, start, stop)
        dst[start:stop] = lut[src[start:stop]]

    return dispatch


apply_lut_2d_rows = _make_apply_lut(False)
apply_lut_3d_rows = _make_apply_lut(True)


def apply_lut_bgr_rev_rows(rgb_src, lut, bgr_dst, start, stop):
    if (rgb_src.dtype.itemsize in (1, 2) and rgb_src.ndim == 3
            and lut.dtype.itemsize == rgb_src.dtype.itemsize
            and bgr_dst.dtype.itemsize == rgb_src.dtype.itemsize):
        native = _native.misc_kernel('of_apply_lut_bgr_rev_rows')
        if native is not None:
            native(rgb_src, lut, bgr_dst, start, stop)
            return
    if _HAS_NUMBA:
        _njit_apply_lut_bgr_rev_rows(rgb_src, lut, bgr_dst, start, stop)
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
    if _HAS_NUMBA:
        _njit_apply_lut_exchange_red_blue_rows(image, lut, start, stop)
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
    if _HAS_NUMBA:
        _njit_apply_lut_bgra_rows(src, lut, dst, start, stop)
        return
    band = src[start:stop]
    dst[start:stop, :, :3] = lut[band[:, :, :3]]
    dst[start:stop, :, 3] = band[:, :, 3]


def _make_scale_clip_f32(is_bgra):
    if _HAS_NUMBA:
        def kernel(src, gain, limit, dst, start, stop):
            zero, gain32, limit32 = np.float32(0.0), np.float32(gain), np.float32(limit)
            width = src.shape[1]
            for y in range(start, stop):
                srow, drow = src[y], dst[y]
                for x in range(width):
                    if is_bgra:
                        for c in range(3):
                            v = np.float32(srow[x, c] * gain32)
                            drow[x, c] = zero if v < zero else (limit32 if v > limit32 else v)
                        drow[x, 3] = srow[x, 3]
                    else:
                        v = np.float32(srow[x] * gain32)
                        drow[x] = zero if v < zero else (limit32 if v > limit32 else v)

        njit_fn = _njit(nogil=True, fastmath=False, cache=False)(kernel)
    else:
        njit_fn = None

    def dispatch(src, gain, limit, dst, start, stop):
        if njit_fn is not None:
            return njit_fn(src, gain, limit, dst, start, stop)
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


def _make_quantize(is_f64, to_u16, is_3d):
    ftype = np.float64 if is_f64 else np.float32
    dtype, hi_int = (np.uint16, 65535) if to_u16 else (np.uint8, 255)
    zero, hi, scale = ftype(0.0), ftype(255.0), ftype(65535.0 / 255.0)
    if _HAS_NUMBA:
        rint_fn = _rint_f64 if is_f64 else _rint_f32

        def kernel(src, dst, start, stop):
            width, channels = src.shape[1], (src.shape[2] if is_3d else 1)
            for y in range(start, stop):
                srow, drow = src[y], dst[y]
                for x in range(width):
                    if is_3d:
                        for c in range(channels):
                            v = srow[x, c]
                            drow[x, c] = (dtype(0) if (v <= zero or v != v)
                                          else (dtype(hi_int) if v >= hi else dtype(rint_fn(ftype(v * scale) if to_u16 else v))))
                    else:
                        v = srow[x]
                        drow[x] = (dtype(0) if (v <= zero or v != v)
                                   else (dtype(hi_int) if v >= hi else dtype(rint_fn(ftype(v * scale) if to_u16 else v))))

        njit_fn = _njit(nogil=True, fastmath=False, cache=False)(kernel)
    else:
        njit_fn = None

    def dispatch(src, dst, start, stop):
        if njit_fn is not None:
            return njit_fn(src, dst, start, stop)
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


quantize_f32_to_u16_2d = _make_quantize(False, True, False)
quantize_f32_to_u16_3d = _make_quantize(False, True, True)
quantize_f32_to_u8_2d = _make_quantize(False, False, False)
quantize_f32_to_u8_3d = _make_quantize(False, False, True)
quantize_f64_to_u16_2d = _make_quantize(True, True, False)
quantize_f64_to_u16_3d = _make_quantize(True, True, True)
quantize_f64_to_u8_2d = _make_quantize(True, False, False)
quantize_f64_to_u8_3d = _make_quantize(True, False, True)


def _make_u16_to_display_u8(is_3d):
    if _HAS_NUMBA:
        def kernel(src, dst, start, stop):
            width, channels = src.shape[1], (src.shape[2] if is_3d else 1)
            for y in range(start, stop):
                srow, drow = src[y], dst[y]
                for x in range(width):
                    if is_3d:
                        for c in range(channels):
                            drow[x, c] = np.uint8((np.uint32(srow[x, c]) + np.uint32(128)) // np.uint32(257))
                    else:
                        drow[x] = np.uint8((np.uint32(srow[x]) + np.uint32(128)) // np.uint32(257))

        njit_fn = _njit(nogil=True, fastmath=False, cache=False)(kernel)
    else:
        njit_fn = None

    def dispatch(src, dst, start, stop):
        if njit_fn is not None:
            return njit_fn(src, dst, start, stop)
        dst[start:stop] = ((src[start:stop].astype(np.uint32) + np.uint32(128))
                           // np.uint32(257)).astype(np.uint8)

    return dispatch


u16_to_display_u8_2d = _make_u16_to_display_u8(False)
u16_to_display_u8_3d = _make_u16_to_display_u8(True)


def u16_bgr_rev_to_display_u8(rgb_src, bgr_dst, start, stop):
    if rgb_src.dtype.itemsize == 2 and bgr_dst.dtype.itemsize == 1 and rgb_src.ndim == 3:
        native = _native.misc_kernel('of_u16_bgr_rev_to_display_u8')
        if native is not None:
            native(rgb_src, bgr_dst, start, stop)
            return
    if _HAS_NUMBA:
        _njit_u16_bgr_rev_to_display_u8(rgb_src, bgr_dst, start, stop)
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
    """A native kernel could not be compiled or loaded."""