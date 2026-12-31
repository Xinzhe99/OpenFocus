"""Bounded, optional OpenCL Lanczos4 warping for large 8-bit and 16-bit frames."""
import ctypes
import math
import os
import platform
import time
from collections import Counter
from fractions import Fraction
from string import Template
from threading import Lock

import cv2
import numpy as np

from core._ecc_area_gpu import _cpu_contract
from core._lanczos_warp import normalize_exposure_gain, weight_table
from core.frame_storage import async_upload_view
from fusion_methods._openfocus_gpu import _device, _device_cache_key, _free_vram, opencl_device_name
from fusion_methods._openfocus_gpu_lanczos import _ARITHMETIC, _FUSED_OPTIONS, _has_fast_fma
from utils.logging_setup import get_logger

_MIN_PIXELS = 1024 * 1024
_BAND_ROWS = (512, 256, 128, 64, 32, 16)
_REPAIR_LIMIT = 32
_REPAIR_BYTES = (_REPAIR_LIMIT + 1) * np.dtype(np.int32).itemsize
_MAX_SIDE = 32766
_MAX_WORKSPACE_BYTES = 64 * 1024 ** 2
_HALO = 8
_queue_lock = Lock()
_program = _inverse_verified = None
_log = get_logger(__name__)

_BODY = '''
__kernel void $name(__global const $pixel *src, __global $pixel *dst,
                    __global const $coeff *weights, volatile __global int *repair,
                    int sw, int sh, int bw, int bx, int by,
                    int dw, int full_w, int y0, int x0, double tolerance,
                    double a, double b, double c, double d, double e, double f,
                    double g, double h, double i,
                    float g0, float g1, float g2) {
    int lx = get_global_id(0), ly = get_global_id(1), x = x0 + lx, y = y0 + ly;
    double scale = 32.0 / ((h * y + i) + g * x);
    double fx = ((b * y + c) + a * x) * scale;
    double fy = ((e * y + f) + d * x) * scale;
    if (fabs(fx - floor(fx) - 0.5) <= tolerance ||
        fabs(fy - floor(fy) - 0.5) <= tolerance) {
        int slot = atomic_inc(repair);
        if (slot < REPAIR_LIMIT)
            repair[slot + 1] = y * full_w + x;
        return;
    }
    int qx = convert_int_rte(fx), qy = convert_int_rte(fy);
    int sx = (qx >> 5) - 3, sy = (qy >> 5) - 3;
    __global const $coeff *coeffs = weights + (((qy & 31) * 32 + (qx & 31)) * 64);
    __global $pixel *out = dst + ((size_t)(ly * dw + lx) * $ch);
    $vec sum = ($vec)($zero);
    if (sx >= 0 && sx + 7 < sw && sy >= 0 && sy + 7 < sh) {
        __global const $pixel *row = src + ((size_t)(sy - by) * bw + (sx - bx)) * $ch;
        for (int j = 0; j < 8; ++j, row += (size_t)bw * $ch) {
            __global const $coeff *w = coeffs + j * 8;
$rows
            sum += r;
        }
    } else {
        for (int j = 0; j < 8; ++j) {
            int yy = sy + j;
            if (yy < 0 || yy >= sh) continue;
            __global const $pixel *row = src + (size_t)(yy - by) * bw * $ch;
            for (int k = 0; k < 8; ++k) {
                int xx = sx + k;
                if (xx < 0 || xx >= sw) continue;
                sum = MAC_$acc(sum, convert_$vec($sample)$sw, ($vec)(coeffs[j * 8 + k]));
            }
        }
    }
    $store
}
'''

_VARIANTS = tuple(
    (f'warp_{label}_c{channels}{"_rev" if reverse else ""}', pixel, acc, coeff, channels, reverse)
    for label, pixel, acc, coeff in (('u8', 'uchar', 'int', 'short'), ('u16', 'ushort', 'float', 'float'))
    for channels, reverse in ((1, False), (3, False), (3, True), (4, False)))

def _kernel_source(name, pixel, acc, coeff, channels, reverse):
    suffix = '' if channels == 1 else str(channels)
    vec, swizzle = acc + suffix, '.zyx' if reverse else ''
    sample = (lambda idx: f'vload{suffix}({idx}, row)') if suffix else (lambda idx: f'row[{idx}]')
    result = ('convert_' + ('uchar' if pixel == 'uchar' else 'ushort') + suffix + '_sat'
              + ('_rte' if acc == 'float' else ''))
    shift = ' >> 15' if acc == 'int' else ''
    taps = [f'convert_{vec}({sample(k)}){swizzle}, ({vec})(w[{k}])' for k in range(8)]
    rows = '\n'.join([f'            {vec} r = PAIR_{acc}({taps[0]}, {taps[1]});']
                     + [f'            r = MAC_{acc}(r, {tap});' for tap in taps[2:]])
    # The exposure gain multiplies the already clamped channel value in
    # registers; unit gains round-trip exactly, so the plain warp is unchanged.
    plain = f'{result}(sum{shift})'
    gain = ('g0' if channels == 1 else '(float3)(g0, g1, g2)' if channels == 3
            else '(float4)(g0, g1, g2, 1.0f)')
    outer = 'convert_' + ('uchar' if pixel == 'uchar' else 'ushort') + suffix + '_sat_rte'
    store = (f'vstore{suffix}({outer}(convert_float{suffix}({plain}) * {gain}), 0, out);'
             if suffix else f'out[0] = {outer}(convert_float({plain}) * {gain});')
    return Template(_BODY).substitute(
        name=name, pixel=pixel, acc=acc, coeff=coeff, ch=channels, vec=vec, sw=swizzle,
        sample=sample('xx - bx'), zero='1 << 14' if acc == 'int' else '0.0f', rows=rows, store=store)

_SOURCE = ('#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n#pragma OPENCL FP_CONTRACT OFF\n'
           + _ARITHMETIC + ''.join(_kernel_source(*v) for v in _VARIANTS))

_CHECK_MATRICES = (
    np.array(((1.002, -.004, 5.37), (.003, .998, -3.81), (1e-5, -2e-5, 1))),
    np.array(((.94, .08, -7.4), (-.06, 1.05, 6.7), (4e-4, -3e-4, 1))),
    np.array(((1., 0., 61.), (0., 1., 23.), (0., 0., 1.))),
)
# A block starts on a tie here that fused and separate rounding decide differently.
_FUSED_CHECK_MATRIX = np.array(((1.002, .00151825, 0.), (0., 1., 0.), (0., 0., 1.)))

def _host_options():
    """Build options for the rounding of the installed OpenCV, or ``None`` where that is not known.

    OpenCV's ARM builds fuse multiply-add. The program repeats that, and its self-check
    decides whether the pixels match.
    """
    if _cpu_contract():
        return []
    return _FUSED_OPTIONS if platform.machine().lower() in ('aarch64', 'arm64') else None

def _rect_corners(x0, y0, width, height):
    return np.array(((x0, y0, 1), (x0 + width - 1, y0, 1),
                     (x0, y0 + height - 1, 1), (x0 + width - 1, y0 + height - 1, 1)))

def _warp_geometry(matrix, x0, y0, width, height, *, inverse_map=False):
    matrix = np.asarray(matrix, dtype=np.float64).reshape(3, 3)
    inverse = (True, matrix) if inverse_map else cv2.invert(matrix)
    if not inverse[0] or not np.isfinite(inverse[1]).all():
        return None
    corners = _rect_corners(x0, y0, width, height)
    points = inverse[1] @ corners.T
    min_w = points[2].min()
    if min_w <= 1e-6 or np.max(np.abs(points[:2] / points[2])) >= _MAX_SIDE:
        return None
    magnitude = np.abs(inverse[1]) @ corners[-1]
    eps = 16 * np.finfo(np.float64).eps
    if (denom := min_w - eps * magnitude[2]) <= 0:
        return None
    tolerance = 32 * eps * max(magnitude[:2]) / denom * (1 + magnitude[2] / denom)
    return (inverse[1], tolerance) if math.isfinite(tolerance) and tolerance < 0.25 else None

def _source_window(inverse, rect, src_w, src_h):
    points = inverse @ _rect_corners(*rect).T
    sx, sy = points[0] / points[2], points[1] / points[2]
    left, top = max(0, int(math.floor(sx.min())) - _HALO), max(0, int(math.floor(sy.min())) - _HALO)
    return (left, top, max(left, min(src_w, int(math.ceil(sx.max())) + 1 + _HALO)),
            max(top, min(src_h, int(math.ceil(sy.max())) + 1 + _HALO)))

def _band_plan(inverse, rect, src_size, channels, itemsize, budget, max_alloc, fixed_bytes,
               *, shared_budget=None):
    x0, y0, width, height = rect
    src_h, src_w = src_size
    for rows in _BAND_ROWS:
        bands = [(start, count := min(rows, height - start),
                  *_source_window(inverse, (x0, y0 + start, width, count), src_w, src_h))
                 for start in range(0, height, rows)]
        areas = [(w[2] - w[0]) * (w[3] - w[1]) for _, _, *w in bands]
        staged = max(area if w[0] > 0 or w[2] < src_w else 0 for area, (_, _, *w) in zip(areas, bands))
        src_bytes = max(areas) * channels * itemsize
        rows_bytes = min(rows, height) * width * channels * itemsize
        transfer_bytes = src_bytes + rows_bytes
        if shared_budget is not None and fixed_bytes + 2 * transfer_bytes + staged * channels * itemsize > shared_budget:
            continue
        if transfer_bytes + fixed_bytes <= budget and max(src_bytes, rows_bytes) <= max_alloc:
            return bands, src_bytes, rows_bytes, staged * channels
    return None

def _apply_exposure_row_gain(row, gains):
    """Reproduce the fused kernel's clamped gain-and-round step on warp rows."""
    scaled = row.astype(np.float32)
    limit = 65535.0 if row.dtype == np.uint16 else 255.0
    if scaled.ndim == 3:
        color = scaled[..., :3]
        color *= np.asarray(gains, np.float32)
        np.clip(color, 0.0, limit, out=color)
    else:
        scaled *= gains[0]
        np.clip(scaled, 0.0, limit, out=scaled)
    np.rint(scaled, out=scaled)
    return scaled.astype(row.dtype)


def _block_origin(inverse, x, y):
    """Where OpenCV starts the block at ``x``, ``y``, rounded as the installed build does."""
    down = inverse[:, 1] * y
    if _host_options():         # fused: the first product and the sum are rounded once, together
        along = np.array([float(Fraction(step) * x + Fraction(rest))
                          for step, rest in zip(inverse[:, 0].tolist(), down.tolist())])
    else:
        along = inverse[:, 0] * x + down
    return along + inverse[:, 2]

def _repair_rounding_edges(image, inverse, result, coordinates, rect, dsize, should_cancel, *, bgr_rev=False,
                           exposure_gain=None):
    from core.registration import _check_cancel

    x0, y0, width, _ = rect
    full_w, full_h = dsize
    block_width = min(1024 // min(16, full_h), full_w)
    blocks = {(y, x // block_width * block_width) for offset in coordinates for y, x in (divmod(int(offset), full_w),)}
    shifted = inverse.copy()
    shifted[:, 1] = 0
    for y, x in blocks:
        _check_cancel(should_cancel)
        shifted[:, 2] = _block_origin(inverse, x, y)
        cols = min(block_width, full_w - x)
        row = cv2.warpPerspective(image, shifted, (cols, 1), flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP)
        if bgr_rev:
            row = row[..., ::-1]
        if exposure_gain is not None:
            row = _apply_exposure_row_gain(row, exposure_gain)
        left, right = max(x, x0), min(x + cols, x0 + width)
        result[y - y0, left - x0:right - x0] = row[0, left - x:right - x]

def _self_check(cl, device, program, *, inverse_map=False):
    rng, dsize, rects = np.random.default_rng(4916), (417, 293), ((0, 0, 417, 293), (151, 97, 233, 151))
    block = min(1024 // min(16, dsize[1]), dsize[0])
    columns = (0, block - 1, block, 150, 151, 383, 416)
    probe = ExactPerspectiveGpu()
    probe._cl, probe._device = cl, device
    matrices = (*_CHECK_MATRICES, _FUSED_CHECK_MATRIX) if _host_options() else _CHECK_MATRICES
    layouts = ((3, False),) if inverse_map else ((1, False), (3, False), (3, True), (4, False))
    try:
        for dtype, high in ((np.uint8, 256), (np.uint16, 65536)):
            for channels, reverse in layouts:
                sample = rng.integers(0, high, (317, 461) if channels == 1 else (317, 461, channels), dtype)
                logical = np.ascontiguousarray(sample[..., ::-1]) if reverse else sample
                for matrix in matrices:
                    entry = cv2.invert(matrix)[1] if inverse_map else matrix
                    if (geometry := _warp_geometry(entry, 0, 0, *dsize, inverse_map=inverse_map)) is None:
                        raise RuntimeError('OpenCL Lanczos4 self-check geometry was declined')
                    inverse, tolerance = geometry
                    expected = cv2.warpPerspective(
                        logical, entry, dsize, flags=cv2.INTER_LANCZOS4 | (cv2.WARP_INVERSE_MAP if inverse_map else 0))
                    for rect in rects:
                        x0, y0, width, height = rect
                        wanted = expected[y0:y0 + height, x0:x0 + width]
                        actual = probe._dispatch(program, sample, inverse, tolerance, reverse, rect, dsize, None)
                        if actual is None or not np.array_equal(actual, wanted):
                            raise RuntimeError('OpenCL Lanczos4 self-check differed from OpenCV')
                        offsets = [y * dsize[0] + x for y in (y0, y0 + height - 1, y0 + 150) for x in columns if x0 <= x < x0 + width]
                        _repair_rounding_edges(logical, inverse, actual, offsets, rect, dsize, None)
                        if not np.array_equal(actual, wanted):
                            raise RuntimeError('OpenCL Lanczos4 self-check differed from OpenCV')
    finally:
        probe.close()

def _verified_program(cl, device, *, inverse_map=False):
    global _program, _inverse_verified
    from fusion_methods._openfocus_gpu import _build_cached_program, _get_shared_context

    context, key = _get_shared_context(cl, device), _device_cache_key(device)
    if _program is not None and _program[0] == key and _program[1][0] is context:
        built = _program[1]
    else:
        queue = cl.CommandQueue(context, device=device)
        program = _build_cached_program(cl, device, context, _SOURCE,
                                        options=[f'-DREPAIR_LIMIT={_REPAIR_LIMIT}', *(_host_options() or ())])
        kernels = {(2 if pixel == 'ushort' else 1, ch, rev): cl.Kernel(program, name)
                   for name, pixel, _, _, ch, rev in _VARIANTS}
        copy_host = cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR
        weights = (cl.Buffer(context, copy_host, hostbuf=weight_table(np.uint8)),
                   cl.Buffer(context, copy_host, hostbuf=weight_table(np.uint16)))
        built = (context, queue, kernels, *weights)
        try:
            _self_check(cl, device, built)
            queue.finish()
        except Exception:
            for table in weights:
                table.release()
            raise
        _program, _inverse_verified = (key, built), None
    if inverse_map and _inverse_verified is not built:
        if _inverse_verified is False:
            raise RuntimeError('OpenCL Lanczos4 inverse-map self-check differed from OpenCV')
        try:
            _self_check(cl, device, built, inverse_map=True)
            built[1].finish()
        except Exception:
            _inverse_verified = False
            raise
        _inverse_verified = built
    return built

def warm_programs():
    """Build and prove both warp programs before a render needs them."""
    backend = ExactPerspectiveGpu()
    with _queue_lock:
        try:
            if backend._initialize() and backend._round_mode() == 0 and not cv2.ipp.useIPP_NotExact():
                _verified_program(backend._cl, backend._device)
                _verified_program(backend._cl, backend._device, inverse_map=True)
                return True
        except Exception as exc:
            _log.info('Deferred Lanczos4 warp waits for its first use: %s', exc)
        finally:
            backend.close()
    return False

def ready_array(shape, dtype):
    """An array whose memory the system has already handed out.

    A device that writes into untouched memory waits for every page, which takes
    several times as long as the transfer. Callers do this before they take a queue.
    """
    result = np.empty(shape, dtype)
    result.reshape(-1).view(np.uint8)[::4096] = 0
    return result


class ExactPerspectiveGpu:
    """One scope's device buffers and dispatch counts."""

    _overlap_bands = True

    def __init__(self):
        self._cl = self._device = self._buffers = self._buffer_context = self._vram_cache = self._round_mode = None
        self._disabled, self.device_name, self.gpu_warps, self.cpu_warps = False, '', 0, 0
        self._gpu_by_method, self._cpu_by_method = Counter(), Counter()

    def close(self):
        self._vram_cache, (buffers, self._buffers), self._buffer_context = None, (self._buffers, None), None
        for buffer in (buffers or ())[2:]:
            buffer.release()

    def _initialize(self):
        options = _host_options()
        if options is None or os.environ.get('PYOPENCL_BUILD_OPTIONS'):
            return False
        import pyopencl as cl
        device = _device(cl)
        if (device is None or not device.endian_little or 'cl_khr_fp64' not in device.extensions.split()
                or not (device.double_fp_config & cl.device_fp_config.ROUND_TO_NEAREST)
                or (options and not _has_fast_fma(cl, device))):
            return False
        try:
            self._round_mode = ctypes.CDLL('ucrtbase').fegetround
        except OSError:
            self._round_mode = ctypes.CDLL(None).fegetround
        self._cl, self._device = cl, device
        return True

    def _workspace(self, context, cl, src_bytes, dst_bytes):
        src_bytes, dst_bytes = max(1, src_bytes), max(1, dst_bytes)
        buffers = self._buffers
        if self._buffer_context is not context or buffers is None or buffers[0] < src_bytes or buffers[1] < dst_bytes:
            self.close()
            flags = cl.mem_flags
            self._buffers = (src_bytes, dst_bytes, cl.Buffer(context, flags.READ_ONLY, src_bytes),
                             cl.Buffer(context, flags.WRITE_ONLY, dst_bytes),
                             cl.Buffer(context, flags.READ_WRITE, _REPAIR_BYTES))
            self._buffer_context, buffers = context, self._buffers
        return buffers[2:]

    @property
    def devices_by_method(self):
        return {method: ('CPU / ' if self._cpu_by_method[method] else '') + self.device_name
                for method in self._gpu_by_method if method}

    def note_cpu_warp(self, method=''):
        with _queue_lock:
            self.cpu_warps += 1
            self._cpu_by_method[method] += 1

    def warp(self, image, matrix, dsize, should_cancel, *, bgr_rev=False, region=None, method='',
             destination=None, inverse_map=False, exposure_gain=None):
        """Return exact pixels when the device, layout and geometry are admitted.

        ``exposure_gain`` (``None``, a scalar, or BGR 3-tuple gains) folds the
        exposure multiply into the kernel's final store: a few register FMAs,
        no extra device or host memory, and no second pass over the frame.
        """
        global _program
        from core.registration import RegistrationCancelled, _check_cancel
        gains = normalize_exposure_gain(exposure_gain)

        width, height = dsize
        x0, y0, rw, rh = region if region is not None else (0, 0, width, height)
        channels = image.shape[2] if image.ndim == 3 else 1
        if isinstance(gains, tuple) and channels != 3:
            raise ValueError('BGR 3-tuple exposure_gain requires a 3-channel image')
        if (self._disabled or image.dtype not in (np.uint8, np.uint16) or image.ndim not in (2, 3)
                or channels not in (1, 3, 4) or not image.flags.c_contiguous or (bgr_rev and channels != 3)
                or rw * rh < _MIN_PIXELS or max(width, height, rw, rh, *image.shape[:2]) > _MAX_SIDE
                or x0 < 0 or y0 < 0 or x0 + rw > width or y0 + rh > height):
            return None
        if destination is not None:
            expected_shape = (rh, rw) if channels == 1 else (rh, rw, channels)
            if (not isinstance(destination, np.ndarray) or destination.shape != expected_shape
                    or destination.dtype != image.dtype or not destination.flags.writeable
                    or not destination.flags.c_contiguous):
                return None
        if (geometry := _warp_geometry(matrix, x0, y0, rw, rh, inverse_map=inverse_map)) is None:
            return None
        inverse, tolerance = geometry
        if (inverse[0, 1] == inverse[1, 0] == inverse[2, 0] == inverse[2, 1] == 0
                and inverse[0, 0] == inverse[1, 1] == inverse[2, 2]
                and np.any(np.abs((32 * (inverse[:2, 2] + inverse[0, 0] * np.array((x0, y0)))
                                   / inverse[2, 2]) % 1 - .5) <= tolerance)):
            return None
        if destination is None and self.gpu_warps:      # the first warp may still be declined
            from core.resource_policy import ResourceLimitError, require_memory
            try:
                require_memory(rh * rw * channels * image.dtype.itemsize)
                destination = ready_array((rh, rw) if image.ndim == 2 else (rh, rw, channels), image.dtype)
            except (MemoryError, ResourceLimitError):
                pass            # the plan below decides what still fits
        with _queue_lock:
            _check_cancel(should_cancel)
            if self._disabled:
                return None
            queue = None
            try:
                if self._cl is None and not self._initialize():
                    self._disabled = True
                    return None
                if cv2.ipp.useIPP_NotExact() or self._round_mode() != 0:
                    return None
                program = _verified_program(self._cl, self._device, inverse_map=inverse_map)
                queue = program[1]
                result = self._dispatch(program, image, inverse, tolerance, bgr_rev,
                                        (x0, y0, rw, rh), (width, height), should_cancel, destination=destination,
                                        exposure_gain=gains)
                if result is None:
                    return None
                if self.gpu_warps == 0:
                    self.device_name = opencl_device_name(self._device)
                    _log.info('Deferred Lanczos4 warp on %s', self.device_name)
                self.gpu_warps += 1
                self._gpu_by_method[method] += 1
                return result
            except Exception as exc:
                if queue is not None:
                    try:
                        queue.finish()
                    except Exception:
                        from fusion_methods._openfocus_gpu import _invalidate_shared_context
                        _program = None
                        _invalidate_shared_context(program[0])
                if isinstance(exc, RegistrationCancelled):
                    raise
                self.close()
                self._disabled = True
                _log.info('Deferred Lanczos4 warp using OpenCV: %s', exc)
                return None

    def _plan_bands(self, inverse, rect, src_size, channels, itemsize, fixed_bytes, *, allocate_output=True):
        from core import resource_policy as policy

        max_alloc = int(self._device.max_mem_alloc_size)
        if getattr(self._device, 'host_unified_memory', False):
            snapshot = policy.probe_memory()
            budget = min(_MAX_WORKSPACE_BYTES, policy.frame_ram_budget(snapshot), int(self._device.global_mem_size) // 4)
            shared_budget = policy.ram_ceiling(snapshot) - (rect[2] * rect[3] * channels * itemsize if allocate_output else 0)
            if budget <= 0 or shared_budget <= 0:
                return None
            return _band_plan(inverse, rect, src_size, channels, itemsize, budget, max_alloc, fixed_bytes,
                              shared_budget=shared_budget)
        cache = self._vram_cache
        cached = cache is not None and time.monotonic() - cache[0] < 2.0
        memory = cache[1] if cached else None
        while True:
            if not cached:
                memory = _free_vram(self._device)
                self._vram_cache = (time.monotonic(), memory)
            if memory is None:
                return None
            budget = min(_MAX_WORKSPACE_BYTES, policy.vram_budget(policy.ResourceSnapshot(free_vram=memory[0], total_vram=memory[1])))
            if (plan := _band_plan(inverse, rect, src_size, channels, itemsize, budget, max_alloc, fixed_bytes)) is not None or not cached:
                return plan
            cached = False

    def _dispatch(self, program, image, inverse, tolerance, bgr_rev, rect, dsize, should_cancel, *, destination=None,
                  exposure_gain=None):
        from core import resource_policy as policy
        from core.registration import _check_cancel

        context, queue, kernels, weights8, weights16 = program
        cl, (x0, y0, width, height), (src_h, src_w) = self._cl, rect, image.shape[:2]
        channels, itemsize = image.shape[2] if image.ndim == 3 else 1, image.dtype.itemsize
        weights = weights8 if itemsize == 1 else weights16
        gains = normalize_exposure_gain(exposure_gain)
        if isinstance(gains, float):
            gains = (gains, gains, gains)
        g0, g1, g2 = gains if gains is not None else (1.0, 1.0, 1.0)
        plan = self._plan_bands(inverse, rect, (src_h, src_w), channels, itemsize,
                                weights8.size + weights16.size + _REPAIR_BYTES, allocate_output=destination is None)
        if plan is None:
            return None
        bands, src_bytes, dst_bytes, staged = plan
        if not getattr(self._device, 'host_unified_memory', False):
            output_bytes = 0 if destination is not None else width * height * channels * itemsize
            if output_bytes + staged * itemsize:
                policy.require_memory(output_bytes + staged * itemsize)
        _check_cancel(should_cancel)
        result = (destination if destination is not None
                  else np.empty((height, width) if channels == 1 else (height, width, channels), image.dtype))
        stage = np.empty(staged, image.dtype) if staged else None
        d_src, d_dst, d_repair = self._workspace(context, cl, src_bytes, dst_bytes)
        kernel = kernels[(itemsize, channels, bgr_rev)]
        cl.enqueue_fill_buffer(queue, d_repair, np.int32(0), 0, 4)
        # A second destination buffer lets band i+1 upload and compute overlap
        # band i's readback. Both hold the same bytes, so the result is identical.
        alt, dst, pending = d_dst, d_dst, []
        if self._overlap_bands and len(bands) > 1 and dst_bytes:
            try:
                alt = cl.Buffer(context, cl.mem_flags.WRITE_ONLY, dst_bytes)
            except (cl.Error, MemoryError):
                alt = d_dst
        try:
            prev_upload = None
            for ly0, rows, sx0, sy0, sx1, sy1 in bands:
                _check_cancel(should_cancel)
                if sx0 >= sx1 or sy0 >= sy1:
                    result[ly0:ly0 + rows] = 0
                    continue
                band = image[sy0:sy1]
                staged_band = sx0 > 0 or sx1 < src_w
                if staged_band:
                    # The shared stage buffer is reused; the previous band's
                    # async upload must have drained it before this copyto.
                    if prev_upload is not None:
                        prev_upload.wait()
                    shape = (sy1 - sy0, sx1 - sx0, channels) if image.ndim == 3 else (sy1 - sy0, sx1 - sx0)
                    band = stage[:(sy1 - sy0) * (sx1 - sx0) * channels].reshape(shape)
                    np.copyto(band, image[sy0:sy1, sx0:sx1])
                upload = cl.enqueue_copy(queue, d_src, async_upload_view(band), is_blocking=False)
                kernel(queue, (width, rows), None, d_src, dst, weights, d_repair,
                       np.int32(src_w), np.int32(src_h), np.int32(sx1 - sx0), np.int32(sx0), np.int32(sy0),
                       np.int32(width), np.int32(dsize[0]), np.int32(y0 + ly0), np.int32(x0),
                       np.float64(tolerance), *inverse.flat,
                       np.float32(g0), np.float32(g1), np.float32(g2))
                dst_band = result[ly0:ly0 + rows]
                pending.append(cl.enqueue_copy(queue, dst_band, dst, is_blocking=False))
                dst = alt if dst is d_dst else d_dst
                prev_upload = upload if staged_band else None
                del upload, band
        finally:
            # A mid-loop cancel must not leave OpenCL writing freed result/alt.
            if pending:
                cl.wait_for_events(pending)
        edges = np.empty(_REPAIR_LIMIT + 1, np.int32)
        cl.enqueue_copy(queue, edges, d_repair, is_blocking=True)
        _check_cancel(should_cancel)
        if edges[0] > _REPAIR_LIMIT:
            return None
        if edges[0]:
            _repair_rounding_edges(image, inverse, result, edges[1:1 + edges[0]], rect, dsize, should_cancel,
                                   bgr_rev=bgr_rev, exposure_gain=gains)
            _check_cancel(should_cancel)
        return result
