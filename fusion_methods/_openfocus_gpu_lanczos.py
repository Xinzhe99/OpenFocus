"""Device-to-device Lanczos4 inverse warp and exposure into interleaved float32."""
from __future__ import annotations

from dataclasses import dataclass
from string import Template
from threading import Lock

import cv2
import numpy as np

from core._lanczos_warp import weight_table
from fusion_methods._openfocus_gpu_base import (
    GpuError, _build_cached_program, _device_cache_key, _enqueue_kernel,
)
from utils.logging_setup import get_logger

_log = get_logger(__name__)
_BODY = Template('''
__kernel void k_opencl_ingest_lanczos4_$tag(
        __global const $pixel *src, __global float *dst,
        double a, double b, double c, double d, double e, double f,
        double g, double h, double i, __global const $coeff *weights,
        float g0, float g1, float g2, int src_h, int src_w, int channels,
        int dst_h, int dst_w, float hi) {
    int x = get_global_id(0), y = get_global_id(1);
    if (x >= dst_w || y >= dst_h) return;
    // Match OpenCV's block-row origin so half-phase ties need no host repair.
    int dx = dst_h >= 16 ? (x & 63) : x % (1024 / dst_h);
    int x0 = x - dx;
    double scale = 32.0 / (((g * x0 + h * y) + i) + g * dx);
    double fx = (((a * x0 + b * y) + c) + a * dx) * scale;
    double fy = (((d * x0 + e * y) + f) + d * dx) * scale;
    int qx = convert_int_rte(fx), qy = convert_int_rte(fy);
    int sx = (qx >> 5) - 3, sy = (qy >> 5) - 3;
    __global const $coeff *coeffs = weights + (((qy & 31) * 32 + (qx & 31)) * 64);
    int inside = sx >= 0 && sx + 7 < src_w && sy >= 0 && sy + 7 < src_h;
    for (int ch = 0; ch < channels; ++ch) {
        $acc sum = $zero;
        // OpenCV groups interior taps by row but adds border taps individually.
        if (inside) {
            __global const $pixel *row = src + ((size_t)sy * src_w + sx) * channels + ch;
            for (int j = 0; j < 8; ++j, row += (size_t)src_w * channels) {
                __global const $coeff *w = coeffs + j * 8;
                $acc r = row[0] * w[0];
                for (int k = 1; k < 8; ++k) r += row[k * channels] * w[k];
                sum += r;
            }
        } else {
            for (int j = 0; j < 8; ++j) {
                int yy = sy + j;
                if (yy < 0 || yy >= src_h) continue;
                __global const $pixel *row = src + (size_t)yy * src_w * channels + ch;
                for (int k = 0; k < 8; ++k) {
                    int xx = sx + k;
                    if (xx < 0 || xx >= src_w) continue;
                    sum += row[xx * channels] * coeffs[j * 8 + k];
                }
            }
        }
        float value = (float)($rounded);
        float gain = ch == 0 ? g0 : ch == 1 ? g1 : ch == 2 ? g2 : 1.0f;
        dst[((size_t)y * dst_w + x) * channels + ch] = clamp(value * gain, 0.0f, hi);
    }
}
''')
_SOURCE = (
    '#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n#pragma OPENCL FP_CONTRACT OFF\n'
    + _BODY.substitute(tag='u8', pixel='uchar', coeff='short', acc='int', zero='1 << 14',
                       rounded='clamp(sum >> 15, 0, 255)')
    + _BODY.substitute(tag='u16', pixel='ushort', coeff='float', acc='float', zero='0.0f',
                       rounded='convert_ushort_rte(clamp(sum, 0.0f, 65535.0f))'))


def supports_exact_lanczos(device) -> bool:
    try:
        import pyopencl as cl
        return bool(device is not None and device.endian_little and 'cl_khr_fp64' in device.extensions.split()
                    and device.double_fp_config & cl.device_fp_config.ROUND_TO_NEAREST)
    except Exception:
        _log.debug('OpenCL Lanczos4 capability query failed', exc_info=True)
        return False


@dataclass
class _Resources:
    context: object
    weights: tuple
    program: object = None
    verified: bool = False
    kernels: tuple = ()


_lock = Lock()
_cache = {}


def _resources(cl, context, device):
    key = id(context), _device_cache_key(device)
    if key not in _cache:
        flags = cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR
        # weight_table takes the source pixel dtype, yielding int16 Q15 or float32.
        weights = tuple(cl.Buffer(context, flags, hostbuf=weight_table(dtype))
                        for dtype in (np.uint8, np.uint16))
        if len(_cache) == 2:
            del _cache[next(iter(_cache))]
        _cache[key] = _Resources(context, weights)
    return _cache[key]


def lanczos_weight_buffers(cl, context, device) -> tuple:
    """Return the context's read-only (Q15, float32) phase tables."""
    with _lock:
        return _resources(cl, context, device).weights


def _program(cl, device, context, verify):
    entry = _resources(cl, context, device)
    if entry.program is None:
        if not supports_exact_lanczos(device):
            raise GpuError('OpenCL Lanczos4 requires fp64 and round-to-nearest')
        program = _build_cached_program(cl, device, context, _SOURCE)
        entry.kernels = tuple(cl.Kernel(program, f'k_opencl_ingest_lanczos4_{tag}') for tag in ('u8', 'u16'))
        entry.program = program
    if verify and not entry.verified:
        queue = cl.CommandQueue(context, device=device)
        _self_check(cl, queue, entry.program, *entry.weights)
        entry.verified = True
    return entry


def lanczos_program(cl, device, context, *, verify: bool = True):
    """Build once per device/context and verify before the first checked use."""
    with _lock:
        return _program(cl, device, context, verify).program


def _enqueue(kernel, queue, src, dst, matrix, weights, gain, src_shape, dst_shape, hi, wait_for=None):
    height, width = dst_shape
    return _enqueue_kernel(kernel, queue, (width, height), None, src, dst, *matrix.flat, weights,
                           *gain[:3], *map(np.int32, src_shape), np.int32(height), np.int32(width),
                           np.float32(hi), wait_for=wait_for, pad=True)


def run_lanczos_ingest(chain, queue, src_dev_buf, dst_dev_buf, *, src_shape, dst_shape, src_dtype,
                       matrix=None, gain=None, hi=None, wait_for=None):
    """Enqueue a dst-to-src warp. Pass gain / peak and hi=1 for normalized ingest.

    By default the output stays in source units. Channel four always has unity gain.
    """
    from fusion_methods._openfocus_gpu_post import _gain_vector

    dtype = np.dtype(src_dtype)
    if dtype not in (np.uint8, np.uint16) or not 1 <= src_shape[2] <= 4:
        raise GpuError(f'Unsupported Lanczos4 source {src_shape} {dtype}')
    inverse = np.eye(3) if matrix is None else np.asarray(matrix, np.float64)
    if inverse.size != 9:
        raise GpuError('Lanczos4 ingest matrix must be a 3x3 homography')
    index = dtype.itemsize - 1
    gain = _gain_vector(gain)
    if hi is None:
        hi = np.iinfo(dtype).max
    # Setting kernel arguments and enqueueing must be atomic for shared kernels.
    with _lock:
        entry = _program(chain.cl, chain.device, chain.ctx, True)
        return _enqueue(entry.kernels[index], queue if queue is not None else chain.q,
                        src_dev_buf, dst_dev_buf, inverse, entry.weights[index], gain,
                        src_shape, dst_shape, hi, wait_for)


def _rounding_edges(matrix, height, width):
    from core._perspective_gpu import _warp_geometry

    geometry = _warp_geometry(matrix, 0, 0, width, height, inverse_map=True)
    if geometry is None:
        raise GpuError('Invalid Lanczos4 self-check geometry')
    inverse, tolerance = geometry
    a, b, c, d, e, f, g, h, i = inverse.flat
    y, x = np.ogrid[:height, :width]
    scale = 32.0 / ((h * y + i) + g * x)
    fx, fy = ((b * y + c) + a * x) * scale, ((e * y + f) + d * x) * scale
    return ((np.abs(fx - np.floor(fx) - 0.5) <= tolerance) |
            (np.abs(fy - np.floor(fy) - 0.5) <= tolerance))


def _self_check(cl, queue, program, weights_u8, weights_u16):
    from core._perspective_gpu import _CHECK_MATRICES

    rng = np.random.default_rng(4916)
    # Include half-phase ties beyond the first block in the perspective probes.
    height, width, channels = shape = (208, 96, 3)
    actual = np.empty(shape, np.float32)
    dst = cl.Buffer(queue.context, cl.mem_flags.WRITE_ONLY, actual.nbytes)
    gain = np.ones(3, np.float32)
    for dtype, tag, weights in ((np.uint8, 'u8', weights_u8), (np.uint16, 'u16', weights_u16)):
        kernel = cl.Kernel(program, f'k_opencl_ingest_lanczos4_{tag}')
        hi = np.iinfo(dtype).max
        image = rng.integers(0, hi + 1, shape, dtype)
        src = cl.Buffer(queue.context, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=image)
        for matrix in _CHECK_MATRICES:
            _enqueue(kernel, queue, src, dst, matrix, weights, gain, shape, shape[:2], hi)
            cl.enqueue_copy(queue, actual, dst, is_blocking=True)
            expected = cv2.warpPerspective(image, matrix, (width, height),
                                           flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP)
            diff = np.abs(actual - expected)
            if not np.all(diff <= 1) or np.any(diff[~_rounding_edges(matrix, height, width)]):
                raise GpuError(f'OpenCL Lanczos4 {tag} self-check differed from OpenCV (max {diff.max()})')
