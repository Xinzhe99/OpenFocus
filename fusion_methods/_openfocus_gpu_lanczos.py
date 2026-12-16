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
    if (inside && channels == 3) {
        $acc s0 = $zero, s1 = $zero, s2 = $zero;
        __global const $pixel *row = src + ((size_t)sy * src_w + sx) * 3;
        size_t row_step = (size_t)src_w * 3;
        for (int j = 0; j < 8; ++j, row += row_step) {
            __global const $coeff *w = coeffs + j * 8;
            $coeff w0 = w[0];
            $acc r0 = row[0] * w0, r1 = row[1] * w0, r2 = row[2] * w0;
            for (int k = 1; k < 8; ++k) {
                $coeff wk = w[k];
                __global const $pixel *p = row + k * 3;
                r0 += p[0] * wk;
                r1 += p[1] * wk;
                r2 += p[2] * wk;
            }
            s0 += r0; s1 += r1; s2 += r2;
        }
        size_t dst_off = ((size_t)y * dst_w + x) * 3;
        dst[dst_off + 0] = clamp((float)($rounded0) * g0, 0.0f, hi);
        dst[dst_off + 1] = clamp((float)($rounded1) * g1, 0.0f, hi);
        dst[dst_off + 2] = clamp((float)($rounded2) * g2, 0.0f, hi);
        return;
    }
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
_MERGE_BODY = Template('''
__kernel void k_opencl_merge_lanczos4_${tag}_${dtag}(
        __global ushort *acc, __global const $pixel *src, __global const $depth_t *depth,
        double a, double b, double c, double d, double e, double f,
        double g, double h, double i, __global const $coeff *weights,
        float g0, float g1, float g2, int src_h, int src_w, int channels,
        int dst_h, int dst_w, int step, int index, int scale, int reverse) {
    int x = get_global_id(0), y = get_global_id(1);
    if (x >= dst_w || y >= dst_h) return;
    size_t pixel = (size_t)y * dst_w + x;
    long dcode = (long)depth[pixel];
    if ($check_bounds && (dcode < 0 || dcode > 131070)) return;
    long delta = dcode - (long)step * index;
    int weight = 1024;
    if (delta >= 0) { if (delta > step) return; }
    else {
        if (delta <= -step) return;
        weight = 1024 - (int)(((-delta) << 10) / step);
        if (weight <= 0) return;
    }
    int dx = dst_h >= 16 ? (x & 63) : x % (1024 / dst_h);
    int x0 = x - dx;
    double dscale = 32.0 / (((g * x0 + h * y) + i) + g * dx);
    double fx = (((a * x0 + b * y) + c) + a * dx) * dscale;
    double fy = (((d * x0 + e * y) + f) + d * dx) * dscale;
    int qx = convert_int_rte(fx), qy = convert_int_rte(fy);
    int sx = (qx >> 5) - 3, sy = (qy >> 5) - 3;
    __global const $coeff *coeffs = weights + (((qy & 31) * 32 + (qx & 31)) * 64);
    int inside = sx >= 0 && sx + 7 < src_w && sy >= 0 && sy + 7 < src_h;
    if (channels == 3) {
        $acc s0 = $zero, s1 = $zero, s2 = $zero;
        if (inside) {
            __global const $pixel *row = src + ((size_t)sy * src_w + sx) * 3;
            size_t row_step = (size_t)src_w * 3;
            for (int j = 0; j < 8; ++j, row += row_step) {
                __global const $coeff *w = coeffs + j * 8;
                $coeff w0 = w[0];
                $acc r0 = row[0] * w0, r1 = row[1] * w0, r2 = row[2] * w0;
                for (int k = 1; k < 8; ++k) {
                    $coeff wk = w[k];
                    __global const $pixel *p = row + k * 3;
                    r0 += p[0] * wk;
                    r1 += p[1] * wk;
                    r2 += p[2] * wk;
                }
                s0 += r0; s1 += r1; s2 += r2;
            }
        } else {
            for (int j = 0; j < 8; ++j) {
                int yy = sy + j;
                if (yy < 0 || yy >= src_h) continue;
                __global const $pixel *row = src + (size_t)yy * src_w * 3;
                for (int k = 0; k < 8; ++k) {
                    int xx = sx + k;
                    if (xx < 0 || xx >= src_w) continue;
                    $coeff wk = coeffs[j * 8 + k];
                    __global const $pixel *p = row + (size_t)xx * 3;
                    s0 += p[0] * wk; s1 += p[1] * wk; s2 += p[2] * wk;
                }
            }
        }
        float n0 = clamp((float)($rounded0) * g0, 0.0f, 1.0f);
        float n1 = clamp((float)($rounded1) * g1, 0.0f, 1.0f);
        float n2 = clamp((float)($rounded2) * g2, 0.0f, 1.0f);
        int v0 = (int)($pixel)clamp(rint((reverse ? n2 : n0) * $maxv), 0.0f, $maxv) * scale;
        int v1 = (int)($pixel)clamp(rint(n1 * $maxv), 0.0f, $maxv) * scale;
        int v2 = (int)($pixel)clamp(rint((reverse ? n0 : n2) * $maxv), 0.0f, $maxv) * scale;
        size_t base = pixel * 3;
        if (weight == 1024) {
            acc[base + 0] = (ushort)v0;
            acc[base + 1] = (ushort)v1;
            acc[base + 2] = (ushort)v2;
        } else {
            int invw = 1024 - weight;
            acc[base + 0] = (ushort)(((int)acc[base + 0] * invw + v0 * weight) >> 10);
            acc[base + 1] = (ushort)(((int)acc[base + 1] * invw + v1 * weight) >> 10);
            acc[base + 2] = (ushort)(((int)acc[base + 2] * invw + v2 * weight) >> 10);
        }
        return;
    }
    for (int ch = 0; ch < channels; ++ch) {
        $acc sum = $zero;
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
        float gain = ch == 0 ? g0 : ch == 1 ? g1 : ch == 2 ? g2 : 1.0f;
        float norm = clamp((float)($rounded) * gain, 0.0f, 1.0f);
        int value = (int)($pixel)clamp(rint(norm * $maxv), 0.0f, $maxv) * scale;
        size_t k = pixel * channels + ch;
        acc[k] = (weight == 1024) ? (ushort)value
                                  : (ushort)(((int)acc[k] * (1024 - weight) + value * weight) >> 10);
    }
}
''')
_U8_SUB = dict(tag='u8', pixel='uchar', coeff='short', acc='int', zero='1 << 14', maxv='255.0f',
               rounded='clamp(sum >> 15, 0, 255)', rounded0='clamp(s0 >> 15, 0, 255)',
               rounded1='clamp(s1 >> 15, 0, 255)', rounded2='clamp(s2 >> 15, 0, 255)')
_U16_SUB = dict(tag='u16', pixel='ushort', coeff='float', acc='float', zero='0.0f', maxv='65535.0f',
                rounded='convert_ushort_rte(clamp(sum, 0.0f, 65535.0f))',
                rounded0='convert_ushort_rte(clamp(s0, 0.0f, 65535.0f))',
                rounded1='convert_ushort_rte(clamp(s1, 0.0f, 65535.0f))',
                rounded2='convert_ushort_rte(clamp(s2, 0.0f, 65535.0f))')
_SOURCE = (
    '#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n#pragma OPENCL FP_CONTRACT OFF\n'
    + _BODY.substitute(**_U8_SUB) + _BODY.substitute(**_U16_SUB)
    + _MERGE_BODY.substitute(**_U8_SUB, dtag='u16', depth_t='ushort', check_bounds='0')
    + _MERGE_BODY.substitute(**_U8_SUB, dtag='i64', depth_t='long', check_bounds='1')
    + _MERGE_BODY.substitute(**_U16_SUB, dtag='u16', depth_t='ushort', check_bounds='0')
    + _MERGE_BODY.substitute(**_U16_SUB, dtag='i64', depth_t='long', check_bounds='1'))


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
    merge_kernels: tuple = ()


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
        entry.merge_kernels = tuple(
            tuple(cl.Kernel(program, f'k_opencl_merge_lanczos4_{tag}_{dtag}') for dtag in ('u16', 'i64'))
            for tag in ('u8', 'u16')
        )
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


def try_lanczos_merge(ingest, queue, acc_buf, src_buf, depth_buf, *, u16_depth,
                      src_shape, dst_shape, src_dtype, index, step, scale, reverse, wait_for=None):
    """Run depth-gated fused Lanczos4 merge when eligible, else return None."""
    if index <= 0 or ingest.interpolation != 'lanczos':
        return None
    matrix = ingest.matrix(index)
    dtype = np.dtype(src_dtype)
    if matrix is None or dtype not in (np.uint8, np.uint16) or not 1 <= src_shape[2] <= 4:
        return None
    from fusion_methods._openfocus_gpu_post import _gain_vector

    chain = ingest.chain
    inverse = np.asarray(matrix, np.float64)
    if inverse.size != 9:
        raise GpuError('Lanczos4 merge matrix must be a 3x3 homography')
    t_idx, d_idx = dtype.itemsize - 1, 0 if u16_depth else 1
    peak = float(np.iinfo(dtype).max)
    gain_vec = _gain_vector(ingest.gain(index)) / np.float32(peak)
    height, width = int(dst_shape[0]), int(dst_shape[1])
    with _lock:
        entry = _program(chain.cl, chain.device, chain.ctx, True)
        event = _enqueue_kernel(
            entry.merge_kernels[t_idx][d_idx], queue if queue is not None else chain.q,
            (width, height), None, acc_buf, src_buf, depth_buf, *inverse.flat,
            entry.weights[t_idx], *gain_vec[:3], *map(np.int32, src_shape),
            np.int32(height), np.int32(width), np.int32(step), np.int32(index),
            np.int32(scale), np.int32(1 if reverse else 0), wait_for=wait_for, pad=True,
        )
    chain.note_frame_upload()
    chain.frames_seen += 1
    return event


def merge_device_ingest_frame(merge_gpu, src_buf, image, index, step, scale, bgr_rev, is_u8, wait_upload):
    """Run fused Lanczos4 merge or fall back to ingest + pack for OpenFocus B."""
    height, width = merge_gpu._merge_shape[:2]
    channels = 1 if image.ndim == 2 else image.shape[2]
    ingest, epilogue = merge_gpu.device_ingest, merge_gpu.device_epilogue
    is_base = (merge_gpu._device_base is not None and epilogue is not None
               and epilogue.base_frame_index == index)
    if not is_base and index > 0:
        event = try_lanczos_merge(
            ingest, merge_gpu.queue, merge_gpu._merge_acc, src_buf, merge_gpu._merge_depth,
            u16_depth=merge_gpu._merge_u16_depth, src_shape=(image.shape[0], image.shape[1], channels),
            dst_shape=(height, width), src_dtype=image.dtype, index=index, step=step,
            scale=scale, reverse=bgr_rev, wait_for=wait_upload)
        if event is not None:
            return event
    chain = ingest.chain
    chain.note_frame_upload()
    chain.ingest_to_device_buffer(
        merge_gpu.queue, src_buf, merge_gpu._device_work,
        src_shape=(image.shape[0], image.shape[1], channels), dst_shape=(height, width),
        src_dtype=image.dtype, matrix=ingest.matrix(index),
        gain=ingest.gain(index), interpolation=ingest.interpolation, wait_for=wait_upload)
    if is_base:
        chain.downsample_base_on_device(
            merge_gpu.queue, merge_gpu._device_work, merge_gpu._device_base, height, width,
            channels, scale=epilogue.base_scale, value_scale=255.0)
    chain.pack_to_codes(merge_gpu.queue, merge_gpu._device_work, merge_gpu._device_codes,
                        pixels=height * width, channels=channels,
                        dtype=np.uint8 if is_u8 else np.uint16, reverse=bgr_rev)
    return None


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
