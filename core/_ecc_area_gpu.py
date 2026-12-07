"""Optional job-local OpenCL implementation of audited CPU INTER_AREA paths."""
import ctypes
import math
import os
import sys
import time
from threading import Lock

import cv2
import numpy as np

from core.frame_storage import async_upload_view
from utils.logging_setup import get_logger

_MAX_SCALE, _TAPS, _TILE_ROWS, _MIN_SOURCE_BYTES, _MAX_SIDE = 8, 9, 128, 8 * 1024**2, 32768
_AXIS = np.dtype([('start', '<i4'), ('count', '<i4'), ('weight', '<f4', _TAPS)])
_KERNEL_NAMES = tuple(
    (size, rev, block, f"{'block' if block else 'area'}{8 * size}{'_bgr_rev' if rev else ''}")
    for block in (False, True) for rev in (False, True) for size in (1, 2)
)
_cache_lock, _queue_lock, _PROGRAM_CACHE = Lock(), Lock(), None

def _is_bgr_rev(image):
    return (not image.flags.c_contiguous and image.ndim == 3 and image.shape[2] == 3
            and image.dtype in (np.uint8, np.uint16) and image[..., ::-1].flags.c_contiguous)

def _get_or_build_program(cl, device):
    global _PROGRAM_CACHE
    from fusion_methods._openfocus_gpu import _build_cached_program, _device_cache_key, _get_shared_context
    key = _device_cache_key(device)
    with _cache_lock:
        context = _get_shared_context(cl, device)
        if _PROGRAM_CACHE is not None and _PROGRAM_CACHE[0] == key and _PROGRAM_CACHE[1] is context:
            return _PROGRAM_CACHE[1:]
        queue = cl.CommandQueue(context, device=device)
        program = _build_cached_program(cl, device, context, _KERNEL)
        kernels = {(size, rev, block): cl.Kernel(program, name) for size, rev, block, name in _KERNEL_NAMES}
        _PROGRAM_CACHE = (key, context, queue, kernels)
        return context, queue, kernels

def _invalidate_program_cache(context=None):
    global _PROGRAM_CACHE
    from fusion_methods._openfocus_gpu import _invalidate_shared_context
    with _cache_lock:
        _PROGRAM_CACHE = None
        _invalidate_shared_context(context)

_KERNEL = f'#define AREA_TAPS {_TAPS}\n' + r'''
#pragma OPENCL FP_CONTRACT OFF
typedef struct { int start, count; float weight[AREA_TAPS]; } Span;
#define AREA(NAME, TYPE, STORE, REVERSE) \
__kernel void NAME(__global const TYPE *src, __global TYPE *dst, __global const Span *xs, \
                   __global const Span *ys, int ch, int stride, int src_y0, int dst_y0) { \
    int k = get_global_id(0), y = get_global_id(1), c = k % ch; \
    Span xs_ = xs[k / ch], ys_ = ys[dst_y0 + y]; \
    int i = (ys_.start - src_y0) * stride + xs_.start * ch + (REVERSE ? 2 - c : c); \
    float total = 0.0f; \
    for (int dy = 0; dy < ys_.count; ++dy, i += stride) { \
        float row = 0.0f; \
        for (int dx = 0; dx < xs_.count; ++dx) row += (float)src[i + dx * ch] * xs_.weight[dx]; \
        total += row * ys_.weight[dy]; \
    } \
    dst[y * get_global_size(0) + k] = STORE(total); \
}
AREA(area8, uchar, convert_uchar_sat_rte, 0)
AREA(area16, ushort, convert_ushort_sat_rte, 0)
AREA(area8_bgr_rev, uchar, convert_uchar_sat_rte, 1)
AREA(area16_bgr_rev, ushort, convert_ushort_sat_rte, 1)
#define BLOCK(NAME, TYPE, STORE, REVERSE) \
__kernel void NAME(__global const TYPE *src, __global TYPE *dst, int ch, int stride, int sx, int sy, float scale) { \
    int k = get_global_id(0), y = get_global_id(1), c = k % ch; \
    int i = y * sy * stride + (k - c) * sx + (REVERSE ? 2 - c : c); \
    uint sum = 0; \
    for (int dy = 0; dy < sy; ++dy, i += stride) for (int dx = 0; dx < sx; ++dx) sum += src[i + dx * ch]; \
    dst[y * get_global_size(0) + k] = STORE((float)sum * scale); \
}
BLOCK(block8, uchar, convert_uchar_sat_rte, 0)
BLOCK(block16, ushort, convert_ushort_sat_rte, 0)
BLOCK(block8_bgr_rev, uchar, convert_uchar_sat_rte, 1)
BLOCK(block16_bgr_rev, ushort, convert_ushort_sat_rte, 1)
'''
_AUDITED_OPENCV = ('4.11.0', '5.0.0')

def _cpu_contract():
    """Admit only the audited generic CPU path and its rounding semantics."""
    if sys.platform != 'win32' or (version := cv2.__version__) not in _AUDITED_OPENCV:
        return False
    fields = {k: v.strip() for line in cv2.getBuildInformation().splitlines()
              if ':' in line for k, v in (line.strip().split(':', 1),)}
    flags = fields.get('C++ flags (Release)', '').lower().split()
    return (fields.get('Version control') == version and fields.get('Host', '').endswith('AMD64')
            and fields.get('Baseline') == 'SSE SSE2 SSE3' and '/cl.exe ' in fields.get('C++ Compiler', '').lower()
            and '/fp:precise' in flags and '/fp:fast' not in flags and '/fp:contract' not in flags
            and not any(flag.startswith('/arch:') for flag in flags)
            and fields.get('Custom HAL') in ('NO', 'YES (ipp (ver 0.0.1))'))

def _axis_table(source, dest):
    scale, table = 1.0 / (dest / source), np.zeros(dest, _AXIS)
    for d in range(dest):
        left, right = d * scale, (d + 1) * scale
        cell, end = min(scale, source - left), min(math.floor(right), source - 1)
        start = min(math.ceil(left), end)
        weights, first = [], start
        if start - left > 1e-3:
            first -= 1
            weights.append((start - left) / cell)
        weights.extend([1.0 / cell] * (end - start))
        if right - end > 1e-3:
            weights.append(min(right - end, 1.0, cell) / cell)
        table['start'][d], table['count'][d], table['weight'][d, :len(weights)] = first, len(weights), weights
    return table

class ExactAreaGpu:
    """One stack's lazy kernel and stripe buffers. None requests CPU resize."""

    def __init__(self, *, should_cancel=None):
        self._should_cancel, self._lock = should_cancel, Lock()
        self._disabled = self.fell_back = False
        self._cl = self._shape = self._buffers = self._ys = None
        self._context = self._queue = self._kernels = None
        self._vram_retry_at, self.frames_resized, self.device_name = 0.0, 0, ''

    def close(self):
        from fusion_methods._openfocus_gpu import _release_buffers
        _release_buffers(self._buffers)
        self._buffers = self._shape = self._ys = None

    def _select_device(self):
        if not _cpu_contract() or os.environ.get('PYOPENCL_BUILD_OPTIONS'):
            return False
        from fusion_methods._openfocus_gpu import _device
        import pyopencl as cl
        device = _device(cl)
        if device is None or not device.endian_little or not (device.single_fp_config & cl.device_fp_config.ROUND_TO_NEAREST):
            return False
        self._round_mode, self._device, self._cl = ctypes.CDLL('ucrtbase').fegetround, device, cl
        return True

    def _workspace(self, image, width, height, channels, block):
        from core import resource_policy as policy
        from fusion_methods._openfocus_gpu import _free_vram

        self.close()
        source_h, source_w = image.shape[:2]
        itemsize = image.itemsize
        rows = min(_TILE_ROWS, height, _TILE_ROWS * 4 * height // source_h)
        source_rows = rows * block[1] if block else min(source_h, math.ceil(rows * source_h / height) + 2)
        src_bytes, dst_bytes = source_rows * source_w * channels * itemsize, rows * width * channels * itemsize
        table_bytes = 0 if block else (width + height) * _AXIS.itemsize
        workspace = src_bytes + dst_bytes + table_bytes
        frame_budget = policy.frame_ram_budget(policy.probe_memory())
        unified = getattr(self._device, 'host_unified_memory', False)
        if unified:
            budget = int(self._device.global_mem_size) // 4
        else:
            if time.monotonic() < self._vram_retry_at:
                return False
            if (memory := _free_vram(self._device)) is None:
                self._vram_retry_at = time.monotonic() + 2.0
                return False
            budget = policy.vram_budget(policy.ResourceSnapshot(free_vram=memory[0], total_vram=memory[1]))
        host_bytes = workspace * (2 if unified else 1) + height * width * channels * itemsize
        if (workspace > budget or max(src_bytes, dst_bytes, table_bytes) > self._device.max_mem_alloc_size
                or host_bytes > frame_budget):
            return False
        if self._context is None:
            self._context, self._queue, self._kernels = _get_or_build_program(self._cl, self._device)
        cl, context, flags = self._cl, self._context, self._cl.mem_flags
        self._buffers = (cl.Buffer(context, flags.READ_ONLY, src_bytes), cl.Buffer(context, flags.WRITE_ONLY, dst_bytes))
        if not block:
            xs, ys = _axis_table(source_w, width), _axis_table(source_h, height)
            self._buffers += (cl.Buffer(context, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=xs),
                              cl.Buffer(context, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=ys))
            self._ys = ys
        self._rows, self._shape = rows, (image.shape, image.dtype, width, height)
        return True

    def resize(self, image, dsize):
        """Return CPU-equivalent cv2.resize(image, dsize, interpolation=INTER_AREA), or None."""
        bgr_rev = _is_bgr_rev(image)
        if (self._disabled or image.dtype not in (np.uint8, np.uint16) or image.ndim not in (2, 3)
                or not (image.flags.c_contiguous or bgr_rev) or image.nbytes < _MIN_SOURCE_BYTES):
            return None
        h, w = image.shape[:2]
        width, height = dsize
        channels = image.shape[2] if image.ndim == 3 else 1
        if (channels not in (1, 3, 4) or max(h, w) > _MAX_SIDE
                or not (0 < width < w <= _MAX_SCALE * width and 0 < height < h <= _MAX_SCALE * height)):
            return None
        if (block := (w // width, h // height) if w % width == 0 and h % height == 0 else None) == (2, 2):
            return None
        from core.registration import RegistrationCancelled, _check_cancel
        should_cancel = self._should_cancel
        with self._lock, _queue_lock:
            _check_cancel(should_cancel)
            if self._disabled:
                return None
            try:
                if self._cl is None and not self._select_device():
                    self._disabled = self.fell_back = True
                    return None
                if cv2.ipp.useIPP_NotExact() or self._round_mode() != 0:
                    self.fell_back = True
                    return None
                if self._shape != (image.shape, image.dtype, width, height) and not self._workspace(
                        image, width, height, channels, block):
                    self.fell_back = True
                    return None
                output = np.empty((height, width) if channels == 1 else (height, width, channels), image.dtype)
                src, dst = self._buffers[:2]
                kernel = self._kernels[(image.itemsize, bgr_rev, block is not None)]
                layout = (np.int32(channels), np.int32(w * channels))
                if block:
                    sx, sy = block
                    args = (*layout, np.int32(sx), np.int32(sy), np.float32(1.0 / (sx * sy)))
                else:
                    args, starts, counts = (*self._buffers[2:], *layout), self._ys['start'], self._ys['count']
                source_view = image[..., ::-1] if bgr_rev else image
                for row in range(0, height, self._rows):
                    _check_cancel(should_cancel)
                    stop = min(row + self._rows, height)
                    first, last, stripe_args = (
                        (row * sy, stop * sy, args) if block
                        else (starts[row], starts[stop - 1] + counts[stop - 1], (*args, starts[row], np.int32(row))))
                    upload = self._cl.enqueue_copy(self._queue, src, async_upload_view(source_view[first:last]),
                                                   is_blocking=False)
                    kernel(self._queue, (width * channels, stop - row), None, src, dst, *stripe_args)
                    self._cl.enqueue_copy(self._queue, output[row:stop], dst, is_blocking=True)
                    del upload
                _check_cancel(should_cancel)
                if self.frames_resized == 0:
                    from fusion_methods._openfocus_gpu import opencl_device_name
                    self.device_name = opencl_device_name(self._device)
                    get_logger(__name__).info('ECC working-frame resize on %s', self.device_name)
                self.frames_resized += 1
                return output
            except RegistrationCancelled:
                raise
            except Exception as exc:
                drain_failed = False
                if self._queue is not None:
                    try:
                        self._queue.finish()
                    except Exception:
                        drain_failed = True
                err_types = tuple(t for t in (getattr(self._cl, 'Error', None), MemoryError) if isinstance(t, type))
                if drain_failed or (err_types and isinstance(exc, err_types)):
                    _invalidate_program_cache(self._context)
                self._disabled = self.fell_back = True
                self.close()
                self._context = self._queue = self._kernels = None
                get_logger(__name__).info('ECC area resize using CPU: %s', exc)
                return None
