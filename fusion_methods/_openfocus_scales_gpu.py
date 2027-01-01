"""The sums of :class:`_openfocus_scales.ScaleMerge` on an OpenCL device.

The steps and borders are those of the OpenCV calls there. Floats may round differently in
their last digit, so a sum can differ by one unit, which is 1/256 of a 16-bit code. Sums are
whole numbers here as well, so the order of the photos does not change the result.
"""
from __future__ import annotations

from collections import deque
from dataclasses import replace
from threading import Lock

import cv2
import numpy as np

from core.frame_storage import async_upload_view
from fusion_methods._openfocus_gpu_base import GpuError, _release_buffers

_SHARE = 4                  # at most this part of the free device memory, which the merge needs as well
_AHEAD = 4                  # photos whose cells may wait for the device

_SOURCE = r'''
/* Index of a sample beyond the border, mirrored without repeating the border sample. */
inline int mirror(int i, int n) {
    if (n == 1) return 0;
    while (i < 0 || i >= n) i = i < 0 ? -i : 2 * n - 2 - i;
    return i;
}

__kernel void load(__global const ushort *cells, __global float *level) {
    size_t i = get_global_id(0);
    level[i] = convert_float(cells[i]);
}

/* Half the size, as cv2.pyrDown. */
__kernel void down(__global const float *from, __global float *to, int H, int W, int w, int C) {
    const float k[5] = {1.0f, 4.0f, 6.0f, 4.0f, 1.0f};
    int c = get_global_id(0), x = get_global_id(1), y = get_global_id(2), column[5];
    for (int i = 0; i < 5; ++i) column[i] = mirror(2 * x + i - 2, W) * C + c;
    float sum = 0.0f;
    for (int j = 0; j < 5; ++j) {
        size_t row = (size_t)mirror(2 * y + j - 2, H) * W * C;
        float line = 0.0f;
        for (int i = 0; i < 5; ++i) line += k[i] * from[row + column[i]];
        sum += k[j] * line;
    }
    to[((size_t)y * w + x) * C + c] = sum * (1.0f / 256.0f);
}

/* One sample of a picture enlarged to twice its size of h by w, as cv2.pyrUp. */
inline float enlarged(__global const float *from, int h, int w, int C, int y, int x, int c) {
    int ys[3] = {mirror(y / 2 - 1, h), y / 2, min(y / 2 + 1, h - 1)}, xs[3] = {mirror(x / 2 - 1, w), x / 2, min(x / 2 + 1, w - 1)};
    float3 across = (x & 1) ? (float3)(0.0f, 4.0f, 4.0f) : (float3)(1.0f, 6.0f, 1.0f);
    float3 along = (y & 1) ? (float3)(0.0f, 4.0f, 4.0f) : (float3)(1.0f, 6.0f, 1.0f), line;
    for (int j = 0; j < 3; ++j) {
        __global const float *row = from + (size_t)ys[j] * w * C + c;
        float sum = dot(across, (float3)(row[xs[0] * C], row[xs[1] * C], row[xs[2] * C]));
        if (j == 0) line.x = sum; else if (j == 1) line.y = sum; else line.z = sum;
    }
    return dot(along, line) * (1.0f / 64.0f);
}

__kernel void up(__global const float *from, __global float *to, int h, int w, int W) {
    int x = get_global_id(0), y = get_global_id(1);
    to[(size_t)y * W + x] = enlarged(from, h, w, 1, y, x, 0);
}

/* The darkest and brightest cells of the photos that take part. */
__kernel void limits(__global const ushort *cells, __global const float *reach, __global ushort *least, __global ushort *most,
                     int W, int C, int top, int left, int stride, float takes_part) {
    int c = get_global_id(0), x = get_global_id(1), y = get_global_id(2);
    size_t i = (size_t)y * W + x, o = ((size_t)(top + y) * stride + left + x) * C + c;
    if (!(reach[i] > takes_part)) return;
    ushort value = cells[i * C + c];
    least[o] = min(least[o], value);
    most[o] = max(most[o], value);
}

/* What one scale has beyond the next coarser one of h by w, times the photo's share. */
__kernel void gather(__global const float *level, __global const float *coarser, __global const float *share,
                     __global int *total, int W, int h, int w, int C, int top, int left, int stride, float unit) {
    int c = get_global_id(0), x = get_global_id(1), y = get_global_id(2);
    size_t i = (size_t)y * W + x;
    float value = level[i * C + c];
    if (h) value -= enlarged(coarser, h, w, C, y, x, c);
    total[((size_t)(top + y) * stride + left + x) * C + c] += convert_int_rte(value * (share[i] * unit));
}

/* cv2.GaussianBlur of 13 samples: across, from a part of a larger picture, then along. */
__kernel void blur_across(__global const float *from, __global float *to, int W, int C, int top, int left, int stride,
                          float scale, __constant float *k) {
    int c = get_global_id(0), x = get_global_id(1), y = get_global_id(2);
    __global const float *row = from + ((size_t)(top + y) * stride + left) * C + c;
    float sum = k[0] * (row[mirror(x - 6, W) * C] / scale);
    for (int i = -5; i <= 6; ++i) sum = fma(k[i + 6], row[mirror(x + i, W) * C] / scale, sum);
    to[((size_t)y * W + x) * C + c] = sum;
}

__kernel void blur_along(__global const float *from, __global float *to, int H, int W, int C, __constant float *k) {
    int c = get_global_id(0), x = get_global_id(1), y = get_global_id(2);
    __global const float *column = from + (size_t)x * C + c;
    size_t row = (size_t)W * C;
    float sum = k[6] * column[y * row];
    for (int i = 1; i <= 6; ++i) sum = fma(k[i + 6], column[mirror(y - i, H) * row] + column[mirror(y + i, H) * row], sum);
    to[((size_t)y * W + x) * C + c] = sum;
}

/* ScaleMerge._compare for all channels of a cell; near and outline are blurred already. */
__kernel void compare(__global const float *level, __global const float *share, __global const float *near, __global const float *outline,
                      __global int *direct, __global int *mean, __global int *square, __global int *edges,
                      __global short *gentlest, __global short *steepest, int H, int W, int C,
                      int inner_top, int inner_left, int box_stride, int top, int left, int stride, int cells,
                      float takes_part, float unit, float fine, float code, float slope_unit) {
    int x = get_global_id(0), y = get_global_id(1);
    size_t i = (size_t)y * W + x, s = (size_t)(inner_top + y) * box_stride + inner_left + x, o = (size_t)(top + y) * stride + left + x;
    __global const float *from = level + ((size_t)inner_top * box_stride + inner_left) * C;
    int ys[3] = {mirror(y - 1, H), y, mirror(y + 1, H)}, xs[3] = {mirror(x - 1, W), x, mirror(x + 1, W)};
    float strongest = 0.0f, wide = near[i];
    for (int c = 0; c < C; ++c) {
        float low = INFINITY, high = -INFINITY;
        for (int yy = max(y - 2, 0); yy <= min(y + 2, H - 1); ++yy)
            for (int xx = max(x - 2, 0); xx <= min(x + 2, W - 1); ++xx) {
                float v = outline[((size_t)yy * W + xx) * C + c];
                low = fmin(low, v);
                high = fmax(high, v);
            }
        strongest = fmax(strongest, high - low);
        float smooth = level[s * C + c], value = smooth / code;
        direct[o * C + c] += convert_int_rte(smooth * (share[s] * unit));
        mean[o * C + c] += convert_int_rte(smooth * (wide * unit));
        square[o * C + c] += convert_int_rte(value * value * (wide * fine));
        if (wide > takes_part) {
#define V(j, i) (from[((size_t)ys[j] * box_stride + xs[i]) * C + c] / code)
            float across = 3.0f * (V(0, 2) - V(0, 0)) + 10.0f * (V(1, 2) - V(1, 0)) + 3.0f * (V(2, 2) - V(2, 0));
            float along = 3.0f * (V(2, 0) - V(0, 0)) + 10.0f * (V(2, 1) - V(0, 1)) + 3.0f * (V(2, 2) - V(0, 2));
            short2 slopes = convert_short2_sat_rte((float2)(across, along) * slope_unit);
            size_t first = o * C + c, second = (size_t)cells * C + first;
            gentlest[first] = min(gentlest[first], slopes.x);
            gentlest[second] = min(gentlest[second], slopes.y);
            steepest[first] = max(steepest[first], slopes.x);
            steepest[second] = max(steepest[second], slopes.y);
        }
    }
    edges[o] += convert_int_rte(strongest * wide * fine);
}
'''


class BlendGpuError(GpuError):
    """The GPU cannot blend, or lost what it had summed up."""


class DeviceSums:
    """The sums of one merge. Several threads may call :meth:`add`; errors come out as ``BlendGpuError``."""

    def __init__(self, shapes, channels):
        try:
            import pyopencl as cl
        except ImportError as exc:
            raise BlendGpuError('pyopencl is not installed') from exc
        from fusion_methods._openfocus_gpu import _build_cached_program, _device, _get_shared_context
        self.shapes, self.channels, self.count = shapes, channels, int(np.prod(channels, dtype=int))
        self._cl, self._lock, self._held, self._waiting = cl, Lock(), {}, deque()
        try:
            if (device := _device(cl)) is None:
                raise BlendGpuError('no OpenCL GPU for blending')
            self._check_room(device)
            self._context = _get_shared_context(cl, device)
            program = _build_cached_program(cl, device, self._context, _SOURCE, options=[])
            self._kernels = {name: cl.Kernel(program, name)
                             for name in ('load', 'down', 'up', 'limits', 'gather', 'blur_across', 'blur_along', 'compare')}
            self._queue = cl.CommandQueue(self._context, device=device)
            from fusion_methods._openfocus_scales import _MEET
            self._weights = cl.Buffer(self._context, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR,
                                      hostbuf=cv2.getGaussianKernel(13, _MEET, cv2.CV_32F))
            for name, _shape, kind, first in self._grids():
                cl.enqueue_fill_buffer(self._queue, self._buffer(name, self._bytes(name)), np.array(first, kind), 0, self._bytes(name))
            # Room for a whole photo at once: to grow a buffer later, the device has to finish its work first.
            for scale, shape in enumerate(shapes):
                size = int(np.prod(shape, dtype=np.int64)) * 4
                for name, samples in ((f'share{scale}', 1), (f'level{scale}', self.count), (f'reach{scale}', int(scale + 1 < len(shapes)))):
                    if samples:
                        self._buffer(name, size * samples)
            size = int(np.prod(shapes[0], dtype=np.int64)) * 4
            for name, samples in (('half', self.count), ('near', 1), ('outline', self.count)):
                self._buffer(name, size * samples)
            self._buffer('cells', size // 2 * self.count)
        except BaseException as exc:
            self.close()
            if isinstance(exc, BlendGpuError) or not isinstance(exc, Exception):
                raise
            raise BlendGpuError(f'blending: {exc}') from exc

    def _grids(self):
        """Name, shape, type and first value of everything collected."""
        whole = (*self.shapes[0], *self.channels)
        return [('least', whole, np.uint16, 65535), ('most', whole, np.uint16, 0), ('direct', whole, np.int32, 0),
                ('mean', whole, np.int32, 0), ('square', whole, np.int32, 0), ('edges', self.shapes[0], np.int32, 0),
                ('gentlest', (2, *whole), np.int16, 32767), ('steepest', (2, *whole), np.int16, -32768),
                *((f'sum{scale}', (*shape, *self.channels), np.int32, 0) for scale, shape in enumerate(self.shapes))]

    def _bytes(self, name):
        return next(int(np.prod(shape, dtype=np.int64)) * np.dtype(kind).itemsize for known, shape, kind, _ in self._grids() if known == name)

    def _check_room(self, device):
        from core import resource_policy as policy
        from fusion_methods._openfocus_gpu import _free_vram
        cells = self.shapes[0][0] * self.shapes[0][1]
        # The sums, and what one photo needs: its cells, shares, levels and blurred copies.
        need = sum(self._bytes(name) for name, *_ in self._grids()) + cells * (16 * self.count + 16)
        if device.host_unified_memory:
            free = budget = policy.ram_ceiling(policy.probe_memory())
        elif (memory := _free_vram(device)) is None:
            free = budget = 0
        else:
            free = memory[0]
            budget = policy.vram_budget(replace(policy.probe_resources(), free_vram=free, total_vram=memory[1]))
        if need > budget or need * _SHARE > free or cells * 4 * self.count > int(device.max_mem_alloc_size):
            raise BlendGpuError(f'blending needs {need >> 20} MiB of device memory')

    def _buffer(self, name, size):
        held = self._held.get(name)
        if held is None or held.size < size:
            if held is not None:
                _release_buffers(self._held.pop(name))
            held = self._held[name] = self._cl.Buffer(self._context, self._cl.mem_flags.READ_WRITE, max(int(size), 4))
        return held

    def _run(self, name, area, *arguments):
        self._kernels[name](self._queue, area, None, *(np.int32(value) if type(value) is int else value for value in arguments))

    def add(self, cells, share, box, inner):
        """Add the 16-bit ``cells`` of one photo at ``box``; ``inner`` is the part of it to compare."""
        cells, share = np.ascontiguousarray(cells), np.ascontiguousarray(share)
        with self._lock:
            if self._held is None:
                raise BlendGpuError('blending was stopped')
            try:
                while len(self._waiting) >= _AHEAD:
                    for event in self._waiting.popleft():
                        event.wait()
                self._add(cells, share, box, inner)
                self._queue.flush()
            except self._cl.Error as exc:
                raise BlendGpuError(f'blending: {exc}') from exc

    def _add(self, cells, share, box, inner):
        from fusion_methods._openfocus_scales import _FINE, _LEVEL, _SLOPE, _TAKES_PART, _UNIT
        cl, count, run = self._cl, self.count, self._run
        f32 = np.float32
        sizes = [share.shape]
        for _ in self.shapes[1:]:
            sizes.append(tuple((side + 1) // 2 for side in sizes[-1]))
        area = [height * width * 4 for height, width in sizes]
        shares = [self._buffer(f'share{scale}', size) for scale, size in enumerate(area)]
        levels = [self._buffer(f'level{scale}', size * count) for scale, size in enumerate(area)]
        given = self._buffer('cells', cells.nbytes)
        self._waiting.append([cl.enqueue_copy(self._queue, target, async_upload_view(source), is_blocking=False)
                              for target, source in ((given, cells), (shares[0], share))])
        run('load', (cells.size,), given, levels[0])
        for scale, ((height, width), (low, narrow)) in enumerate(zip(sizes, sizes[1:])):
            run('down', (1, narrow, low), shares[scale], shares[scale + 1], height, width, narrow, 1)
            run('down', (count, narrow, low), levels[scale], levels[scale + 1], height, width, narrow, count)
        reach = shares[-1]
        for scale in range(len(sizes) - 2, -1, -1):
            larger = self._buffer(f'reach{scale}', area[scale])
            run('up', sizes[scale][::-1], reach, larger, *sizes[scale + 1], sizes[scale][1])
            reach = larger
        top, left = (side.start for side in box)
        height, width = sizes[0]
        run('limits', (count, width, height), given, reach, self._held['least'], self._held['most'], width, count,
            top, left, self.shapes[0][1], f32(_TAKES_PART))
        for scale, size in enumerate(sizes):
            coarser, small = (levels[scale + 1], sizes[scale + 1]) if scale + 1 < len(sizes) else (levels[scale], (0, 0))
            run('gather', (count, *size[::-1]), levels[scale], coarser, shares[scale], self._held[f'sum{scale}'], size[1], *small,
                count, top >> scale, left >> scale, self.shapes[scale][1], f32(_UNIT))

        first, second = (part.start - side.start for part, side in zip(inner, box))
        rows, columns = (part.stop - part.start for part in inner)
        room = rows * columns * 4
        half, near, outline = (self._buffer(name, room * size) for name, size in (('half', count), ('near', 1), ('outline', count)))
        for source, target, channels, scale in ((shares[0], near, 1, 1), (levels[0], outline, count, _LEVEL)):
            run('blur_across', (channels, columns, rows), source, half, columns, channels, first, second, width, f32(scale), self._weights)
            run('blur_along', (channels, columns, rows), half, target, rows, columns, channels, self._weights)
        run('compare', (columns, rows), levels[0], shares[0], near, outline,
            *(self._held[name] for name in ('direct', 'mean', 'square', 'edges', 'gentlest', 'steepest')), rows, columns, count,
            first, second, width, inner[0].start, inner[1].start, self.shapes[0][1], self.shapes[0][0] * self.shapes[0][1],
            f32(_TAKES_PART), f32(_UNIT), f32(_FINE), f32(_LEVEL), f32(_SLOPE / 32))

    def collect(self, new=np.empty):
        """Everything summed up so far, by name, in arrays from ``new``, and give the device memory back."""
        with self._lock:
            if self._held is None:
                raise BlendGpuError('blending was stopped')
            try:
                found = {name: new(shape, kind) for name, shape, kind, _ in self._grids()}
                for name, grid in found.items():
                    self._cl.enqueue_copy(self._queue, grid, self._held[name], is_blocking=False)
                self._queue.finish()
            except self._cl.Error as exc:
                raise BlendGpuError(f'blending: {exc}') from exc
        self.close()
        return found

    def close(self):
        with self._lock:
            held, self._held = self._held, None
            if held is None:
                return
            try:
                if (queue := getattr(self, '_queue', None)) is not None:
                    queue.finish()          # nothing may still read a photo's cells
            except self._cl.Error:
                pass                        # the device is gone, and what it held with it
            self._waiting.clear()
            _release_buffers(held)
