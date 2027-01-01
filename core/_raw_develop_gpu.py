"""Develop Bayer RAW photos on the GPU: LibRaw's AHD demosaic, color conversion and tone curve.

The steps are those of ``cpp/bayer_ahd.cpp``, in a few passes over bands of the picture. A
device may round ties between the two directions of AHD differently from the installed LibRaw,
so a few pixels can differ by a trace; ``core/raw_gpu_develop.py`` decides whether it is used.
"""
from __future__ import annotations

from dataclasses import dataclass
from threading import Lock

import numpy as np

from core._perspective_gpu import ready_array
from core.frame_storage import async_upload_view
from fusion_methods._openfocus_gpu_base import GpuError, _release_buffers

_HALO = 5                   # rows around a band that its pixels depend on
_BAND_ROWS = 512
_BAND_BYTES = 34             # device bytes per pixel of a band
_SHARE = 4                  # at most this part of the free device memory, which the fusion needs as well
_LANES = 2                  # photos in work at the same time, so that one computes while another is copied

_XYZ_FROM_RGB = np.array([[0.4124564, 0.3575761, 0.1804375],
                          [0.2126729, 0.7151522, 0.0721750],
                          [0.0193339, 0.1191920, 0.9503041]])
_D65_WHITE = np.array([0.95047, 1.0, 1.08883], np.float32)

_SOURCE = r'''
#define AT(y, x) ((size_t)(y) * W + (x))
/* Rows of the band whose surroundings are not all there, where a pass has nothing to do. */
#define OUTSIDE(n) (row < (n) || row >= (int)get_global_size(1) - (n))
#define COLOR(y, x) ((colors >> (2 * ((((y) & 1) << 1) | ((x) & 1)))) & 3)

/* Buffers hold the rows top - 5 .. of the picture; y counts rows of the picture. */

__kernel void mosaic(__global const ushort *raw, __global ushort *m, int W, int stride,
                     uint4 black, float4 scale, int first) {
    int x = get_global_id(0), row = get_global_id(1), site = (((first + row) & 1) << 1) | (x & 1);
    uint b = ((uint *)&black)[site];
    float s = ((float *)&scale)[site];
    uint v = raw[(size_t)row * stride + x];
    v = v > b ? v - b : 0;
    if (s != 0.0f) {
        float f = (float)v * s;
        v = f < 65535.0f ? (uint)(int)f : 65535u;
    }
    m[AT(row, x)] = (ushort)v;
}

inline int between(int v, int a, int b) { return clamp(v, min(a, b), max(a, b)); }

__kernel void green(__global const ushort *m, __global ushort *g, int W, int H, uint colors, int first) {
    int x = get_global_id(0), row = get_global_id(1), y = first + row;
    if (OUTSIDE(2) || y < 2 || y >= H - 2 || x < 2 || x > W - 3) return;
    size_t i = AT(row, x);
    int c = m[i];
    if (COLOR(y, x) == 1) { vstore2((ushort2)(c, c), i, g); return; }
    int l = m[i - 1], r = m[i + 1], u = m[i - W], d = m[i + W];
    int h = ((l + c + r) * 2 - m[i - 2] - m[i + 2]) >> 2;
    int v = ((u + c + d) * 2 - m[i - 2 * W] - m[i + 2 * W]) >> 2;
    vstore2((ushort2)(between(h, l, r), between(v, u, d)), i, g);
}

inline short4 lab(int4 rgb, float4 x_cam, float4 y_cam, float4 z_cam, __global const float *root) {
    float4 c = convert_float4(rgb);
    float fx = root[clamp((int)(0.5f + x_cam.x * c.x + x_cam.y * c.y + x_cam.z * c.z), 0, 65535)];
    float fy = root[clamp((int)(0.5f + y_cam.x * c.x + y_cam.y * c.y + y_cam.z * c.z), 0, 65535)];
    float fz = root[clamp((int)(0.5f + z_cam.x * c.x + z_cam.y * c.y + z_cam.z * c.z), 0, 65535)];
    return convert_short4((int4)((int)(64.0f * (116.0f * fy - 16.0f)), (int)(32000.0f * (fx - fy)),
                                 (int)(12800.0f * (fy - fz)), 0));
}

/* Red and blue for both directions, and the two pictures in Lab. */
__kernel void color(__global const ushort *m, __global const ushort2 *g, __global ushort2 *rb, __global short4 *labs,
                    int W, int H, uint colors, int first, float4 x_cam, float4 y_cam, float4 z_cam,
                    __global const float *root) {
    int x = get_global_id(0), row = get_global_id(1), y = first + row;
    if (OUTSIDE(3) || y < 3 || y >= H - 3 || x < 3 || x > W - 4) return;
    size_t i = AT(row, x);
    int c = m[i], f = COLOR(y, x);
    int2 here = convert_int2(g[i]), red, blue;
    if (f == 1) {
        int2 along = c + (((int)m[i - 1] + m[i + 1] - convert_int2(g[i - 1]) - convert_int2(g[i + 1])) >> 1);
        int2 across = c + (((int)m[i - W] + m[i + W] - convert_int2(g[i - W]) - convert_int2(g[i + W])) >> 1);
        along = clamp(along, 0, 65535); across = clamp(across, 0, 65535);
        int down = COLOR(y + 1, x);
        red = down == 0 ? across : along;
        blue = down == 0 ? along : across;
    } else {
        int2 other = here + (((int)m[i - W - 1] + m[i - W + 1] + m[i + W - 1] + m[i + W + 1]
                              - convert_int2(g[i - W - 1]) - convert_int2(g[i - W + 1])
                              - convert_int2(g[i + W - 1]) - convert_int2(g[i + W + 1]) + 1) >> 2);
        other = clamp(other, 0, 65535);
        red = f == 0 ? (int2)(c) : other;
        blue = f == 0 ? other : (int2)(c);
    }
    rb[2 * i] = (ushort2)(red.x, blue.x);
    rb[2 * i + 1] = (ushort2)(red.y, blue.y);
    labs[2 * i] = lab((int4)(red.x, here.x, blue.x, 0), x_cam, y_cam, z_cam, root);
    labs[2 * i + 1] = lab((int4)(red.y, here.y, blue.y, 0), x_cam, y_cam, z_cam, root);
}

/* How many neighbors look like the pixel, for each direction. */
__kernel void homogeneity(__global const short4 *labs, __global uchar2 *homo, int W, int H, int first) {
    int x = get_global_id(0), row = get_global_id(1), y = first + row;
    size_t i = AT(row, x);
    if (OUTSIDE(4) || y < 4 || y >= H - 4 || x < 4 || x > W - 5) { homo[i] = (uchar2)(0); return; }
    uint4 l[2], ab[2];
    for (int d = 0; d < 2; ++d) {
        int4 c = convert_int4(labs[2 * i + d]);
        int4 n0 = c - convert_int4(labs[2 * (i - 1) + d]), n1 = c - convert_int4(labs[2 * (i + 1) + d]);
        int4 n2 = c - convert_int4(labs[2 * (i - W) + d]), n3 = c - convert_int4(labs[2 * (i + W) + d]);
        l[d] = abs((int4)(n0.x, n1.x, n2.x, n3.x));
        uint4 a = as_uint4((int4)(n0.y, n1.y, n2.y, n3.y)), b = as_uint4((int4)(n0.z, n1.z, n2.z, n3.z));
        ab[d] = a * a + b * b;
    }
    uint leps = min(max(l[0].x, l[0].y), max(l[1].z, l[1].w));
    uint abeps = min(max(ab[0].x, ab[0].y), max(ab[1].z, ab[1].w));
    int4 h = -((l[0] <= leps) & (ab[0] <= abeps)), v = -((l[1] <= leps) & (ab[1] <= abeps));
    homo[i] = (uchar2)(h.x + h.y + h.z + h.w, v.x + v.y + v.z + v.w);
}

/* The better direction, then color matrix, curve and orientation; writes BGR. */
__kernel void combine(__global const ushort *m, __global const ushort2 *g, __global const ushort2 *rb,
                      __global const uchar2 *homo, __global ushort *out, int W, int H, uint colors, int first,
                      int flip, int convert, float4 to_red, float4 to_green, float4 to_blue,
                      __global const ushort *curve) {
    int x = get_global_id(0), row = get_global_id(1), y = first + row;
    size_t i = AT(row, x);
    int4 rgb = (int4)(0);
    if (y < 5 || y >= H - 5 || x < 5 || x >= W - 5) {
        uint sum[3] = {0, 0, 0}, count[3] = {0, 0, 0};
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) {
                int yy = y + dy, xx = x + dx;
                if (yy < 0 || yy >= H || xx < 0 || xx >= W) continue;
                int c = COLOR(yy, xx);
                sum[c] += m[AT(row + dy, xx)];
                ++count[c];
            }
        int f = COLOR(y, x), own = m[i];
        rgb.x = f == 0 ? own : count[0] ? (int)(sum[0] / count[0]) : 0;
        rgb.y = f == 1 ? own : count[1] ? (int)(sum[1] / count[1]) : 0;
        rgb.z = f == 2 ? own : count[2] ? (int)(sum[2] / count[2]) : 0;
    } else {
        int2 score = (int2)(0);
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx)
                score += convert_int2(homo[i + dy * W + dx]);
        int2 h = convert_int2(rb[2 * i]), v = convert_int2(rb[2 * i + 1]), e = convert_int2(g[i]);
        if (score.x > score.y) rgb.xyz = (int3)(h.x, e.x, h.y);
        else if (score.y > score.x) rgb.xyz = (int3)(v.x, e.y, v.y);
        else rgb.xyz = (int3)((h.x + v.x) >> 1, (e.x + e.y) >> 1, (h.y + v.y) >> 1);
    }
    if (convert) {
        float4 c = convert_float4(rgb);
        rgb.x = clamp((int)(to_red.x * c.x + to_red.y * c.y + to_red.z * c.z), 0, 65535);
        rgb.y = clamp((int)(to_green.x * c.x + to_green.y * c.y + to_green.z * c.z), 0, 65535);
        rgb.z = clamp((int)(to_blue.x * c.x + to_blue.y * c.y + to_blue.z * c.z), 0, 65535);
    }
    int oy = (flip & 2) ? H - 1 - y : y, ox = (flip & 1) ? W - 1 - x : x;
    size_t o = (flip & 4) ? (size_t)ox * H + oy : (size_t)oy * W + ox;
    vstore3((ushort3)(curve[131072 + rgb.z], curve[65536 + rgb.y], curve[rgb.x]), o, out);
}
'''


@dataclass(frozen=True)
class Recipe:
    """How to develop one mosaic. Two by two arrays go with the sites of the Bayer pattern."""

    color: np.ndarray                   # 0 red, 1 green, 2 blue
    black: np.ndarray
    scale: np.ndarray | None            # factors that stretch the mosaic to 16 bits
    camera: np.ndarray                  # linear sRGB from camera colors, 3 by 3
    curve: np.ndarray                   # 3 by 65536 codes, red first
    convert: np.ndarray | None = None   # output colors from camera colors, 3 by 3
    flip: int = 0                       # LibRaw's orientation


class _Lane:
    """Queue and buffers for one photo at a time."""

    def __init__(self, cl, context, device, program):
        self.cl, self.context, self.lock = cl, context, Lock()
        self.queue = cl.CommandQueue(context, device=device)
        self.kernels = {name: cl.Kernel(program, name) for name in ('mosaic', 'green', 'color', 'homogeneity', 'combine')}
        self.buffers, self.curve = {}, (None, None)

    def buffer(self, name, size):
        held = self.buffers.get(name)
        if held is None or held.size < size:
            if held is not None:
                held.release()
            self.buffers.pop(name, None)
            held = self.buffers[name] = self.cl.Buffer(self.context, self.cl.mem_flags.READ_WRITE, size)
        return held

    def curve_for(self, table):
        if self.curve[0] is None or not np.array_equal(self.curve[0], table):
            flags = self.cl.mem_flags
            self.curve = table, self.cl.Buffer(self.context, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=table)
        return self.curve[1]


class RawGpu:
    """The programs and buffers of one device. Several threads may call ``develop``."""

    def __init__(self, root_table):
        import pyopencl as cl
        from fusion_methods._openfocus_gpu import _build_cached_program, _device, _get_shared_context
        device = _device(cl)
        if device is None or not device.endian_little:
            raise GpuError('no OpenCL GPU for RAW photos')
        self.cl, self.device, self.context = cl, device, _get_shared_context(cl, device)
        program = _build_cached_program(cl, device, self.context, _SOURCE, options=[])
        flags = cl.mem_flags
        self.root = cl.Buffer(self.context, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(root_table, np.float32))
        self.lanes = [_Lane(cl, self.context, device, program) for _ in range(_LANES)]
        self._next, self._lock, self._fits = 0, Lock(), {}

    def release(self):
        for lane in self.lanes:
            with lane.lock:
                held = list(lane.buffers.values())
                lane.buffers.clear()
                _release_buffers(held)
        self._fits = {}

    def fits(self, mosaic):
        """Whether the device has room to spare for photos like ``mosaic``; decided once until ``release``."""
        from core import resource_policy as policy
        from fusion_methods._openfocus_gpu import _free_vram
        with self._lock:
            if (known := self._fits.get(mosaic.shape)) is not None:
                return known
            height, width = mosaic.shape
            result = height * width * 6
            need = _LANES * (result + (min(height, _BAND_ROWS) + 2 * _HALO) * width * _BAND_BYTES)
            if self.device.host_unified_memory:
                free = policy.ram_ceiling(policy.probe_memory())
            else:
                memory = _free_vram(self.device)
                free = memory[0] if memory is not None else 0
            self._fits[mosaic.shape] = found = need * _SHARE <= free and result <= int(self.device.max_mem_alloc_size)
            return found

    def _lane(self):
        with self._lock:
            self._next += 1
            order = [self.lanes[(self._next + step) % len(self.lanes)] for step in range(len(self.lanes))]
        for lane in order:
            if lane.lock.acquire(blocking=False):
                return lane
        order[0].lock.acquire()
        return order[0]

    def develop(self, mosaic, recipe, cancel=lambda: None):
        """The BGR picture of ``mosaic`` as 16-bit codes."""
        height, width = mosaic.shape
        shape = (width, height, 3) if recipe.flip & 4 else (height, width, 3)
        out = ready_array(shape, np.uint16)
        cl, lane = self.cl, self._lane()
        try:
            try:
                self._run(cl, lane, mosaic, recipe, out, cancel)
            except cl.Error as exc:
                raise GpuError(f'RAW develop: {exc}') from exc
        finally:
            lane.lock.release()
        return out

    def _run(self, cl, lane, mosaic, recipe, out, cancel):
        queue, kernels = lane.queue, lane.kernels
        height, width = mosaic.shape
        stride = mosaic.strides[0] // 2
        sites = recipe.color.reshape(-1)
        colors = np.uint32(sum(int(value) << (2 * site) for site, value in enumerate(sites)))
        black = np.array(recipe.black.reshape(-1), np.uint32)
        scale = np.zeros(4, np.float32) if recipe.scale is None else np.array(recipe.scale.reshape(-1), np.float32)
        camera = (_XYZ_FROM_RGB @ np.asarray(recipe.camera, np.float64) / _D65_WHITE[:, None].astype(np.float64)).astype(np.float32)
        rows4 = lambda matrix: [np.append(row, np.float32(0)).astype(np.float32) for row in np.asarray(matrix, np.float32)]  # noqa: E731
        curve = lane.curve_for(recipe.curve)
        band = min(height, _BAND_ROWS)
        most = (band + 2 * _HALO) * width
        d_raw, d_m = lane.buffer('raw', (band + 2 * _HALO) * stride * 2), lane.buffer('mosaic', most * 2)
        d_green, d_rb, d_lab, d_homo = (lane.buffer(name, most * size) for name, size in (('green', 4), ('rb', 8), ('lab', 16), ('homo', 2)))
        d_out = lane.buffer('out', height * width * 6)      # read back at once, which is much faster than in bands
        try:
            for top in range(0, height, band):
                cancel()
                stop = min(height, top + band)
                first, last = max(0, top - _HALO), min(height, stop + _HALO)
                area = (width, last - first)
                source = mosaic[first:last]
                if source.flags.c_contiguous:
                    cl.enqueue_copy(queue, d_raw, async_upload_view(source), is_blocking=False)
                else:
                    cl.enqueue_copy(queue, d_raw, np.ascontiguousarray(source), is_blocking=True)
                    stride = width
                size = lambda value: np.int32(value)  # noqa: E731
                kernels['mosaic'](queue, area, None, d_raw, d_m, size(width), size(stride), black, scale, size(first))
                kernels['green'](queue, area, None, d_m, d_green, size(width), size(height), colors, size(first))
                kernels['color'](queue, area, None, d_m, d_green, d_rb, d_lab, size(width), size(height), colors,
                                 size(first), *rows4(camera), self.root)
                kernels['homogeneity'](queue, area, None, d_lab, d_homo, size(width), size(height), size(first))
                kernels['combine'](queue, (width, stop - top), None, d_m, d_green, d_rb, d_homo, d_out,
                                   size(width), size(height), colors, size(first), size(recipe.flip),
                                   size(recipe.convert is not None),
                                   *rows4(np.eye(3) if recipe.convert is None else recipe.convert), curve,
                                   global_offset=(0, top - first))
                queue.flush()
            cl.enqueue_copy(queue, out, d_out, is_blocking=False)
        finally:
            queue.finish()      # nothing may still read the mosaic or write the result
