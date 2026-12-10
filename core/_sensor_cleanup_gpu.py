"""OpenCL seed scan for sensor-defect detection.

``k_sensor_scan_seed`` reproduces the exact per-pixel vote of the C++ reference
(:func:`cpp/sensor_cleanup.cpp::scan_tile_typed`) over the whole image:

* a 22x22 ``__local`` tile per 16x16 workgroup (covers the 3x3 neighbourhood and
  the 7x7 median window, so every pixel is read from global memory once),
* 3x3 min/max for the hot/cold neighbour test,
* for the 7x7 median vote it does not materialize the median: ``median <= c-32``
  is equivalent to "at least 25 of the 49 window values are ``<= c-32``" (and
  symmetrically for cold), so two 49-value counts give the identical bit,
* only non-zero votes are compacted with ``atomic_inc`` into sparse coordinate
  arrays handed to the union-find in :func:`cpp/sensor_cleanup.cpp`.

Every entry point raises :class:`GpuError` when the device cannot run the scan;
callers fall back to the CPU path.
"""
from __future__ import annotations

from threading import Lock

import numpy as np

from fusion_methods._openfocus_gpu_base import GpuError
from utils.logging_setup import get_logger

_LOG = get_logger(__name__)

_cap_lock = Lock()
_PROGRAM_CACHE = None
_WG = 16

_SOURCE = r'''
#define TILE 28
#define WG 16

inline int _clampi(const int v, const int lo, const int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

inline uint _fetch(const __global uchar* raw, const int idx, const int is_u16) {
    if (is_u16) return (uint)((__global const ushort*)raw)[idx];
    return (uint)raw[idx];
}

__kernel void k_sensor_scan_seed(
    __global const uchar* raw, __global int* counter,
    __global long* out_sites, __global uchar* out_flags,
    const int height, const int width, const int pc, const int is_u16,
    const int channels, const int color_channels, const int use_median7,
    const int capacity)
{
    __local uint tile[TILE * TILE * 3];
    const int lx = get_local_id(0), ly = get_local_id(1);
    const int bx = get_group_id(0) * WG, by = get_group_id(1) * WG;
    const int tx0 = bx - 6, ty0 = by - 6;
    for (int i = ly * WG + lx; i < TILE * TILE; i += WG * WG) {
        const int ry = i / TILE, rx = i - ry * TILE;
        const int sy = _clampi(ty0 + ry, 0, height - 1);
        const int sx = _clampi(tx0 + rx, 0, width - 1);
        const int base = (sy * width + sx) * pc;
        for (int ch = 0; ch < channels; ++ch)
            tile[i * 3 + ch] = _fetch(raw, base + ch, is_u16);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int y = by + ly, x = bx + lx;
    if (y >= height || x >= width) return;
    const int nb_dy[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
    const int nb_dx[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
    const int center_base = (y * width + x) * pc;
    const int threshold = is_u16 ? 32 * 257 : 32;
    uint bits = 0;
    for (int ch = 0; ch < channels; ++ch) {
        const uint center_full = _fetch(raw, center_base + ch, is_u16);
        bool hot = false, cold = false;
        if (use_median7) {
            const int cr = _clampi(y, 3, height - 4);
            const int cc = _clampi(x, 3, width - 4);
            const int wy = cr - 3 - ty0, wx = cc - 3 - tx0;
            const int center_hb = is_u16 ? (int)(center_full >> 8) : (int)center_full;
            const int hot_thr = center_hb - 32, cold_thr = center_hb + 32;
            int hot_cnt = 0, cold_cnt = 0;
            for (int dy = 0; dy < 7; ++dy) {
                const int row = (wy + dy) * TILE + wx;
                for (int dx = 0; dx < 7; ++dx) {
                    uint v = tile[(row + dx) * 3 + ch];
                    if (is_u16) v >>= 8;
                    hot_cnt += (int)v <= hot_thr;
                    cold_cnt += (int)v >= cold_thr;
                }
            }
            hot = hot_cnt >= 25;
            cold = cold_cnt >= 25;
            if (is_u16) {
                uint max_nbr = 0, min_nbr = 65535;
                for (int k = 0; k < 8; ++k) {
                    const int ny = y + nb_dy[k], nx = x + nb_dx[k];
                    if (ny < 0 || ny >= height || nx < 0 || nx >= width) continue;
                    const uint v = tile[((ny - ty0) * TILE + (nx - tx0)) * 3 + ch];
                    max_nbr = max(max_nbr, v);
                    min_nbr = min(min_nbr, v);
                }
                hot = hot || ((int)center_full - (int)max_nbr) >= 32 * 257;
                cold = cold || ((int)min_nbr - (int)center_full) >= 32 * 257;
            }
        } else {
            uint max_nbr = 0, min_nbr = is_u16 ? 65535 : 255;
            for (int k = 0; k < 8; ++k) {
                const int ny = y + nb_dy[k], nx = x + nb_dx[k];
                if (ny < 0 || ny >= height || nx < 0 || nx >= width) continue;
                const uint v = tile[((ny - ty0) * TILE + (nx - tx0)) * 3 + ch];
                max_nbr = max(max_nbr, v);
                min_nbr = min(min_nbr, v);
            }
            hot = ((int)center_full - (int)max_nbr) >= threshold;
            cold = ((int)min_nbr - (int)center_full) >= threshold;
        }
        if (hot) bits |= 1u << (2 * ch);
        if (cold) bits |= 1u << (2 * ch + 1);
    }
    uchar flags = (uchar)bits;
    if (channels == 1 && color_channels == 3) flags = (uchar)(flags * 0x15);
    if (flags) {
        const int pos = atomic_inc(counter);
        if (pos < capacity) {
            out_sites[pos] = (long)y * (long)width + (long)x;
            out_flags[pos] = flags;
        }
    }
}
'''


def _opencl_device():
    import pyopencl as cl
    from fusion_methods._openfocus_gpu import _device

    device = _device(cl)
    if device is None:
        raise GpuError('No available OpenCL GPU')
    return cl, device


def _get_or_build_program(cl, device):
    global _PROGRAM_CACHE
    from fusion_methods._openfocus_gpu import (
        _build_cached_program, _device_cache_key, _get_shared_context,
    )
    key = _device_cache_key(device)
    with _cap_lock:
        context = _get_shared_context(cl, device)
        if _PROGRAM_CACHE is not None and _PROGRAM_CACHE[0] == key and _PROGRAM_CACHE[1] is context:
            program = _PROGRAM_CACHE[2]
        else:
            program = _build_cached_program(cl, device, context, _SOURCE)
            _PROGRAM_CACHE = (key, context, program)
    queue = cl.CommandQueue(context, device=device)
    return queue, context, cl.Kernel(program, 'k_sensor_scan_seed')


def gpu_available() -> bool:
    try:
        _opencl_device()
        return True
    except Exception:
        _LOG.debug('OpenCL sensor scan device query failed', exc_info=True)
        return False


def scan_seed_candidates(image, channels, color_channels, use_median7, limit):
    """Return ``(sites, flags)`` for every non-zero seed vote in ``image``.

    ``None`` is returned when the vote count exceeds ``limit`` (the reference
    then falls back to its dense path).  Raises :class:`GpuError` when the
    device cannot run the scan.
    """
    img = np.asarray(image)
    if img.ndim == 2:
        img = img[..., None]
    if img.ndim != 3 or img.dtype not in (np.uint8, np.uint16):
        raise GpuError('sensor scan needs an HxWxC 8/16-bit image')
    if not img.flags.c_contiguous:
        img = np.ascontiguousarray(img)
    height, width, pc = img.shape
    is_u16 = img.dtype == np.uint16
    capacity = int(limit) + 1

    cl, device = _opencl_device()
    queue, context, kernel = _get_or_build_program(cl, device)
    raw_buf = cl.Buffer(context, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=img)
    counter_buf = cl.Buffer(context, cl.mem_flags.READ_WRITE | cl.mem_flags.COPY_HOST_PTR,
                            hostbuf=np.zeros(1, np.int32))
    sites_buf = cl.Buffer(context, cl.mem_flags.WRITE_ONLY, capacity * 8)
    flags_buf = cl.Buffer(context, cl.mem_flags.WRITE_ONLY, capacity)
    try:
        gx = ((width + _WG - 1) // _WG) * _WG
        gy = ((height + _WG - 1) // _WG) * _WG
        kernel(
            queue, (gx, gy), (_WG, _WG), raw_buf, counter_buf, sites_buf, flags_buf,
            np.int32(height), np.int32(width), np.int32(pc), np.int32(1 if is_u16 else 0),
            np.int32(channels), np.int32(color_channels), np.int32(1 if use_median7 else 0),
            np.int32(capacity))
        count = np.empty(1, np.int32)
        cl.enqueue_copy(queue, count, counter_buf, is_blocking=True)
        found = int(count[0])
        if found > limit:
            return None
        sites = np.empty(found, np.intp)
        flags = np.empty(found, np.uint8)
        if found:
            cl.enqueue_copy(queue, sites, sites_buf, is_blocking=True)
            cl.enqueue_copy(queue, flags, flags_buf, is_blocking=True)
    finally:
        for buf in (raw_buf, counter_buf, sites_buf, flags_buf):
            buf.release()
    order = np.argsort(sites)
    return sites[order], flags[order]
