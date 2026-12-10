"""Shared OpenCL infrastructure, caching, upload streaming, and C preludes for OpenFocus GPU modules."""
from __future__ import annotations

import atexit
from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait
import contextvars
from dataclasses import replace
import hashlib
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile
from threading import Event, Lock

import cv2
import numpy as np

from core.frame_storage import async_upload_view
from fusion_methods._cpu_common import gf_bounds, reflect_span
from fusion_methods.dct import _ensure_color_image
from fusion_methods.openfocus_ab import _check_cancel
from utils.logging_setup import get_logger

_LOG = get_logger(__name__)
_device_lock, _context_lock, _cache_lock = Lock(), Lock(), Lock()
_transfer_queue_lock, _nvml_lock = Lock(), Lock()
_SHARED_CONTEXT = _TRANSFER_QUEUE_CACHE = _nvml_state = None
_nvml_atexit_registered = False
_pool_atexit_registered = False
_READBACK_BUFFER_BYTES = 8 * 1024 * 1024
_WORKSPACE_RESERVE_BYTES = 16 * 1024 * 1024
# Process-wide device buffer cache: bounded by the smaller of a flat cap and a
# quarter of the free VRAM reading, keyed by rounded size and memory flags.
_POOL_MAX_BYTES = 1024 * 1024 * 1024
_POOL_VRAM_FRACTION = 0.25
_POOL_BUCKET_BYTES = 1024 * 1024
_POOL_RING_SLOTS = 3
_FAST_PRECISION = 'fast'
_FAST_BUILD_OPTIONS = ('-cl-mad-enable', '-cl-no-signed-zeros', '-cl-fast-relaxed-math')

_PREVIEW_KERNEL = r'''
__kernel void sample_focus_plane(__global const {type}* plane, __global {type}* sample,
                                 const int height, const int width,
                                 const int rows, const int cols)
{{
    int col = get_global_id(0), row = get_global_id(1);
    size_t y = ((2 * row + 1) * (size_t)height) / (2 * rows);
    size_t x = ((2 * col + 1) * (size_t)width) / (2 * cols);
    sample[row * cols + col] = plane[y * width + x];
}}
'''

_CL_REFLECT_PRELUDE = r'''
#pragma OPENCL FP_CONTRACT OFF

static inline int reflect_idx(int i, int n) {
    if (n <= 1) return 0;
    while (i < 0 || i >= n) {
        if (i < 0) i = -i - 1;
        if (i >= n) i = 2 * n - 1 - i;
    }
    return i;
}

static inline int reflect101_idx(int i, int n) {
    if (n <= 1) return 0;
    while (i < 0 || i >= n) {
        if (i < 0) i = -i;
        if (i >= n) i = 2 * (n - 1) - i;
    }
    return i;
}
'''

_CL_PIXEL_LOAD_PRELUDE = _CL_REFLECT_PRELUDE + r'''
#define CL_LOAD_RGB_F32(src, p, C, bgr_rev, CONV_EXPR, c0, c1, c2) \
    do { \
        if ((C) == 1) { \
            float _v = (CONV_EXPR((src)[p])); \
            (c0) = (c1) = (c2) = _v; \
        } else { \
            size_t _b = (size_t)(p) * (C); \
            (c0) = (CONV_EXPR((src)[_b + ((bgr_rev) ? 2 : 0)])); \
            (c1) = (CONV_EXPR((src)[_b + 1])); \
            (c2) = (CONV_EXPR((src)[_b + ((bgr_rev) ? 0 : 2)])); \
        } \
    } while (0)

#define CL_CONV_U8_01(x) ((float)(x) / 255.0f)
#define CL_CONV_U16_01(x) (((float)(x) * (255.0f / 65535.0f)) / 255.0f)
#define CL_CONV_F32_01(x) ((float)(x) / 255.0f)

#define DEFINE_ACTIVE_BBOXES(NAME) \
__kernel void NAME(__global const int* idx, __global uint* wins, \
                   __global uint* ymin, __global uint* ymax, \
                   __global uint* xmin, __global uint* xmax, \
                   const int H, const int W) { \
    int x = get_global_id(0), y = get_global_id(1); \
    if (x >= W || y >= H) return; \
    int k = idx[(size_t)y * W + x]; \
    if (wins[k] == 0u) wins[k] = 1u; \
    uint uy = (uint)y, ux = (uint)x; \
    if (uy < ymin[k]) atomic_min(&ymin[k], uy); \
    if (uy > ymax[k]) atomic_max(&ymax[k], uy); \
    if (ux < xmin[k]) atomic_min(&xmin[k], ux); \
    if (ux > xmax[k]) atomic_max(&xmax[k], ux); \
}

#define CL_PREFIX_SCAN_128(VEC_T, ZERO_V, scan, blk, lx) \
    do { \
        VEC_T _v0 = (scan)[2 * (lx)]; \
        VEC_T _v1 = (scan)[2 * (lx) + 1]; \
        VEC_T _psum = _v0 + _v1; \
        (blk)[lx] = _psum; \
        barrier(CLK_LOCAL_MEM_FENCE); \
        for (int _off = 1; _off < 128; _off <<= 1) { \
            VEC_T _add = ((lx) >= _off) ? (blk)[(lx) - _off] : (ZERO_V); \
            barrier(CLK_LOCAL_MEM_FENCE); \
            (blk)[lx] = (blk)[lx] + _add; \
            barrier(CLK_LOCAL_MEM_FENCE); \
        } \
        VEC_T _pref = ((lx) > 0) ? (blk)[(lx) - 1] : (ZERO_V); \
        (scan)[2 * (lx)] = _pref + _v0; \
        (scan)[2 * (lx) + 1] = _pref + _psum; \
        barrier(CLK_LOCAL_MEM_FENCE); \
    } while (0)
'''

_FILTER_K_BODY = r'''
#define FILT_PREFETCH 16

__kernel void filt(__global const ushort* src, __global ushort* out,
                   __global ushort* first, const int H, const int W,
                   const int count, const uint q, const uint t)
{
    int x = get_global_id(0);
    if (x >= W) return;
    const uint mask = 0xffffffffu;
    const uint it = 16u * t;
    uint acc = 0;
    for (int y = 0; y < count; ++y) acc += (uint)src[(size_t)y*W + x];
    acc = (acc << 4) / (uint)count;
    acc *= (t + q);
    // One work-item owns one column and walks it top-down then bottom-up.  The
    // recurrence is serial, so the only latency to hide is the source load of
    // the next rows: fetch FILT_PREFETCH rows into registers first, then run
    // their arithmetic while the next block's loads are in flight.
    int y = 0;
    for (; y + FILT_PREFETCH <= H; y += FILT_PREFETCH) {
        uint v[FILT_PREFETCH];
        #pragma unroll
        for (int i = 0; i < FILT_PREFETCH; ++i) v[i] = (uint)src[(size_t)(y + i)*W + x];
        #pragma unroll
        for (int i = 0; i < FILT_PREFETCH; ++i) {
            uint innovation = (v[i] * it) & mask;
            uint state = ((acc + 2048u + innovation) & mask) >> 12;
            first[(size_t)(y + i)*W + x] = (ushort)(((state + 4u) >> 4) & 0xffffu);
            acc = (state * q + innovation) & mask;
        }
    }
    for (; y < H; ++y) {
        uint value = (uint)src[(size_t)y*W + x];
        uint innovation = (value * it) & mask;
        uint state = ((acc + 2048u + innovation) & mask) >> 12;
        first[(size_t)y*W + x] = (ushort)(((state + 4u) >> 4) & 0xffffu);
        acc = (state * q + innovation) & mask;
    }
    acc = (uint)first[(size_t)(H-1)*W + x] << 4;
    acc *= (t + q);
    y = H - 1;
    int rem = H % FILT_PREFETCH;
    for (int i = 0; i < rem; ++i, --y) {
        uint value = (uint)src[(size_t)y*W + x];
        uint innovation = (value * it) & mask;
        uint state = ((acc + 2048u + innovation) & mask) >> 12;
        out[(size_t)y*W + x] = (ushort)(((((state + 3u) >> 4) + 1u
            + (uint)first[(size_t)y*W + x]) >> 1) & 0xffffu);
        acc = (state * q + innovation) & mask;
    }
    for (; y >= FILT_PREFETCH - 1; y -= FILT_PREFETCH) {
        uint v[FILT_PREFETCH];
        #pragma unroll
        for (int i = 0; i < FILT_PREFETCH; ++i) v[i] = (uint)src[(size_t)(y - i)*W + x];
        #pragma unroll
        for (int i = 0; i < FILT_PREFETCH; ++i) {
            uint innovation = (v[i] * it) & mask;
            uint state = ((acc + 2048u + innovation) & mask) >> 12;
            out[(size_t)(y - i)*W + x] = (ushort)(((((state + 3u) >> 4) + 1u
                + (uint)first[(size_t)(y - i)*W + x]) >> 1) & 0xffffu);
            acc = (state * q + innovation) & mask;
        }
    }
    for (; y >= 0; --y) {
        uint value = (uint)src[(size_t)y*W + x];
        uint innovation = (value * it) & mask;
        uint state = ((acc + 2048u + innovation) & mask) >> 12;
        out[(size_t)y*W + x] = (ushort)(((((state + 3u) >> 4) + 1u
            + (uint)first[(size_t)y*W + x]) >> 1) & 0xffffu);
        acc = (state * q + innovation) & mask;
    }
}

__kernel void filt_guided(__global const ushort* src, __global const ushort* guide,
                          __global ushort* out, __global uint* first,
                          const int H, const int W, const int count,
                          const uint tm, const uint tl)
{
    int x=get_global_id(0); if(x>=W)return;
    const uint mask=0xffffffffu;
    uint acc=0;
    for(int y=0;y<count;++y) acc += (uint)src[(size_t)y*W+x];
    acc=(acc<<4)/(uint)count;
    // Same serial-per-column shape as filt: prefetch a block of source and
    // guide rows into registers, then run the recurrence on them.
    int y=0;
    uint prev=(uint)src[x];
    for(;y+FILT_PREFETCH<=H;y+=FILT_PREFETCH){
        uint v[FILT_PREFETCH], g[FILT_PREFETCH];
        #pragma unroll
        for(int i=0;i<FILT_PREFETCH;++i){
            v[i]=(uint)src[(size_t)(y+i)*W+x];
            g[i]=(uint)guide[(size_t)(y+i)*W+x];
        }
        #pragma unroll
        for(int i=0;i<FILT_PREFETCH;++i){
            uint value=v[i];
            uint strength=g[i];
            uint amount=((((65536u-strength)*tl+strength*tm)&mask)>>16);
            uint previous=(i==0)?prev:v[i-1];
            uint state=((((4096u-2u*amount)*acc+2048u
                +(value+previous)*(amount<<4))&mask)>>12);
            acc=state;
            first[(size_t)(y+i)*W+x]=(state+4u)>>4;
            prev=value;
        }
    }
    for(;y<H;++y){
        uint value=(uint)src[(size_t)y*W+x];
        uint strength=(uint)guide[(size_t)y*W+x];
        uint amount=((((65536u-strength)*tl+strength*tm)&mask)>>16);
        uint previous=(y==0)?value:(uint)src[(size_t)(y-1)*W+x];
        uint state=((((4096u-2u*amount)*acc+2048u
            +(value+previous)*(amount<<4))&mask)>>12);
        acc=state;
        first[(size_t)y*W+x]=(state+4u)>>4;
    }
    acc=(uint)first[(size_t)(H-1)*W+x]<<4;
    y=H-1;
    uint next=(uint)first[(size_t)y*W+x];
    int rem=H%FILT_PREFETCH;
    for(int i=0;i<rem;++i,--y){
        uint value=(uint)src[(size_t)y*W+x];
        uint strength=(uint)guide[(size_t)y*W+x];
        uint amount=((((65536u-strength)*tl+strength*tm)&mask)>>16);
        uint previous=(y==H-1)?(uint)first[(size_t)y*W+x]:next;
        uint state=((((4096u-2u*amount)*acc+2048u
            +(value+previous)*(amount<<4))&mask)>>12);
        acc=state;
        out[(size_t)y*W+x]=(ushort)(((((state+3u)>>4)+1u
            +first[(size_t)y*W+x])>>1)&0xffffu);
        next=value;
    }
    for(;y>=FILT_PREFETCH-1;y-=FILT_PREFETCH){
        uint v[FILT_PREFETCH], g[FILT_PREFETCH];
        #pragma unroll
        for(int i=0;i<FILT_PREFETCH;++i){
            v[i]=(uint)src[(size_t)(y-i)*W+x];
            g[i]=(uint)guide[(size_t)(y-i)*W+x];
        }
        #pragma unroll
        for(int i=0;i<FILT_PREFETCH;++i){
            uint value=v[i];
            uint strength=g[i];
            uint amount=((((65536u-strength)*tl+strength*tm)&mask)>>16);
            uint previous=(i==0)?next:v[i-1];
            uint state=((((4096u-2u*amount)*acc+2048u
                +(value+previous)*(amount<<4))&mask)>>12);
            acc=state;
            out[(size_t)(y-i)*W+x]=(ushort)(((((state+3u)>>4)+1u
                +first[(size_t)(y-i)*W+x])>>1)&0xffffu);
            next=value;
        }
    }
    for(;y>=0;--y){
        uint value=(uint)src[(size_t)y*W+x];
        uint strength=(uint)guide[(size_t)y*W+x];
        uint amount=((((65536u-strength)*tl+strength*tm)&mask)>>16);
        uint previous=(y==H-1)?(uint)first[(size_t)y*W+x]:next;
        uint state=((((4096u-2u*amount)*acc+2048u
            +(value+previous)*(amount<<4))&mask)>>12);
        acc=state;
        out[(size_t)y*W+x]=(ushort)(((((state+3u)>>4)+1u
            +first[(size_t)y*W+x])>>1)&0xffffu);
        next=value;
    }
}
'''

_TRANSPOSE_TILED_K = r'''
__kernel void transpose_u16(__global const ushort* s, __global ushort* d,
                            const int W, const int H)
{
    __local ushort tile[16][17];
    int gx = get_group_id(0) * 16 + get_local_id(0);
    int gy = get_group_id(1) * 16 + get_local_id(1);
    int lx = get_local_id(0), ly = get_local_id(1);
    if (gx < W && gy < H) tile[ly][lx] = s[(size_t)gy * W + gx];
    barrier(CLK_LOCAL_MEM_FENCE);
    int ox = get_group_id(1) * 16 + lx;
    int oy = get_group_id(0) * 16 + ly;
    if (ox < H && oy < W) d[(size_t)oy * H + ox] = tile[lx][ly];
}
'''

_TRANSPOSE_NAIVE_K = r'''
__kernel void transpose_u16(__global const ushort* s, __global ushort* d,
                            const int W, const int H)
{
    int x = get_global_id(0); if (x >= W) return;
    int y = get_global_id(1); if (y >= H) return;
    d[(size_t)x * H + y] = s[(size_t)y * W + x];
}
'''


def _gpu_module():
    return sys.modules.get('fusion_methods._openfocus_gpu')


def _state_owner():
    return _gpu_module() or sys.modules[__name__]


def _hook(name, default_fn):
    mod = _gpu_module()
    fn = getattr(mod, name, None) if mod is not None else None
    return fn if fn is not None else default_fn


class GpuError(RuntimeError):
    """A device operation failed; the caller may continue on the CPU."""


def log_fallback(error):
    reason = error.__cause__ or error
    get_logger('fusion_methods._openfocus_gpu').warning('OpenFocus GPU fallback to CPU: %s', reason)


def device_status(gpu):
    if gpu is None or not gpu.used:
        return 'CPU'
    return ('CPU + ' + gpu.device_name) if gpu.failed else gpu.device_name


def opencl_device_name(device):
    try:
        name = str(device.name or '').strip()
    except Exception:
        name = ''
    return f'OpenCL: {name}' if name else 'OpenCL'


def probe_device_name():
    try:
        import pyopencl as cl
        device = _hook('_device', _device_impl)(cl)
        return opencl_device_name(device) if device is not None else ''
    except Exception:
        _LOG.debug('OpenCL GPU name query unavailable', exc_info=True)
        return ''


def gpu_available():
    return bool(probe_device_name())


class _PreviewPlaneReader:
    def __init__(self, cl, context, queue, kernel, shape, dtype):
        self._cl, self._context, self._queue = cl, context, queue
        self._kernel, self._shape, self._dtype = kernel, shape, dtype
        self._buffer = self._pixels = None

    def read(self, source, preview):
        from core.fusion_live_preview import preview_shape
        try:
            if self._pixels is None:
                self._pixels = np.empty(preview_shape(*self._shape), self._dtype)
                self._buffer = self._cl.Buffer(self._context, self._cl.mem_flags.WRITE_ONLY, self._pixels.nbytes)
            rows, cols = self._pixels.shape
            self._kernel(self._queue, (cols, rows), None, source, self._buffer, *map(np.int32, (*self._shape, rows, cols)))
            self._cl.enqueue_copy(self._queue, self._pixels, self._buffer, is_blocking=True)
        except (self._cl.Error, MemoryError):
            preview.unavailable()
            return None
        return self._pixels

    def close(self):
        _release_buffers(self._buffer)
        self._buffer = None


def _release_buffers(*items):
    seen = set()

    def _walk(item):
        if item is None:
            return
        if isinstance(item, (dict, list, tuple)):
            for value in (item.values() if isinstance(item, dict) else item):
                _walk(value)
        elif id(item) not in seen:
            seen.add(id(item))
            pool = getattr(item, '_pool', None)
            if pool is not None:
                pool.release(item)
                return
            release = getattr(item, 'release', None)
            if callable(release):
                try:
                    release()
                except Exception:
                    _LOG.debug('OpenCL resource release failed', exc_info=True)

    for entry in items:
        _walk(entry)


def _prepare_gpu_upload(array, dtype=None):
    if dtype is not None and array.dtype != dtype:
        return np.ascontiguousarray(array, dtype=dtype), False
    if array.flags.c_contiguous:
        return array, False
    if array.ndim == 3 and array.shape[2] == 3 and (rev := array[..., ::-1]).flags.c_contiguous:
        return rev, True
    return np.ascontiguousarray(array), False


def _supports_tiled_transpose(device):
    item_sizes = getattr(device, 'max_work_item_sizes', (16, 16))
    return (getattr(device, 'max_work_group_size', 256) >= 256
            and len(item_sizes) >= 2 and min(item_sizes[:2]) >= 16
            and getattr(device, 'local_mem_size', 16 * 17 * 2) >= 16 * 17 * 2)


def _opencl_cache_dir() -> Path | None:
    try:
        override = os.environ.get('OPENFOCUS_OPENCL_CACHE_DIR')
        local = os.environ.get('LOCALAPPDATA') or os.environ.get('XDG_CACHE_HOME') or (Path.home() / '.cache')
        path = Path(override) if override else Path(local) / 'OpenFocus' / 'opencl_cache'
        path.mkdir(parents=True, exist_ok=True)
        return path
    except Exception:
        _LOG.debug('OpenCL binary cache directory unavailable', exc_info=True)
        return None


def _program_cache_path(device, source: str, options=None) -> Path | None:
    cache_dir = _opencl_cache_dir()
    if cache_dir is None:
        return None
    opts = tuple(str(opt) for opt in options) if options else ()
    platform = getattr(device, 'platform', None)
    key = '|'.join((
        *(str(getattr(device, k, '')) for k in ('name', 'vendor', 'driver_version', 'version')),
        *(str(getattr(platform, k, '')) for k in ('name', 'vendor', 'version')),
        str(opts), os.environ.get('PYOPENCL_BUILD_OPTIONS', ''),
    )).encode('utf-8', errors='replace')
    digest = hashlib.sha256(key + b'\0' + source.encode('utf-8')).hexdigest()
    return cache_dir / f'{digest}.clbin'


def _build_cached_program(cl, device, context, source, *, options=None):
    build_opts = list(options) if options else []
    cache_path = _program_cache_path(device, source, build_opts)
    can_binary = cache_path is not None and hasattr(cl, 'program_info') and hasattr(cl.program_info, 'BINARIES')
    if can_binary:
        try:
            blob = cache_path.read_bytes()
            if blob:
                prg = cl.Program(context, [device], [blob])
                return prg.build(options=build_opts) if build_opts else prg.build()
        except Exception:
            _LOG.debug('Rebuilding OpenCL program from source after cache load miss', exc_info=True)
    prg = cl.Program(context, source)
    program = prg.build(options=build_opts) if build_opts else prg.build()
    if can_binary:
        tmp_path = None
        try:
            binaries = program.get_info(cl.program_info.BINARIES)
            blob = binaries[0] if isinstance(binaries, (list, tuple)) and binaries else None
            if isinstance(blob, (bytes, bytearray)) and blob:
                with NamedTemporaryFile(dir=cache_path.parent, prefix=cache_path.stem, suffix='.tmp', delete=False) as s:
                    tmp_path = Path(s.name)
                    s.write(blob)
                tmp_path.replace(cache_path)
        except Exception:
            _LOG.debug('OpenCL binary cache write skipped', exc_info=True)
        finally:
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    _LOG.debug('OpenCL binary cache temp cleanup failed', exc_info=True)
    return program


def _build_filter_program(cl, device, context, extra_source, *, options=None):
    tiled = _supports_tiled_transpose(device)
    source = _TRANSPOSE_TILED_K if tiled else _TRANSPOSE_NAIVE_K
    program = _build_cached_program(cl, device, context, _FILTER_K_BODY + source + extra_source, options=options)
    if tiled and cl.Kernel(program, 'transpose_u16').get_work_group_info(cl.kernel_work_group_info.WORK_GROUP_SIZE, device) < 256:
        program = _build_cached_program(cl, device, context, _FILTER_K_BODY + _TRANSPOSE_NAIVE_K + extra_source, options=options)
        tiled = False
    return program, tiled


def _bounded_prefetch(host_budget: int, host_staging: int, frame_bytes: int, count: int, slot_cap: int, thread_count) -> int:
    if count < 2 or thread_count == 1 or frame_bytes <= 0 or host_staging + frame_bytes > host_budget:
        return 0
    return max(0, min(slot_cap, int(max(0, int(host_budget) - int(host_staging)) // int(frame_bytes)), int(count) - 1))


def _prefetch_window_impl(host_budget: int, host_staging: int, frame_bytes: int, count: int,
                          *, max_slots: int = 3, thread_count=None) -> int:
    if thread_count is None:
        from fusion_methods._openfocus_execution import _current
        thread_count = getattr(_current.get(), 'thread_count', None)
    slot_cap = min(int(max_slots), max(1, (os.cpu_count() or 2) // 2))
    if thread_count is not None and thread_count > 0:
        slot_cap = min(slot_cap, thread_count - 1)
    return _bounded_prefetch(host_budget, host_staging, frame_bytes, count, slot_cap, thread_count)


def _prefetch_slots_cap6(host_budget: int, host_staging: int, frame_bytes: int, count: int) -> int:
    from fusion_methods._openfocus_execution import _current
    tc = getattr(_current.get(), 'thread_count', None)
    return _bounded_prefetch(host_budget, host_staging, frame_bytes, count, max(1, min(6, (os.cpu_count() or 2) // 2)), tc)


def _wait_event(event, cancel=None) -> None:
    if cancel is not None:
        cancel()
    if event is not None and hasattr(event, 'wait'):
        event.wait()
    if cancel is not None:
        cancel()


def _event_wait_list(event):
    return [event] if (event is not None and hasattr(event, 'wait')) else None


def _enqueue_kernel(kernel, queue, gsize, lsize, *args, wait_for=None):
    if wait_for:
        try:
            return kernel(queue, gsize, lsize, *args, wait_for=wait_for)
        except TypeError:
            for ev in wait_for:
                _wait_event(ev)
    return kernel(queue, gsize, lsize, *args)


def _get_transfer_queue(cl, device, context):
    owner, key = _state_owner(), (_device_cache_key(device), id(context))
    with _transfer_queue_lock:
        cached = getattr(owner, '_TRANSFER_QUEUE_CACHE', None)
        if cached is not None and cached[0] == key:
            return cached[1]
        try:
            tq = cl.CommandQueue(context, device=device)
        except Exception:
            _LOG.debug('Dedicated OpenCL transfer queue unavailable', exc_info=True)
            return None
        owner._TRANSFER_QUEUE_CACHE = (key, tq)
        return tq


def _drain_command_queue(queue, context=None, invalidate_fn=None):
    if queue is not None:
        try:
            queue.finish()
        except Exception:
            (invalidate_fn or _invalidate_shared_context)(context)


class _PinnedUploader:
    def __init__(self, cl, ctx, compute_q, transfer_q, slots, max_bytes, *, use_pinned=False):
        self._cl, self._ctx, self._compute_q = cl, ctx, compute_q
        self._tq = transfer_q if transfer_q is not None else compute_q
        self._slots, self._max_bytes = max(1, int(slots)), max(0, int(max_bytes))
        self._dma_events = [None] * self._slots
        self._pool = _get_buffer_pool(cl, ctx) if use_pinned else None
        self.pinned = self._pool is not None

    @property
    def separate_queue(self):
        return self._tq is not self._compute_q

    def upload(self, slot, dev_buf, host_array, *, wait_for=None, cancel=None):
        if self._dma_events[slot] is not None:
            _wait_event(self._dma_events[slot], cancel)
            self._dma_events[slot] = None
        source = host_array
        if self.pinned:
            try:
                flat = np.ascontiguousarray(host_array).reshape(-1).view(np.uint8)
                stage = self._pool.host_slot(slot, flat.size)
                np.copyto(stage, flat)
                source = stage
            except (ValueError, TypeError, MemoryError):
                _LOG.debug('Pinned host staging copy failed', exc_info=True)
                source = host_array
        wait_list = wait_for if (wait_for and self.separate_queue) else None
        try:
            ev = self._cl.enqueue_copy(self._tq, dev_buf, async_upload_view(source), is_blocking=False, wait_for=wait_list)
        except TypeError:
            if wait_list:
                for item in wait_list:
                    _wait_event(item, cancel)
            ev = self._cl.enqueue_copy(self._tq, dev_buf, async_upload_view(source), is_blocking=False)
        self._dma_events[slot] = ev
        if self.separate_queue and hasattr(self._tq, 'flush'):
            self._tq.flush()
        return ev

    def finish(self, cancel=None):
        for slot in range(len(self._dma_events)):
            if self._dma_events[slot] is not None:
                _wait_event(self._dma_events[slot], cancel)
                self._dma_events[slot] = None

    def close(self):
        for slot in range(len(self._dma_events)):
            ev = self._dma_events[slot]
            if ev is not None and hasattr(ev, 'wait'):
                try:
                    ev.wait()
                except Exception:
                    _LOG.debug('OpenCL DMA event wait failed during cleanup', exc_info=True)
            self._dma_events[slot] = None


def _read_ahead_item(items, index):
    if index < len(items):
        from core.frame_storage import read_ahead
        from core.source_frames import mapped_pixels
        try:
            pixels = mapped_pixels(items[index])
            if pixels is not None:
                read_ahead(pixels)
        except Exception:
            get_logger(__name__).debug('frame read-ahead hint failed', exc_info=True)


def _iter_prefetched_pool(keys, prepare_item_fn, *, slots: int, max_workers: int,
                          should_cancel=None, timing_pipeline=None, on_yield=None, use_native_limit: bool = True):
    """Prepare up to ``slots`` items ahead in a bounded, cancellable thread pool.

    The consumer (the GPU frame loop) keeps running while workers decode the
    next items, so decode of frame k+1 overlaps compute of frame k. The window
    never exceeds the slot count, and closing the iterator cancels pending work.
    """
    total = len(keys)
    if total == 0:
        return
    if slots <= 0 or total < 2:
        for pos, key in enumerate(keys):
            _check_cancel(should_cancel)
            result = prepare_item_fn(pos, key, should_cancel)
            _check_cancel(should_cancel)
            if on_yield is not None:
                on_yield(pos, key)
            yield key, result
            del result
        return

    from core.source_frames import source_tiff_workers
    from fusion_methods._openfocus_execution import _worker_native_limit
    stop = Event()
    cancelled = lambda: stop.is_set() or (should_cancel is not None and should_cancel())  # noqa: E731
    wrapped = timing_pipeline.wrap_producer(prepare_item_fn) if timing_pipeline is not None else prepare_item_fn
    workers = min(slots, max_workers)
    # Frames already decode in parallel across workers. Two strip-decode threads
    # per frame is where the codec pool engages without oversubscribing the
    # cores; one would disable the parallel strip reader entirely.
    inner_tiff = min(2, max(1, (os.cpu_count() or 2) // max(1, workers))) if workers > 1 else None

    def run_item(pos, key):
        with source_tiff_workers(inner_tiff):
            return wrapped(pos, key, cancelled)

    submit_item = lambda pool, pos, key: pool.submit(contextvars.copy_context().run, run_item, pos, key)  # noqa: E731
    _check_cancel(should_cancel)
    pool_kw = {'max_workers': workers, **({'initializer': _worker_native_limit} if use_native_limit else {})}
    with ThreadPoolExecutor(**pool_kw) as pool:
        pending, next_pos = deque(), 0
        try:
            while next_pos < min(slots, total):
                pending.append((next_pos, keys[next_pos], submit_item(pool, next_pos, keys[next_pos])))
                next_pos += 1
            while pending:
                pos, key, future = pending[0]
                while not future.done():
                    _check_cancel(should_cancel)
                    if timing_pipeline is not None:
                        with timing_pipeline.wait_scope():
                            wait((future,), timeout=0.05)
                    else:
                        wait((future,), timeout=0.05)
                _check_cancel(should_cancel)
                pending.popleft()
                result = future.result()
                if on_yield is not None:
                    on_yield(pos, key)
                while next_pos < total and len(pending) < slots:
                    pending.append((next_pos, keys[next_pos], submit_item(pool, next_pos, keys[next_pos])))
                    next_pos += 1
                yield key, result
                del result
        finally:
            stop.set()
            for _, _, future in pending:
                future.cancel()


def _iter_prefetched(items, prepare_fn, *, enabled: bool, should_cancel=None, max_in_flight: int = 1, read_ahead_mask=None):
    from core.registration import deferred_alignment_pipeline
    from fusion_methods._openfocus_execution import _current

    total = len(items)
    if total == 0:
        return
    next_hint = 0

    def hint_next(_pos, index):
        nonlocal next_hint
        if next_hint > index:
            return
        next_hint = index + 1
        if read_ahead_mask is not None:
            while next_hint < total and not read_ahead_mask[next_hint]:
                next_hint += 1
        _read_ahead_item(items, next_hint)

    job = _current.get() if enabled else None
    slots = max(0, min(int(max_in_flight), total - 1)) if (enabled and not (job is not None and job.thread_count == 1)) else 0
    prep = lambda _pos, index, cancel: prepare_fn(index, items[index], cancel)  # noqa: E731
    if slots <= 0 or total < 2:
        yield from _iter_prefetched_pool(range(total), prep, slots=0, max_workers=1, should_cancel=should_cancel, on_yield=hint_next)
        return
    with deferred_alignment_pipeline() as timing_pipeline:
        yield from _iter_prefetched_pool(range(total), prep, slots=slots, max_workers=3,
                                         should_cancel=should_cancel, timing_pipeline=timing_pipeline, on_yield=hint_next)


def _iter_prefetched_indices(indices, prepare_fn, *, slots: int, should_cancel=None):
    yield from _iter_prefetched_pool(list(indices), lambda _pos, idx, cancel: prepare_fn(idx, cancel),
                                     slots=slots, max_workers=6, should_cancel=should_cancel)


def _device_cache_key(device):
    return (getattr(device, 'int_ptr', None), *(str(getattr(device, k, '')) for k in ('name', 'vendor', 'driver_version')),
            int(getattr(device, 'global_mem_size', 0)))


def _get_shared_context(cl, device):
    # A pooled ``cl`` wrapper delegates to the real module; the context cache
    # keys on the real module's identity so wrapping must not split it.
    real_cl = getattr(cl, '_cl', cl)
    owner, key, factory = _state_owner(), _device_cache_key(device), real_cl.Context
    with _context_lock:
        shared = getattr(owner, '_SHARED_CONTEXT', None)
        if shared is not None:
            ck, ccl, cfac, cdev, ctx = shared
            if ck == key and ccl is real_cl and cfac is factory and (key[0] is not None or cdev is device):
                return ctx
        try:
            ctx = factory(devices=[device])
        except TypeError:
            ctx = factory([device])
        owner._SHARED_CONTEXT = (key, real_cl, factory, device, ctx)
        return ctx


def _invalidate_shared_context(context=None):
    owner = _state_owner()
    if context is not None:
        closed = None
        with _context_lock:
            shared = getattr(owner, '_SHARED_CONTEXT', None)
            if shared is not None and shared[-1] is context:
                owner._SHARED_CONTEXT = None
            pools = getattr(owner, '_BUFFER_POOLS', None)
            if pools is not None:
                closed = pools.pop(id(context), None)
        with _transfer_queue_lock:
            tq_cache = getattr(owner, '_TRANSFER_QUEUE_CACHE', None)
            if tq_cache is not None and tq_cache[0][1] == id(context):
                owner._TRANSFER_QUEUE_CACHE = None
        if closed is not None:
            closed.close()


class ModuleProgramCache:
    def __init__(self, mod_globals, kernel_names, source_fn, *, filter_program: bool = False, fp32_options: bool = True):
        self._g, self._kernel_names, self._source_fn = mod_globals, kernel_names, source_fn
        self._filter_program, self._fp32_options, self._lock = filter_program, fp32_options, Lock()

    def get_or_build(self, cl, device, variant=None):
        key = (_device_cache_key(device), variant)
        with self._lock:
            ctx = _get_shared_context(cl, device)
            cached = self._g.get('_PROGRAM_CACHE')
            if cached is not None and cached[0] == key and cached[1] is ctx:
                return cached[1:]
            queue = cl.CommandQueue(ctx, device=device)
            options = _hook('_fp32_build_options', _fp32_build_options_impl)(cl, device) if self._fp32_options else None
            if variant is not None and _normalize_precision(variant) == _FAST_PRECISION:
                options = [*(options or []), *_FAST_BUILD_OPTIONS]
            source = self._source_fn(options) if callable(self._source_fn) else self._source_fn
            if self._filter_program:
                program, tiled = _build_filter_program(cl, device, ctx, source, options=options)
                entry = (key, ctx, queue, {n: cl.Kernel(program, n) for n in self._kernel_names}, tiled)
            else:
                program = _build_cached_program(cl, device, ctx, source, options=options)
                entry = (key, ctx, queue, {n: cl.Kernel(program, n) for n in self._kernel_names})
            self._g['_PROGRAM_CACHE'] = entry
            return entry[1:]

    def invalidate(self, context=None):
        with self._lock:
            self._g['_PROGRAM_CACHE'] = None
            _invalidate_shared_context(context)


def _dev_attr(device, attr, default, cast):
    try:
        return cast(getattr(device, attr, default) or default)
    except Exception:
        _LOG.debug('OpenCL device attribute %s unavailable', attr, exc_info=True)
        return default


def _device_rank(device, index):
    unified = _dev_attr(device, 'host_unified_memory', False, bool)
    return (0 if unified else 1, _dev_attr(device, 'global_mem_size', 0, int),
            _dev_attr(device, 'max_compute_units', 0, int), -index)


def _is_weak_integrated_gpu(device) -> bool:
    try:
        unified, cus = bool(getattr(device, 'host_unified_memory', False)), int(getattr(device, 'max_compute_units', 0) or 0)
    except Exception:
        _LOG.debug('Could not read OpenCL device compute units', exc_info=True)
        return False
    if not unified or cus <= 0 or cus > 8 or (os.cpu_count() or 0) < 8:
        return False
    from core._native import native_available
    return native_available()


def _device_impl(cl):
    try:
        platforms = cl.get_platforms()
    except cl.Error as error:
        if error.code != cl.status_code.PLATFORM_NOT_FOUND_KHR:
            raise
        return None
    candidates, index = [], 0
    for platform in platforms:
        try:
            devices = platform.get_devices(device_type=cl.device_type.GPU)
        except cl.Error:
            continue
        for device in devices:
            if device.type & cl.device_type.GPU and device.available and device.compiler_available and not _is_weak_integrated_gpu(device):
                candidates.append((index, device))
                index += 1
    if not candidates:
        return None
    ranked = sorted(candidates, key=lambda item: _device_rank(item[1], item[0]), reverse=True)
    discrete = [device for index, device in ranked if _device_rank(device, index)[0]]
    if len(discrete) > 1:
        free_vram_fn = _hook('_free_vram', _free_vram_impl)
        for device in discrete:
            try:
                if free_vram_fn(device) is not None:
                    return device
            except Exception:
                _LOG.debug('OpenCL device VRAM probe skipped', exc_info=True)
    return ranked[0][1]


def _shutdown_nvml_locked():
    owner = _state_owner()
    state = getattr(owner, '_nvml_state', None)
    owner._nvml_state = None
    if state is not None:
        try:
            state[0]()
        except Exception:
            _LOG.debug('NVML shutdown failed', exc_info=True)


def _shutdown_nvml():
    with _nvml_lock:
        _shutdown_nvml_locked()


def _load_nvml_state_locked():
    import ctypes
    owner = _state_owner()
    if (state := getattr(owner, '_nvml_state', None)) is not None:
        return state
    candidates = ['nvml.dll'] if sys.platform == 'win32' else ['libnvidia-ml.so.1', 'libnvidia-ml.so']
    if sys.platform == 'win32':
        nvsmi = os.path.join(os.environ.get('ProgramFiles', r'C:\Program Files'), 'NVIDIA Corporation', 'NVSMI', 'nvml.dll')
        if os.path.isfile(nvsmi):
            candidates.append(nvsmi)
    lib = None
    for candidate in candidates:
        try:
            lib = ctypes.CDLL(candidate)
            break
        except OSError:
            continue
    if lib is None:
        return None

    class _MemInfo(ctypes.Structure):
        _fields_ = [('total', ctypes.c_uint64), ('free', ctypes.c_uint64), ('used', ctypes.c_uint64)]

    try:
        init, shutdown, get_count, get_handle, get_name, get_mem = (
            lib.nvmlInit_v2, lib.nvmlShutdown, lib.nvmlDeviceGetCount_v2,
            lib.nvmlDeviceGetHandleByIndex_v2, lib.nvmlDeviceGetName, lib.nvmlDeviceGetMemoryInfo,
        )
    except AttributeError:
        return None
    get_count.argtypes = (ctypes.POINTER(ctypes.c_uint),)
    get_handle.argtypes = (ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p))
    get_name.argtypes = (ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint)
    get_mem.argtypes = (ctypes.c_void_p, ctypes.POINTER(_MemInfo))
    try:
        if init() != 0:
            return None
    except Exception:
        _LOG.debug('NVML initialization failed', exc_info=True)
        return None
    if not getattr(owner, '_nvml_atexit_registered', False):
        atexit.register(_shutdown_nvml)
        owner._nvml_atexit_registered = True
    owner._nvml_state = (shutdown, get_count, get_handle, get_name, get_mem, _MemInfo)
    return owner._nvml_state


def _match_vram(matches, name, free_bytes, total_bytes, target_name, target_total):
    if name == target_name and abs(total_bytes - target_total) <= 64 * 1024 * 1024:
        matches.append((free_bytes, total_bytes))


def _nvml_free_vram_impl(device):
    import ctypes
    target_name, target_total = str(device.name).strip(), int(device.global_mem_size)
    with _nvml_lock:
        for _ in range(2):
            state = _load_nvml_state_locked()
            if state is None:
                return None
            _, get_count, get_handle, get_name, get_mem, mem_info_cls = state
            try:
                count = ctypes.c_uint()
                if get_count(ctypes.byref(count)) != 0:
                    _shutdown_nvml_locked()
                    continue
                matches, buf, info = [], ctypes.create_string_buffer(256), mem_info_cls()
                for idx in range(count.value):
                    handle = ctypes.c_void_p()
                    if get_handle(idx, ctypes.byref(handle)) != 0 or get_name(handle, buf, len(buf)) != 0 or get_mem(handle, ctypes.byref(info)) != 0:
                        break
                    _match_vram(matches, buf.value.decode('utf-8', errors='replace').strip(), int(info.free), int(info.total), target_name, target_total)
                else:
                    return matches[0] if len(matches) == 1 else None
                _shutdown_nvml_locked()
            except Exception:
                _shutdown_nvml_locked()
        return None


def _fp32_build_options_impl(cl, device):
    try:
        rounded, single_fp = cl.device_fp_config.CORRECTLY_ROUNDED_DIVIDE_SQRT, device.single_fp_config
    except Exception:
        _LOG.debug('OpenCL FP config query failed', exc_info=True)
        return []
    if (isinstance(rounded, int) and not isinstance(rounded, bool) and rounded > 0
            and isinstance(single_fp, int) and not isinstance(single_fp, bool)
            and single_fp >= 0 and (single_fp & rounded) == rounded):
        return ['-cl-fp32-correctly-rounded-divide-sqrt']
    return []


def _opencl_device_query(device):
    import ctypes
    try:
        import pyopencl as cl
    except ImportError:
        return None
    try:
        if not isinstance(device, cl.Device) or 'cl_khr_icd' not in device.platform.extensions.split() or not (handle := device.int_ptr):
            return None
        table = ctypes.cast(handle, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
        conv = ctypes.WINFUNCTYPE if sys.platform == 'win32' else ctypes.CFUNCTYPE
        get_info = conv(ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_size_t, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t))(table[3])
    except (cl.Error, AttributeError, TypeError, ValueError):
        return None

    def read_info(field, result):
        size, written = ctypes.sizeof(result), ctypes.c_size_t()
        return get_info(handle, field, size, ctypes.byref(result), ctypes.byref(written)) == 0 and written.value == size

    return read_info


def _opencl_dxgi_identity_impl(device):
    if 'cl_khr_device_uuid' not in getattr(device, 'extensions', '').split() or (query := _opencl_device_query(device)) is None:
        return None
    import ctypes
    valid, luid, node_mask = ctypes.c_uint32(), (ctypes.c_uint32 * 2)(), ctypes.c_uint32()
    if not query(0x106C, valid) or not valid.value or not query(0x106D, luid):
        return None
    return tuple(luid), node_mask.value if query(0x106E, node_mask) else 0


def _dxgi_free_vram_impl(device):
    if sys.platform != 'win32' or (vid := _dev_attr(device, 'vendor_id', 0, int)) <= 0:
        return None
    from core import resource_policy
    dev_mem, dev_name = _dev_attr(device, 'global_mem_size', 0, int), str(getattr(device, 'name', '') or '').strip().lower()
    try:
        adapters = resource_policy._dxgi_adapter_budgets(vid)
    except Exception:
        _LOG.debug('DXGI adapter VRAM budget query failed', exc_info=True)
        return None
    if (identity := _hook('_opencl_dxgi_identity', _opencl_dxgi_identity_impl)(device)) is not None:
        luid, node_mask = identity
        return None if node_mask != 1 else next((r for al, _, _, r in adapters if al == luid), None)
    seen_luids, exact_matches, mem_matches = set(), [], []
    for luid, name, dedicated, reading in adapters:
        if luid in seen_luids:
            continue
        seen_luids.add(luid)
        if dev_name and name.strip().lower() == dev_name:
            exact_matches.append(reading)
        elif dev_mem > 0 and dedicated > 0 and abs(dedicated - dev_mem) <= max(512 * 1024**2, dev_mem // 8):
            mem_matches.append(reading)
    matches = exact_matches or mem_matches
    return matches[0] if len(matches) == 1 else None


def _opencl_pci_address_impl(device):
    if not sys.platform.startswith('linux'):
        return None
    import ctypes
    try:
        extensions = device.extensions.split()
    except Exception:
        _LOG.debug('OpenCL device extensions unavailable', exc_info=True)
        return None
    khr, amd = 'cl_khr_pci_bus_info' in extensions, 'cl_amd_device_attribute_query' in extensions
    if (query := _opencl_device_query(device) if (khr or amd) else None) is None:
        return None
    if khr and query(0x410F, address := (ctypes.c_uint32 * 4)()):
        domain, bus, slot, function = address
        if bus <= 0xff and slot <= 0x1f and function <= 7:
            return domain, bus, slot, function
    if amd:
        class AmdTopology(ctypes.Structure):
            _fields_ = [('type', ctypes.c_uint32), ('unused', ctypes.c_uint8 * 17),
                        ('bus', ctypes.c_uint8), ('slot', ctypes.c_uint8), ('function', ctypes.c_uint8)]
        if query(0x4037, topology := AmdTopology()) and topology.type == 1 and topology.slot <= 0x1f and topology.function <= 7:
            return None, topology.bus, topology.slot, topology.function
    return None


def _drm_counter(device_path, name, base=10):
    try:
        return int((device_path / name).read_text(encoding='ascii'), base)
    except (OSError, ValueError):
        return None


def _linux_drm_free_vram_impl(device, *, drm_root='/sys/class/drm'):
    if _dev_attr(device, 'vendor_id', 0, int) != 0x1002:
        return None
    pci_address = _hook('_opencl_pci_address', _opencl_pci_address_impl)(device)
    if pci_address is None:
        if (dev_mem := _dev_attr(device, 'global_mem_size', 0, int)) <= 0:
            return None
        tol = max(256 * 1024**2, dev_mem // 8)
    else:
        domain, bus, slot, function = pci_address
        bdf = f':{bus:02x}:{slot:02x}.{function:x}'
        full_address = f'{domain:04x}{bdf}' if domain is not None else None
    try:
        entries = sorted(os.listdir(drm_root))
    except OSError:
        return None
    seen_devs, matches = set(), []
    for name in entries:
        if not (name.startswith('card') and name[4:].isdigit()):
            continue
        dev_dir = Path(drm_root) / name / 'device'
        real_dev = Path(os.path.realpath(os.fspath(dev_dir)))
        if real_dev in seen_devs:
            continue
        seen_devs.add(real_dev)
        if pci_address is not None and ((full_address is not None and real_dev.name != full_address)
                                        or (full_address is None and not real_dev.name.endswith(bdf))):
            continue
        vendor = _drm_counter(dev_dir, 'vendor', 16)
        if vendor is None and pci_address is not None:
            return None
        if vendor != 0x1002:
            continue
        total = _drm_counter(dev_dir, 'mem_info_vram_total')
        if pci_address is None and total is not None and total > 0 and abs(total - dev_mem) > tol:
            continue
        if matches:
            return None
        matches.append((dev_dir, total))
    if not matches:
        return None
    dev_dir, total = matches[0]
    used = _drm_counter(dev_dir, 'mem_info_vram_used') if (total is not None and total > 0) else None
    return (total - used, total) if (used is not None and 0 <= used <= total) else None


def _free_vram_impl(device):
    vid = _dev_attr(device, 'vendor_id', 0, int)
    if vid == 0x1002:
        try:
            if 'cl_amd_device_attribute_query' in getattr(device, 'extensions', '').split():
                free_kib = int(device.get_info(0x4039)[0])
                if 0 < free_kib * 1024 <= int(device.global_mem_size):
                    return free_kib * 1024, int(device.global_mem_size)
        except Exception:
            _LOG.debug('OpenCL AMD free memory query unavailable', exc_info=True)
    if vid == 0x10de and (nvml := _hook('_nvml_free_vram', _nvml_free_vram_impl)(device)) is not None:
        return nvml
    if sys.platform == 'win32' and (dxgi := _hook('_dxgi_free_vram', _dxgi_free_vram_impl)(device)) is not None:
        return dxgi
    if vid == 0x10de:
        try:
            res = subprocess.run(
                ['nvidia-smi', '--query-gpu=name,memory.free,memory.total', '--format=csv,noheader,nounits'],
                capture_output=True, text=True, timeout=3, check=True,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
            )
            matches, target_name, target_total = [], str(device.name).strip(), int(device.global_mem_size)
            for line in res.stdout.splitlines():
                name, free, total = (part.strip() for part in line.rsplit(',', 2))
                _match_vram(matches, name, int(free) * 1024 * 1024, int(total) * 1024 * 1024, target_name, target_total)
            if len(matches) == 1:
                return matches[0]
        except (OSError, ValueError, subprocess.SubprocessError):
            _LOG.debug('nvidia-smi VRAM probe failed', exc_info=True)
    return _hook('_linux_drm_free_vram', _linux_drm_free_vram_impl)(device) if sys.platform.startswith('linux') else None


def _cdiv(value, divisor):
    return (value + divisor - 1) // divisor


def _round_up(value, multiple):
    return ((value + multiple - 1) // multiple) * multiple


def _normalize_precision(value):
    from core.precision import normalize_precision
    return normalize_precision(value)


class _OpenClBufferPool:
    """Process-wide cache of OpenCL device buffers and pinned host staging.

    Buffers are handed out per ``(size bucket, memory flags)`` and returned by
    :func:`_release_buffers` instead of being destroyed, so consecutive renders
    reuse the same device allocations.  The cache is bounded by
    ``min(_POOL_MAX_BYTES, _POOL_VRAM_FRACTION * free VRAM)`` and drains itself
    on memory pressure and at process exit.
    """

    def __init__(self, cl, context, device=None, *, cap_bytes=None):
        self._cl, self._context, self._device = cl, context, device
        self._lock = Lock()
        self._free, self._order, self._queued = {}, deque(), set()
        self._free_bytes = 0
        self._cap = None if cap_bytes is None else max(0, int(cap_bytes))
        self._closed = False
        self._host_ring = [None] * _POOL_RING_SLOTS
        self._host_maps = []
        self._host_queue = None

    @property
    def closed(self):
        return self._closed

    @property
    def device(self):
        return self._device

    @device.setter
    def device(self, value):
        self._device = value

    @property
    def cached_bytes(self):
        with self._lock:
            return self._free_bytes

    def capacity(self):
        with self._lock:
            return self._capacity_locked()

    def _capacity_locked(self):
        if self._cap is not None:
            return self._cap
        free = None
        if self._device is not None:
            try:
                reading = _hook('_free_vram', _free_vram_impl)(self._device)
            except Exception:
                reading = None
            if reading:
                free = int(reading[0])
        if free is None and self._device is not None:
            free = int(getattr(self._device, 'global_mem_size', 0) or 0)
        self._cap = (_POOL_MAX_BYTES if free is None
                     else max(0, min(_POOL_MAX_BYTES, int(free * _POOL_VRAM_FRACTION))))
        return self._cap

    def acquire(self, context, flags, size=0, hostbuf=None):
        flags = int(flags)
        if hostbuf is not None:
            return self._cl.Buffer(context, flags, int(size or 0), hostbuf=hostbuf)
        need = max(1, int(size))
        bucket = _round_up(need, _POOL_BUCKET_BYTES)
        with self._lock:
            if not self._closed:
                buf = self._take_locked(bucket, flags, need)
                if buf is not None:
                    return buf
        try:
            buf = self._cl.Buffer(context, flags, need)
        except Exception:
            self.trim()
            raise
        self._tag(buf, bucket, flags)
        return buf

    def _take_locked(self, bucket, flags, need):
        for key in sorted(self._free):
            key_bucket, key_flags = key
            if key_flags != flags or key_bucket < bucket:
                continue
            entries = self._free[key]
            while entries:
                buf = entries.pop()
                size = int(getattr(buf, 'size', 0) or 0)
                self._free_bytes -= size
                if size < need:
                    buf._pool_state = 'released'
                    self._release_raw(buf)
                    continue
                if not entries:
                    del self._free[key]
                buf._pool_state = 'leased'
                return buf
            del self._free[key]
        return None

    def _tag(self, buf, bucket, flags):
        try:
            buf._pool = self
            buf._pool_bucket, buf._pool_flags, buf._pool_state = bucket, flags, 'leased'
        except AttributeError:
            pass

    def release(self, buf):
        if getattr(buf, '_pool', None) is not self:
            return False
        with self._lock:
            if getattr(buf, '_pool_state', None) != 'leased':
                return True
            size = int(getattr(buf, 'size', 0) or 0)
            if self._closed or size <= 0:
                buf._pool_state = 'released'
                self._release_raw(buf)
                return True
            cap = self._capacity_locked()
            if size > cap:
                buf._pool_state = 'released'
                self._release_raw(buf)
                return True
            while self._order and self._free_bytes + size > cap:
                if not self._evict_one_locked():
                    break
            if self._free_bytes + size > cap:
                buf._pool_state = 'released'
                self._release_raw(buf)
                return True
            key = (getattr(buf, '_pool_bucket', _POOL_BUCKET_BYTES), getattr(buf, '_pool_flags', 0))
            buf._pool_state = 'free'
            entries = self._free.setdefault(key, [])
            if not entries and key not in self._queued:
                self._order.append(key)
                self._queued.add(key)
            entries.append(buf)
            self._free_bytes += size
            return True

    def _evict_one_locked(self):
        while self._order:
            key = self._order.popleft()
            self._queued.discard(key)
            entries = self._free.get(key)
            if not entries:
                continue
            buf = entries.pop(0)
            if entries:
                self._order.append(key)
                self._queued.add(key)
            else:
                del self._free[key]
            self._free_bytes -= int(getattr(buf, 'size', 0) or 0)
            buf._pool_state = 'released'
            self._release_raw(buf)
            return True
        return False

    def trim(self):
        """Drop every cached device buffer (memory pressure)."""
        with self._lock:
            while self._evict_one_locked():
                pass

    def host_slot(self, slot, nbytes):
        """One of three reusable pinned host staging arrays, keyed by slot."""
        nbytes = max(1, int(nbytes))
        index = int(slot) % _POOL_RING_SLOTS
        with self._lock:
            if self._closed:
                return np.empty(nbytes, np.uint8)
            arr = self._host_ring[index]
            if arr is not None and arr.size >= nbytes:
                return arr[:nbytes]
            if arr is not None:
                self._drop_host_locked(arr)
            arr = self._pinned_locked(nbytes)
            self._host_ring[index] = arr
            return arr

    def _drop_host_locked(self, arr):
        for pos, (buf, mapped, queue) in enumerate(self._host_maps):
            if mapped is not arr:
                continue
            self._host_maps.pop(pos)
            self._unmap(buf, mapped, queue)
            return

    def _pinned_locked(self, nbytes):
        cl = self._cl
        try:
            if self._host_queue is None:
                queue = cl.CommandQueue(self._context, device=self._device) if self._device is not None else cl.CommandQueue(self._context)
                self._host_queue = queue
            flags = cl.mem_flags.ALLOC_HOST_PTR | cl.mem_flags.READ_WRITE
            buf = cl.Buffer(self._context, flags, nbytes)
            mapped, _ = cl.enqueue_map_buffer(
                self._host_queue, buf, cl.map_flags.READ | cl.map_flags.WRITE, 0,
                (nbytes,), np.uint8, order='C', is_blocking=True)
            self._host_maps.append((buf, mapped, self._host_queue))
            return mapped
        except Exception:
            _LOG.debug('Pinned host staging unavailable', exc_info=True)
            return np.empty(nbytes, np.uint8)

    @staticmethod
    def _unmap(buf, mapped, queue):
        try:
            base = getattr(mapped, 'base', None)
            if base is not None and hasattr(base, 'release'):
                base.release()
        except Exception:
            _LOG.debug('Pinned host unmap failed', exc_info=True)
        try:
            buf.release()
        except Exception:
            _LOG.debug('Pinned host buffer release failed', exc_info=True)

    @staticmethod
    def _release_raw(buf):
        try:
            buf.release()
        except Exception:
            _LOG.debug('OpenCL buffer release failed', exc_info=True)

    def close(self):
        """Release every cached buffer and pinned staging array."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            while self._evict_one_locked():
                pass
            for entries in self._free.values():
                for buf in entries:
                    buf._pool_state = 'released'
                    self._release_raw(buf)
            self._free.clear()
            self._order.clear()
            self._queued.clear()
            self._free_bytes = 0
            hosts, self._host_maps = self._host_maps, []
            self._host_ring = [None] * _POOL_RING_SLOTS
        for buf, mapped, queue in hosts:
            self._unmap(buf, mapped, queue)


class _PooledCL:
    """The pyopencl module with ``Buffer`` allocations served by a pool."""

    __slots__ = ('_cl', '_pool')

    def __init__(self, cl, pool):
        self._cl, self._pool = cl, pool

    def __getattr__(self, name):
        return getattr(self._cl, name)

    def Buffer(self, context, flags, size=0, hostbuf=None):
        return self._pool.acquire(context, flags, size, hostbuf=hostbuf)


def _register_pool_atexit():
    global _pool_atexit_registered
    if not _pool_atexit_registered:
        _pool_atexit_registered = True
        atexit.register(_shutdown_buffer_pools)


def _shutdown_buffer_pools():
    owner = _state_owner()
    with _context_lock:
        pools = getattr(owner, '_BUFFER_POOLS', None)
        if pools is None:
            return
        owner._BUFFER_POOLS = None
        items = list(pools.values())
    for pool in items:
        pool.close()


def _get_buffer_pool(cl, context, device=None):
    """The process-wide pool attached to ``context`` (created on demand)."""
    if context is None:
        return None
    real_cl = getattr(cl, '_cl', cl)
    owner = _state_owner()
    with _context_lock:
        pools = getattr(owner, '_BUFFER_POOLS', None)
        if pools is None:
            pools = owner._BUFFER_POOLS = {}
        pool = pools.get(id(context))
        if pool is None or pool.closed:
            pool = _OpenClBufferPool(real_cl, context, device)
            pools[id(context)] = pool
            _register_pool_atexit()
        elif device is not None and pool.device is None:
            pool.device = device
    return pool


_reflect_span = reflect_span
_gf_active_bounds = gf_bounds


def _reflect101_span(lo, hi, rad, n):
    return reflect_span(lo, hi, rad, n, reflect101=True)


def _upload_kind(dtype):
    return 'u8' if dtype == np.uint8 else ('u16' if dtype == np.uint16 else 'f32')


def _source_staging_bytes_common(frame, resized: bool, resized_bytes: int):
    from core.source_frames import frame_has_mapped_pixels, frame_resolution_bytes
    resolution = frame_resolution_bytes(frame)
    if frame_has_mapped_pixels(frame):
        resolution = max(resolution, frame.nbytes)
    if resized:
        return resolution + frame.nbytes * 4 + resized_bytes
    packed = 0 if isinstance(frame, np.ndarray) and frame.flags.c_contiguous else frame.nbytes
    return resolution + packed + frame.size * min(4, np.dtype(frame.dtype).itemsize)


def _gf_source_staging_bytes(frame, shape, img_resize):
    return _source_staging_bytes_common(frame, img_resize is not None, math.prod(shape) * 12)


def _gf_frame_upload_bytes(frame, shape, img_resize):
    height, width = shape[:2]
    if img_resize is not None:
        return height * width * 3 * 4
    channels = 1 if len(frame.shape) == 2 else int(frame.shape[2])
    return height * width * channels * min(4, np.dtype(frame.dtype).itemsize)


def _check_float_frame(raw):
    if raw.dtype.kind == 'f':
        if not np.isfinite(raw).all():
            raise GpuError('Non-finite floating-point frame uses CPU fallback')
        if float(np.min(raw)) < -255.0 or float(np.max(raw)) > 255.0:
            raise GpuError('Unbounded floating-point frame uses CPU fallback')


def _prepare_resized_f32(raw, img_resize, *, force_f32=False, interpolation=None):
    image = _ensure_color_image(np.ascontiguousarray(raw))
    del raw
    if force_f32 and image.dtype == np.uint16:
        image = image.astype(np.float32) * (255.0 / 65535.0)
    elif image.dtype == np.float64:
        image = image.astype(np.float32)
    resized = cv2.resize(image, img_resize, **({'interpolation': interpolation} if interpolation is not None else {}))
    del image
    return np.ascontiguousarray(resized, dtype=np.float32) if force_f32 else np.ascontiguousarray(resized)


def _validate_and_normalize_dtype(raw, height, width, label):
    if raw.ndim == 2:
        channels = 1
    elif raw.ndim == 3 and raw.shape[2] in (3, 4):
        channels = int(raw.shape[2])
    else:
        raise ValueError(f'Unsupported image shape: {raw.shape}')
    if raw.shape[:2] != (height, width):
        raise ValueError(f'{label} requires frames with matching shapes')
    dtype = np.float32 if raw.dtype == np.float64 else raw.dtype
    if dtype not in (np.uint8, np.uint16, np.float32):
        raise GpuError(f'Unsupported GPU pixel dtype: {raw.dtype}')
    return channels, dtype


def _admit_workspace(device, snapshot, host_budget, staging, need, largest, label):
    from core import resource_policy
    limit, unified_memory = int(device.global_mem_size) // 2, device.host_unified_memory
    if unified_memory:
        limit = min(limit, host_budget - staging)
    else:
        memory = _hook('_free_vram', _free_vram_impl)(device)
        if memory is None:
            raise GpuError(f'{label} free memory is unknown')
        limit = min(limit, resource_policy.vram_budget(replace(snapshot, free_vram=memory[0], total_vram=memory[1])))
    if need > limit or largest > int(device.max_mem_alloc_size):
        raise GpuError(f'{label} workspace exceeds the device budget')
    return limit, unified_memory


def _compute_ping_pong(device, count, need, upload_bytes, limit, host_budget,
                       staging, source_peak, *, cap6=False, enabled=True):
    unified_memory = device.host_unified_memory
    prefetch_budget = host_budget - need if unified_memory else host_budget
    if not enabled:
        return prefetch_budget, 0, False
    fn = _prefetch_slots_cap6 if cap6 else _hook('_prefetch_window', _prefetch_window_impl)
    prefetch_slots = fn(prefetch_budget, staging, source_peak, count)
    ping_pong = (
        count >= 2 and (need + upload_bytes) <= limit
        and (staging + prefetch_slots * source_peak + 2 * upload_bytes
             + (upload_bytes if unified_memory else 0)) <= prefetch_budget
    )
    return prefetch_budget, prefetch_slots, ping_pong


class _SlotRing:
    def __init__(self, cl, q, src_bufs, ping_pong, uploader, cancel_fn):
        self.cl, self.q, self.src_bufs = cl, q, src_bufs
        self.ping_pong, self.uploader, self.cancel_fn = ping_pong, uploader, cancel_fn
        self.events, self.hosts = [None, None], [None, None]

    def begin(self, step_pos, host_src, *, already_on_gpu=False):
        slot = 0 if already_on_gpu else (step_pos & 1 if self.ping_pong else 0)
        prev_ev = self.events[slot]
        if not already_on_gpu and prev_ev is not None and (self.uploader is None or not self.uploader.separate_queue):
            _wait_event(prev_ev, self.cancel_fn)
            self.events[slot] = self.hosts[slot] = prev_ev = None
        self.cancel_fn()
        src_buf = self.src_bufs[slot]
        if already_on_gpu:
            return slot, src_buf, None, None
        if self.uploader is not None:
            upload = self.uploader.upload(slot, src_buf, host_src, wait_for=_event_wait_list(prev_ev), cancel=self.cancel_fn)
            return slot, src_buf, (_event_wait_list(upload) if self.uploader.separate_queue else None), upload
        upload = self.cl.enqueue_copy(self.q, src_buf, async_upload_view(host_src), is_blocking=False)
        return slot, src_buf, None, upload

    def end(self, slot, event, host_refs, *, keep_pinned_only=False):
        if self.ping_pong and event is not None and hasattr(event, 'wait'):
            if hasattr(self.q, 'flush'):
                self.q.flush()
            self.events[slot] = event
            self.hosts[slot] = (host_refs[-1],) if (keep_pinned_only and self.uploader is not None and self.uploader.pinned) else host_refs
            return True
        self.q.finish()
        return False

    def wait_slot(self, slot):
        if self.events[slot] is not None:
            _wait_event(self.events[slot], self.cancel_fn)
            self.events[slot] = None
        self.hosts[slot] = None

    def finish_pass(self):
        if self.ping_pong:
            if self.uploader is not None:
                self.uploader.finish(self.cancel_fn)
            for slot in (0, 1):
                self.wait_slot(slot)
            self.q.finish()


def _readback_chunks(cl, q, dst_buf, flat_out, total_items, chunk_items,
                    kernel, run_fn, src_buf, should_cancel, extra_args=()):
    for start in range(0, total_items, chunk_items):
        _check_cancel(should_cancel)
        cnt = min(chunk_items, total_items - start)
        run_fn(kernel, cnt, src_buf, dst_buf, np.int32(start), np.int32(cnt), *extra_args)
        cl.enqueue_copy(q, flat_out[start:start + cnt], dst_buf, is_blocking=True)


class GpuBase:
    _invalidate_cache = staticmethod(_invalidate_shared_context)

    def _init_device(self, cache, label, *, min_wg=0, min_local=0, discover_only=False, variant=None):
        try:
            import pyopencl as cl
        except (ImportError, OSError) as exc:
            raise GpuError('OpenCL loader unavailable' if discover_only else f'{label} initialization failed') from exc
        try:
            device = _hook('_device', _device_impl)(cl)
            if device is None:
                raise GpuError('No available OpenCL GPU')
            if min_wg and int(device.max_work_group_size) < min_wg:
                raise GpuError(f'OpenCL GPU lacks required {min_wg}-thread workgroups or local memory')
            if min_local and int(device.local_mem_size) < min_local:
                raise GpuError('OpenCL GPU lacks required workgroup local memory')
            self.cl, self.device, self.device_name, self.mf = cl, device, opencl_device_name(device), cl.mem_flags
            if not discover_only:
                built = cache.get_or_build(cl, device, variant)
                self.ctx, self.q, self.k = built[:3]
                if len(built) > 3:
                    self._tiled_transpose = built[3]
                self.tq = _get_transfer_queue(cl, device, self.ctx)
                self._buffer_pool = _get_buffer_pool(cl, self.ctx, device)
                if self._buffer_pool is not None:
                    # Route this instance's buffer allocations through the pool.
                    self.cl = _PooledCL(cl, self._buffer_pool)
        except GpuError:
            raise
        except Exception as exc:
            raise GpuError(f'{label} initialization failed') from exc

    def _run(self, kernel, gsize, *args, lsize=None, wait_for=None):
        return _enqueue_kernel(kernel, self.q, gsize if isinstance(gsize, tuple) else (gsize,),
                               (lsize,) if isinstance(lsize, int) else lsize, *args, wait_for=wait_for)

    def _buffer(self, size, flags, hostbuf=None):
        """Allocate (or reuse) a device buffer from the process-wide pool."""
        return self.cl.Buffer(self.ctx, flags, int(size), hostbuf=hostbuf)

    def _release_buffer(self, buf):
        _release_buffers(buf)

    def _host_staging(self, slot, nbytes):
        """A reusable pinned host staging array for an upload ring slot."""
        pool = getattr(self, '_buffer_pool', None)
        return pool.host_slot(slot, nbytes) if pool is not None else np.empty(int(nbytes), np.uint8)

    def _drain_queue(self):
        ctx, tq, q = getattr(self, 'ctx', None), getattr(self, 'tq', None), getattr(self, 'q', None)
        if tq is not None and tq is not q:
            _drain_command_queue(tq, ctx, self._invalidate_cache)
        if q is not None:
            _drain_command_queue(q, ctx, self._invalidate_cache)

    def _execute_locked(self, should_cancel, fn, label):
        class CallbackFailure(BaseException):
            pass

        def wrap_cb(cb):
            if cb is None:
                return None

            def wrapped(*args):
                try:
                    cb(*args)
                except BaseException as exc:
                    raise CallbackFailure() from exc
            return wrapped

        while not _device_lock.acquire(timeout=0.1):
            _check_cancel(should_cancel)
        try:
            _check_cancel(should_cancel)
            try:
                return fn(wrap_cb)
            except CallbackFailure as exc:
                self._drain_queue()
                raise exc.__cause__
            except (self.cl.Error, MemoryError) as exc:
                self._invalidate_cache(getattr(self, 'ctx', None))
                self._drain_queue()
                raise GpuError(f'{label} execution failed') from exc
            except BaseException:
                self._drain_queue()
                raise
        finally:
            self.k = self.tq = self.q = self.ctx = None
            _device_lock.release()
