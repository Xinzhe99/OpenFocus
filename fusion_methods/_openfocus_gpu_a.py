"""OpenFocus A GPU fusion (opt-in via use_gpu=True on openfocus_a_impl).

Device-resident port of OpenFocus A's default (hard) fusion: a Weber
brightness-normalized Burt-pyramid focus response with optional separable
exponential IIR smoothing, and a streaming running-max power-weighted pixel average
that mirrors the CPU kernels in fusion_methods/openfocus_a.py.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from fusion_methods import _frame_prefetch
from fusion_methods._openfocus_gpu import _run_transpose
from fusion_methods._openfocus_gpu_base import (
    _PREVIEW_KERNEL,
    _READBACK_BUFFER_BYTES,
    _WORKSPACE_RESERVE_BYTES,
    GpuBase,
    GpuError,
    ModuleProgramCache,
    _PinnedUploader,
    _PreviewPlaneReader,
    _SlotRing,
    _admit_workspace,
    _compute_ping_pong,
    _prepare_gpu_upload,
    _release_buffers,
)
from fusion_methods._openfocus_pixels import frame_codes
from fusion_methods.openfocus_a import _a_gamma_curve
from fusion_methods.openfocus_ab import _check_cancel
from fusion_methods.openfocus_depth import _weight

_KERNEL_NAMES = (
    'a_gray_u8', 'a_gray_u16', 'a_gray_f32', 'a_gray_n8', 'a_gray_n16',
    'a_hgray_vert_u8', 'a_hgray_vert_u16', 'a_hgray_vert_f32', 'a_hgray_vert_n8', 'a_hgray_vert_n16',
    'a_hgray_horiz',
    'a_activity', 'transpose_u16', 'filt',
    'a_wavg_u8', 'a_wavg_u16', 'a_wavg_f32', 'a_wavg_n8', 'a_wavg_n16',
    'a_wavg_u8_bgr_rev', 'a_wavg_u16_bgr_rev', 'a_wavg_f32_bgr_rev', 'a_wavg_n8_bgr_rev', 'a_wavg_n16_bgr_rev',
    'a_finalize_f32', 'a_finalize_u8', 'sample_focus_plane',
)

_PROGRAM_CACHE = None

_A_K = r'''
#pragma OPENCL FP_CONTRACT OFF

#define A_INV257 (1.0f / 257.0f)
#define A_CURVE_LAST 999
#define PIX_F32(x) ((float)(x))
#define PIX_U16(x) ((float)(x) * A_INV257)
#define PIX_N8(x) (clamp(rint((float)(x) * 255.0f), 0.0f, 255.0f))
#define PIX_N16(x) (clamp(rint((float)(x) * 65535.0f), 0.0f, 65535.0f) * A_INV257)

#define U16_FROM_U8(x) ((uint)(x) << 8)
#define U16_FROM_U16(x) ((uint)(x))
#define U16_FROM_F32(x) ((uint)clamp(rint((float)(x) * 257.0f), 0.0f, 65535.0f))
#define U16_FROM_N8(x) ((uint)clamp(rint((float)(x) * 255.0f), 0.0f, 255.0f) << 8)
#define U16_FROM_N16(x) ((uint)clamp(rint((float)(x) * 65535.0f), 0.0f, 65535.0f))

#define DEFINE_A_GRAY(NAME, PIXEL_T, U16_CONV) \
__kernel void NAME(__global const PIXEL_T* src, __global ushort* out, \
                   const int H, const int W, const int C, const int rev) \
{ \
    int x = get_global_id(0), y = get_global_id(1); \
    if (x >= W || y >= H) return; \
    size_t k = (size_t)y * W + x; \
    uint gray; \
    if (C == 1) { \
        gray = U16_CONV(src[k]); \
    } else { \
        size_t base = k * (size_t)C; \
        int first = (rev && C == 3) ? 2 : 0, last = (rev && C == 3) ? 0 : 2; \
        uint total = U16_CONV(src[base + first]) + U16_CONV(src[base + 1]); \
        if (C >= 3) total += U16_CONV(src[base + last]); \
        gray = total / 3u; \
    } \
    out[k] = (ushort)min(gray, 65535u); \
}

DEFINE_A_GRAY(a_gray_u8, uchar, U16_FROM_U8)
DEFINE_A_GRAY(a_gray_u16, ushort, U16_FROM_U16)
DEFINE_A_GRAY(a_gray_f32, float, U16_FROM_F32)
DEFINE_A_GRAY(a_gray_n8, float, U16_FROM_N8)
DEFINE_A_GRAY(a_gray_n16, float, U16_FROM_N16)

static inline uint a_depth_gray_u8(__global const uchar* src, size_t k, int C)
{
    if (C == 1) return (uint)src[k] << 8;
    size_t base = k * (size_t)C;
    if (C == 2) {
        uint total = (uint)src[base] + (uint)src[base + 1];
        return (total / 3u) * 256u;
    }
    uint total = (uint)src[base] + (uint)src[base + 1] + (uint)src[base + 2];
    return total * 85u;
}

static inline uint a_depth_gray_u16(__global const ushort* src, size_t k, int C)
{
    if (C == 1) return (uint)src[k];
    size_t base = k * (size_t)C;
    if (C == 2) {
        uint total = (uint)src[base] + (uint)src[base + 1];
        return total / 3u;
    }
    uint total = (uint)src[base] + (uint)src[base + 1] + (uint)src[base + 2];
    return (total * 85u) >> 8;
}

static inline uint a_depth_gray_n8(__global const float* src, size_t k, int C)
{
    if (C == 1) return (uint)clamp(rint(src[k] * 255.0f), 0.0f, 255.0f) << 8;
    size_t base = k * (size_t)C;
    if (C == 2) {
        uint total = (uint)clamp(rint(src[base] * 255.0f), 0.0f, 255.0f)
                   + (uint)clamp(rint(src[base + 1] * 255.0f), 0.0f, 255.0f);
        return (total / 3u) * 256u;
    }
    uint total = (uint)clamp(rint(src[base] * 255.0f), 0.0f, 255.0f)
               + (uint)clamp(rint(src[base + 1] * 255.0f), 0.0f, 255.0f)
               + (uint)clamp(rint(src[base + 2] * 255.0f), 0.0f, 255.0f);
    return total * 85u;
}

static inline uint a_depth_gray_n16(__global const float* src, size_t k, int C)
{
    if (C == 1) return (uint)clamp(rint(src[k] * 65535.0f), 0.0f, 65535.0f);
    size_t base = k * (size_t)C;
    if (C == 2) {
        uint total = (uint)clamp(rint(src[base] * 65535.0f), 0.0f, 65535.0f)
                   + (uint)clamp(rint(src[base + 1] * 65535.0f), 0.0f, 65535.0f);
        return total / 3u;
    }
    uint total = (uint)clamp(rint(src[base] * 65535.0f), 0.0f, 65535.0f)
               + (uint)clamp(rint(src[base + 1] * 65535.0f), 0.0f, 65535.0f)
               + (uint)clamp(rint(src[base + 2] * 65535.0f), 0.0f, 65535.0f);
    return (total * 85u) >> 8;
}

static inline uint a_float_gray(__global const float* src, size_t k, int C)
{
    if (C == 1) return (uint)clamp(rint(src[k] * 257.0f), 0.0f, 65535.0f);
    size_t base = k * (size_t)C;
    uint total = (uint)clamp(rint(src[base] * 257.0f), 0.0f, 65535.0f)
               + (uint)clamp(rint(src[base + 1] * 257.0f), 0.0f, 65535.0f);
    if (C >= 3) total += (uint)clamp(rint(src[base + 2] * 257.0f), 0.0f, 65535.0f);
    return total / 3u;
}

#define A_GRAY_U8(src, k, C) a_depth_gray_u8(src, k, C)
#define A_GRAY_U16(src, k, C) a_depth_gray_u16(src, k, C)
#define A_GRAY_F32(src, k, C) a_float_gray(src, k, C)
#define A_GRAY_N8(src, k, C) a_depth_gray_n8(src, k, C)
#define A_GRAY_N16(src, k, C) a_depth_gray_n16(src, k, C)

#define DEFINE_A_HGRAY_VERT(NAME, PIXEL_T, GRAY_FN) \
__kernel void NAME(__global const PIXEL_T* src, __global float* scratch, \
                 __global const int* vidx, __global const float* vwt, __global const int* vcnt, \
                 const int W, const int C, const int OH) \
{ \
    int x = get_global_id(0), y = get_global_id(1); \
    if (x >= W || y >= OH) return; \
    float acc = 0.0f; \
    int n = (int)vcnt[y]; \
    for (int t = 0; t < n; ++t) { \
        int sy = vidx[y * 8 + t]; \
        size_t k = (size_t)sy * W + x; \
        uint gray = GRAY_FN(src, k, C); \
        acc = fma(vwt[y * 8 + t], (float)gray, acc); \
    } \
    scratch[(size_t)y * W + x] = acc; \
}

DEFINE_A_HGRAY_VERT(a_hgray_vert_u8, uchar, A_GRAY_U8)
DEFINE_A_HGRAY_VERT(a_hgray_vert_u16, ushort, A_GRAY_U16)
DEFINE_A_HGRAY_VERT(a_hgray_vert_f32, float, A_GRAY_F32)
DEFINE_A_HGRAY_VERT(a_hgray_vert_n8, float, A_GRAY_N8)
DEFINE_A_HGRAY_VERT(a_hgray_vert_n16, float, A_GRAY_N16)

__kernel void a_hgray_horiz(__global const float* scratch, __global ushort* out,
                            __global const int* hidx, __global const float* hwt, __global const int* hcnt,
                            const int OH, const int OW, const int SW)
{
    int x = get_global_id(0), y = get_global_id(1);
    if (x >= OW || y >= OH) return;
    float acc = 0.0f;
    int n = (int)hcnt[x];
    for (int t = 0; t < n; ++t)
        acc = fma(hwt[x * 8 + t], scratch[(size_t)y * SW + hidx[x * 8 + t]], acc);
    float rounded = acc + 0.5f;
    out[(size_t)y * OW + x] = (ushort)clamp(rounded, 0.0f, 65535.0f);
}

__kernel void a_activity(__global const ushort* gray, __global const ushort* fine,
                         __global ushort* out, const ulong n)
{
    size_t i = get_global_id(0);
    if (i >= n) return;
    ulong g = (ulong)gray[i], f = (ulong)fine[i];
    ulong maximum = max(g, f);
    ulong denom = ((maximum * 100ul * 0x80008001ul) >> 32) >> 15;
    ulong diff = g > f ? g - f : f - g;
    out[i] = (ushort)min(65535ul, (110ul * diff) / (denom + 10ul));
}

static inline float a_interp_curve(__global const float* curve, float x)
{
    float xf = clamp(x, 0.0f, 1.0f);
    float pos = xf * (float)A_CURVE_LAST;
    int ix = (int)pos;
    if (ix >= A_CURVE_LAST) return curve[A_CURVE_LAST];
    float delta = pos - (float)ix;
    if (delta == 0.0f) return curve[ix];
    return (1.0f - delta) * curve[ix] + delta * curve[ix + 1];
}

static inline float a_conv_u8(uchar x, int u8d)
{
    return u8d ? (float)((uint)(x) << 8) : (float)x;
}

static inline float a_conv_u16(ushort x, int u8d)
{
    (void)u8d;
    return (float)x * A_INV257;
}

static inline float a_conv_f32(float x, int u8d)
{
    return u8d ? ((float)x * 256.0f) : (float)x;
}

static inline float a_conv_n8(float x, int u8d)
{
    float v = clamp(rint(x * 255.0f), 0.0f, 255.0f);
    return u8d ? (v * 256.0f) : v;
}

static inline float a_conv_n16(float x, int u8d)
{
    (void)u8d;
    return clamp(rint(x * 65535.0f), 0.0f, 65535.0f) * A_INV257;
}

#define DEFINE_A_WAVG(NAME, PIXEL_T, CONV, BGR_REV) \
__kernel void NAME(__global const PIXEL_T* image, __global const ushort* opacity, \
                   __global const float* curve, \
                   __global float* max_score, __global float* weight_sum, __global float* accumulated, \
                   const int H, const int W, const int C, const int first, \
                   const int OH, const int OW, const int use_half, const int u8_domain) \
{ \
    int x = get_global_id(0), y = get_global_id(1); \
    if (x >= W || y >= H) return; \
    size_t k = (size_t)y * W + x; \
    float cur; \
    if (use_half) { \
        float sx = fmin((float)x * 0.5f, (float)OW - 1.001f); \
        float sy = fmin((float)y * 0.5f, (float)OH - 1.001f); \
        sx = fmax(sx, 0.0f); sy = fmax(sy, 0.0f); \
        int ix = (int)sx, iy = (int)sy; \
        int ix1 = min(ix + 1, OW - 1), iy1 = min(iy + 1, OH - 1); \
        int dx = (int)((sx - (float)ix) * 256.0f); \
        int dy = (int)((sy - (float)iy) * 256.0f); \
        int idx = 256 - dx, idy = 256 - dy; \
        ulong v00 = (ulong)opacity[(size_t)iy  * OW + ix ]; \
        ulong v01 = (ulong)opacity[(size_t)iy  * OW + ix1]; \
        ulong v10 = (ulong)opacity[(size_t)iy1 * OW + ix ]; \
        ulong v11 = (ulong)opacity[(size_t)iy1 * OW + ix1]; \
        ulong top = v00 * (ulong)idx + v01 * (ulong)dx; \
        ulong bot = v10 * (ulong)idx + v11 * (ulong)dx; \
        ulong cur_i = (top * (ulong)idy + bot * (ulong)dy) >> 16; \
        cur = (float)cur_i; \
    } else { \
        cur = (float)opacity[(size_t)y * W + x]; \
    } \
    if (first) { \
        max_score[k] = cur; \
        weight_sum[k] = 1.0f; \
        for (int c = 0; c < C; ++c) { \
            size_t sidx = (BGR_REV && C == 3) ? (k * 3 + (2 - c)) : (k * C + c); \
            accumulated[k * C + c] = CONV(image[sidx], u8_domain); \
        } \
        return; \
    } \
    float old = max_score[k]; \
    if (cur < old) { \
        float w = a_interp_curve(curve, cur / old); \
        if (w <= 0.0f) return; \
        weight_sum[k] += w; \
        for (int c = 0; c < C; ++c) { \
            size_t sidx = (BGR_REV && C == 3) ? (k * 3 + (2 - c)) : (k * C + c); \
            accumulated[k * C + c] += w * CONV(image[sidx], u8_domain); \
        } \
        return; \
    } \
    float decay = (cur == 0.0f) ? 1.0f : a_interp_curve(curve, old / cur); \
    weight_sum[k] = weight_sum[k] * decay + 1.0f; \
    for (int c = 0; c < C; ++c) { \
        size_t sidx = (BGR_REV && C == 3) ? (k * 3 + (2 - c)) : (k * C + c); \
        accumulated[k * C + c] = accumulated[k * C + c] * decay + CONV(image[sidx], u8_domain); \
    } \
    max_score[k] = cur; \
}

DEFINE_A_WAVG(a_wavg_u8, uchar, a_conv_u8, 0)
DEFINE_A_WAVG(a_wavg_u16, ushort, a_conv_u16, 0)
DEFINE_A_WAVG(a_wavg_f32, float, a_conv_f32, 0)
DEFINE_A_WAVG(a_wavg_n8, float, a_conv_n8, 0)
DEFINE_A_WAVG(a_wavg_n16, float, a_conv_n16, 0)
DEFINE_A_WAVG(a_wavg_u8_bgr_rev, uchar, a_conv_u8, 1)
DEFINE_A_WAVG(a_wavg_u16_bgr_rev, ushort, a_conv_u16, 1)
DEFINE_A_WAVG(a_wavg_f32_bgr_rev, float, a_conv_f32, 1)
DEFINE_A_WAVG(a_wavg_n8_bgr_rev, float, a_conv_n8, 1)
DEFINE_A_WAVG(a_wavg_n16_bgr_rev, float, a_conv_n16, 1)

__kernel void a_finalize_f32(__global const float* accumulated, __global const float* weight_sum,
                             __global float* out, const int start, const int n, const int C,
                             const int u8_domain)
{
    int i = get_global_id(0);
    if (i >= n) return;
    size_t sample = (size_t)start + i;
    float val = accumulated[sample] / fmax(weight_sum[sample / C], 1e-12f);
    ushort q = (ushort)clamp(val, 0.0f, 65535.0f);
    if (u8_domain) out[i] = (float)(q >> 8);
    else out[i] = val;
}

__kernel void a_finalize_u8(__global const float* accumulated, __global const float* weight_sum,
                             __global uchar* out, const int start, const int n, const int C)
{
    int i = get_global_id(0);
    if (i >= n) return;
    size_t sample = (size_t)start + i;
    float val = accumulated[sample] / fmax(weight_sum[sample / C], 1e-12f);
    ushort q = (ushort)clamp(val, 0.0f, 65535.0f);
    out[i] = (uchar)(q >> 8);
}
'''

_CACHE = ModuleProgramCache(
    globals(), _KERNEL_NAMES, lambda _opts: _A_K + _PREVIEW_KERNEL.format(type='float'),
    filter_program=True,
)
_get_or_build_program = _CACHE.get_or_build
_invalidate_program_cache = _CACHE.invalidate


def _source_staging_bytes(frame, shape, img_resize, native_upload):
    from core.source_frames import SourceFrame, frame_has_mapped_pixels, frame_resolution_bytes

    resolution = frame_resolution_bytes(frame)
    if frame_has_mapped_pixels(frame):
        resolution = max(resolution, frame.nbytes)
    if native_upload:
        is_packed = ((isinstance(frame, np.ndarray) and frame.flags.c_contiguous)
                     or (type(frame) is SourceFrame and frame._rgb_tiff_offset is None))
        return resolution + (0 if is_packed else frame.nbytes) + frame.nbytes
    source_strip = min(frame.shape[0], 128) * math.prod(frame.shape[1:])
    samples = math.prod(shape)
    conversion = frame.size * 4
    if img_resize is not None:
        source_strip = max(source_strip, min(shape[0], 128) * math.prod(shape[1:]))
        conversion = 8 * (frame.size + samples)
    return resolution + max(samples * 8, conversion + source_strip * 16)


def _a_upload_pixels(raw, img_resize):
    """Float32 [0, 255] pixels mirroring openfocus_ab._prepare_frame conversions."""
    if img_resize is None:
        if raw.dtype == np.uint8:
            return raw.astype(np.float32)
        if raw.dtype == np.uint16:
            return raw.astype(np.float32) * np.float32(255.0 / 65535.0)
        return np.asarray(raw, np.float32)
    width, height = img_resize
    if raw.dtype == np.uint8:
        return cv2.resize(raw, (int(width), int(height)), interpolation=cv2.INTER_AREA)
    if raw.dtype == np.uint16:
        raw = raw.astype(np.float32) * np.float32(255.0 / 65535.0)
    return cv2.resize(np.asarray(raw, np.float32), (int(width), int(height)), interpolation=cv2.INTER_AREA)


class GpuA(GpuBase):
    """Device-resident OpenFocus A fusion with Weber-normalized responses."""

    _invalidate_cache = staticmethod(_invalidate_program_cache)

    def __init__(self):
        self._init_device(_CACHE, 'OpenCL GPU A')

    def _run(self, kernel, gsize, *args, lsize=None, wait_for=None, pad=True):
        return super()._run(kernel, gsize, *args, lsize=lsize, wait_for=wait_for, pad=pad)

    def fuse(self, frames, img_resize, radius, should_cancel=None, progress_callback=None,
             *, blend_smoothing=4.0, live_preview=None, device_ingest=None, device_epilogue=None):
        def body(wrap_cb):
            args = (frames, img_resize, radius, should_cancel, wrap_cb(progress_callback))
            kwargs = {'blend_smoothing': blend_smoothing}
            if live_preview is not None:
                kwargs['live_preview'] = live_preview
            if device_ingest is not None:
                kwargs['device_ingest'] = device_ingest
            if device_epilogue is not None:
                kwargs['device_epilogue'] = device_epilogue
            return self._fuse_locked(*args, **kwargs)
        return self._execute_locked(should_cancel, body, 'OpenCL GPU A')

    def _filt(self, src, dst, first, h, w, count, q, t):
        self._run(self.k['filt'], (w,), src, dst, first,
                  np.int32(h), np.int32(w), np.int32(count), np.uint32(q), np.uint32(t), pad=True)

    def _filter_u16(self, src, dst, scratch, trans, h, w, config):
        """Device-side bidirectional exponential IIR filter (axis 1 then axis 0)."""
        if config is None:
            if dst is not src:
                self.cl.enqueue_copy(self.q, dst, src)
            return
        count_h, count_v, q, t = config
        _run_transpose(self.q, self.k['transpose_u16'], self._tiled_transpose, src, trans, w, h)
        self._filt(trans, scratch, scratch, w, h, count_h, q, t)
        _run_transpose(self.q, self.k['transpose_u16'], self._tiled_transpose, scratch, trans, h, w)
        self._filt(trans, dst, scratch, h, w, count_v, q, t)

    def _fuse_locked(self, frames, img_resize, radius, should_cancel, progress_callback,
                     *, blend_smoothing=4.0, live_preview=None, device_ingest=None, device_epilogue=None):
        from core import resource_policy
        from core.source_frames import (
            resolve_frame, without_source_cache_growth, without_storing_resolved_frames,
        )

        shape = frames[0].shape
        if img_resize is not None:
            tail = () if len(shape) == 2 or shape[2] == 1 else shape[2:]
            shape = (int(img_resize[1]), int(img_resize[0])) + tail
        height, width = int(shape[0]), int(shape[1])
        if min(height, width) < 1:
            raise GpuError('OpenFocus A GPU requires non-empty frames')
        channels = 1 if len(shape) == 2 else int(shape[2])
        n, total = height * width, len(frames)
        if progress_callback is not None:
            progress_callback(0, total)
        _check_cancel(should_cancel)

        is_u8 = all(getattr(source, 'dtype', None) == np.uint8 for source in frames)
        device_path = (
            device_ingest is not None and device_ingest.chain is not None
            and img_resize is None and channels <= 4
            and device_ingest.dst_shape(height, width) == (height, width)
        )
        from fusion_methods._gpu_ingest_helper import require_streaming_device_path
        require_streaming_device_path(device_ingest, device_path, 'OpenFocus A')
        device_base_index = (device_epilogue.base_frame_index
                             if device_path and device_epilogue is not None else None)
        native_upload = img_resize is None
        snapshot = resource_policy.probe_memory()
        host_budget = resource_policy.ram_ceiling(snapshot)
        samples = n * channels
        raw_shape = None
        if device_path and device_ingest.passthrough:
            from core._device_ingest_handoff import raw_source_shape
            raw_shape = max((rs for s in frames if (rs := raw_source_shape(s)) is not None),
                            key=lambda hw: hw[0] * hw[1], default=None)
            if raw_shape is None or raw_shape == (height, width):
                raw_shape = None  # passthrough uploads the raw frame; no crop needs no extra slot
        out_dtype = np.dtype((device_epilogue.out_dtype if device_path and device_epilogue is not None
                              else (np.uint8 if is_u8 else np.float32)))
        out_bytes = samples * out_dtype.itemsize
        readback_bytes = min(out_bytes, _READBACK_BUFFER_BYTES)
        passthrough_active = bool(device_path and device_ingest.passthrough)
        if passthrough_active:
            from core._device_ingest_handoff import passthrough_source_bytes
        source_peak = 0
        for frame in frames:
            _check_cancel(should_cancel)
            use_native = native_upload and frame.dtype in (np.uint8, np.uint16)
            if passthrough_active and use_native:
                source_peak = max(source_peak, passthrough_source_bytes(frame))
            else:
                source_peak = max(source_peak, _source_staging_bytes(frame, shape, img_resize, use_native))
        staging = max(source_peak, out_bytes + readback_bytes) + _WORKSPACE_RESERVE_BYTES
        if staging > host_budget:
            raise GpuError(f'OpenFocus A GPU staging exceeds the host memory budget '
                           f'({staging >> 20} MiB needed, {host_budget >> 20} MiB available)')

        use_half = min(height, width) >= 2
        focus_h = height // 2 if use_half else height
        focus_w = width // 2 if use_half else width
        focus_n = focus_h * focus_w
        extent = np.float32(max(focus_h, focus_w))
        r_param = float(np.float64(max(1, int(radius))) * np.float64(np.float32(0.075)))
        fine_r = np.float32(extent * np.float32(r_param * 0.5) / np.float32(100))
        coarse_r = np.float32(extent * np.float32(r_param * 2.0) / np.float32(100))

        def _make_filt_cfg(r):
            if r <= 0:
                return None
            q = int(_weight(r))
            return (max(1, min(int(r), focus_w)), max(1, min(int(r), focus_h)), q, (4096 - q) >> 1)

        fine_cfg = _make_filt_cfg(fine_r)
        coarse_cfg = _make_filt_cfg(coarse_r)
        curve_arr = np.ascontiguousarray(_a_gamma_curve(blend_smoothing), dtype=np.float32)

        if raw_shape is not None:
            src_bytes = raw_shape[0] * raw_shape[1] * channels * (1 if native_upload and is_u8 else 2)
        elif device_path:
            src_bytes = samples * (1 if is_u8 else 2)
        elif (img_resize is not None
              or any(getattr(source, 'dtype', None) not in (np.uint8, np.uint16) for source in frames)):
            src_bytes = samples * 4
        else:
            src_bytes = samples * (1 if is_u8 else 2)
        from fusion_methods._openfocus_gpu_post import device_workspace_sizes
        ws = device_workspace_sizes(device_ingest if device_path else None,
                                    device_epilogue if device_path else None,
                                    height, width, channels, 2)
        base_small_bytes = ws[3] if len(ws) > 3 else 0
        if use_half:
            focus_buf_bytes = (4 * focus_n * 2 + focus_h * width * 4
                               + (focus_h + focus_w) * 68)
        else:
            focus_buf_bytes = 4 * focus_n * 2
        need = (focus_buf_bytes + n * 4 * 2 + curve_arr.nbytes
                + n * channels * 4 + max(src_bytes, readback_bytes) + sum(ws)
                + _WORKSPACE_RESERVE_BYTES)
        largest_focus = focus_h * width * 4 if use_half else 0
        limit, _ = _admit_workspace(self.device, snapshot, host_budget, staging, need,
                                    max(max(ws, default=0), n * channels * 4, n * 4, largest_focus),
                                    'OpenFocus A GPU')

        gray_buf = blur_buf = scratch_buf = trans_buf = vscratch_buf = curve_buf = None
        vidx_buf = vwt_buf = vcnt_buf = hidx_buf = hwt_buf = hcnt_buf = None
        max_buf = wsum_buf = accum_buf = dst_buf = None
        device_work = device_codes = base_small = out_dev = None
        src_bufs = ()
        reader = prepared_iter = uploader = None
        in_flight = False
        try:
            focus_alloc = max(1, focus_n * 2)
            gray_buf = self.cl.Buffer(self.ctx, self.mf.READ_WRITE, focus_alloc)
            blur_buf = self.cl.Buffer(self.ctx, self.mf.READ_WRITE, focus_alloc)
            scratch_buf = self.cl.Buffer(self.ctx, self.mf.READ_WRITE, focus_alloc)
            trans_buf = self.cl.Buffer(self.ctx, self.mf.READ_WRITE, focus_alloc)
            if use_half:
                from fusion_methods._openfocus_axes import half_gray_axes
                vscratch_buf = self.cl.Buffer(self.ctx, self.mf.READ_WRITE, max(1, focus_h * width * 4))
                vertical, horizontal = half_gray_axes(height, width)
                vidx_buf = self.cl.Buffer(self.ctx, self.mf.READ_ONLY | self.mf.COPY_HOST_PTR,
                                         hostbuf=np.ascontiguousarray(vertical.indices, np.int32))
                vwt_buf = self.cl.Buffer(self.ctx, self.mf.READ_ONLY | self.mf.COPY_HOST_PTR,
                                        hostbuf=np.ascontiguousarray(vertical.weights, np.float32))
                vcnt_buf = self.cl.Buffer(self.ctx, self.mf.READ_ONLY | self.mf.COPY_HOST_PTR,
                                         hostbuf=np.ascontiguousarray(vertical.counts, np.int32))
                hidx_buf = self.cl.Buffer(self.ctx, self.mf.READ_ONLY | self.mf.COPY_HOST_PTR,
                                         hostbuf=np.ascontiguousarray(horizontal.indices, np.int32))
                hwt_buf = self.cl.Buffer(self.ctx, self.mf.READ_ONLY | self.mf.COPY_HOST_PTR,
                                        hostbuf=np.ascontiguousarray(horizontal.weights, np.float32))
                hcnt_buf = self.cl.Buffer(self.ctx, self.mf.READ_ONLY | self.mf.COPY_HOST_PTR,
                                         hostbuf=np.ascontiguousarray(horizontal.counts, np.int32))
            curve_buf = self.cl.Buffer(self.ctx, self.mf.READ_ONLY | self.mf.COPY_HOST_PTR, hostbuf=curve_arr)
            max_buf = self.cl.Buffer(self.ctx, self.mf.READ_WRITE, max(1, n * 4))
            wsum_buf = self.cl.Buffer(self.ctx, self.mf.READ_WRITE, max(1, n * 4))
            accum_buf = self.cl.Buffer(self.ctx, self.mf.READ_WRITE, max(1, n * channels * 4))

            _, prefetch_slots, ping_pong = _compute_ping_pong(
                self.device, total, need, src_bytes, limit, host_budget, staging, source_peak)
            src_bufs = tuple(self.cl.Buffer(self.ctx, self.mf.READ_ONLY, src_bytes)
                             for _ in range(2 if ping_pong else 1))
            if ping_pong:
                uploader = _PinnedUploader(
                    self.cl, self.ctx, self.q, getattr(self, 'tq', None), 2, src_bytes,
                )
            if device_path:
                from fusion_methods._openfocus_gpu_post import is_identity_ingest
                device_work = self.cl.Buffer(self.ctx, self.mf.READ_WRITE, max(1, ws[0]))
                if base_small_bytes:
                    base_small = self.cl.Buffer(self.ctx, self.mf.READ_WRITE, base_small_bytes)
                if device_epilogue is not None:
                    out_dev = self.cl.Buffer(self.ctx, self.mf.WRITE_ONLY, max(1, ws[2]))
            if live_preview is not None:
                reader = _PreviewPlaneReader(self.cl, self.ctx, self.q, self.k['sample_focus_plane'],
                                             (height, width), np.float32)

            from contextlib import nullcontext
            from core.frame_resolution_cache import within_retention_limit
            skip_res_store = (device_path and device_ingest.passthrough) or not within_retention_limit(frames)

            def prepare_frame(_index, source, cancelled):
                _check_cancel(cancelled)
                store_ctx = without_storing_resolved_frames() if skip_res_store else nullcontext()
                with without_source_cache_growth(), store_ctx:
                    if device_path and device_ingest.passthrough:
                        from core._device_ingest_handoff import raw_source_pixels
                        raw = raw_source_pixels(source, should_cancel=cancelled)
                    else:
                        raw = resolve_frame(source, should_cancel=cancelled)
                if native_upload and source.dtype in (np.uint8, np.uint16):
                    _check_cancel(cancelled)
                    if raw_shape is not None:
                        rh, rw = raw_shape
                        if raw.shape[0] < rh or raw.shape[1] < rw or raw.ndim < 2:
                            raise ValueError('OpenFocus A passthrough needs a full raw frame')
                    elif tuple(raw.shape) != tuple(shape):
                        raise ValueError('OpenFocus A requires frames with matching shapes')
                    host_src, bgr_rev = _prepare_gpu_upload(raw)
                    del raw
                    return host_src, bgr_rev
                if device_path:
                    raw_code = frame_codes(raw, img_resize, cancelled)
                    del raw
                    host_src, bgr_rev = _prepare_gpu_upload(raw_code, np.uint16)
                    return host_src, bgr_rev
                frame = _a_upload_pixels(raw, img_resize)
                del raw
                if tuple(frame.shape) != tuple(shape):
                    raise ValueError('OpenFocus A requires frames with matching shapes')
                host_src, bgr_rev = _prepare_gpu_upload(frame)
                del frame
                return host_src, bgr_rev

            prepared_iter = _frame_prefetch._iter_prefetched(
                frames, prepare_frame, enabled=prefetch_slots > 0,
                should_cancel=should_cancel, max_in_flight=max(1, prefetch_slots),
                item_bytes=source_peak)
            ring = _SlotRing(self.cl, self.q, src_bufs, ping_pong, uploader,
                             lambda: _check_cancel(should_cancel))
            for index, (host_src, bgr_rev) in prepared_iter:
                slot, src_buf, wait_upload, upload = ring.begin(index, host_src)
                up_h, up_w = host_src.shape[:2]
                in_flight = True
                _check_cancel(should_cancel)
                src_tag = ('u8' if host_src.dtype == np.uint8
                           else 'u16' if host_src.dtype == np.uint16 else 'f32')
                ingest_event = None
                if device_path:
                    chain = device_ingest.chain
                    base_buf = (base_small if (base_small is not None
                                and device_base_index is not None and index == device_base_index)
                                else None)
                    matrix = device_ingest.matrix(index)
                    gain = device_ingest.gain(index)
                    if base_buf is None and is_identity_ingest(
                            (up_h, up_w, channels), (height, width), matrix, gain):
                        chain.note_frame_upload()
                        if hasattr(chain, 'frames_seen'):
                            chain.frames_seen += 1
                    else:
                        ingest_event = chain.ingest_and_capture_base(
                            self.q, src_buf, device_work,
                            src_shape=(up_h, up_w, channels), dst_shape=(height, width),
                            src_dtype=host_src.dtype, matrix=matrix, gain=gain,
                            interpolation=device_ingest.interpolation,
                            reverse_rgb=bool(bgr_rev),
                            border_replicate=bool(getattr(device_ingest, 'border_replicate', False)),
                            wait_for=wait_upload,
                            base_small_dev_buf=base_buf,
                            base_scale=device_epilogue.base_scale if device_epilogue is not None else 8,
                        )
                        src_buf, src_tag, wait_upload = (
                            device_work, ('n8' if src_tag == 'u8' else 'n16'), None)
                if use_half:
                    self._run(self.k[f'a_hgray_vert_{src_tag}'], (width, focus_h), src_buf, vscratch_buf,
                              vidx_buf, vwt_buf, vcnt_buf,
                              np.int32(width), np.int32(channels), np.int32(focus_h),
                              wait_for=wait_upload)
                    self._run(self.k['a_hgray_horiz'], (focus_w, focus_h), vscratch_buf, gray_buf,
                              hidx_buf, hwt_buf, hcnt_buf,
                              np.int32(focus_h), np.int32(focus_w), np.int32(width))
                else:
                    self._run(self.k[f'a_gray_{src_tag}'], (width, height), src_buf, gray_buf,
                              np.int32(height), np.int32(width), np.int32(channels), np.int32(bgr_rev),
                              wait_for=wait_upload)
                self._filter_u16(gray_buf, blur_buf, scratch_buf, trans_buf, focus_h, focus_w, fine_cfg)
                self._run(self.k['a_activity'], (focus_n,), gray_buf, blur_buf, blur_buf, np.uint64(focus_n))
                self._filter_u16(blur_buf, blur_buf, scratch_buf, trans_buf, focus_h, focus_w, coarse_cfg)
                _check_cancel(should_cancel)
                kern_name = f'a_wavg_{src_tag}' + ('_bgr_rev' if bgr_rev else '')
                last_event = self._run(self.k[kern_name], (width, height), src_buf, blur_buf, curve_buf,
                                       max_buf, wsum_buf, accum_buf,
                                       np.int32(height), np.int32(width), np.int32(channels),
                                       np.int32(index == 0),
                                       np.int32(focus_h), np.int32(focus_w),
                                       np.int32(1 if use_half else 0), np.int32(1 if is_u8 else 0))
                # On the identity fastpath ingest_event is None, so the ring
                # waits on last_event (a_wavg), which reads the raw upload slot.
                slot_ev = ingest_event if ingest_event is not None else last_event
                deferred = ring.end(slot, slot_ev, (host_src, upload), keep_pinned_only=True)
                if not deferred:
                    in_flight = False
                if reader is not None and live_preview.tracks():
                    if live_preview.ready():
                        ring.wait_slot(slot) if deferred else _check_cancel(should_cancel)
                    reader.track_best(max_buf, index, total, live_preview)
                if not deferred:
                    del host_src, upload
                if progress_callback is not None:
                    progress_callback(index + 1, total)

            ring.finish_pass()
            in_flight = False
            if uploader is not None:
                uploader.close()
                uploader = None
            _release_buffers(src_bufs, gray_buf, blur_buf, scratch_buf, trans_buf, vscratch_buf,
                             vidx_buf, vwt_buf, vcnt_buf, hidx_buf, hwt_buf, hcnt_buf, curve_buf)
            src_bufs = gray_buf = blur_buf = scratch_buf = trans_buf = vscratch_buf = curve_buf = None
            vidx_buf = vwt_buf = vcnt_buf = hidx_buf = hwt_buf = hcnt_buf = None
            _check_cancel(should_cancel)
            in_flight = True
            out = np.empty(shape, dtype=out_dtype)
            if device_path and device_epilogue is not None:
                chain = device_epilogue.chain or device_ingest.chain
                # The per-frame ingest use of device_work is finished (the ring
                # drained before finalize); reuse it as the epilogue input.
                self._run(self.k['a_finalize_f32'], (samples,), accum_buf, wsum_buf, device_work,
                          np.int32(0), np.int32(samples), np.int32(channels),
                          np.int32(1 if is_u8 else 0))
                chain.apply_epilogue_on_device(
                    self.q, device_work, base_small, out_dev,
                    height=height, width=width, channels=channels,
                    sigma=device_epilogue.base_sigma, scale=device_epilogue.base_scale,
                    sharpen_strength=device_epilogue.sharpen_strength,
                    out_dtype=out_dtype)
                self.cl.enqueue_copy(self.q, out.reshape(-1), out_dev, is_blocking=True)
                chain.readbacks += 1
                device_epilogue.applied = True
            else:
                dst_buf = self.cl.Buffer(self.ctx, self.mf.WRITE_ONLY, readback_bytes)
                item_bytes = 1 if is_u8 else 4
                chunk = max(1, readback_bytes // item_bytes)
                scratch = np.empty(chunk, np.uint8 if is_u8 else np.float32)
                kernel = self.k['a_finalize_u8'] if is_u8 else self.k['a_finalize_f32']
                for start in range(0, samples, chunk):
                    _check_cancel(should_cancel)
                    cnt = min(chunk, samples - start)
                    if is_u8:
                        self._run(kernel, cnt, accum_buf, wsum_buf, dst_buf,
                                  np.int32(start), np.int32(cnt), np.int32(channels))
                    else:
                        self._run(kernel, cnt, accum_buf, wsum_buf, dst_buf,
                                  np.int32(start), np.int32(cnt), np.int32(channels), np.int32(0))
                    self.cl.enqueue_copy(self.q, scratch[:cnt], dst_buf, is_blocking=True)
                    values = scratch[:cnt]
                    out.reshape(-1)[start:start + cnt] = (
                        values if is_u8 else np.clip(values, 0.0, 255.0))
            in_flight = False
            _check_cancel(should_cancel)
            return out
        except BaseException:
            if in_flight:
                self._drain_queue()
            raise
        finally:
            for obj in (uploader, prepared_iter, reader):
                if obj is not None:
                    obj.close()
            _release_buffers(gray_buf, blur_buf, scratch_buf, trans_buf, vscratch_buf, curve_buf,
                             vidx_buf, vwt_buf, vcnt_buf, hidx_buf, hwt_buf, hcnt_buf,
                             max_buf, wsum_buf, accum_buf,
                             src_bufs, dst_buf, device_work, device_codes, base_small, out_dev)