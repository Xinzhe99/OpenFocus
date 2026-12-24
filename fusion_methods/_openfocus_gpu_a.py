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
from fusion_methods.openfocus_a import _a_smooth_radius, _pyramid_plan
from fusion_methods.openfocus_ab import _check_cancel

_KERNEL_NAMES = (
    'a_gray_u8', 'a_gray_u16', 'a_gray_f32', 'a_gray_n8', 'a_gray_n16', 'a_down2_f32', 'a_weber_lap_f32',
    'a_accum_level_f32', 'a_accum_all_levels_f32', 'a_transpose_f32', 'a_iir_h_f32', 'a_iir_v_f32',
    'a_wavg_u8', 'a_wavg_u16', 'a_wavg_f32', 'a_wavg_n8', 'a_wavg_n16',
    'a_wavg_u8_bgr_rev', 'a_wavg_u16_bgr_rev', 'a_wavg_f32_bgr_rev', 'a_wavg_n8_bgr_rev', 'a_wavg_n16_bgr_rev',
    'a_finalize_f32', 'sample_focus_plane',
)

_PROGRAM_CACHE = None

_A_K = r'''
#pragma OPENCL FP_CONTRACT OFF

#define A_THIRD (1.0f / 3.0f)
#define A_INV257 (1.0f / 257.0f)
#define A_WEBER_BIAS 12.0f
#define A_SCORE_FLOOR 1e-6f
#define PIX_F32(x) ((float)(x))
#define PIX_U16(x) ((float)(x) * A_INV257)
#define PIX_N8(x) (clamp(rint((float)(x) * 255.0f), 0.0f, 255.0f))
#define PIX_N16(x) (clamp(rint((float)(x) * 65535.0f), 0.0f, 65535.0f) * A_INV257)

#define DEFINE_A_GRAY(NAME, PIXEL_T, CONV) \
__kernel void NAME(__global const PIXEL_T* src, __global float* out, \
                   const int H, const int W, const int C, const int rev) \
{ \
    int x = get_global_id(0), y = get_global_id(1); \
    if (x >= W || y >= H) return; \
    size_t k = (size_t)y * W + x; \
    float gray; \
    if (C == 1) { \
        gray = CONV(src[k]); \
    } else { \
        size_t base = k * C; \
        int first = (rev && C == 3) ? 2 : 0, last = (rev && C == 3) ? 0 : 2; \
        float total = CONV(src[base + first]) + CONV(src[base + 1]); \
        if (C >= 3) total += CONV(src[base + last]); \
        gray = total * A_THIRD; \
    } \
    out[k] = gray; \
}

DEFINE_A_GRAY(a_gray_u8, uchar, PIX_F32)
DEFINE_A_GRAY(a_gray_u16, ushort, PIX_U16)
DEFINE_A_GRAY(a_gray_f32, float, PIX_F32)
DEFINE_A_GRAY(a_gray_n8, float, PIX_N8)
DEFINE_A_GRAY(a_gray_n16, float, PIX_N16)

__kernel void a_down2_f32(__global const float* src, __global float* out,
                          const int H, const int W, const int OH, const int OW)
{
    int x = get_global_id(0), y = get_global_id(1);
    if (x >= OW || y >= OH) return;
    size_t top = (size_t)(2 * y) * W;
    size_t bottom = (size_t)min(2 * y + 1, H - 1) * W;
    int left = 2 * x, right = min(left + 1, W - 1);
    float total = src[top + left] + src[top + right] + src[bottom + left] + src[bottom + right];
    out[(size_t)y * OW + x] = total * 0.25f;
}

static inline float a_bilinear_sample(__global const float* plane, int offset, int y, int x,
                                      int PH, int PW, int H, int W)
{
    float sx = min(max(((float)x + 0.5f) * ((float)PW / (float)W) - 0.5f, 0.0f), (float)(PW - 1));
    int xi = (int)floor(sx);
    float fx = sx - (float)xi;
    int xi1 = min(xi + 1, PW - 1);
    float sy = min(max(((float)y + 0.5f) * ((float)PH / (float)H) - 0.5f, 0.0f), (float)(PH - 1));
    int yi = (int)floor(sy);
    float fy = sy - (float)yi;
    int yi1 = min(yi + 1, PH - 1);
    size_t r0 = offset + (size_t)yi * PW, r1 = offset + (size_t)yi1 * PW;
    float top = plane[r0 + xi] * (1.0f - fx) + plane[r0 + xi1] * fx;
    float bottom = plane[r1 + xi] * (1.0f - fx) + plane[r1 + xi1] * fx;
    return top * (1.0f - fy) + bottom * fy;
}

__kernel void a_weber_lap_f32(__global const float* cur, __global const float* reduced,
                              __global float* out, const int offset,
                              const int CH, const int CW, const int RH, const int RW,
                              const float weight)
{
    int x = get_global_id(0), y = get_global_id(1);
    if (x >= CW || y >= CH) return;
    float expanded = a_bilinear_sample(reduced, 0, y, x, RH, RW, CH, CW);
    float c = cur[(size_t)y * CW + x];
    out[offset + (size_t)y * CW + x] =
        fabs(c - expanded) / (fmax(c, expanded) + A_WEBER_BIAS) * weight;
}

__kernel void a_accum_level_f32(__global const float* lap, __global float* score,
                                const int offset, const int LH, const int LW,
                                const int H, const int W)
{
    int x = get_global_id(0), y = get_global_id(1);
    if (x >= W || y >= H) return;
    size_t i = (size_t)y * W + x;
    score[i] += a_bilinear_sample(lap, offset, y, x, LH, LW, H, W);
}

__kernel void a_accum_all_levels_f32(__global const float* lap, __global float* score,
                                     __global const int* meta, const int n_extra,
                                     const int H, const int W)
{
    int x = get_global_id(0), y = get_global_id(1);
    if (x >= W || y >= H) return;
    size_t i = (size_t)y * W + x;
    float acc = score[i];
    for (int lvl = 0; lvl < n_extra; ++lvl) {
        int base = lvl * 3;
        acc += a_bilinear_sample(lap, meta[base], y, x, meta[base + 1], meta[base + 2], H, W);
    }
    score[i] = acc;
}

__kernel void a_transpose_f32(__global const float* src, __global float* dst,
                              const int H, const int W)
{
    __local float tile[16][17];
    int lx = get_local_id(0), ly = get_local_id(1);
    int gx = get_group_id(0) * 16 + lx, gy = get_group_id(1) * 16 + ly;
    if (gx < W && gy < H) tile[ly][lx] = src[(size_t)gy * W + gx];
    barrier(CLK_LOCAL_MEM_FENCE);
    int ox = get_group_id(1) * 16 + lx, oy = get_group_id(0) * 16 + ly;
    if (ox < H && oy < W) dst[(size_t)oy * H + ox] = tile[lx][ly];
}

__kernel void a_iir_h_f32(__global float* score, const int H, const int W,
                          const float a, const float b)
{
    int y = get_global_id(1);
    if (y >= H) return;
    size_t row = (size_t)y * W;
    for (int x = 1; x < W; ++x)
        score[row + x] = b * score[row + x] + a * score[row + x - 1];
    for (int x = W - 2; x >= 0; --x)
        score[row + x] = b * score[row + x] + a * score[row + x + 1];
}

__kernel void a_iir_v_f32(__global float* score, const int H, const int W,
                          const float a, const float b)
{
    int x = get_global_id(0);
    if (x >= W) return;
    for (int y = 1; y < H; ++y)
        score[(size_t)y * W + x] = b * score[(size_t)y * W + x] + a * score[(size_t)(y - 1) * W + x];
    for (int y = H - 2; y >= 0; --y)
        score[(size_t)y * W + x] = b * score[(size_t)y * W + x] + a * score[(size_t)(y + 1) * W + x];
}

#define DEFINE_A_WAVG(NAME, PIXEL_T, CONV, BGR_REV) \
__kernel void NAME(__global const PIXEL_T* image, __global const float* score, \
                   __global float* max_score, __global float* weight_sum, __global float* accumulated, \
                   const int H, const int W, const int C, const int first) \
{ \
    int x = get_global_id(0), y = get_global_id(1); \
    if (x >= W || y >= H) return; \
    size_t k = (size_t)y * W + x; \
    float s = fmax(score[k], A_SCORE_FLOOR); \
    if (first) { \
        max_score[k] = s; \
        weight_sum[k] = 1.0f; \
        for (int c = 0; c < C; ++c) { \
            size_t sidx = (BGR_REV && C == 3) ? (k * 3 + (2 - c)) : (k * C + c); \
            accumulated[k * C + c] = CONV(image[sidx]); \
        } \
        return; \
    } \
    float best = max_score[k]; \
    if (s > best) { \
        float ratio = best / s; \
        float square = ratio * ratio; \
        float fourth = square * square; \
        float eighth = fourth * fourth; \
        float decay = eighth * eighth; \
        weight_sum[k] *= decay; \
        for (int c = 0; c < C; ++c) accumulated[k * C + c] *= decay; \
        max_score[k] = s; \
        best = s; \
    } \
    float ratio = s / best; \
    float square = ratio * ratio; \
    float fourth = square * square; \
    float eighth = fourth * fourth; \
    float weight = eighth * eighth; \
    if (weight < 1e-12f) return; \
    weight_sum[k] += weight; \
    for (int c = 0; c < C; ++c) { \
        size_t sidx = (BGR_REV && C == 3) ? (k * 3 + (2 - c)) : (k * C + c); \
        accumulated[k * C + c] += weight * CONV(image[sidx]); \
    } \
}

DEFINE_A_WAVG(a_wavg_u8, uchar, PIX_F32, 0)
DEFINE_A_WAVG(a_wavg_u16, ushort, PIX_U16, 0)
DEFINE_A_WAVG(a_wavg_f32, float, PIX_F32, 0)
DEFINE_A_WAVG(a_wavg_n8, float, PIX_N8, 0)
DEFINE_A_WAVG(a_wavg_n16, float, PIX_N16, 0)
DEFINE_A_WAVG(a_wavg_u8_bgr_rev, uchar, PIX_F32, 1)
DEFINE_A_WAVG(a_wavg_u16_bgr_rev, ushort, PIX_U16, 1)
DEFINE_A_WAVG(a_wavg_f32_bgr_rev, float, PIX_F32, 1)
DEFINE_A_WAVG(a_wavg_n8_bgr_rev, float, PIX_N8, 1)
DEFINE_A_WAVG(a_wavg_n16_bgr_rev, float, PIX_N16, 1)

__kernel void a_finalize_f32(__global const float* accumulated, __global const float* weight_sum,
                             __global float* out, const int start, const int n, const int C)
{
    int i = get_global_id(0);
    if (i >= n) return;
    size_t sample = (size_t)start + i;
    out[i] = accumulated[sample] / fmax(weight_sum[sample / C], 1e-12f);
}
'''

_CACHE = ModuleProgramCache(
    globals(), _KERNEL_NAMES, lambda _opts: _A_K + _PREVIEW_KERNEL.format(type='float'),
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
        return cv2.resize(raw, (int(width), int(height)), interpolation=cv2.INTER_AREA).astype(np.float32)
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

        pyr_shapes, last_weight = _pyramid_plan((height, width), radius)
        levels_count = len(pyr_shapes) - 1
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

        r_smooth = (_a_smooth_radius(height, width, blend_smoothing)
                    if blend_smoothing > 0 and min(height, width) >= 4 else 0)
        iir_a = iir_b = None
        if r_smooth:
            iir_a = np.float32(math.exp(-1.0 / max(1.0, float(r_smooth))))
            iir_b = np.float32(1.0 - float(iir_a))
        gray_bytes = [n * 4, math.prod(pyr_shapes[1]) * 4]
        lap_bytes = sum(h * w * 4 for h, w in pyr_shapes[1:-1])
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
        need = (sum(gray_bytes) + lap_bytes + n * 4 * 3
                + n * channels * 4 + max(src_bytes, readback_bytes) + sum(ws)
                + _WORKSPACE_RESERVE_BYTES)
        limit, _ = _admit_workspace(self.device, snapshot, host_budget, staging, need,
                                    max(max(ws, default=0), n * channels * 4, n * 4), 'OpenFocus A GPU')

        gray_bufs = lap_buf = None
        score_buf = max_buf = wsum_buf = accum_buf = dst_buf = None
        device_work = device_codes = base_small = out_dev = lap_meta_buf = None
        src_bufs = ()
        reader = prepared_iter = uploader = None
        in_flight = False
        try:
            gray_bufs = [self.cl.Buffer(self.ctx, self.mf.READ_WRITE, size) for size in gray_bytes]
            lap_buf = self.cl.Buffer(self.ctx, self.mf.READ_WRITE, lap_bytes) if lap_bytes else gray_bufs[0]
            score_buf = self.cl.Buffer(self.ctx, self.mf.READ_WRITE, max(1, n * 4))
            max_buf = self.cl.Buffer(self.ctx, self.mf.READ_WRITE, max(1, n * 4))
            wsum_buf = self.cl.Buffer(self.ctx, self.mf.READ_WRITE, max(1, n * 4))
            accum_buf = self.cl.Buffer(self.ctx, self.mf.READ_WRITE, max(1, n * channels * 4))
            if levels_count > 1:
                meta = []
                off = 0
                for lvl in range(1, levels_count):
                    lh, lw = pyr_shapes[lvl]
                    meta.extend((off, lh, lw))
                    off += lh * lw
                meta_arr = np.asarray(meta, dtype=np.int32)
                lap_meta_buf = self.cl.Buffer(
                    self.ctx, self.mf.READ_ONLY | self.mf.COPY_HOST_PTR, hostbuf=meta_arr)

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
                self._run(self.k[f'a_gray_{src_tag}'], (width, height), src_buf, gray_bufs[0],
                          np.int32(height), np.int32(width), np.int32(channels), np.int32(bgr_rev),
                          wait_for=wait_upload)
                offset = 0
                for level in range(levels_count):
                    _check_cancel(should_cancel)
                    cur_h, cur_w = pyr_shapes[level]
                    red_h, red_w = pyr_shapes[level + 1]
                    cur_slot, red_slot = level & 1, (level + 1) & 1
                    self._run(self.k['a_down2_f32'], (red_w, red_h), gray_bufs[cur_slot], gray_bufs[red_slot],
                              np.int32(cur_h), np.int32(cur_w), np.int32(red_h), np.int32(red_w))
                    weighted = level == levels_count - 1 and last_weight != 2048
                    self._run(self.k['a_weber_lap_f32'], (cur_w, cur_h),
                              gray_bufs[cur_slot], gray_bufs[red_slot],
                              score_buf if level == 0 else lap_buf,
                              np.int32(0 if level == 0 else offset),
                              np.int32(cur_h), np.int32(cur_w), np.int32(red_h), np.int32(red_w),
                              np.float32(last_weight / 2048.0) if weighted else np.float32(1.0))
                    if level:
                        offset += cur_h * cur_w
                if levels_count > 1:
                    self._run(self.k['a_accum_all_levels_f32'], (width, height), lap_buf, score_buf,
                              lap_meta_buf, np.int32(levels_count - 1),
                              np.int32(height), np.int32(width))
                if r_smooth:
                    _check_cancel(should_cancel)
                    gw_t = ((width + 15) // 16) * 16
                    gh_t = ((height + 15) // 16) * 16
                    self._run(self.k['a_transpose_f32'], (gw_t, gh_t), score_buf, gray_bufs[0],
                              np.int32(height), np.int32(width), lsize=(16, 16), pad=False)
                    self._run(self.k['a_iir_v_f32'], (height, 1), gray_bufs[0],
                              np.int32(width), np.int32(height), iir_a, iir_b)
                    self._run(self.k['a_transpose_f32'], (gh_t, gw_t), gray_bufs[0], score_buf,
                              np.int32(width), np.int32(height), lsize=(16, 16), pad=False)
                    self._run(self.k['a_iir_v_f32'], (width, 1), score_buf,
                              np.int32(height), np.int32(width), iir_a, iir_b)
                _check_cancel(should_cancel)
                kern_name = f'a_wavg_{src_tag}' + ('_bgr_rev' if bgr_rev else '')
                last_event = self._run(self.k[kern_name], (width, height), src_buf, score_buf,
                                       max_buf, wsum_buf, accum_buf,
                                       np.int32(height), np.int32(width), np.int32(channels),
                                       np.int32(index == 0))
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
            _release_buffers(src_bufs, gray_bufs, lap_buf, lap_meta_buf)
            src_bufs = gray_bufs = lap_buf = lap_meta_buf = None
            _check_cancel(should_cancel)
            in_flight = True
            out = np.empty(shape, dtype=out_dtype)
            if device_path and device_epilogue is not None:
                chain = device_epilogue.chain or device_ingest.chain
                # The per-frame ingest use of device_work is finished (the ring
                # drained before finalize); reuse it as the epilogue input.
                self._run(self.k['a_finalize_f32'], (samples,), accum_buf, wsum_buf, device_work,
                          np.int32(0), np.int32(samples), np.int32(channels))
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
                chunk = max(1, readback_bytes // 4)
                scratch = np.empty(chunk, np.float32)
                kernel = self.k['a_finalize_f32']
                for start in range(0, samples, chunk):
                    _check_cancel(should_cancel)
                    cnt = min(chunk, samples - start)
                    self._run(kernel, cnt, accum_buf, wsum_buf, dst_buf,
                              np.int32(start), np.int32(cnt), np.int32(channels))
                    self.cl.enqueue_copy(self.q, scratch[:cnt], dst_buf, is_blocking=True)
                    values = scratch[:cnt]
                    out.reshape(-1)[start:start + cnt] = (
                        np.clip(np.rint(values), 0, 255).astype(np.uint8) if is_u8
                        else np.clip(values, 0.0, 255.0))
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
            _release_buffers(gray_bufs, lap_buf, lap_meta_buf, score_buf, max_buf, wsum_buf, accum_buf,
                             src_bufs, dst_buf, device_work, device_codes, base_small, out_dev)