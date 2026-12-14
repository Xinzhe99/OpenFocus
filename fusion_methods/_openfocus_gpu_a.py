"""OpenFocus A GPU fusion (opt-in via use_gpu=True on openfocus_a_impl).

Bit-exact port of OpenFocus A's default (hard) Burt-pyramid response,
winner-take-all selection with low-response background accumulation,
low-response blending, and output code exit onto OpenCL kernels.
"""
from __future__ import annotations

import math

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
    _readback_chunks,
    _release_buffers,
)
from fusion_methods._openfocus_pixels import frame_codes
from fusion_methods.openfocus_a import _pyramid_plan
from fusion_methods.openfocus_ab import _check_cancel

_KERNEL_NAMES = (
    'a_down2_u8', 'a_down2_u16', 'a_down2', 'a_laplacian',
    'a_select_u8', 'a_select_u16', 'a_select_u8_bgr_rev', 'a_select_u16_bgr_rev',
    'a_blend_low', 'a_out_u8', 'a_out_f32', 'a_out_f32_u8', 'sample_focus_plane',
)

_PROGRAM_CACHE = None

_A_K = r'''
#pragma OPENCL FP_CONTRACT OFF

static inline int gray_u8(__global const uchar* src, size_t i, int channels, int u8_gray)
{
    if (channels == 1) return (int)src[i] << 8;
    size_t base = i * channels;
    int total = (int)src[base] + (int)src[base + 1]
              + (channels >= 3 ? (int)src[base + 2] : 0);
    return (total / 3) << 8;
}

static inline int gray_u16(__global const ushort* src, size_t i, int channels, int u8_gray)
{
    if (channels == 1) return (int)src[i];
    size_t base = i * channels;
    int total = (int)src[base] + (int)src[base + 1]
              + (channels >= 3 ? (int)src[base + 2] : 0);
    return u8_gray ? (((total >> 8) / 3) << 8) : (total / 3);
}

#define DEFINE_A_DOWN2(NAME, PIXEL_T, GRAY) \
__kernel void NAME(__global const PIXEL_T* src, __global int* out, \
                   const int H, const int W, const int OH, const int OW, \
                   const int channels, const int u8_gray) \
{ \
    int x = get_global_id(0), y = get_global_id(1); \
    if (x >= OW || y >= OH) return; \
    size_t top = (size_t)(2 * y) * W; \
    size_t bottom = (size_t)min(2 * y + 1, H - 1) * W; \
    int left = 2 * x, right = min(left + 1, W - 1); \
    int total = GRAY(src, top + left, channels, u8_gray) \
              + GRAY(src, top + right, channels, u8_gray) \
              + GRAY(src, bottom + left, channels, u8_gray) \
              + GRAY(src, bottom + right, channels, u8_gray); \
    out[(size_t)y * OW + x] = total >> 2; \
}

DEFINE_A_DOWN2(a_down2_u8, uchar, gray_u8)
DEFINE_A_DOWN2(a_down2_u16, ushort, gray_u16)

__kernel void a_down2(__global const int* gray, __global int* out,
                      const int H, const int W, const int OH, const int OW)
{
    int x = get_global_id(0), y = get_global_id(1);
    if (x >= OW || y >= OH) return;
    int top = 2 * y, bottom = min(top + 1, H - 1);
    int left = 2 * x, right = min(left + 1, W - 1);
    int total = gray[(size_t)top * W + left] + gray[(size_t)top * W + right]
              + gray[(size_t)bottom * W + left] + gray[(size_t)bottom * W + right];
    out[(size_t)y * OW + x] = total >> 2;
}

static inline int burt_expand2(__global const int* reduced, int y, int x, int H, int W)
{
    int y0 = (y >> 1) - ((y & 1) == 0);
    int y1 = min(y0 + 1, H - 1);
    y0 = max(y0, 0);
    int wy0 = (y & 1) == 0 ? 1 : 3, wy1 = 4 - wy0;
    int x0 = (x >> 1) - ((x & 1) == 0);
    int x1 = min(x0 + 1, W - 1);
    x0 = max(x0, 0);
    int wx0 = (x & 1) == 0 ? 1 : 3, wx1 = 4 - wx0;
    size_t row0 = (size_t)y0 * W, row1 = (size_t)y1 * W;
    int top = reduced[row0 + x0] * wx0 + reduced[row0 + x1] * wx1;
    int bottom = reduced[row1 + x0] * wx0 + reduced[row1 + x1] * wx1;
    return top * wy0 + bottom * wy1;
}

__kernel void a_laplacian(__global const int* gray, __global const int* reduced,
                          __global int* lap, const int offset, const int GH, const int GW,
                          const int RH, const int RW, const int weight)
{
    int x = get_global_id(0), y = get_global_id(1);
    if (x >= GW || y >= GH) return;
    size_t i = (size_t)y * GW + x;
    int value = (int)abs(gray[i] * 16 - burt_expand2(reduced, y, x, RH, RW));
    lap[offset + i] = (value * weight + 1024) >> 11;
}

static inline int burt_expand_laplacian(__global const int* lap, int y, int x,
                                        int H, int W, int level)
{
    if (level == 1) return (burt_expand2(lap, y, x, H, W) + 8) >> 4;
    int shift = level + 1, factor = 1 << level, den = 1 << shift;
    int py = 2 * y + 1 - factor, px = 2 * x + 1 - factor;
    int y0 = py >> shift, x0 = px >> shift;
    int fy = py - y0 * den, fx = px - x0 * den;
    int ya = max(0, min(y0, H - 1)), yb = max(0, min(y0 + 1, H - 1));
    int xa = max(0, min(x0, W - 1)), xb = max(0, min(x0 + 1, W - 1));
    size_t row0 = (size_t)ya * W, row1 = (size_t)yb * W;
    int a = lap[row0 + xa], b = lap[row1 + xa];
    int c = lap[row0 + xb], d = lap[row1 + xb];
    int bits = shift * 2;
    if (shift <= 5) {
        int left = a * (den - fy) + b * fy;
        int right = c * (den - fy) + d * fy;
        return (left * (den - fx) + right * fx + (1 << (bits - 1))) >> bits;
    }
    long left = (long)a * (den - fy) + (long)b * fy;
    long right = (long)c * (den - fy) + (long)d * fy;
    return (int)((left * (den - fx) + right * fx + (1L << (bits - 1))) >> bits);
}

#define DEFINE_A_SELECT(NAME, PIXEL_T, SCALE, GRAY, BGR_REV) \
__kernel void NAME(__global const PIXEL_T* image, __global const int* half_gray, \
                   __global const int* lap, __global int* best, __global ushort* output, \
                   __global float* accumulated, __global float* weights, \
                   __global ushort* stats, const int H, const int W, const int C, \
                   const int levels, const int first, const int u8_gray) \
{ \
    int x = get_global_id(0), y = get_global_id(1); \
    if (x >= W || y >= H) return; \
    size_t k = (size_t)y * W + x; \
    int previous = first ? 0 : best[k]; \
    if (previous == 65535 * 16) return; \
    int h = (H + 1) >> 1, w = (W + 1) >> 1; \
    int score = (int)abs(GRAY(image, k, C, u8_gray) * 16 - burt_expand2(half_gray, y, x, h, w)); \
    for (int level = 1; level < levels && score < 65535 * 16; ++level) { \
        score += burt_expand_laplacian(lap, y, x, h, w, level); \
        lap += (size_t)h * w; \
        h = (h + 1) >> 1; w = (w + 1) >> 1; \
    } \
    score = min(score, 65535 * 16); \
    int take = first || score > previous; \
    int collect = previous < 65536 && score < 65536; \
    if (!take && !collect) return; \
    float factor = 1.0f, weight = 0.0f; \
    if (collect) { \
        ushort current_code = (ushort)(score >> 4); \
        size_t sk = (size_t)k * 2; \
        if (!first && score == 0) { \
            if (stats[sk]) stats[sk] = (ushort)0; \
            return; \
        } \
        if (first) { \
            stats[sk] = current_code; stats[sk + 1] = (ushort)0; \
            weight = score ? 1.0f : 0.0f; \
            weights[k] = weight; \
        } else { \
            ushort minimum = stats[sk], second = stats[sk + 1]; \
            if (current_code < minimum) minimum = current_code; \
            if (score > previous) second = (ushort)(previous >> 4); \
            else if (current_code > second) second = current_code; \
            stats[sk] = minimum; stats[sk + 1] = second; \
            if (score > previous) { \
                float ratio = (float)previous / (float)score; \
                float r2 = ratio * ratio; \
                factor = r2 * r2; weight = 1.0f; \
                weights[k] = weights[k] * factor + weight; \
            } else { \
                float ratio = previous ? ((float)score / (float)previous) : 0.0f; \
                float r2 = ratio * ratio; \
                weight = r2 * r2; \
                weights[k] = weights[k] + weight; \
            } \
        } \
    } \
    for (int c = 0; c < C; ++c) { \
        size_t idx = (size_t)k * C + c; \
        size_t sidx = BGR_REV ? ((size_t)k * 3 + (2 - c)) : idx; \
        int value = (int)image[sidx] * SCALE; \
        if (collect) { \
            accumulated[idx] = first ? (float)value * weight \
                                     : accumulated[idx] * factor + (float)value * weight; \
        } \
        if (take) output[idx] = (ushort)value; \
    } \
    if (take) best[k] = (int)score; \
}

DEFINE_A_SELECT(a_select_u8, uchar, 256, gray_u8, 0)
DEFINE_A_SELECT(a_select_u16, ushort, 1, gray_u16, 0)
DEFINE_A_SELECT(a_select_u8_bgr_rev, uchar, 256, gray_u8, 1)
DEFINE_A_SELECT(a_select_u16_bgr_rev, ushort, 1, gray_u16, 1)

__kernel void a_blend_low(__global ushort* output, __global const int* best,
                          __global const float* accumulated, __global const float* weights,
                          __global const ushort* stats, const int n, const int C)
{
    int k = get_global_id(0);
    if (k >= n) return;
    long score = (long)best[k];
    size_t sk = (size_t)k * 2;
    if (score >= 65536L || (score >> 4) == (long)stats[sk]) return;
    long second = (long)stats[sk + 1] << 4;
    long gap = max(0L, score - second);
    if (gap * 2L >= score) return;
    long confidence = min(score, 5L * score - 10L * gap);
    float s1 = (float)min(32768L, 65536L - score) / 32768.0f;
    float strength = (s1 * (float)confidence) / (float)score;
    float denominator = weights[k];
    if (denominator <= 0.0f) return;
    float inv_strength = 1.0f - strength;
    for (int c = 0; c < C; ++c) {
        size_t idx = (size_t)k * C + c;
        float value = (float)output[idx] * inv_strength + (accumulated[idx] / denominator) * strength;
        output[idx] = (ushort)min(65535, max(0, (int)(value + 0.5f)));
    }
}

__kernel void a_out_u8(__global const ushort* src, __global uchar* dst,
                       const int start, const int n, const int C)
{
    int i = get_global_id(0);
    if (i >= n) return;
    int sample = start + i;
    int v = (int)src[sample] >> 8;
    if (C != 4 || (sample % 4) != 3) v = max(v - 1, 0);
    dst[i] = (uchar)v;
}

__kernel void a_out_f32(__global const ushort* src, __global float* dst,
                        const int start, const int n)
{
    int i = get_global_id(0);
    if (i >= n) return;
    dst[i] = (float)src[start + i] * (1.0f / 257.0f);
}

__kernel void a_out_f32_u8(__global const ushort* src, __global float* dst,
                           const int start, const int n, const int C)
{
    int i = get_global_id(0);
    if (i >= n) return;
    int sample = start + i;
    int v = (int)src[sample] >> 8;
    if (C != 4 || (sample % 4) != 3) v = max(v - 1, 0);
    dst[i] = (float)v;
}
'''

_CACHE = ModuleProgramCache(
    globals(), _KERNEL_NAMES, lambda _opts: _A_K + _PREVIEW_KERNEL.format(type='int'),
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


class GpuA(GpuBase):
    """Device-resident OpenFocus A fusion with exact integer Burt responses."""

    _invalidate_cache = staticmethod(_invalidate_program_cache)

    def __init__(self):
        self._init_device(_CACHE, 'OpenCL GPU A')

    def fuse(self, frames, img_resize, radius, should_cancel=None, progress_callback=None,
             *, live_preview=None, device_ingest=None, device_epilogue=None):
        def body(wrap_cb):
            args = (frames, img_resize, radius, should_cancel, wrap_cb(progress_callback))
            kwargs = {}
            if live_preview is not None:
                kwargs['live_preview'] = live_preview
            if device_ingest is not None:
                kwargs['device_ingest'] = device_ingest
            if device_epilogue is not None:
                kwargs['device_epilogue'] = device_epilogue
            return self._fuse_locked(*args, **kwargs)
        return self._execute_locked(should_cancel, body, 'OpenCL GPU A')

    def _fuse_locked(self, frames, img_resize, radius, should_cancel, progress_callback,
                     *, live_preview=None, device_ingest=None, device_epilogue=None):
        from core import resource_policy
        from core.source_frames import resolve_frame, without_source_cache_growth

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
        from core.precision import is_fast
        device_path = (
            device_ingest is not None and device_ingest.chain is not None and is_fast()
            and img_resize is None and live_preview is None and channels <= 4
            and device_ingest.dst_shape(height, width) == (height, width)
        )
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
        source_peak = 0
        for frame in frames:
            _check_cancel(should_cancel)
            use_native = native_upload and frame.dtype in (np.uint8, np.uint16)
            source_peak = max(source_peak, _source_staging_bytes(frame, shape, img_resize, use_native))
        staging = max(source_peak, out_bytes + readback_bytes) + _WORKSPACE_RESERVE_BYTES
        if staging > host_budget:
            raise GpuError(f'OpenFocus A GPU staging exceeds the host memory budget '
                           f'({staging >> 20} MiB needed, {host_budget >> 20} MiB available)')

        gray_sizes = [h * w * 4 for h, w in pyr_shapes[1:4]]
        lap_bytes = sum(h * w * 4 for h, w in pyr_shapes[1:-1])
        src_bytes = ((raw_shape[0] * raw_shape[1] * channels) if raw_shape is not None else samples) \
            * (1 if native_upload and is_u8 else 2)
        from fusion_methods._openfocus_gpu_post import device_workspace_sizes
        ws = device_workspace_sizes(device_ingest if device_path else None,
                                    device_epilogue if device_path else None,
                                    height, width, channels, 2)
        base_small_bytes = ws[3] if len(ws) > 3 else 0
        need = (sum(gray_sizes) + lap_bytes + n * 4 * 3 + n * channels * 6
                + max(src_bytes, readback_bytes) + sum(ws)
                + _WORKSPACE_RESERVE_BYTES)
        limit, _ = _admit_workspace(self.device, snapshot, host_budget, staging, need,
                                    max(max(ws, default=0), n * channels * 4, n * 4), 'OpenFocus A GPU')

        gray_bufs = lap_buf = best_buf = out_buf = acc_buf = wt_buf = stat_buf = dst_buf = None
        device_work = device_codes = base_small = out_dev = None
        src_bufs = ()
        reader = prepared_iter = uploader = None
        in_flight = False
        try:
            gray_bufs = [self.cl.Buffer(self.ctx, self.mf.READ_WRITE, size) for size in gray_sizes]
            lap_buf = self.cl.Buffer(self.ctx, self.mf.READ_WRITE, lap_bytes) if lap_bytes else gray_bufs[0]
            best_buf = self.cl.Buffer(self.ctx, self.mf.READ_WRITE, max(1, n * 4))
            out_buf = self.cl.Buffer(self.ctx, self.mf.READ_WRITE, max(1, n * channels * 2))
            acc_buf = self.cl.Buffer(self.ctx, self.mf.READ_WRITE, max(1, n * channels * 4))
            wt_buf = self.cl.Buffer(self.ctx, self.mf.READ_WRITE, max(1, n * 4))
            stat_buf = self.cl.Buffer(self.ctx, self.mf.READ_WRITE, max(1, n * 4))

            _, prefetch_slots, ping_pong = _compute_ping_pong(
                self.device, total, need, src_bytes, limit, host_budget, staging, source_peak)
            src_bufs = tuple(self.cl.Buffer(self.ctx, self.mf.READ_ONLY, src_bytes)
                             for _ in range(2 if ping_pong else 1))
            if ping_pong:
                uploader = _PinnedUploader(self.cl, self.ctx, self.q, getattr(self, 'tq', None), 2, src_bytes)
            if device_path:
                device_work = self.cl.Buffer(self.ctx, self.mf.READ_WRITE, max(1, ws[0]))
                device_codes = self.cl.Buffer(self.ctx, self.mf.READ_WRITE, max(1, ws[1]))
                if base_small_bytes:
                    base_small = self.cl.Buffer(self.ctx, self.mf.READ_WRITE, base_small_bytes)
                if device_epilogue is not None:
                    out_dev = self.cl.Buffer(self.ctx, self.mf.WRITE_ONLY, max(1, ws[2]))
            if live_preview is not None:
                reader = _PreviewPlaneReader(self.cl, self.ctx, self.q, self.k['sample_focus_plane'],
                                             (height, width), np.int32)

            def prepare_frame(_index, source, cancelled):
                _check_cancel(cancelled)
                with without_source_cache_growth():
                    if device_ingest is not None and device_ingest.passthrough:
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
                    return host_src, host_src.dtype == np.uint8, 0, bgr_rev
                raw_code = frame_codes(raw, img_resize, cancelled)
                del raw
                if tuple(raw_code.shape) != tuple(shape):
                    raise ValueError('OpenFocus A requires frames with matching shapes')
                host_src, bgr_rev = _prepare_gpu_upload(raw_code, np.uint16)
                del raw_code
                return host_src, False, (1 if getattr(source, 'dtype', None) == np.uint8 else 0), bgr_rev

            prepared_iter = _frame_prefetch._iter_prefetched(
                frames, prepare_frame, enabled=prefetch_slots > 0,
                should_cancel=should_cancel, max_in_flight=max(1, prefetch_slots),
                item_bytes=source_peak)
            ring = _SlotRing(self.cl, self.q, src_bufs, ping_pong, uploader,
                             lambda: _check_cancel(should_cancel))
            for index, (host_src, src_is_u8, u8_gray, bgr_rev) in prepared_iter:
                slot, src_buf, wait_upload, upload = ring.begin(index, host_src)
                up_h, up_w = host_src.shape[:2]
                in_flight = True
                _check_cancel(should_cancel)
                if device_path:
                    chain = device_ingest.chain
                    chain.note_frame_upload()
                    chain.ingest_to_device_buffer(
                        self.q, src_buf, device_work,
                        src_shape=(up_h, up_w, channels), dst_shape=(height, width),
                        src_dtype=host_src.dtype, matrix=device_ingest.matrix(index),
                        gain=device_ingest.gain(index),
                        interpolation=device_ingest.interpolation, wait_for=wait_upload)
                    if (base_small is not None and device_base_index is not None
                            and index == device_base_index):
                        chain.downsample_base_on_device(
                            self.q, device_work, base_small, height, width, channels,
                            scale=device_epilogue.base_scale, value_scale=255.0)
                    chain.pack_to_codes(self.q, device_work, device_codes, pixels=n,
                                        channels=channels,
                                        dtype=np.uint8 if src_is_u8 else np.uint16,
                                        reverse=bgr_rev)
                    src_buf, bgr_rev = device_codes, False
                rh, rw = pyr_shapes[1]
                down2 = self.k['a_down2_u8'] if src_is_u8 else self.k['a_down2_u16']
                self._run(down2, (rw, rh), src_buf, gray_bufs[0], np.int32(height), np.int32(width),
                          np.int32(rh), np.int32(rw), np.int32(channels), np.int32(u8_gray),
                          wait_for=wait_upload)

                offset = gray_slot = 0
                for level in range(1, levels_count):
                    _check_cancel(should_cancel)
                    gh, gw = pyr_shapes[level]
                    rh, rw = pyr_shapes[level + 1]
                    reduced_slot = 1 + (level - 1) % 2
                    self._run(self.k['a_down2'], (rw, rh), gray_bufs[gray_slot], gray_bufs[reduced_slot],
                              np.int32(gh), np.int32(gw), np.int32(rh), np.int32(rw))
                    self._run(self.k['a_laplacian'], (gw, gh), gray_bufs[gray_slot], gray_bufs[reduced_slot],
                              lap_buf, np.int32(offset), np.int32(gh), np.int32(gw), np.int32(rh), np.int32(rw),
                              np.int32(last_weight if level == levels_count - 1 else 2048))
                    offset += gh * gw
                    gray_slot = reduced_slot

                _check_cancel(should_cancel)
                kern_name = (('a_select_u8_bgr_rev' if bgr_rev else 'a_select_u8') if src_is_u8
                             else ('a_select_u16_bgr_rev' if bgr_rev else 'a_select_u16'))
                last_event = self._run(
                    self.k[kern_name], (width, height), src_buf, gray_bufs[0], lap_buf, best_buf,
                    out_buf, acc_buf, wt_buf, stat_buf, np.int32(height), np.int32(width),
                    np.int32(channels), np.int32(levels_count), np.int32(index == 0), np.int32(u8_gray))
                deferred = ring.end(slot, last_event, (host_src, upload), keep_pinned_only=True)
                if not deferred:
                    in_flight = False
                if reader is not None and live_preview.tracks():
                    ring.wait_slot(slot) if deferred else _check_cancel(should_cancel)
                    sample = reader.read(best_buf, live_preview)
                    if sample is not None:
                        live_preview.update_best(sample, index, total, sampled=True)
                if not deferred:
                    del host_src, upload
                if progress_callback is not None:
                    progress_callback(index + 1, total)

            ring.finish_pass()
            in_flight = False
            if uploader is not None:
                uploader.close()
                uploader = None
            _release_buffers(src_bufs, gray_bufs, lap_buf)
            src_bufs = gray_bufs = lap_buf = None
            _check_cancel(should_cancel)
            in_flight = True
            self._run(self.k['a_blend_low'], n, out_buf, best_buf, acc_buf, wt_buf, stat_buf,
                      np.int32(n), np.int32(channels))

            out = np.empty(shape, dtype=out_dtype)
            if device_path and device_epilogue is not None:
                chain = device_epilogue.chain or device_ingest.chain
                # The per-frame ingest use of device_work is finished (the ring
                # drained before a_blend_low); reuse it as the epilogue input.
                if is_u8:
                    self._run(self.k['a_out_f32_u8'], (samples,), out_buf, device_work,
                              np.int32(0), np.int32(samples), np.int32(channels))
                else:
                    self._run(self.k['a_out_f32'], (samples,), out_buf, device_work,
                              np.int32(0), np.int32(samples))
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
                chunk = readback_bytes // out_dtype.itemsize
                kernel = self.k['a_out_u8'] if is_u8 else self.k['a_out_f32']
                _readback_chunks(self.cl, self.q, dst_buf, out.reshape(-1), samples, chunk, kernel,
                                 self._run, out_buf, should_cancel, (np.int32(channels),) if is_u8 else ())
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
            _release_buffers(gray_bufs, lap_buf, best_buf, out_buf, acc_buf, wt_buf, stat_buf,
                             src_bufs, dst_buf, device_work, device_codes, base_small, out_dev)
