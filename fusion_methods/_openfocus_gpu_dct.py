"""OpenCL GPU fusion for DCT block-variance fusion (opt-in via use_gpu=True)."""
from __future__ import annotations

import cv2
import numpy as np

from fusion_methods import _frame_prefetch
from fusion_methods._gpu_ingest_helper import (
    ingest_passthrough_active,
    ingest_raw_upload_bytes,
    ingest_workspace_bytes,
    prepare_raw_ingest_upload,
    run_device_ingest,
)
from fusion_methods._openfocus_gpu_base import (
    _WORKSPACE_RESERVE_BYTES,
    GpuBase,
    GpuError,
    ModuleProgramCache,
    _PinnedUploader,
    _SlotRing,
    _admit_workspace,
    _check_float_frame,
    _compute_ping_pong,
    _prepare_gpu_upload,
    _prepare_resized_f32,
    _release_buffers,
    _source_staging_bytes_common,
    _upload_kind,
    _validate_and_normalize_dtype,
)
from fusion_methods.dct import _DCT_OPENCL_MIN_EDGE
from fusion_methods.openfocus_ab import _check_cancel, _require_fusion_frames
from utils.image_utils import fuse_output_dtype
from utils.logging_setup import get_logger

_LOG = get_logger(__name__)

_DCT_K = r'''
#pragma OPENCL FP_CONTRACT OFF

static inline uint cv_bgr_to_gray_u8(__global const uchar* src, size_t pos, int C, int bgr_rev) {
    if (C == 1) return (uint)src[pos];
    size_t b = pos * (size_t)C;
    uint c0 = (uint)src[b + ((bgr_rev && C == 3) ? 2 : 0)];
    uint c1 = (uint)src[b + 1];
    uint c2 = (uint)src[b + ((bgr_rev && C == 3) ? 0 : 2)];
    return (c0 * 3735u + c1 * 19235u + c2 * 9798u + 16384u) >> 15;
}

__kernel void dct_block_var_argmax_u8_b8(
    __global const uchar* src, __global float* max_var, __global int* best_idx,
    const int orig_h, const int orig_w, const int map_h, const int map_w,
    const int C, const int bgr_rev, const int frame_idx, const int first_frame)
{
    int bx = get_group_id(0), by = get_group_id(1);
    if (bx >= map_w || by >= map_h) return;
    int tx = get_local_id(0), ty = get_local_id(1), tid = (ty << 3) | tx;
    int sy = min(by * 8 + ty, orig_h - 1);
    int sx_i = min(bx * 8 + tx, orig_w - 1);
    uint v = cv_bgr_to_gray_u8(src, (size_t)sy * (size_t)orig_w + (size_t)sx_i, C, bgr_rev);
    __local uint l_sx[64], l_sx2[64];
    l_sx[tid] = v; l_sx2[tid] = v * v;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 32; s > 1; s >>= 1) {
        if (tid < s) { l_sx[tid] += l_sx[tid + s]; l_sx2[tid] += l_sx2[tid + s]; }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (tid == 0) {
        const float inv = 1.0f / 64.0f;
        float m = (float)(l_sx[0] + l_sx[1]) * inv;
        float var = (float)(l_sx2[0] + l_sx2[1]) * inv - m * m;
        size_t pos = (size_t)by * (size_t)map_w + (size_t)bx;
        if (first_frame || var > max_var[pos]) { max_var[pos] = var; best_idx[pos] = frame_idx; }
    }
}

__kernel void dct_block_var_argmax_u16_b8(
    __global const ushort* src, __global float* max_var, __global int* best_idx,
    const int orig_h, const int orig_w, const int map_h, const int map_w,
    const int C, const int bgr_rev, const int frame_idx, const int first_frame)
{
    int bx = get_group_id(0), by = get_group_id(1);
    if (bx >= map_w || by >= map_h) return;
    int tx = get_local_id(0), ty = get_local_id(1), tid = (ty << 3) | tx;
    int sy = min(by * 8 + ty, orig_h - 1);
    int sx_i = min(bx * 8 + tx, orig_w - 1);
    size_t p = (size_t)sy * (size_t)orig_w + (size_t)sx_i;
    const float kscale = 255.0f / 65535.0f;
    float v;
    if (C == 1) {
        v = (float)src[p] * kscale;
    } else {
        size_t b = p * (size_t)C;
        float c0 = (float)src[b + ((bgr_rev && C == 3) ? 2 : 0)] * kscale;
        float c1 = (float)src[b + 1] * kscale;
        float c2 = (float)src[b + ((bgr_rev && C == 3) ? 0 : 2)] * kscale;
        v = (0.114f * c0 + 0.587f * c1) + 0.299f * c2;
    }
    __local float l_sx[64], l_sx2[64];
    l_sx[tid] = v; l_sx2[tid] = v * v;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 32; s > 1; s >>= 1) {
        if (tid < s) { l_sx[tid] += l_sx[tid + s]; l_sx2[tid] += l_sx2[tid + s]; }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (tid == 0) {
        const float inv = 1.0f / 64.0f;
        float m = (l_sx[0] + l_sx[1]) * inv;
        float var = (l_sx2[0] + l_sx2[1]) * inv - m * m;
        size_t pos = (size_t)by * (size_t)map_w + (size_t)bx;
        if (first_frame || var > max_var[pos]) { max_var[pos] = var; best_idx[pos] = frame_idx; }
    }
}

__kernel void dct_block_var_argmax_u8(
    __global const uchar* src, __global float* max_var, __global int* best_idx,
    const int orig_h, const int orig_w, const int map_h, const int map_w,
    const int block_size, const int C, const int bgr_rev, const int frame_idx, const int first_frame)
{
    int bx = get_global_id(0), by = get_global_id(1);
    if (bx >= map_w || by >= map_h) return;
    int y0 = by * block_size, x0 = bx * block_size;
    int max_y = orig_h - 1, max_x = orig_w - 1;
    float var;
    if (block_size <= 16) {
        uint sx = 0u, sx2 = 0u;
        int interior = (y0 + block_size <= orig_h && x0 + block_size <= orig_w);
        for (int dy = 0; dy < block_size; ++dy) {
            size_t row = (size_t)(interior ? (y0 + dy) : min(y0 + dy, max_y)) * (size_t)orig_w;
            for (int dx = 0; dx < block_size; ++dx) {
                int sx_i = interior ? (x0 + dx) : min(x0 + dx, max_x);
                uint v = cv_bgr_to_gray_u8(src, row + (size_t)sx_i, C, bgr_rev);
                sx += v; sx2 += v * v;
            }
        }
        float inv = 1.0f / (float)(block_size * block_size);
        float m = (float)sx * inv;
        var = (float)sx2 * inv - m * m;
    } else {
        float inv_side = 1.0f / (float)block_size, col_s = 0.0f, col_s2 = 0.0f;
        for (int dy = 0; dy < block_size; ++dy) {
            size_t row = (size_t)min(y0 + dy, max_y) * (size_t)orig_w;
            float row_s = 0.0f, row_s2 = 0.0f;
            for (int dx = 0; dx < block_size; ++dx) {
                float v = (float)cv_bgr_to_gray_u8(src, row + (size_t)min(x0 + dx, max_x), C, bgr_rev);
                row_s = row_s + v; row_s2 = row_s2 + v * v;
            }
            col_s = col_s + row_s * inv_side; col_s2 = col_s2 + row_s2 * inv_side;
        }
        float m = col_s * inv_side;
        var = col_s2 * inv_side - m * m;
    }
    size_t pos = (size_t)by * (size_t)map_w + (size_t)bx;
    if (first_frame || var > max_var[pos]) { max_var[pos] = var; best_idx[pos] = frame_idx; }
}

#define DEFINE_BLOCK_VAR_ARGMAX(NAME, SRC_T, CONV_EXPR) \
__kernel void NAME( \
    __global const SRC_T* src, __global float* max_var, __global int* best_idx, \
    const int orig_h, const int orig_w, const int map_h, const int map_w, \
    const int block_size, const int C, const int bgr_rev, const int frame_idx, const int first_frame) \
{ \
    int bx = get_global_id(0), by = get_global_id(1); \
    if (bx >= map_w || by >= map_h) return; \
    int y0 = by * block_size, x0 = bx * block_size, max_y = orig_h - 1, max_x = orig_w - 1; \
    float inv_side = 1.0f / (float)block_size, col_s = 0.0f, col_s2 = 0.0f; \
    for (int dy = 0; dy < block_size; ++dy) { \
        size_t row = (size_t)min(y0 + dy, max_y) * (size_t)orig_w; \
        float row_s = 0.0f, row_s2 = 0.0f; \
        for (int dx = 0; dx < block_size; ++dx) { \
            size_t p = row + (size_t)min(x0 + dx, max_x); \
            float v; \
            if (C == 1) { SRC_T raw0 = src[p]; v = (CONV_EXPR); } \
            else { \
                size_t b = p * (size_t)C; \
                SRC_T raw0 = src[b + ((bgr_rev && C == 3) ? 2 : 0)]; float c0 = (CONV_EXPR); \
                raw0 = src[b + 1];                                    float c1 = (CONV_EXPR); \
                raw0 = src[b + ((bgr_rev && C == 3) ? 0 : 2)];        float c2 = (CONV_EXPR); \
                v = (0.114f * c0 + 0.587f * c1) + 0.299f * c2; \
            } \
            row_s = row_s + v; row_s2 = row_s2 + v * v; \
        } \
        col_s = col_s + row_s * inv_side; col_s2 = col_s2 + row_s2 * inv_side; \
    } \
    float m = col_s * inv_side, var = col_s2 * inv_side - m * m; \
    size_t pos = (size_t)by * (size_t)map_w + (size_t)bx; \
    if (first_frame || var > max_var[pos]) { max_var[pos] = var; best_idx[pos] = frame_idx; } \
}

DEFINE_BLOCK_VAR_ARGMAX(dct_block_var_argmax_u16, ushort, ((float)raw0 * (255.0f / 65535.0f)))
DEFINE_BLOCK_VAR_ARGMAX(dct_block_var_argmax_f32, float, raw0)

__kernel void dct_median_filter_i32(
    __global const int* src, __global int* dst, const int h, const int w, const int ksize)
{
    int x = get_global_id(0), y = get_global_id(1);
    if (x >= w || y >= h) return;
    int r = ksize >> 1, center = src[(size_t)y * (size_t)w + (size_t)x];
    int buf[49], pos = 0, uniform = 1;
    int interior = (y >= r && y < h - r && x >= r && x < w - r);
    for (int dy = -r; dy <= r; ++dy) {
        size_t row = (size_t)(interior ? (y + dy) : clamp(y + dy, 0, h - 1)) * (size_t)w;
        for (int dx = -r; dx <= r; ++dx) {
            int v = src[row + (size_t)(interior ? (x + dx) : clamp(x + dx, 0, w - 1))];
            if (v != center) uniform = 0;
            buf[pos++] = v;
        }
    }
    if (uniform) { dst[(size_t)y * (size_t)w + (size_t)x] = center; return; }
    int k = pos >> 1, lo = 0, hi = pos - 1;
    while (lo < hi) {
        int pivot = buf[(lo + hi) >> 1], i = lo, j = hi;
        while (i <= j) {
            while (buf[i] < pivot) ++i;
            while (buf[j] > pivot) --j;
            if (i <= j) { int tmp = buf[i]; buf[i] = buf[j]; buf[j] = tmp; ++i; --j; }
        }
        if (k <= j) hi = j; else if (k >= i) lo = i; else break;
    }
    dst[(size_t)y * (size_t)w + (size_t)x] = buf[k];
}

__kernel void dct_mark_active_i32(
    __global const int* final_idx, volatile __global uint* active_flags,
    const int n_blocks, const int count)
{
    int gid = get_global_id(0);
    if (gid >= n_blocks) return;
    int f = final_idx[gid];
    if (gid > 0 && final_idx[gid - 1] == f) return;
    if (f >= 0 && f < count) atomic_or(&active_flags[f], 1u);
}

#define DEFINE_COPY_BLOCKS(NAME, SRC_T, DST_T, CONV_EXPR) \
__kernel void NAME( \
    __global const SRC_T* src, __global const int* final_idx, __global DST_T* out, \
    const int orig_h, const int orig_w, const int map_w, const int block_size, \
    const int C, const int bgr_rev, const int frame_idx) \
{ \
    int x = get_global_id(0), y = get_global_id(1); \
    if (x >= orig_w || y >= orig_h) return; \
    int bx = x / block_size, by = y / block_size; \
    if (final_idx[(size_t)by * (size_t)map_w + (size_t)bx] != frame_idx) return; \
    size_t p = (size_t)y * (size_t)orig_w + (size_t)x, ob = p * 3; \
    if (C == 1) { \
        SRC_T raw0 = src[p]; DST_T v = (CONV_EXPR); \
        out[ob] = v; out[ob + 1] = v; out[ob + 2] = v; \
    } else { \
        size_t ib = p * (size_t)C; \
        SRC_T raw0 = src[ib + ((bgr_rev && C == 3) ? 2 : 0)]; out[ob] = (CONV_EXPR); \
        raw0 = src[ib + 1];                                    out[ob + 1] = (CONV_EXPR); \
        raw0 = src[ib + ((bgr_rev && C == 3) ? 0 : 2)];        out[ob + 2] = (CONV_EXPR); \
    } \
}

DEFINE_COPY_BLOCKS(dct_copy_u8_u8, uchar, uchar, raw0)
DEFINE_COPY_BLOCKS(dct_copy_u8_f32, uchar, float, (float)raw0)
DEFINE_COPY_BLOCKS(dct_copy_u16_f32, ushort, float, ((float)raw0 * (255.0f / 65535.0f)))
DEFINE_COPY_BLOCKS(dct_copy_f32_f32, float, float, raw0)
'''

_KERNEL_NAMES = (
    'dct_block_var_argmax_u8_b8', 'dct_block_var_argmax_u16_b8', 'dct_block_var_argmax_u8',
    'dct_block_var_argmax_u16', 'dct_block_var_argmax_f32', 'dct_median_filter_i32',
    'dct_mark_active_i32', 'dct_copy_u8_u8', 'dct_copy_u8_f32', 'dct_copy_u16_f32',
    'dct_copy_f32_f32',
)
_PROGRAM_CACHE = None
_CACHE = ModuleProgramCache(globals(), _KERNEL_NAMES, _DCT_K)
_get_or_build_program, _invalidate_program_cache = _CACHE.get_or_build, _CACHE.invalidate

def _source_staging_bytes(frame, shape):
    resized = tuple(frame.shape[:2]) != tuple(shape[:2])
    staging = _source_staging_bytes_common(frame, resized, int(shape[0]) * int(shape[1]) * 12)
    if not resized and not isinstance(frame, np.ndarray):
        from core.source_frames import ProcessedFrame
        if isinstance(frame, ProcessedFrame):
            # Processed wrappers (crops, scaled previews) can materialize
            # the processed array and a packing copy for upload beside the
            # parent decode estimate the resolution carries.
            staging += frame.nbytes * 2
    return staging

def _frame_upload_bytes(frame, shape):
    channels = 3 if tuple(frame.shape[:2]) != tuple(shape[:2]) else (frame.shape[2] if frame.ndim == 3 else 1)
    return int(shape[0]) * int(shape[1]) * channels * min(4, np.dtype(frame.dtype).itemsize)

def _supports_b8_local(cl, device, kernel) -> bool:
    try:
        max_wg = int(kernel.get_work_group_info(cl.kernel_work_group_info.WORK_GROUP_SIZE, device))
        item_sizes = getattr(device, 'max_work_item_sizes', (8, 8))
        return max_wg >= 64 and len(item_sizes) >= 2 and min(item_sizes[:2]) >= 8 and int(getattr(device, 'local_mem_size', 1024)) >= 512
    except Exception:
        _LOG.debug('b8 local-workgroup support probe failed', exc_info=True)
        return False

class GpuDct(GpuBase):
    _invalidate_cache = staticmethod(_invalidate_program_cache)

    def __init__(self):
        self._init_device(_CACHE, 'OpenCL GPU DCT')
        self._b8_local = _supports_b8_local(self.cl, self.device, self.k['dct_block_var_argmax_u8_b8'])

    def _run(self, kernel, gsize, *args, lsize=None, wait_for=None, pad=True):
        return super()._run(kernel, gsize, *args, lsize=lsize, wait_for=wait_for, pad=pad)

    def fuse(self, frames, block_size, kernel_size, should_cancel=None, progress_callback=None, device_ingest=None):
        kw = {'device_ingest': device_ingest} if device_ingest is not None else {}
        return self._execute_locked(should_cancel, lambda wrap_cb: self._fuse_locked(
            frames, block_size, kernel_size, should_cancel, wrap_cb(progress_callback), **kw), 'OpenCL GPU DCT')

    def _fuse_locked(self, frames, block_size, kernel_size, should_cancel, progress_callback, device_ingest=None):
        from core import resource_policy
        from core.source_frames import (
            resolve_frame, without_source_cache_growth, without_storing_resolved_frames,
        )

        _require_fusion_frames(frames)
        block_size, ksize = max(2, int(block_size)), int(kernel_size) | 1
        orig_h, orig_w = int(frames[0].shape[0]), int(frames[0].shape[1])
        if min(orig_h, orig_w) < _DCT_OPENCL_MIN_EDGE:
            raise GpuError(f'DCT GPU needs image dimensions of at least {_DCT_OPENCL_MIN_EDGE} pixels')
        map_h, map_w = (orig_h + block_size - 1) // block_size, (orig_w + block_size - 1) // block_size
        if map_h == 0 or map_w == 0:
            raise ValueError('Block size is too large for image size.')

        shape, n_blocks, count = (orig_h, orig_w, 3), map_h * map_w, len(frames)
        device_path = ingest_passthrough_active(device_ingest, frames, None, orig_h, orig_w)
        all_u8 = all(getattr(f, 'dtype', None) == np.uint8 for f in frames)
        device_channels = max(1 if f.ndim == 2 else int(f.shape[2]) for f in frames)
        total_steps = count * 2
        if progress_callback is not None:
            progress_callback(0, total_steps)
        _check_cancel(should_cancel)
        out_dtype = fuse_output_dtype(frames)
        is_u8_out = out_dtype == np.uint8
        out_bytes = orig_h * orig_w * 3 * (1 if is_u8_out else 4)

        snapshot = resource_policy.probe_memory()
        host_budget = resource_policy.ram_ceiling(snapshot)
        source_peak = src_bytes = 0
        if device_path:
            src_bytes, source_peak = ingest_raw_upload_bytes(frames)
        for frame in frames:
            _check_cancel(should_cancel)
            if not device_path:
                source_peak = max(source_peak, _source_staging_bytes(frame, shape))
                src_bytes = max(src_bytes, _frame_upload_bytes(frame, shape))
        staging = max(source_peak, out_bytes * 2) + _WORKSPACE_RESERVE_BYTES
        if staging > host_budget:
            raise GpuError(f'DCT GPU staging exceeds the host memory budget ({staging >> 20} MiB needed, {host_budget >> 20} MiB available)')
        work_bytes = code_bytes = 0
        if device_path:
            work_bytes, code_bytes, _ = ingest_workspace_bytes(orig_h, orig_w, device_channels, is_u8=all_u8)
        need = src_bytes + out_bytes + work_bytes + code_bytes + 8 * n_blocks + _WORKSPACE_RESERVE_BYTES
        limit, _ = _admit_workspace(self.device, snapshot, host_budget, staging, need,
                                    max(src_bytes, out_bytes, 4 * n_blocks, work_bytes + code_bytes), 'DCT GPU')

        def prepare_upload(index, cancelled):
            if device_path:
                return prepare_raw_ingest_upload(frames[index], orig_h, orig_w, 'DCT', cancelled)
            _check_cancel(cancelled)
            with without_source_cache_growth(), without_storing_resolved_frames():
                raw = resolve_frame(frames[index], should_cancel=cancelled)
            _check_cancel(cancelled)
            _check_float_frame(raw)
            if raw.shape[:2] != (orig_h, orig_w):
                host_src = _prepare_resized_f32(raw, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
                return host_src, 3, _upload_kind(host_src.dtype), 0
            channels, dtype = _validate_and_normalize_dtype(raw, orig_h, orig_w, 'DCT')
            host_src, bgr_rev = _prepare_gpu_upload(raw, dtype)
            del raw
            return host_src, channels, _upload_kind(dtype), (1 if bgr_rev else 0)

        src_bufs, max_var_buf = (), None
        idx_buf = active_buf = out_buf = uploader = pass1_iter = pass3_iter = None
        work_buf = code_buf = None
        in_flight = False
        cancel_fn = lambda: _check_cancel(should_cancel)  # noqa: E731
        try:
            prefetch_budget, prefetch_slots, ping_pong = _compute_ping_pong(
                self.device, count, need, src_bytes, limit, host_budget, staging, source_peak, max_slots=6)
            src_bufs = tuple(self.cl.Buffer(self.ctx, self.mf.READ_ONLY, max(1, src_bytes)) for _ in range(2 if ping_pong else 1))
            if device_path:
                work_buf = self.cl.Buffer(self.ctx, self.mf.READ_WRITE, max(1, work_bytes))
                code_buf = self.cl.Buffer(self.ctx, self.mf.READ_WRITE, max(1, code_bytes))
            max_var_buf = self.cl.Buffer(self.ctx, self.mf.READ_WRITE, max(1, 4 * n_blocks))
            idx_buf = self.cl.Buffer(self.ctx, self.mf.READ_WRITE, max(1, 4 * n_blocks))
            if ping_pong:
                uploader = _PinnedUploader(
                    self.cl, self.ctx, self.q, getattr(self, 'tq', None), 2, src_bytes,
                )

            use_b8 = (block_size == 8) and bool(getattr(self, '_b8_local', False))
            pass1_iter = _frame_prefetch._iter_prefetched_indices(range(count), prepare_upload, slots=prefetch_slots, item_bytes=src_bytes, should_cancel=should_cancel)
            ring = _SlotRing(self.cl, self.q, src_bufs, ping_pong, uploader, cancel_fn)
            for item in pass1_iter:
                index, (h_src, ch, kind, bgr_rev) = item
                slot, src_buf, wait_upload, upload = ring.begin(index, h_src)
                in_flight = True
                if device_path:
                    src_buf, kind, bgr_rev = run_device_ingest(
                        device_ingest, self.q, src_buf, work_buf, code_buf, h_src,
                        index, orig_h, orig_w, ch, bgr_rev, wait_for=wait_upload)
                    wait_upload = None
                if use_b8 and kind in ('u8', 'u16'):
                    last_ev = self._run(self.k[f'dct_block_var_argmax_{kind}_b8'], (map_w * 8, map_h * 8), src_buf, max_var_buf,
                                        idx_buf, np.int32(orig_h), np.int32(orig_w), np.int32(map_h), np.int32(map_w),
                                        np.int32(ch), np.int32(bgr_rev), np.int32(index), np.int32(index == 0), lsize=(8, 8), wait_for=wait_upload)
                else:
                    last_ev = self._run(self.k[f'dct_block_var_argmax_{kind}'], (map_w, map_h), src_buf, max_var_buf,
                                        idx_buf, np.int32(orig_h), np.int32(orig_w), np.int32(map_h), np.int32(map_w),
                                        np.int32(block_size), np.int32(ch), np.int32(bgr_rev), np.int32(index), np.int32(index == 0), wait_for=wait_upload)
                if not ring.end(slot, last_ev, (h_src, upload)):
                    in_flight = False
                    del h_src, upload
                if progress_callback is not None:
                    progress_callback(index + 1, total_steps)

            pass1_iter.close()
            pass1_iter = None
            ring.finish_pass()
            in_flight = False
            _check_cancel(should_cancel)

            if ksize <= 7:
                in_flight = True
                if ksize > 1:
                    self._run(self.k['dct_median_filter_i32'], (map_w, map_h), idx_buf, max_var_buf, np.int32(map_h), np.int32(map_w), np.int32(ksize))
                    self._run(self.k['dct_median_filter_i32'], (map_w, map_h), max_var_buf, idx_buf, np.int32(map_h), np.int32(map_w), np.int32(ksize))
                active_buf = self.cl.Buffer(self.ctx, self.mf.READ_WRITE, max(4, count * 4))
                self.cl.enqueue_fill_buffer(self.q, active_buf, np.uint32(0), 0, max(4, count * 4))
                self._run(self.k['dct_mark_active_i32'], (n_blocks,), idx_buf, active_buf, np.int32(n_blocks), np.int32(count))
                active_flags = np.empty(count, dtype=np.uint32)
                self.cl.enqueue_copy(self.q, active_flags, active_buf, is_blocking=True)
                in_flight = False
                _release_buffers(active_buf, max_var_buf)
                active_buf = max_var_buf = None
                active_indices = [i for i in range(count) if active_flags[i]]
            else:
                from scipy.ndimage import median_filter
                _release_buffers(max_var_buf)
                max_var_buf = None
                best_index_map = np.empty((map_h, map_w), dtype=np.int32)
                in_flight = True
                self.cl.enqueue_copy(self.q, best_index_map, idx_buf, is_blocking=True)
                in_flight = False
                _check_cancel(should_cancel)
                filtered = median_filter(best_index_map, size=ksize, mode='nearest')
                _check_cancel(should_cancel)
                final_index_map = np.ascontiguousarray(median_filter(filtered, size=ksize, mode='nearest'), dtype=np.int32)
                del best_index_map, filtered
                unique_set = set(int(v) for v in np.unique(final_index_map))
                active_indices = [i for i in range(count) if i in unique_set]
                in_flight = True
                self.cl.enqueue_copy(self.q, idx_buf, final_index_map, is_blocking=True)
                in_flight = False
                del final_index_map

            out_buf = self.cl.Buffer(self.ctx, self.mf.WRITE_ONLY, max(1, out_bytes))
            in_flight = True
            self.cl.enqueue_fill_buffer(self.q, out_buf, np.uint8(0) if is_u8_out else np.float32(0.0), 0, out_bytes)
            pass3_slots = _frame_prefetch.prefetch_window(prefetch_budget, staging, source_peak, len(active_indices), max_slots=6)
            pass3_iter = _frame_prefetch._iter_prefetched_indices(active_indices, prepare_upload, slots=pass3_slots, item_bytes=src_bytes, should_cancel=should_cancel)
            ring3, next_progress = _SlotRing(self.cl, self.q, src_bufs, ping_pong, uploader, cancel_fn), 0
            for step_pos, item in enumerate(pass3_iter):
                index, (h_src, ch, kind, bgr_rev) = item
                slot, src_buf, wait_upload, upload = ring3.begin(step_pos, h_src)
                in_flight = True
                if device_path:
                    src_buf, kind, bgr_rev = run_device_ingest(
                        device_ingest, self.q, src_buf, work_buf, code_buf, h_src,
                        index, orig_h, orig_w, ch, bgr_rev, wait_for=wait_upload)
                    wait_upload = None
                last_ev = self._run(
                    self.k[f"dct_copy_{kind}_{'u8' if is_u8_out else 'f32'}"], (orig_w, orig_h),
                    src_buf, idx_buf, out_buf, np.int32(orig_h), np.int32(orig_w),
                    np.int32(map_w), np.int32(block_size), np.int32(ch), np.int32(bgr_rev), np.int32(index), wait_for=wait_upload)
                if not ring3.end(slot, last_ev, (h_src, upload)):
                    in_flight = False
                    del h_src, upload
                if progress_callback is not None:
                    while next_progress <= index:
                        progress_callback(count + next_progress + 1, total_steps)
                        next_progress += 1

            pass3_iter.close()
            pass3_iter = None
            ring3.finish_pass()
            if in_flight:
                self.q.finish()
                in_flight = False
            if uploader is not None:
                uploader.close()
                uploader = None
            _release_buffers(src_bufs, idx_buf)
            src_bufs, idx_buf = (), None
            _check_cancel(should_cancel)
            out = np.empty(shape, dtype=out_dtype)
            in_flight = True
            self.cl.enqueue_copy(self.q, out, out_buf, is_blocking=True)
            in_flight = False
            if progress_callback is not None:
                progress_callback(total_steps, total_steps)
            _check_cancel(should_cancel)
            return out
        except BaseException:
            if in_flight:
                self._drain_queue()
            raise
        finally:
            if uploader is not None:
                uploader.close()
            if pass1_iter is not None:
                pass1_iter.close()
            if pass3_iter is not None:
                pass3_iter.close()
            _release_buffers(src_bufs, max_var_buf, idx_buf, active_buf, out_buf, work_buf, code_buf)
