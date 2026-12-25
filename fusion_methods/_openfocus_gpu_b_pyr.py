"""OpenCL GPU streaming multi-scale Gaussian differential pyramid merge for OpenFocus B."""
from __future__ import annotations

import numpy as np

from fusion_methods import _frame_prefetch
from fusion_methods._openfocus_gpu import _alloc_upload_ring
from fusion_methods._openfocus_gpu_base import (
    _READBACK_BUFFER_BYTES,
    _WORKSPACE_RESERVE_BYTES,
    GpuBase,
    GpuError,
    ModuleProgramCache,
    _SlotRing,
    _compute_ping_pong,
    _free_vram_impl,
    _hook,
    _prepare_gpu_upload,
    _release_buffers,
)
from fusion_methods._openfocus_gpu_c import (
    _STRIP_ROWS,
    _gauss_pyramid_dims,
    _make_bilinear_axis_plan,
    _make_gauss_axis_plan,
)
from fusion_methods.openfocus_ab import _check_cancel
from fusion_methods.openfocus_bc import _source_codes

_KERNEL_NAMES = (
    'b_gauss_v_src_strip', 'b_gauss_h_u16_strip',
    'b_gauss_v_u16_strip', 'b_diff_merge_up_strip',
    'b_merge_top_src', 'b_collapse_up_strip',
    'b_out_u8', 'b_out_f32', 'b_out_epilogue_f32',
)

_PROGRAM_CACHE = None

_B_PYR_K = r'''
#pragma OPENCL FP_CONTRACT OFF

#define B_SCALE_TO_255 (255.0f / 65535.0f)

static inline ushort b_to_u16(__global const uchar* src, size_t k, int c, int C,
                              int kind, int rev)
{
    size_t i = k * (size_t)C + (size_t)(rev && C == 3 ? 2 - c : c);
    if (kind == 0) return (ushort)((uint)src[i] << 8);
    if (kind == 5) return (ushort)((uint)src[i] * 257u);
    if (kind == 1) return ((__global const ushort*)src)[i];
    float fv = ((__global const float*)src)[i];
    if (kind == 2) return (ushort)clamp(rint(fv * 255.0f) * 256.0f, 0.0f, 65535.0f);
    if (kind == 6) return (ushort)clamp(rint(fv * 255.0f) * 257.0f, 0.0f, 65535.0f);
    if (kind == 3) return (ushort)clamp(rint(fv * 65535.0f), 0.0f, 65535.0f);
    return (ushort)clamp(rint(fv * 257.0f), 0.0f, 65535.0f);
}

static inline void b_merge_pixel(__global ushort* merged, size_t dp, int C,
                                 const ushort vals[4], ushort dval,
                                 int frame_index, int base, int step)
{
    if (frame_index == 0) {
        for (int c = 0; c < C; ++c) merged[dp + (size_t)c] = vals[c];
        return;
    }
    int delta = (int)dval - base;
    if (delta >= 0) {
        if (delta <= step) {
            for (int c = 0; c < C; ++c) merged[dp + (size_t)c] = vals[c];
        }
    } else if (delta > -step) {
        int w = 1024 - (int)(((long)(-delta) << 10) / (long)step);
        if (w > 0) {
            int iw = 1024 - w;
            for (int c = 0; c < C; ++c) {
                int old_v = (int)merged[dp + (size_t)c];
                int new_v = (int)vals[c];
                merged[dp + (size_t)c] = (ushort)((old_v * iw + new_v * w) >> 10);
            }
        }
    }
}

__kernel void b_gauss_v_src_strip(__global const uchar* src, __global float* tmp,
                                  __global const int* vi, __global const float* vw,
                                  const int SW, const int y0, const int rows,
                                  const int C, const int kind, const int rev, const int VT)
{
    int x = get_global_id(0), yl = get_global_id(1);
    if (x >= SW || yl >= rows) return;
    size_t base_t = (size_t)(y0 + yl) * (size_t)VT;
    size_t dst_off = ((size_t)yl * (size_t)SW + (size_t)x) * (size_t)C;
    for (int c = 0; c < C; ++c) {
        float acc = 0.0f;
        for (int t = 0; t < VT; ++t) {
            float w = vw[base_t + (size_t)t];
            if (w != 0.0f) acc += (float)b_to_u16(src, (size_t)vi[base_t + (size_t)t] * (size_t)SW + (size_t)x, c, C, kind, rev) * w;
        }
        tmp[dst_off + (size_t)c] = acc;
    }
}

__kernel void b_gauss_h_u16_strip(__global const float* tmp, __global ushort* dst,
                                  __global const int* hi, __global const float* hw,
                                  const int SW, const int y0, const int rows,
                                  const int DW, const int C, const int HT)
{
    int x = get_global_id(0), yl = get_global_id(1);
    if (x >= DW || yl >= rows) return;
    size_t base_t = (size_t)x * (size_t)HT;
    size_t src_row = (size_t)yl * (size_t)SW * (size_t)C;
    size_t dst_off = ((size_t)(y0 + yl) * (size_t)DW + (size_t)x) * (size_t)C;
    for (int c = 0; c < C; ++c) {
        float v = 0.0f;
        for (int t = 0; t < HT; ++t) {
            float w = hw[base_t + (size_t)t];
            if (w != 0.0f) v += tmp[src_row + (size_t)hi[base_t + (size_t)t] * (size_t)C + (size_t)c] * w;
        }
        float r = v + 0.5f;
        dst[dst_off + (size_t)c] = (ushort)(r <= 0.0f ? 0 : (r >= 65535.0f ? 65535 : (int)r));
    }
}

__kernel void b_gauss_v_u16_strip(__global const ushort* src, __global float* tmp,
                                  __global const int* vi, __global const float* vw,
                                  const int SW, const int y0, const int rows,
                                  const int C, const int VT)
{
    int x = get_global_id(0), yl = get_global_id(1);
    if (x >= SW || yl >= rows) return;
    size_t base_t = (size_t)(y0 + yl) * (size_t)VT;
    size_t row_e = (size_t)SW * (size_t)C, xc = (size_t)x * (size_t)C;
    size_t dst_off = (size_t)yl * row_e + xc;
    for (int c = 0; c < C; ++c) {
        float acc = 0.0f;
        for (int t = 0; t < VT; ++t) {
            float w = vw[base_t + (size_t)t];
            if (w != 0.0f) acc += (float)src[(size_t)vi[base_t + (size_t)t] * row_e + xc + (size_t)c] * w;
        }
        tmp[dst_off + (size_t)c] = acc;
    }
}

__kernel void b_diff_merge_up_strip(__global const uchar* cur_src, __global const float* tmp,
                                    __global const int* hi, __global const float* hw,
                                    __global ushort* merged, __global const ushort* depth,
                                    const int SW, const int y0, const int rows, const int DW,
                                    const int C, const int kind, const int rev,
                                    const int frame_index, const int base, const int step,
                                    const int HT)
{
    int x = get_global_id(0), yl = get_global_id(1);
    if (x >= DW || yl >= rows) return;
    size_t p = (size_t)(y0 + yl) * (size_t)DW + (size_t)x;
    ushort dval = depth[p];
    if (frame_index > 0) {
        int delta = (int)dval - base;
        if (delta > step || delta <= -step) return;
    }
    size_t base_t = (size_t)x * (size_t)HT, src_row = (size_t)yl * (size_t)SW * (size_t)C;
    ushort det[4];
    for (int c = 0; c < C; ++c) {
        float v = 0.0f;
        for (int t = 0; t < HT; ++t) {
            float w = hw[base_t + (size_t)t];
            if (w != 0.0f) v += tmp[src_row + (size_t)hi[base_t + (size_t)t] * (size_t)C + (size_t)c] * w;
        }
        float ur = v + 0.5f;
        int up_v = ur <= 0.0f ? 0 : (ur >= 65535.0f ? 65535 : (int)ur);
        int diff_i = ((int)b_to_u16(cur_src, p, c, C, kind, rev) - up_v) / 2 + 32768;
        det[c] = (ushort)(diff_i < 0 ? 0 : (diff_i > 65535 ? 65535 : diff_i));
    }
    b_merge_pixel(merged, p * (size_t)C, C, det, dval, frame_index, base, step);
}

__kernel void b_merge_top_src(__global const uchar* src, __global ushort* merged,
                              __global const ushort* depth, const ulong n_pixels,
                              const int C, const int kind, const int rev,
                              const int frame_index, const int base, const int step)
{
    size_t p = get_global_id(0);
    if (p >= n_pixels) return;
    ushort dval = depth[p];
    if (frame_index > 0) {
        int delta = (int)dval - base;
        if (delta > step || delta <= -step) return;
    }
    ushort vals[4];
    for (int c = 0; c < C; ++c) vals[c] = b_to_u16(src, p, c, C, kind, rev);
    b_merge_pixel(merged, p * (size_t)C, C, vals, dval, frame_index, base, step);
}

__kernel void b_collapse_up_strip(__global ushort* fine_merged, __global const float* tmp,
                                  __global const int* hi, __global const float* hw,
                                  const int SW, const int y0, const int rows,
                                  const int DW, const int C, const int HT)
{
    int x = get_global_id(0), yl = get_global_id(1);
    if (x >= DW || yl >= rows) return;
    size_t base_t = (size_t)x * (size_t)HT, src_row = (size_t)yl * (size_t)SW * (size_t)C;
    size_t dp = ((size_t)(y0 + yl) * (size_t)DW + (size_t)x) * (size_t)C;
    for (int c = 0; c < C; ++c) {
        float v = 0.0f;
        for (int t = 0; t < HT; ++t) {
            float w = hw[base_t + (size_t)t];
            if (w != 0.0f) v += tmp[src_row + (size_t)hi[base_t + (size_t)t] * (size_t)C + (size_t)c] * w;
        }
        float r = v + 0.5f;
        int bg = r <= 0.0f ? 0 : (r >= 65535.0f ? 65535 : (int)r);
        int out_v = ((int)fine_merged[dp + (size_t)c] - 32768) * 2 + bg;
        fine_merged[dp + (size_t)c] = (ushort)(out_v < 0 ? 0 : (out_v > 65535 ? 65535 : out_v));
    }
}

__kernel void b_out_u8(__global const ushort* src, __global uchar* dst,
                       const ulong start_pix, const ulong n_pixels, const int C)
{
    size_t i = get_global_id(0);
    if (i >= n_pixels) return;
    size_t sp = (start_pix + i) * (size_t)C;
    size_t dp = i * (size_t)C;
    for (int c = 0; c < C; ++c) {
        dst[dp + (size_t)c] = (uchar)(src[sp + (size_t)c] >> 8);
    }
}

__kernel void b_out_f32(__global const ushort* src, __global float* dst,
                        const ulong start_pix, const ulong n_pixels, const int C)
{
    size_t i = get_global_id(0);
    if (i >= n_pixels) return;
    size_t sp = (start_pix + i) * (size_t)C;
    size_t dp = i * (size_t)C;
    for (int c = 0; c < C; ++c) {
        dst[dp + (size_t)c] = clamp((float)src[sp + (size_t)c] * B_SCALE_TO_255, 0.0f, 255.0f);
    }
}

__kernel void b_out_epilogue_f32(__global const ushort* src, __global float* dst,
                                 const ulong n_pixels, const int C, const int is_u8)
{
    size_t i = get_global_id(0);
    if (i >= n_pixels) return;
    size_t sp = i * (size_t)C;
    for (int c = 0; c < C; ++c) {
        ushort v = src[sp + (size_t)c];
        dst[sp + (size_t)c] = is_u8
            ? (float)(v >> 8)
            : clamp((float)v * B_SCALE_TO_255, 0.0f, 255.0f);
    }
}
'''


def _b_pyr_program_source(_opts):
    return _B_PYR_K


_CACHE = ModuleProgramCache(globals(), _KERNEL_NAMES, _b_pyr_program_source)
_get_or_build_program = _CACHE.get_or_build
_invalidate_program_cache = _CACHE.invalidate


class GpuBPyramidMerge(GpuBase):
    """Device-resident streaming multi-scale Gaussian differential pyramid merge for OpenFocus B."""

    _invalidate_cache = staticmethod(_invalidate_program_cache)

    def __init__(self):
        self._init_device(_CACHE, 'OpenCL GPU B Pyramid')

    def _f32(self, elems: int):
        return self.cl.Buffer(self.ctx, self.mf.READ_WRITE, max(1, elems * 4))

    def _u16(self, elems: int):
        return self.cl.Buffer(self.ctx, self.mf.READ_WRITE, max(1, elems * 2))

    def _ro(self, arr: np.ndarray):
        host = np.ascontiguousarray(arr)
        return self.cl.Buffer(self.ctx, self.mf.READ_ONLY | self.mf.COPY_HOST_PTR, hostbuf=host)

    def _down_striped(self, src, dst, tmp, sw, dh, dw, channels, kind, rev,
                      dvi, dvw, dhi, dhw, *, vt: int, ht: int, wait_for=None):
        ev = wait_for
        for y0 in range(0, dh, _STRIP_ROWS):
            rows = min(_STRIP_ROWS, dh - y0)
            self._run(self.k['b_gauss_v_src_strip'], (sw, rows), src, tmp, dvi, dvw,
                      np.int32(sw), np.int32(y0), np.int32(rows),
                      np.int32(channels), np.int32(kind), np.int32(rev), np.int32(vt),
                      wait_for=ev, pad=True)
            ev = None
            self._run(self.k['b_gauss_h_u16_strip'], (dw, rows), tmp, dst, dhi, dhw,
                      np.int32(sw), np.int32(y0), np.int32(rows),
                      np.int32(dw), np.int32(channels), np.int32(ht), pad=True)

    def _merge_level_striped(self, cur_src, nxt_u16, tmp, merged_buf, depth_buf,
                             nw, lh, lw, channels, kind, rev, frame_index, base, step,
                             uvi, uvw, uhi, uhw, *, vt: int, ht: int):
        last_ev = None
        for y0 in range(0, lh, _STRIP_ROWS):
            rows = min(_STRIP_ROWS, lh - y0)
            self._run(self.k['b_gauss_v_u16_strip'], (nw, rows), nxt_u16, tmp, uvi, uvw,
                      np.int32(nw), np.int32(y0), np.int32(rows), np.int32(channels),
                      np.int32(vt), pad=True)
            last_ev = self._run(
                self.k['b_diff_merge_up_strip'], (lw, rows), cur_src, tmp, uhi, uhw,
                merged_buf, depth_buf,
                np.int32(nw), np.int32(y0), np.int32(rows), np.int32(lw),
                np.int32(channels), np.int32(kind), np.int32(rev),
                np.int32(frame_index), np.int32(base), np.int32(step), np.int32(ht), pad=True,
            )
        return last_ev

    def _collapse_striped(self, coarse_merged, fine_merged, tmp, nw, lh, lw,
                          channels, uvi, uvw, uhi, uhw, *, vt: int, ht: int):
        for y0 in range(0, lh, _STRIP_ROWS):
            rows = min(_STRIP_ROWS, lh - y0)
            self._run(self.k['b_gauss_v_u16_strip'], (nw, rows), coarse_merged, tmp, uvi, uvw,
                      np.int32(nw), np.int32(y0), np.int32(rows), np.int32(channels),
                      np.int32(vt), pad=True)
            self._run(self.k['b_collapse_up_strip'], (lw, rows), fine_merged, tmp, uhi, uhw,
                      np.int32(nw), np.int32(y0), np.int32(rows), np.int32(lw),
                      np.int32(channels), np.int32(ht), pad=True)

    def fuse(self, frames, depth, shape, img_resize,
             should_cancel=None, progress_callback=None, progress_base=0, progress_total=0, *,
             live_preview=None, device_ingest=None, device_epilogue=None):
        def body(_wrap_cb):
            return self._fuse_locked(
                frames, depth, shape, img_resize, should_cancel,
                progress_callback, progress_base, progress_total,
                live_preview=live_preview, device_ingest=device_ingest,
                device_epilogue=device_epilogue,
            )
        return self._execute_locked(should_cancel, body, 'OpenCL GPU B Pyramid')

    def _fuse_locked(self, frames, depth, shape, img_resize, should_cancel,
                     progress_callback, progress_base, progress_total, *,
                     live_preview=None, device_ingest=None, device_epilogue=None):
        from dataclasses import replace
        from core import resource_policy
        from core.source_frames import (
            SourceFrame, frame_has_mapped_pixels, frame_resolution_bytes,
            without_source_cache_growth, without_storing_resolved_frames,
        )

        height, width = int(shape[0]), int(shape[1])
        is_gray = len(shape) == 2
        channels = 1 if is_gray else int(shape[2])
        is_u8 = all(getattr(f, 'dtype', None) == np.uint8 for f in frames)
        count = len(frames)
        step = 65535 // max(1, count - 1)
        dims = _gauss_pyramid_dims(height, width, 128)
        nlev = len(dims)
        out_dtype = np.uint8 if is_u8 else np.float32
        out_bytes = 1 if is_u8 else 4

        device_path = (
            device_ingest is not None and device_ingest.chain is not None
            and img_resize is None and channels <= 4
            and device_ingest.dst_shape(height, width) == (height, width)
        )
        from fusion_methods._gpu_ingest_helper import require_streaming_device_path
        require_streaming_device_path(device_ingest, device_path, 'OpenFocus B')
        device_base_index = (device_epilogue.base_frame_index
                             if device_path and device_epilogue is not None else None)
        if device_path and device_epilogue is not None:
            out_dtype = np.dtype(device_epilogue.out_dtype)
            out_bytes = out_dtype.itemsize

        snapshot = resource_policy.probe_resources()
        host_budget = resource_policy.ram_ceiling(snapshot)
        in_bytes = 1 if (img_resize is None and is_u8) else 2
        full_size = height * width
        n = full_size * channels
        passthrough_active = bool(device_path and device_ingest.passthrough)
        if passthrough_active:
            from core._device_ingest_handoff import passthrough_source_bytes
        source_peak = 0
        for frame in frames:
            _check_cancel(should_cancel)
            if passthrough_active and img_resize is None and frame.dtype in (np.uint8, np.uint16):
                source_peak = max(source_peak, passthrough_source_bytes(frame))
                continue
            resolution = frame_resolution_bytes(frame)
            if frame_has_mapped_pixels(frame):
                resolution = max(resolution, frame.nbytes)
            working = frame.nbytes * 2 if (img_resize is None and frame.dtype in (np.uint8, np.uint16)) else max(n * 8, frame.size * 4)
            if isinstance(frame, np.ndarray) and (frame.flags.c_contiguous or (frame.ndim == 3 and frame.shape[2] == 3 and frame[..., ::-1].flags.c_contiguous)):
                working = frame.nbytes
            elif type(frame) is SourceFrame and frame._rgb_tiff_offset is None:
                working = 0
            source_peak = max(source_peak, resolution + working)

        readback_bytes = min(max(1, n * out_bytes), _READBACK_BUFFER_BYTES)
        staging = max(source_peak, n * out_bytes + readback_bytes) + _WORKSPACE_RESERVE_BYTES
        if staging > host_budget:
            raise GpuError(f'OpenFocus B GPU pyramid staging exceeds host budget '
                           f'(need {staging:,} bytes, limit {host_budget:,} bytes)')

        level_sizes = [h * w for h, w in dims]
        upload_bytes = n * in_bytes
        raw_shape = None
        if device_path and device_ingest.passthrough:
            from core._device_ingest_handoff import raw_source_shape
            raw_shape = max((rs for s in frames if (rs := raw_source_shape(s)) is not None),
                            key=lambda hw: hw[0] * hw[1], default=None)
            if raw_shape is not None and raw_shape != (height, width):
                upload_bytes = raw_shape[0] * raw_shape[1] * channels * in_bytes
        from fusion_methods._openfocus_gpu_post import device_workspace_sizes
        ws = device_workspace_sizes(device_ingest if device_path else None,
                                    device_epilogue if device_path else None,
                                    height, width, channels, in_bytes)
        base_small_bytes = ws[3] if len(ws) > 3 else 0
        tmp_f32_elems = (
            max(min(dims[1][0], _STRIP_ROWS) * width, min(height, _STRIP_ROWS) * dims[1][1]) * channels
            if nlev > 1 else 0
        )
        l1_bytes = 2 * level_sizes[1] * channels if nlev > 1 else 0
        l2_bytes = 2 * level_sizes[2] * channels if nlev > 2 else 0
        buffers = (
            *(2 * channels * sz for sz in level_sizes),
            *(2 * sz for sz in level_sizes),
            *((l1_bytes,) if l1_bytes else ()),
            *((l2_bytes,) if l2_bytes else ()),
            *((4 * tmp_f32_elems,) if tmp_f32_elems else ()),
            max(upload_bytes, readback_bytes),
            *ws,
        )
        need = sum(buffers) + _WORKSPACE_RESERVE_BYTES
        largest = max(buffers)
        single = int(self.device.max_mem_alloc_size)
        if largest > single:
            raise GpuError(f'OpenFocus B GPU pyramid needs a {largest:,}-byte buffer, '
                           f'but OpenCL max alloc is {single:,} bytes')
        device_cap = int(self.device.global_mem_size) // 2
        unified_memory = self.device.host_unified_memory
        if unified_memory:
            policy_limit = host_budget - staging
        else:
            memory = _hook('_free_vram', _free_vram_impl)(self.device)
            if memory is None:
                raise GpuError(f'OpenFocus B GPU free memory is unknown (need {need:,} bytes)')
            free_vram, total_vram = memory
            snapshot = replace(snapshot, free_vram=free_vram, total_vram=total_vram)
            policy_limit = resource_policy.vram_budget(snapshot)
        limit = min(device_cap, policy_limit)
        if need > limit:
            raise GpuError(f'OpenFocus B GPU pyramid workspace exceeds device budget '
                           f'(need {need:,} bytes, limit {limit:,} bytes)')

        merged = depth_pyr = plan_bufs = []
        pyr_a = pyr_b = tmp_f32 = dst = None
        device_work = base_small = out_dev = None
        srcs, prepared_iter, uploader, in_flight = (), None, None, False
        try:
            merged = [self._u16(sz * channels) for sz in level_sizes]
            depth_pyr = [self._ro(np.ascontiguousarray(depth, dtype=np.uint16))]
            for sz in level_sizes[1:]:
                depth_pyr.append(self._u16(sz))

            plan_bufs = []
            level_plans = []
            level_taps = []
            depth_plans = []
            depth_taps = []
            for l in range(nlev - 1):
                lh, lw = dims[l]
                nh, nw = dims[l + 1]
                dvi, dvw = _make_gauss_axis_plan(lh, nh, corner_aligned=False)
                dhi, dhw = _make_gauss_axis_plan(lw, nw, corner_aligned=False)
                uvi, uvw = _make_gauss_axis_plan(nh, lh, corner_aligned=False)
                uhi, uhw = _make_gauss_axis_plan(nw, lw, corner_aligned=False)
                p_b = tuple(self._ro(a) for a in (dvi, dvw, dhi, dhw, uvi, uvw, uhi, uhw))
                plan_bufs.extend(p_b)
                level_plans.append(p_b)
                level_taps.append((int(dvi.shape[1]), int(dhi.shape[1]),
                                   int(uvi.shape[1]), int(uhi.shape[1])))
                bvi, bvw = _make_bilinear_axis_plan(lh, nh)
                bhi, bhw = _make_bilinear_axis_plan(lw, nw)
                dp_b = tuple(self._ro(a) for a in (bvi, bvw, bhi, bhw))
                plan_bufs.extend(dp_b)
                depth_plans.append(dp_b)
                depth_taps.append((int(bvi.shape[1]), int(bhi.shape[1])))

            if nlev > 1:
                pyr_a = self._u16(level_sizes[1] * channels)
                tmp_f32 = self._f32(tmp_f32_elems)
            if nlev > 2:
                pyr_b = self._u16(level_sizes[2] * channels)

            in_flight = True
            for l in range(nlev - 1):
                lh, lw = dims[l]
                nh, nw = dims[l + 1]
                bvi, bvw, bhi, bhw = depth_plans[l]
                bvt, bht = depth_taps[l]
                self._down_striped(depth_pyr[l], depth_pyr[l + 1], tmp_f32, lw, nh, nw, 1,
                                   1, 0, bvi, bvw, bhi, bhw, vt=bvt, ht=bht)

            _, prefetch_slots, ping_pong = _compute_ping_pong(
                self.device, count, need, upload_bytes, limit, host_budget, staging,
                source_peak, enabled=True,
            )
            srcs, uploader = _alloc_upload_ring(self, upload_bytes, ping_pong)
            if device_path:
                from fusion_methods._openfocus_gpu_post import is_identity_ingest
                device_work = self._f32(full_size * channels)
                if base_small_bytes:
                    base_small = self.cl.Buffer(self.ctx, self.mf.READ_WRITE, base_small_bytes)
                if device_epilogue is not None:
                    out_dev = self.cl.Buffer(self.ctx, self.mf.WRITE_ONLY, max(1, ws[2]))

            def prepare_frame(_index, frame, cancelled):
                _check_cancel(cancelled)
                with without_source_cache_growth(), without_storing_resolved_frames():
                    if device_path and device_ingest.passthrough and frame.dtype in (np.uint8, np.uint16):
                        from core._device_ingest_handoff import raw_source_pixels
                        pixels = raw_source_pixels(frame, should_cancel=cancelled)
                    else:
                        pixels, _scale = _source_codes(frame, img_resize, cancelled)
                if raw_shape is not None:
                    rh, rw = raw_shape
                    if pixels.shape[0] < rh or pixels.shape[1] < rw or pixels.ndim < 2:
                        raise ValueError('OpenFocus B passthrough needs a full raw frame')
                elif tuple(pixels.shape) != tuple(shape):
                    raise ValueError('OpenFocus B requires frames with matching shapes')
                pix_u8 = pixels.dtype == np.uint8
                codes, bgr_rev = _prepare_gpu_upload(pixels, np.uint8 if pix_u8 else np.uint16)
                del pixels
                return codes, pix_u8, bgr_rev

            prepared_iter = _frame_prefetch._iter_prefetched(
                frames, prepare_frame, enabled=prefetch_slots > 0,
                should_cancel=should_cancel, max_in_flight=max(1, prefetch_slots),
                item_bytes=source_peak,
            )
            ring = _SlotRing(self.cl, self.q, srcs, ping_pong, uploader, lambda: _check_cancel(should_cancel))
            for index, (codes, pix_u8, bgr_rev) in prepared_iter:
                _check_cancel(should_cancel)
                slot, src, wait_upload, upload = ring.begin(index, codes)
                up_h, up_w = codes.shape[:2]
                in_flight = True
                kind = (0 if is_u8 else 5) if pix_u8 else 1
                src_rev = int(bgr_rev)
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
                            self.q, src, device_work,
                            src_shape=(up_h, up_w, channels), dst_shape=(height, width),
                            src_dtype=codes.dtype, matrix=matrix, gain=gain,
                            interpolation=device_ingest.interpolation,
                            reverse_rgb=bool(bgr_rev),
                            border_replicate=bool(getattr(device_ingest, 'border_replicate', False)),
                            wait_for=wait_upload,
                            base_small_dev_buf=base_buf,
                            base_scale=device_epilogue.base_scale if device_epilogue is not None else 8,
                        )
                        src = device_work
                        kind = (2 if is_u8 else 6) if pix_u8 else 3
                        src_rev = 0
                        wait_upload = None

                base = int(step * index)
                if nlev == 1:
                    l0_done_event = self._run(
                        self.k['b_merge_top_src'], (full_size,), src, merged[0], depth_pyr[0],
                        np.uint64(full_size), np.int32(channels), np.int32(kind), np.int32(src_rev),
                        np.int32(index), np.int32(base), np.int32(step),
                        wait_for=wait_upload, pad=True,
                    )
                else:
                    lh, lw = dims[0]
                    nh, nw = dims[1]
                    dvi, dvw, dhi, dhw, uvi, uvw, uhi, uhw = level_plans[0]
                    vt_d, ht_d, vt_u, ht_u = level_taps[0]
                    self._down_striped(src, pyr_a, tmp_f32, lw, nh, nw, channels,
                                       kind, src_rev, dvi, dvw, dhi, dhw,
                                       vt=vt_d, ht=ht_d, wait_for=wait_upload)
                    l0_done_event = self._merge_level_striped(
                        src, pyr_a, tmp_f32, merged[0], depth_pyr[0],
                        nw, lh, lw, channels, kind, src_rev, index, base, step,
                        uvi, uvw, uhi, uhw, vt=vt_u, ht=ht_u,
                    )
                    cur_buf, nxt_buf = pyr_a, pyr_b
                    for l in range(1, nlev - 1):
                        _check_cancel(should_cancel)
                        lh, lw = dims[l]
                        nh, nw = dims[l + 1]
                        dvi, dvw, dhi, dhw, uvi, uvw, uhi, uhw = level_plans[l]
                        vt_d, ht_d, vt_u, ht_u = level_taps[l]
                        self._down_striped(cur_buf, nxt_buf, tmp_f32, lw, nh, nw, channels,
                                           1, 0, dvi, dvw, dhi, dhw, vt=vt_d, ht=ht_d)
                        self._merge_level_striped(
                            cur_buf, nxt_buf, tmp_f32, merged[l], depth_pyr[l],
                            nw, lh, lw, channels, 1, 0, index, base, step,
                            uvi, uvw, uhi, uhw, vt=vt_u, ht=ht_u,
                        )
                        cur_buf, nxt_buf = nxt_buf, cur_buf
                    th, tw = dims[nlev - 1]
                    self._run(
                        self.k['b_merge_top_src'], (th * tw,), cur_buf, merged[nlev - 1],
                        depth_pyr[nlev - 1], np.uint64(th * tw), np.int32(channels),
                        np.int32(1), np.int32(0), np.int32(index), np.int32(base), np.int32(step),
                        pad=True,
                    )

                slot_ev = ingest_event if ingest_event is not None else l0_done_event
                deferred = ring.end(slot, slot_ev, (codes, upload), keep_pinned_only=True)
                if not deferred:
                    in_flight = False
                    del codes, upload
                if live_preview is not None:
                    live_preview.show_blend(depth, index, count)
                if progress_callback is not None:
                    progress_callback(progress_base + index + 1, progress_total)

            ring.finish_pass()
            in_flight = False
            if uploader is not None:
                uploader.close()
                uploader = None
            _release_buffers(srcs, pyr_a, pyr_b, depth_pyr)
            srcs = ()
            pyr_a = pyr_b = None
            depth_pyr = []

            in_flight = True
            for l in range(nlev - 2, -1, -1):
                _check_cancel(should_cancel)
                lh, lw = dims[l]
                nh, nw = dims[l + 1]
                _, _, _, _, uvi, uvw, uhi, uhw = level_plans[l]
                _, _, vt_u, ht_u = level_taps[l]
                self._collapse_striped(merged[l + 1], merged[l], tmp_f32,
                                       nw, lh, lw, channels, uvi, uvw, uhi, uhw,
                                       vt=vt_u, ht=ht_u)

            out = np.empty((height, width, channels), out_dtype)
            if device_path and device_epilogue is not None:
                chain = device_epilogue.chain or device_ingest.chain
                self._run(self.k['b_out_epilogue_f32'], (full_size,), merged[0], device_work,
                          np.uint64(full_size), np.int32(channels), np.int32(1 if is_u8 else 0),
                          pad=True)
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
                pix_chunk = max(1, readback_bytes // (channels * out_bytes))
                dst = self.cl.Buffer(self.ctx, self.mf.WRITE_ONLY, pix_chunk * channels * out_bytes)
                flat_out = out.reshape(full_size, channels)
                kern = self.k['b_out_u8' if is_u8 else 'b_out_f32']
                for start_p in range(0, full_size, pix_chunk):
                    _check_cancel(should_cancel)
                    cnt = min(pix_chunk, full_size - start_p)
                    self._run(kern, (cnt,), merged[0], dst, np.uint64(start_p), np.uint64(cnt),
                              np.int32(channels), pad=True)
                    self.cl.enqueue_copy(self.q, flat_out[start_p:start_p + cnt], dst, is_blocking=True)
            in_flight = False
            return out[:, :, 0] if is_gray else out
        except BaseException:
            if in_flight:
                self._drain_queue()
            raise
        finally:
            for obj in (uploader, prepared_iter):
                if obj is not None:
                    obj.close()
            _release_buffers(merged, depth_pyr, plan_bufs, pyr_a, pyr_b,
                             tmp_f32, srcs, dst, device_work, base_small, out_dev)
