"""OpenCL GPU streaming Gaussian differential pyramid fusion for OpenFocus C."""
from __future__ import annotations

import math

import numpy as np

from fusion_methods import _frame_prefetch
from fusion_methods._openfocus_gpu import _alloc_upload_ring
from fusion_methods._openfocus_gpu_base import (
    _PREVIEW_KERNEL,
    _READBACK_BUFFER_BYTES,
    _WORKSPACE_RESERVE_BYTES,
    GpuBase,
    GpuError,
    ModuleProgramCache,
    _PreviewPlaneReader,
    _SlotRing,
    _compute_ping_pong,
    _free_vram_impl,
    _hook,
    _prepare_gpu_upload,
    _release_buffers,
)
from fusion_methods.openfocus_ab import _check_cancel
from fusion_methods.openfocus_bc import _source_codes

_STRIP_ROWS = 256

_KERNEL_NAMES = (
    'c_gauss_v_src_strip', 'c_gauss_h_u16_strip',
    'c_gauss_v_u16_strip', 'c_gamma_combine_up_strip',
    'c_top_mean_src',
    'c_gauss_v_f32_strip', 'c_collapse_up_strip',
    'c_out_u8', 'c_out_f32', 'c_out_epilogue_f32',
    'sample_focus_plane',
)

_PROGRAM_CACHE = None

_C_K = r'''
#pragma OPENCL FP_CONTRACT OFF

#define C_INV65535 (1.0f / 65535.0f)
#define C_HALF_INV65535 (0.5f / 65535.0f)
#define C_CURVE_LAST 999

static inline ushort c_to_u16(__global const uchar* src, size_t k, int c, int C,
                              int kind, int rev, int is_u8)
{
    size_t i = k * (size_t)C + (size_t)(rev && C == 3 ? 2 - c : c);
    if (kind == 0) {
        return (ushort)(is_u8 ? ((uint)src[i] << 8) : ((uint)src[i] * 257u));
    }
    if (kind == 5) {
        return (ushort)(is_u8 ? ((uint)src[i] << 8) : ((uint)src[i] * 257u));
    }
    if (kind == 1) {
        return ((__global const ushort*)src)[i];
    }
    float fv = ((__global const float*)src)[i];
    if (kind == 2) {
        return (ushort)clamp(rint(fv * 255.0f) * (is_u8 ? 256.0f : 257.0f), 0.0f, 65535.0f);
    }
    if (kind == 3) {
        return (ushort)clamp(rint(fv * 65535.0f), 0.0f, 65535.0f);
    }
    return (ushort)clamp(rint(fv * 257.0f), 0.0f, 65535.0f);
}

static inline float c_interp_lut(__global const float* lut, float x)
{
    float xf = clamp(x, 0.0f, 1.0f);
    float pos = xf * (float)C_CURVE_LAST;
    int ix = (int)pos;
    if (ix >= C_CURVE_LAST) return lut[C_CURVE_LAST];
    float delta = pos - (float)ix;
    if (delta == 0.0f) return lut[ix];
    return (1.0f - delta) * lut[ix] + delta * lut[ix + 1];
}

__kernel void c_gauss_v_src_strip(__global const uchar* src, __global float* tmp,
                                  __global const int* vi, __global const float* vw,
                                  const int SW, const int y0, const int rows,
                                  const int C, const int kind, const int rev,
                                  const int VT, const int is_u8)
{
    int x = get_global_id(0), yl = get_global_id(1);
    if (x >= SW || yl >= rows) return;
    int y = y0 + yl;
    size_t dst_off = ((size_t)yl * (size_t)SW + (size_t)x) * (size_t)C;
    for (int c = 0; c < C; ++c) {
        float acc = 0.0f;
        for (int t = 0; t < VT; ++t) {
            int r = vi[y * VT + t];
            float w = vw[y * VT + t];
            acc += (float)c_to_u16(src, (size_t)r * (size_t)SW + (size_t)x, c, C, kind, rev, is_u8) * w;
        }
        tmp[dst_off + (size_t)c] = acc;
    }
}

__kernel void c_gauss_h_u16_strip(__global const float* tmp, __global ushort* dst,
                                  __global const int* hi, __global const float* hw,
                                  const int SW, const int y0, const int rows,
                                  const int DW, const int C, const int HT)
{
    int x = get_global_id(0), yl = get_global_id(1);
    if (x >= DW || yl >= rows) return;
    size_t src_row = (size_t)yl * (size_t)SW * (size_t)C;
    size_t dst_off = ((size_t)(y0 + yl) * (size_t)DW + (size_t)x) * (size_t)C;
    for (int c = 0; c < C; ++c) {
        float v = 0.0f;
        for (int t = 0; t < HT; ++t) {
            int xi = hi[x * HT + t];
            float w = hw[x * HT + t];
            v += tmp[src_row + (size_t)xi * (size_t)C + (size_t)c] * w;
        }
        float r = v + 0.5f;
        dst[dst_off + (size_t)c] = (ushort)(r <= 0.0f ? 0 : (r >= 65535.0f ? 65535 : (int)r));
    }
}

__kernel void c_gauss_v_u16_strip(__global const ushort* src, __global float* tmp,
                                  __global const int* vi, __global const float* vw,
                                  const int SW, const int y0, const int rows, const int C,
                                  const int VT)
{
    int x = get_global_id(0), yl = get_global_id(1);
    if (x >= SW || yl >= rows) return;
    int y = y0 + yl;
    size_t row_e = (size_t)SW * (size_t)C;
    size_t xc = (size_t)x * (size_t)C;
    size_t dst_off = (size_t)yl * row_e + xc;
    for (int c = 0; c < C; ++c) {
        float acc = 0.0f;
        for (int t = 0; t < VT; ++t) {
            int r = vi[y * VT + t];
            float w = vw[y * VT + t];
            acc += (float)src[(size_t)r * row_e + xc + (size_t)c] * w;
        }
        tmp[dst_off + (size_t)c] = acc;
    }
}

__kernel void c_gamma_combine_up_strip(__global const uchar* cur_src, __global const float* tmp,
                                       __global const int* hi, __global const float* hw,
                                       __global float* acc_num, __global float* acc_den,
                                       __global float* max_diff, __global ushort* winner,
                                       __global const float* lut,
                                       const int SW, const int y0, const int rows, const int DW,
                                       const int C, const int kind, const int rev,
                                       const int frame_index, const int write_winner,
                                       const int HT, const int is_u8)
{
    int x = get_global_id(0), yl = get_global_id(1);
    if (x >= DW || yl >= rows) return;
    size_t src_row = (size_t)yl * (size_t)SW * (size_t)C;
    size_t p = (size_t)(y0 + yl) * (size_t)DW + (size_t)x;
    float srcf[4];
    for (int c = 0; c < C; ++c) {
        float up_raw = 0.0f;
        for (int t = 0; t < HT; ++t) {
            int xi = hi[x * HT + t];
            float w = hw[x * HT + t];
            up_raw += tmp[src_row + (size_t)xi * (size_t)C + (size_t)c] * w;
        }
        float ur = up_raw + 0.5f;
        int up_v = ur <= 0.0f ? 0 : (ur >= 65535.0f ? 65535 : (int)ur);
        int cur_v = (int)c_to_u16(cur_src, p, c, C, kind, rev, is_u8);
        int diff_i = (cur_v - up_v) / 2 + 32768;
        ushort diff_u16 = (ushort)(diff_i < 0 ? 0 : (diff_i > 65535 ? 65535 : diff_i));
        srcf[c] = (float)diff_u16 * C_INV65535 - 0.5f;
    }
    float diff_src = (C >= 3)
        ? (fabs(srcf[0]) + fabs(srcf[1]) + fabs(srcf[2])) * 0.3333f
        : fabs(srcf[0]);
    size_t dp = p * (size_t)C;
    if (frame_index == 0) {
        for (int c = 0; c < C; ++c) acc_num[dp + (size_t)c] = srcf[c];
        acc_den[p] = 1.0f;
        max_diff[p] = diff_src;
        if (write_winner) winner[p] = 0;
        return;
    }
    float cur_md = max_diff[p];
    if (diff_src > cur_md) {
        float denom = fmax(diff_src, 1e-5f);
        float w = c_interp_lut(lut, cur_md / denom);
        for (int c = 0; c < C; ++c) acc_num[dp + (size_t)c] = acc_num[dp + (size_t)c] * w + srcf[c];
        acc_den[p] = acc_den[p] * w + 1.0f;
        max_diff[p] = diff_src;
        if (write_winner) winner[p] = (ushort)(frame_index & 0xFFFF);
    } else {
        float denom = fmax(cur_md, 1e-5f);
        float w = c_interp_lut(lut, diff_src / denom);
        for (int c = 0; c < C; ++c) acc_num[dp + (size_t)c] = acc_num[dp + (size_t)c] + srcf[c] * w;
        acc_den[p] = acc_den[p] + w;
    }
}

__kernel void c_top_mean_src(__global const uchar* src, __global float* dest,
                             const ulong n_pixels, const int C,
                             const int kind, const int rev, const int frame_index,
                             const int is_u8)
{
    size_t p = get_global_id(0);
    if (p >= n_pixels) return;
    size_t dp = p * (size_t)C;
    float w_old = (float)frame_index;
    float inv_n = 1.0f / (float)(frame_index + 1);
    for (int c = 0; c < C; ++c) {
        float v = (float)c_to_u16(src, p, c, C, kind, rev, is_u8) * C_INV65535;
        dest[dp + (size_t)c] = (frame_index == 0) ? v : ((dest[dp + (size_t)c] * w_old + v) * inv_n);
    }
}

__kernel void c_gauss_v_f32_strip(__global const float* src, __global float* tmp,
                                  __global const int* vi, __global const float* vw,
                                  const int SW, const int y0, const int rows, const int C,
                                  const int VT)
{
    int x = get_global_id(0), yl = get_global_id(1);
    if (x >= SW || yl >= rows) return;
    int y = y0 + yl;
    size_t row_e = (size_t)SW * (size_t)C;
    size_t xc = (size_t)x * (size_t)C;
    size_t dst_off = (size_t)yl * row_e + xc;
    for (int c = 0; c < C; ++c) {
        float acc = 0.0f;
        for (int t = 0; t < VT; ++t) {
            int r = vi[y * VT + t];
            float w = vw[y * VT + t];
            acc += src[(size_t)r * row_e + xc + (size_t)c] * w;
        }
        tmp[dst_off + (size_t)c] = acc;
    }
}

__kernel void c_collapse_up_strip(__global float* acc_num, __global const float* acc_den,
                                  __global const float* tmp,
                                  __global const int* hi, __global const float* hw,
                                  const int SW, const int y0, const int rows,
                                  const int DW, const int C, const int HT)
{
    int x = get_global_id(0), yl = get_global_id(1);
    if (x >= DW || yl >= rows) return;
    size_t src_row = (size_t)yl * (size_t)SW * (size_t)C;
    size_t p = (size_t)(y0 + yl) * (size_t)DW + (size_t)x;
    size_t dp = p * (size_t)C;
    float alpha = fmax(acc_den[p], 1e-12f);
    float factor = 2.0f / alpha;
    for (int c = 0; c < C; ++c) {
        float bg = 0.0f;
        for (int t = 0; t < HT; ++t) {
            int xi = hi[x * HT + t];
            float w = hw[x * HT + t];
            bg += tmp[src_row + (size_t)xi * (size_t)C + (size_t)c] * w;
        }
        bg = clamp(bg, 0.0f, 1.0f);
        acc_num[dp + (size_t)c] = clamp(acc_num[dp + (size_t)c] * factor + bg, 0.0f, 1.0f);
    }
}

__kernel void c_out_u8(__global const float* src, __global uchar* dst,
                       const ulong start_pix, const ulong n_pixels, const int C)
{
    size_t i = get_global_id(0);
    if (i >= n_pixels) return;
    size_t sp = (start_pix + i) * (size_t)C;
    size_t dp = i * (size_t)C;
    for (int c = 0; c < C; ++c) {
        float v = src[sp + (size_t)c];
        ushort q = (ushort)clamp(v * 65535.0f + 0.5f, 0.0f, 65535.0f);
        dst[dp + (size_t)c] = (uchar)(q >> 8);
    }
}

__kernel void c_out_f32(__global const float* src, __global float* dst,
                        const ulong start_pix, const ulong n_pixels, const int C)
{
    size_t i = get_global_id(0);
    if (i >= n_pixels) return;
    size_t sp = (start_pix + i) * (size_t)C;
    size_t dp = i * (size_t)C;
    for (int c = 0; c < C; ++c) {
        dst[dp + (size_t)c] = clamp(src[sp + (size_t)c] * 255.0f, 0.0f, 255.0f);
    }
}

__kernel void c_out_epilogue_f32(__global const float* src, __global float* dst,
                                 const ulong n_pixels, const int C, const int is_u8)
{
    size_t i = get_global_id(0);
    if (i >= n_pixels) return;
    size_t sp = i * (size_t)C;
    for (int c = 0; c < C; ++c) {
        float v = src[sp + (size_t)c];
        if (is_u8) {
            ushort q = (ushort)clamp(v * 65535.0f + 0.5f, 0.0f, 65535.0f);
            dst[sp + (size_t)c] = (float)(q >> 8);
        } else {
            dst[sp + (size_t)c] = clamp(v * 255.0f, 0.0f, 255.0f);
        }
    }
}
'''

_GAUSS_EXP = 1.1272533795056316
_GAUSS_DEN_SQRT = math.sqrt(2.786944542111349)


def _gauss_pyramid_dims(height: int, width: int, min_size: int = 16):
    dims = [(int(height), int(width))]
    h, w = int(height), int(width)
    while True:
        if h < min_size * 0.5 or w * 0.5 < min_size:
            break
        nh, nw = (h + 1) // 2, (w + 1) // 2
        if nh == h and nw == w:
            break
        h, w = nh, nw
        dims.append((h, w))
    return dims


def _make_gauss_axis_plan(in_len: int, out_len: int, *, corner_aligned: bool = False):
    in_len = int(in_len)
    out_len = int(out_len)
    if out_len == in_len:
        idx = np.arange(out_len, dtype=np.int32).reshape(out_len, 1)
        wt = np.ones((out_len, 1), dtype=np.float32)
        return np.ascontiguousarray(idx), np.ascontiguousarray(wt)
    if out_len < in_len:
        scale = 2.0 if out_len == (in_len + 1) // 2 else float(in_len) / float(out_len)
        kscale = max(1.0, scale)
    else:
        scale = 0.5 if in_len == (out_len + 1) // 2 else float(in_len) / float(out_len)
        kscale = 1.0
    rows = []
    for o in range(out_len):
        center = (o + 0.5) * scale - 0.5
        rad = 2.0 * kscale
        lo = max(0, int(math.ceil(center - rad)))
        hi = min(in_len - 1, int(math.floor(center + rad)))
        taps = []
        s = 0.0
        if lo <= hi:
            for i in range(lo, hi + 1):
                x = abs(i - center) / kscale
                w = math.exp(-(x * x) * _GAUSS_EXP) / _GAUSS_DEN_SQRT if x <= 2.0 else 0.0
                taps.append((i, w))
            s = sum(w for _, w in taps)
            if s > 0:
                taps = [(i, w / s) for i, w in taps]
        if not taps or s <= 0:
            nearest = min(in_len - 1, max(0, int(round(center))))
            taps = [(nearest, 1.0)]
        rows.append(taps)
    max_taps = max([len(t) for t in rows] + [1])
    idx = np.zeros((out_len, max_taps), dtype=np.int32)
    wt = np.zeros((out_len, max_taps), dtype=np.float32)
    for o, taps in enumerate(rows):
        n = len(taps)
        if n:
            idx[o, :n] = [t[0] for t in taps]
            wt[o, :n] = [t[1] for t in taps]
    return np.ascontiguousarray(idx), np.ascontiguousarray(wt)


def _make_bilinear_axis_plan(in_len: int, out_len: int):
    in_len = int(in_len)
    out_len = int(out_len)
    if out_len == in_len:
        idx = np.arange(out_len, dtype=np.int32).reshape(out_len, 1)
        wt = np.ones((out_len, 1), dtype=np.float32)
        return np.ascontiguousarray(idx), np.ascontiguousarray(wt)
    if out_len < in_len:
        scale = 2.0 if out_len == (in_len + 1) // 2 else float(in_len) / float(out_len)
        kscale = max(1.0, scale)
    else:
        scale = 0.5 if in_len == (out_len + 1) // 2 else float(in_len) / float(out_len)
        kscale = 1.0
    rows = []
    for o in range(out_len):
        center = (o + 0.5) * scale - 0.5
        rad = 0.999 * kscale
        lo = max(0, int(math.ceil(center - rad)))
        hi = min(in_len - 1, int(math.floor(center + rad)))
        taps = []
        s = 0.0
        if lo <= hi:
            for i in range(lo, hi + 1):
                x = abs(i - center) / kscale
                taps.append((i, max(0.0, 1.0 - x)))
            s = sum(w for _, w in taps)
            if s > 0:
                taps = [(i, w / s) for i, w in taps]
        if not taps or s <= 0:
            nearest = min(in_len - 1, max(0, int(round(center))))
            taps = [(nearest, 1.0)]
        rows.append(taps)
    max_taps = max([len(t) for t in rows] + [1])
    idx = np.zeros((out_len, max_taps), dtype=np.int32)
    wt = np.zeros((out_len, max_taps), dtype=np.float32)
    for o, taps in enumerate(rows):
        n = len(taps)
        if n:
            idx[o, :n] = [t[0] for t in taps]
            wt[o, :n] = [t[1] for t in taps]
    return np.ascontiguousarray(idx), np.ascontiguousarray(wt)


def _gamma_lut(exponent: float, size: int = 1000) -> np.ndarray:
    x = np.arange(size, dtype=np.float64) / float(size - 1)
    return np.ascontiguousarray(np.power(x, float(exponent)), dtype=np.float32)


def _c_program_source(_opts):
    return _C_K + _PREVIEW_KERNEL.format(type='ushort')


_CACHE = ModuleProgramCache(globals(), _KERNEL_NAMES, _c_program_source)
_get_or_build_program = _CACHE.get_or_build
_invalidate_program_cache = _CACHE.invalidate


class GpuC(GpuBase):
    """Device-resident streaming Gaussian differential pyramid fusion for OpenFocus C."""

    _invalidate_cache = staticmethod(_invalidate_program_cache)

    def __init__(self):
        self._init_device(_CACHE, 'OpenCL GPU C')

    def _f32(self, elems: int):
        return self.cl.Buffer(self.ctx, self.mf.READ_WRITE, max(1, elems * 4))

    def _u16(self, elems: int):
        return self.cl.Buffer(self.ctx, self.mf.READ_WRITE, max(1, elems * 2))

    def _ro(self, arr: np.ndarray):
        host = np.ascontiguousarray(arr)
        return self.cl.Buffer(self.ctx, self.mf.READ_ONLY | self.mf.COPY_HOST_PTR, hostbuf=host)

    def _down_striped(self, src, dst, tmp, sw, dh, dw, channels, kind, rev,
                      dvi, dvw, dhi, dhw, wait_for=None, *,
                      is_u8=False, vt=None, ht=None):
        ev = wait_for
        vt = 5 if vt is None else int(vt)
        ht = 5 if ht is None else int(ht)
        for y0 in range(0, dh, _STRIP_ROWS):
            rows = min(_STRIP_ROWS, dh - y0)
            self._run(self.k['c_gauss_v_src_strip'], (sw, rows), src, tmp, dvi, dvw,
                      np.int32(sw), np.int32(y0), np.int32(rows),
                      np.int32(channels), np.int32(kind), np.int32(rev),
                      np.int32(vt), np.int32(1 if is_u8 else 0),
                      wait_for=ev, pad=True)
            ev = None
            self._run(self.k['c_gauss_h_u16_strip'], (dw, rows), tmp, dst, dhi, dhw,
                      np.int32(sw), np.int32(y0), np.int32(rows),
                      np.int32(dw), np.int32(channels), np.int32(ht), pad=True)

    def _combine_striped(self, cur_src, nxt_u16, tmp, acc_num, acc_den, max_diff,
                         winner, lut, nw, lh, lw, channels, kind, rev,
                         frame_index, write_winner, uvi, uvw, uhi, uhw, *,
                         is_u8=False, vt=None, ht=None):
        vt = 5 if vt is None else int(vt)
        ht = 5 if ht is None else int(ht)
        last_ev = None
        for y0 in range(0, lh, _STRIP_ROWS):
            rows = min(_STRIP_ROWS, lh - y0)
            self._run(self.k['c_gauss_v_u16_strip'], (nw, rows), nxt_u16, tmp, uvi, uvw,
                      np.int32(nw), np.int32(y0), np.int32(rows), np.int32(channels),
                      np.int32(vt), pad=True)
            last_ev = self._run(
                self.k['c_gamma_combine_up_strip'], (lw, rows), cur_src, tmp, uhi, uhw,
                acc_num, acc_den, max_diff, winner, lut,
                np.int32(nw), np.int32(y0), np.int32(rows), np.int32(lw),
                np.int32(channels), np.int32(kind), np.int32(rev),
                np.int32(frame_index), np.int32(write_winner),
                np.int32(ht), np.int32(1 if is_u8 else 0), pad=True,
            )
        return last_ev

    def _collapse_striped(self, coarse_num, fine_num, fine_den, tmp, nw, lh, lw,
                          channels, uvi, uvw, uhi, uhw, *, vt=None, ht=None):
        vt = 5 if vt is None else int(vt)
        ht = 5 if ht is None else int(ht)
        for y0 in range(0, lh, _STRIP_ROWS):
            rows = min(_STRIP_ROWS, lh - y0)
            self._run(self.k['c_gauss_v_f32_strip'], (nw, rows), coarse_num, tmp, uvi, uvw,
                      np.int32(nw), np.int32(y0), np.int32(rows), np.int32(channels),
                      np.int32(vt), pad=True)
            self._run(self.k['c_collapse_up_strip'], (lw, rows), fine_num, fine_den, tmp, uhi, uhw,
                      np.int32(nw), np.int32(y0), np.int32(rows), np.int32(lw), np.int32(channels),
                      np.int32(ht), pad=True)

    def fuse(self, frames, shape, img_resize, smoothing,
             should_cancel=None, progress_callback=None, focus_callback=None, *,
             live_preview=None, device_ingest=None, device_epilogue=None):
        def body(wrap_cb):
            kwargs = {}
            if focus_callback is not None:
                kwargs['focus_callback'] = wrap_cb(focus_callback)
            if live_preview is not None:
                kwargs['live_preview'] = live_preview
            if device_ingest is not None:
                kwargs['device_ingest'] = device_ingest
            if device_epilogue is not None:
                kwargs['device_epilogue'] = device_epilogue
            return self._fuse_locked(frames, shape, img_resize, smoothing,
                                     should_cancel, wrap_cb(progress_callback), **kwargs)
        return self._execute_locked(should_cancel, body, 'OpenCL GPU C')

    def _fuse_locked(self, frames, shape, img_resize, smoothing,
                     should_cancel, progress_callback, focus_callback=None, *,
                     live_preview=None, device_ingest=None, device_epilogue=None):
        from dataclasses import replace
        from core import resource_policy
        from core.source_frames import (
            SourceFrame, frame_has_mapped_pixels, frame_resolution_bytes,
            without_source_cache_growth, without_storing_resolved_frames,
        )
        from utils.logging_setup import log_debug

        height, width = int(shape[0]), int(shape[1])
        is_gray = len(shape) == 2
        channels = 1 if is_gray else int(shape[2])
        is_u8 = all(getattr(f, 'dtype', None) == np.uint8 for f in frames)
        dims = _gauss_pyramid_dims(height, width, 16)
        nlev = len(dims)
        count = len(frames)
        total = count + 1
        if progress_callback is not None:
            progress_callback(0, total)
        out_dtype = np.uint8 if is_u8 else np.float32
        out_bytes = 1 if is_u8 else 4

        device_path = (
            device_ingest is not None and device_ingest.chain is not None
            and img_resize is None and channels <= 4
            and device_ingest.dst_shape(height, width) == (height, width)
        )
        from fusion_methods._gpu_ingest_helper import require_streaming_device_path
        require_streaming_device_path(device_ingest, device_path, 'OpenFocus C')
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
        readback = max(n * out_bytes + readback_bytes,
                       n * out_bytes + 4 * full_size if focus_callback is not None else 0)
        staging = max(source_peak, readback) + _WORKSPACE_RESERVE_BYTES
        if staging > host_budget:
            raise GpuError(f'OpenFocus C GPU staging exceeds the host memory budget '
                           f'(need {staging:,} bytes, limit {host_budget:,} bytes)')

        level_sizes = [h * w for h, w in dims]
        keep_winner = (focus_callback is not None or live_preview is not None) and nlev > 1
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
            *(4 * channels * sz for sz in level_sizes),
            *(4 * sz for sz in level_sizes[:-1]),
            *(4 * sz for sz in level_sizes[:-1]),
            *((l1_bytes,) if l1_bytes else ()),
            *((l2_bytes,) if l2_bytes else ()),
            *((4 * tmp_f32_elems,) if tmp_f32_elems else ()),
            *((2 * full_size,) if keep_winner else ()),
            max(upload_bytes, readback_bytes),
            *ws,
        )
        need = sum(buffers) + _WORKSPACE_RESERVE_BYTES
        largest = max(buffers)
        single = int(self.device.max_mem_alloc_size)
        if largest > single:
            raise GpuError(f'OpenFocus C GPU workspace needs a {largest:,}-byte buffer, '
                           f'but the OpenCL single allocation limit is {single:,} bytes')
        device_cap = int(self.device.global_mem_size) // 2
        unified_memory = self.device.host_unified_memory
        free_vram = total_vram = None
        if unified_memory:
            policy_limit = host_budget - staging
        else:
            memory = _hook('_free_vram', _free_vram_impl)(self.device)
            if memory is None:
                raise GpuError(f'OpenFocus C GPU free memory is unknown (need {need:,} bytes)')
            free_vram, total_vram = memory
            snapshot = replace(snapshot, free_vram=free_vram, total_vram=total_vram)
            policy_limit = resource_policy.vram_budget(snapshot)
        limit = min(device_cap, policy_limit)
        if need > limit:
            detail = f' from {free_vram:,} bytes verified free VRAM' if free_vram is not None else ''
            raise GpuError(f'OpenFocus C GPU workspace exceeds the device budget '
                           f'(need {need:,} bytes, limit {limit:,} bytes{detail})')
        log_debug('openfocus_c.gpu_admitted', shape=shape, workspace_bytes=need, device_budget_bytes=limit,
                  largest_buffer_bytes=largest, max_allocation_bytes=single, free_vram_bytes=free_vram,
                  total_vram_bytes=total_vram, staging_bytes=staging, host_budget_bytes=host_budget)

        acc_num = acc_den = max_diff = curves = plan_bufs = []
        pyr_a = pyr_b = tmp_f32 = winner = dst = None
        device_work = base_small = out_dev = None
        srcs, reader, prepared_iter, uploader, in_flight = (), None, None, None, False
        try:
            acc_num = [self._f32(sz * channels) for sz in level_sizes]
            acc_den = [self._f32(sz) for sz in level_sizes[:-1]]
            max_diff = [self._f32(sz) for sz in level_sizes[:-1]]
            s_val = max(0.0, min(14.0, float(smoothing)))
            curves = []
            plan_bufs = []
            level_plans = []
            level_taps = []
            for l in range(nlev - 1):
                lh, lw = dims[l]
                nh, nw = dims[l + 1]
                frac = l / float(nlev - 1)
                exp = max(0.25, 0.5 * (11.0 - s_val * (0.5 + 0.5 * frac)))
                cb = self._ro(_gamma_lut(exp))
                curves.append(cb)
                dvi, dvw = _make_gauss_axis_plan(lh, nh)
                dhi, dhw = _make_gauss_axis_plan(lw, nw)
                uvi, uvw = _make_gauss_axis_plan(nh, lh)
                uhi, uhw = _make_gauss_axis_plan(nw, lw)
                p_b = tuple(self._ro(a) for a in (dvi, dvw, dhi, dhw, uvi, uvw, uhi, uhw))
                plan_bufs.extend(p_b)
                level_plans.append(p_b)
                level_taps.append((int(dvw.shape[1]), int(dhw.shape[1]),
                                   int(uvw.shape[1]), int(uhw.shape[1])))

            if nlev > 1:
                pyr_a = self._u16(level_sizes[1] * channels)
                tmp_f32 = self._f32(tmp_f32_elems)
            if nlev > 2:
                pyr_b = self._u16(level_sizes[2] * channels)
            winner = self._u16(full_size) if keep_winner else None

            _, prefetch_slots, ping_pong = _compute_ping_pong(
                self.device, total, need, upload_bytes, limit, host_budget, staging,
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
            if live_preview is not None and winner is not None:
                reader = _PreviewPlaneReader(self.cl, self.ctx, self.q, self.k['sample_focus_plane'],
                                             (height, width), np.uint16)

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
                        raise ValueError('OpenFocus C passthrough needs a full raw frame')
                elif tuple(pixels.shape) != tuple(shape):
                    raise ValueError('OpenFocus C requires frames with matching shapes')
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
                        kind = 2 if pix_u8 else 3
                        src_rev = 0
                        wait_upload = None

                if nlev == 1:
                    l0_done_event = self._run(
                        self.k['c_top_mean_src'], (full_size,), src, acc_num[0],
                        np.uint64(full_size), np.int32(channels),
                        np.int32(kind), np.int32(src_rev), np.int32(index),
                        np.int32(1 if is_u8 else 0),
                        wait_for=wait_upload, pad=True,
                    )
                else:
                    lh, lw = dims[0]
                    nh, nw = dims[1]
                    dvi, dvw, dhi, dhw, uvi, uvw, uhi, uhw = level_plans[0]
                    vt_d, ht_d, vt_u, ht_u = level_taps[0]
                    self._down_striped(src, pyr_a, tmp_f32, lw, nh, nw, channels,
                                       kind, src_rev, dvi, dvw, dhi, dhw,
                                       wait_for=wait_upload, is_u8=is_u8, vt=vt_d, ht=ht_d)
                    l0_done_event = self._combine_striped(
                        src, pyr_a, tmp_f32, acc_num[0], acc_den[0], max_diff[0],
                        winner if winner is not None else pyr_a, curves[0],
                        nw, lh, lw, channels, kind, src_rev, index,
                        1 if keep_winner else 0, uvi, uvw, uhi, uhw,
                        is_u8=is_u8, vt=vt_u, ht=ht_u,
                    )
                    cur_buf, nxt_buf = pyr_a, pyr_b
                    for l in range(1, nlev - 1):
                        _check_cancel(should_cancel)
                        lh, lw = dims[l]
                        nh, nw = dims[l + 1]
                        dvi, dvw, dhi, dhw, uvi, uvw, uhi, uhw = level_plans[l]
                        vt_d, ht_d, vt_u, ht_u = level_taps[l]
                        self._down_striped(cur_buf, nxt_buf, tmp_f32, lw, nh, nw, channels,
                                           1, 0, dvi, dvw, dhi, dhw,
                                           is_u8=False, vt=vt_d, ht=ht_d)
                        self._combine_striped(
                            cur_buf, nxt_buf, tmp_f32, acc_num[l], acc_den[l], max_diff[l],
                            pyr_a, curves[l], nw, lh, lw, channels, 1, 0, index, 0,
                            uvi, uvw, uhi, uhw,
                            is_u8=False, vt=vt_u, ht=ht_u,
                        )
                        cur_buf, nxt_buf = nxt_buf, cur_buf
                    th, tw = dims[nlev - 1]
                    self._run(
                        self.k['c_top_mean_src'], (th * tw,), cur_buf, acc_num[nlev - 1],
                        np.uint64(th * tw), np.int32(channels), np.int32(1), np.int32(0),
                        np.int32(index), np.int32(1 if is_u8 else 0), pad=True,
                    )

                slot_ev = ingest_event if ingest_event is not None else l0_done_event
                deferred = ring.end(slot, slot_ev, (codes, upload), keep_pinned_only=True)
                if not deferred:
                    in_flight = False
                if reader is not None and live_preview.tracks():
                    if live_preview.ready():
                        ring.wait_slot(slot) if deferred else _check_cancel(should_cancel)
                    reader.track_best(winner, index, count, live_preview)
                if not deferred:
                    del codes, upload
                if progress_callback is not None:
                    progress_callback(index + 1, total)

            ring.finish_pass()
            in_flight = False
            if uploader is not None:
                uploader.close()
                uploader = None
            _release_buffers(srcs, pyr_a, pyr_b, max_diff, curves)
            srcs = ()
            pyr_a = pyr_b = None
            max_diff = curves = []

            in_flight = True
            for l in range(nlev - 2, -1, -1):
                _check_cancel(should_cancel)
                lh, lw = dims[l]
                nh, nw = dims[l + 1]
                _, _, _, _, uvi, uvw, uhi, uhw = level_plans[l]
                _, _, vt_u, ht_u = level_taps[l]
                self._collapse_striped(acc_num[l + 1], acc_num[l], acc_den[l], tmp_f32,
                                       nw, lh, lw, channels, uvi, uvw, uhi, uhw,
                                       vt=vt_u, ht=ht_u)

            out = np.empty((height, width, channels), out_dtype)
            if device_path and device_epilogue is not None:
                chain = device_epilogue.chain or device_ingest.chain
                self._run(self.k['c_out_epilogue_f32'], (full_size,), acc_num[0], device_work,
                          np.uint64(full_size), np.int32(channels),
                          np.int32(1 if is_u8 else 0), pad=True)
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
                kern = self.k['c_out_u8' if is_u8 else 'c_out_f32']
                for start_p in range(0, full_size, pix_chunk):
                    _check_cancel(should_cancel)
                    cnt = min(pix_chunk, full_size - start_p)
                    self._run(kern, (cnt,), acc_num[0], dst, np.uint64(start_p), np.uint64(cnt),
                              np.int32(channels), pad=True)
                    self.cl.enqueue_copy(self.q, flat_out[start_p:start_p + cnt], dst, is_blocking=True)

            if focus_callback is not None:
                from core.frame_storage import create_transient_frame
                positions = create_transient_frame((height, width), np.uint16)
                if winner is None:
                    positions.fill(0)
                else:
                    self.cl.enqueue_copy(self.q, positions, winner, is_blocking=True)
            in_flight = False
            if progress_callback is not None:
                progress_callback(total, total)
            _check_cancel(should_cancel)
            if focus_callback is not None:
                focus_callback(positions, max(1, count - 1))
            return out[:, :, 0] if is_gray else out
        except BaseException:
            if in_flight:
                self._drain_queue()
            raise
        finally:
            for obj in (uploader, prepared_iter, reader):
                if obj is not None:
                    obj.close()
            _release_buffers(acc_num, acc_den, max_diff, curves, plan_bufs, pyr_a, pyr_b,
                             tmp_f32, winner, srcs, dst, device_work, base_small, out_dev)
