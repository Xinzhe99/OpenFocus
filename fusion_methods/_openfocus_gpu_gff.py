"""OpenCL GPU fusion for Guided Filter (opt-in via use_gpu=True on gff_impl)."""
from __future__ import annotations

import cv2
import numpy as np

from core.frame_storage import async_upload_view, create_frame
from fusion_methods import _frame_prefetch
from fusion_methods._gpu_ingest_helper import (
    ingest_passthrough_active, ingest_raw_upload_bytes, ingest_workspace_bytes,
    prepare_raw_ingest_upload, run_device_ingest,
)
from fusion_methods._openfocus_gpu import (
    _alloc_fill_bboxes,
    _alloc_upload_ring,
    _gf_host_staging,
    _gf_readback_output,
    _prepare_gf_upload,
    _rw_buf,
)
from fusion_methods._openfocus_gpu_base import (
    _CL_PIXEL_LOAD_PRELUDE,
    _READBACK_BUFFER_BYTES,
    _WORKSPACE_RESERVE_BYTES,
    GpuBase,
    GpuError,
    ModuleProgramCache,
    _SlotRing,
    _admit_workspace,
    _cdiv,
    _compute_ping_pong,
    _gf_active_bounds,
    _reflect101_span,
    _reflect_span,
    _release_buffers,
    _round_up,
)
from fusion_methods.openfocus_ab import _check_cancel

_DEFAULT_R1 = 45
_DEFAULT_R2 = 7
_DEFAULT_EPS1 = 0.3
_DEFAULT_EPS2 = 10e-6
_DEFAULT_SIGMA_R = 5.0
_GAUSS_KSIZE = 41
_CHUNK = 64
_BAND_H = 512
_SCAN_MAX_RAD = 64
_STRIP_ALIGN = 16
_STRIP_MIN_H = 64
_READBACK_ROWS = 128
_GAUSS_STRIP_HALO = _GAUSS_KSIZE // 2 + 1
# Test hook: when set, full-frame admission is skipped and macro-strip mode runs
# with this VRAM planning budget instead of probing the device.
_STRIP_LIMIT_OVERRIDE = None

_GFF_K = _CL_PIXEL_LOAD_PRELUDE + r'''
#define CHUNK 64
#define GAUSS_RAD 20

#define DEFINE_SUM_LAP(NAME, SRC_T, CONV_FN) \
__kernel void NAME(__global const SRC_T* src, __global float* dst, \
                   const int H, const int W, const int C, const int bgr_rev) { \
    __local float tile[18][18]; \
    int lx = get_local_id(0), ly = get_local_id(1), tid = ly * 16 + lx; \
    int gx0 = get_group_id(0) * 16, gy0 = get_group_id(1) * 16; \
    for (int i = tid; i < 324; i += 256) { \
        int dy = i / 18, dx = i - dy * 18; \
        int yy = reflect_idx(gy0 + dy - 1, H), xx = reflect_idx(gx0 + dx - 1, W); \
        float c0, c1, c2; \
        CL_LOAD_RGB_F32(src, (size_t)yy * W + xx, C, bgr_rev, CONV_FN, c0, c1, c2); \
        tile[dy][dx] = (c0 + c1) + c2; \
    } \
    barrier(CLK_LOCAL_MEM_FENCE); \
    int x = gx0 + lx, y = gy0 + ly; \
    if (x >= W || y >= H) return; \
    float c = tile[ly + 1][lx + 1]; \
    float nb = (tile[ly][lx + 1] + tile[ly + 2][lx + 1]) + (tile[ly + 1][lx] + tile[ly + 1][lx + 2]); \
    dst[(size_t)y * W + x] = fabs(nb - 4.0f * c); \
}

DEFINE_SUM_LAP(gff_sum_lap_u8, uchar, CL_CONV_U8_01)
DEFINE_SUM_LAP(gff_sum_lap_u16, ushort, CL_CONV_U16_01)
DEFINE_SUM_LAP(gff_sum_lap_f32, float, CL_CONV_F32_01)

__kernel void gff_gauss_h_local(__global const float* src, __global float* dst,
                                __constant float* kern, const int H, const int W) {
    __local float row[256 + 2 * GAUSS_RAD];
    int lx = get_local_id(0), gx0 = get_group_id(0) * 256, y = get_group_id(1);
    if (y >= H) return;
    size_t rbase = (size_t)y * W;
    for (int i = lx; i < 256 + 2 * GAUSS_RAD; i += 256)
        row[i] = src[rbase + reflect_idx(gx0 + i - GAUSS_RAD, W)];
    barrier(CLK_LOCAL_MEM_FENCE);
    int x = gx0 + lx;
    if (x >= W) return;
    float acc = 0.0f;
    for (int d = -GAUSS_RAD; d <= GAUSS_RAD; ++d)
        acc = acc + row[lx + GAUSS_RAD + d] * kern[d + GAUSS_RAD];
    dst[rbase + x] = acc;
}

__kernel void gff_gauss_v_argmax_local(__global const float* src, __global float* best, __global int* idx,
                                       __constant float* kern, const int H, const int W, const int frame_k) {
    __local float tile[16 + 2 * GAUSS_RAD][17];
    int lx = get_local_id(0), ly = get_local_id(1);
    int gx0 = get_group_id(0) * 16, gy0 = get_group_id(1) * 16, x = gx0 + lx, cx = min(x, W - 1);
    for (int dy = ly; dy < 16 + 2 * GAUSS_RAD; dy += 16)
        tile[dy][lx] = src[(size_t)reflect_idx(gy0 + dy - GAUSS_RAD, H) * W + cx];
    barrier(CLK_LOCAL_MEM_FENCE);
    int y = gy0 + ly;
    if (x >= W || y >= H) return;
    float acc = 0.0f;
    for (int d = -GAUSS_RAD; d <= GAUSS_RAD; ++d)
        acc = acc + tile[ly + GAUSS_RAD + d][lx] * kern[d + GAUSS_RAD];
    size_t pos = (size_t)y * W + x;
    if (frame_k == 0 || acc > best[pos]) { best[pos] = acc; idx[pos] = frame_k; }
}

__kernel void gff_gauss_v_strip(__global const float* src, __global float* dst,
                                __constant float* kern, const int H, const int W,
                                const int iy0, const int sh) {
    __local float tile[16 + 2 * GAUSS_RAD][17];
    int lx = get_local_id(0), ly = get_local_id(1);
    int gx0 = get_group_id(0) * 16, gy0 = get_group_id(1) * 16;
    int y = iy0 + gy0 + ly, cx = min(gx0 + lx, W - 1);
    for (int dy = ly; dy < 16 + 2 * GAUSS_RAD; dy += 16)
        tile[dy][lx] = src[(size_t)reflect_idx(iy0 + gy0 + dy - GAUSS_RAD, H) * W + cx];
    barrier(CLK_LOCAL_MEM_FENCE);
    int x = gx0 + lx;
    if (x >= W || y >= iy0 + sh) return;
    float acc = 0.0f;
    for (int d = -GAUSS_RAD; d <= GAUSS_RAD; ++d)
        acc = acc + tile[ly + GAUSS_RAD + d][lx] * kern[d + GAUSS_RAD];
    dst[(size_t)(y - iy0) * W + x] = acc;
}

__kernel void gff_argmax_strip(__global const float* v, __global float* best, __global int* idx,
                               const int y0, const int sh, const int W, const int frame_idx) {
    int x = get_global_id(0), y = get_global_id(1);
    if (x >= W || y >= sh) return;
    size_t vp = (size_t)y * W + x, bp = (size_t)(y0 + y) * W + x;
    if (frame_idx == 0 || v[vp] > best[bp]) { best[bp] = v[vp]; idx[bp] = frame_idx; }
}

DEFINE_ACTIVE_BBOXES(gff_active_bboxes)

#define DEFINE_PREP_GRAY_ROI(NAME, SRC_T, CONV_FN) \
__kernel void NAME(__global const SRC_T* src, __global float* gray, \
                   const int H, const int W, const int C, const int bgr_rev, \
                   const int y0, const int x0, const int rh, const int rw) { \
    int rx = get_global_id(0), ry = get_global_id(1); \
    if (rx >= rw || ry >= rh) return; \
    size_t p = (size_t)(y0 + ry) * W + (x0 + rx); \
    float c0, c1, c2; \
    CL_LOAD_RGB_F32(src, p, C, bgr_rev, CONV_FN, c0, c1, c2); \
    gray[p] = (0.114f * c0 + 0.587f * c1) + 0.299f * c2; \
}

DEFINE_PREP_GRAY_ROI(prep_gray_roi_u8, uchar, CL_CONV_U8_01)
DEFINE_PREP_GRAY_ROI(prep_gray_roi_u16, ushort, CL_CONV_U16_01)
DEFINE_PREP_GRAY_ROI(prep_gray_roi_f32, float, CL_CONV_F32_01)

#define DEFINE_COPY_BASE_ROI(NAME, SRC_T, CONV_FN) \
__kernel void NAME(__global const SRC_T* src, __global float4* dst, \
                   const int H, const int W, const int C, const int bgr_rev, \
                   const int y0, const int x0, const int rh, const int rw) { \
    int rx = get_global_id(0), ry = get_global_id(1); \
    if (rx >= rw || ry >= rh) return; \
    float c0, c1, c2; \
    CL_LOAD_RGB_F32(src, (size_t)(y0 + ry) * W + (x0 + rx), C, bgr_rev, CONV_FN, c0, c1, c2); \
    dst[(size_t)ry * rw + rx] = (float4)(c0, c1, c2, 0.0f); \
}

DEFINE_COPY_BASE_ROI(copy_base_roi_u8, uchar, CL_CONV_U8_01)
DEFINE_COPY_BASE_ROI(copy_base_roi_u16, ushort, CL_CONV_U16_01)
DEFINE_COPY_BASE_ROI(copy_base_roi_f32, float, CL_CONV_F32_01)

#define DEFINE_BOX3_H_SCAN(NAME, SRC_T, CONV_FN) \
__kernel void NAME(__global const SRC_T* src, __global float4* dst, \
                   const int H, const int W, const int C, const int bgr_rev, \
                   const int y0, const int x0, const int rh, const int rw, const int rad) { \
    __local float4 scan[256], blk[128]; \
    int lx = get_local_id(0), tile_x0 = get_group_id(0) * 128, ry = get_group_id(1); \
    if (ry >= rh) return; \
    int gy = y0 + ry, need = 128 + 2 * rad; \
    for (int i = lx; i < 256; i += 128) { \
        if (i < need) { \
            float c0, c1, c2; \
            CL_LOAD_RGB_F32(src, (size_t)gy * W + reflect_idx(x0 + tile_x0 + i - rad, W), \
                            C, bgr_rev, CONV_FN, c0, c1, c2); \
            scan[i] = (float4)(c0, c1, c2, 0.0f); \
        } else { scan[i] = (float4)(0.0f); } \
    } \
    barrier(CLK_LOCAL_MEM_FENCE); \
    CL_PREFIX_SCAN_128(float4, (float4)(0.0f), scan, blk, lx); \
    int col = tile_x0 + lx; \
    if (col < rw) dst[(size_t)ry * rw + col] = scan[lx + 2 * rad] - ((lx > 0) ? scan[lx - 1] : (float4)(0.0f)); \
}

DEFINE_BOX3_H_SCAN(box3_h_scan_u8, uchar, CL_CONV_U8_01)
DEFINE_BOX3_H_SCAN(box3_h_scan_u16, ushort, CL_CONV_U16_01)
DEFINE_BOX3_H_SCAN(box3_h_scan_f32, float, CL_CONV_F32_01)

#define DEFINE_BOX3_H_SLIDE(NAME, SRC_T, CONV_FN) \
__kernel void NAME(__global const SRC_T* src, __global float4* dst, \
                   const int H, const int W, const int C, const int bgr_rev, \
                   const int y0, const int x0, const int rh, const int rw, const int rad) { \
    int ry = get_global_id(0), c0_idx = get_global_id(1) * CHUNK; \
    if (ry >= rh || c0_idx >= rw) return; \
    int c1_idx = min(c0_idx + CHUNK, rw), gy = y0 + ry; \
    float3 s = (float3)(0.0f); \
    for (int d = -rad; d <= rad; ++d) { \
        float a0, a1, a2; \
        CL_LOAD_RGB_F32(src, (size_t)gy * W + reflect_idx(x0 + c0_idx + d, W), C, bgr_rev, CONV_FN, a0, a1, a2); \
        s = s + (float3)(a0, a1, a2); \
    } \
    dst[(size_t)ry * rw + c0_idx] = (float4)(s, 0.0f); \
    for (int col = c0_idx + 1; col < c1_idx; ++col) { \
        size_t pr = (size_t)gy * W + reflect_idx(x0 + col + rad, W); \
        size_t pl = (size_t)gy * W + reflect_idx(x0 + col - rad - 1, W); \
        float r0, r1, r2, l0, l1, l2; \
        CL_LOAD_RGB_F32(src, pr, C, bgr_rev, CONV_FN, r0, r1, r2); \
        CL_LOAD_RGB_F32(src, pl, C, bgr_rev, CONV_FN, l0, l1, l2); \
        s = (s + (float3)(r0, r1, r2)) - (float3)(l0, l1, l2); \
        dst[(size_t)ry * rw + col] = (float4)(s, 0.0f); \
    } \
}

DEFINE_BOX3_H_SLIDE(box3_h_slide_u8, uchar, CL_CONV_U8_01)
DEFINE_BOX3_H_SLIDE(box3_h_slide_u16, ushort, CL_CONV_U16_01)
DEFINE_BOX3_H_SLIDE(box3_h_slide_f32, float, CL_CONV_F32_01)

__kernel void box3_v_band(__global const float4* hsrc, __global float4* dst, const int H, const int hy0,
                          const int by0, const int bh, const int bw, const int rad, const float inv) {
    int col = get_global_id(0), r0 = get_global_id(1) * CHUNK;
    if (col >= bw || r0 >= bh) return;
    int r1 = min(r0 + CHUNK, bh);
    float3 s = (float3)(0.0f);
    for (int d = -rad; d <= rad; ++d)
        s = s + hsrc[(size_t)(reflect_idx(by0 + r0 + d, H) - hy0) * bw + col].xyz;
    dst[(size_t)r0 * bw + col] = (float4)(s * inv, 0.0f);
    for (int r = r0 + 1; r < r1; ++r) {
        int yr = reflect_idx(by0 + r + rad, H) - hy0, yl = reflect_idx(by0 + r - rad - 1, H) - hy0;
        s = (s + hsrc[(size_t)yr * bw + col].xyz) - hsrc[(size_t)yl * bw + col].xyz;
        dst[(size_t)r * bw + col] = (float4)(s * inv, 0.0f);
    }
}

__kernel void gf4_h_scan(__global const float* gray, __global const int* idx, __global float4* dst,
                         const int H, const int W, const int y0, const int x0,
                         const int rh, const int rw, const int rad, const int frame_k) {
    __local float4 scan[256], blk[128];
    int lx = get_local_id(0), tile_x0 = get_group_id(0) * 128, ry = get_group_id(1);
    if (ry >= rh) return;
    int gy = y0 + ry, need = 128 + 2 * rad;
    for (int i = lx; i < 256; i += 128) {
        if (i < need) {
            size_t pos = (size_t)gy * W + reflect101_idx(x0 + tile_x0 + i - rad, W);
            float iv = gray[pos], pv = (idx[pos] == frame_k) ? 1.0f : 0.0f;
            scan[i] = (float4)(iv, pv, iv * pv, iv * iv);
        } else { scan[i] = (float4)(0.0f); }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    CL_PREFIX_SCAN_128(float4, (float4)(0.0f), scan, blk, lx);
    int col = tile_x0 + lx;
    if (col < rw) dst[(size_t)ry * rw + col] = scan[lx + 2 * rad] - ((lx > 0) ? scan[lx - 1] : (float4)(0.0f));
}

__kernel void gf4_v_ab_band(__global const float4* hsrc, __global float2* ab, const int H, const int hy0,
                            const int ay0, const int ah, const int aw, const int rad, const float eps) {
    int col = get_global_id(0), r0 = get_global_id(1) * CHUNK;
    if (col >= aw || r0 >= ah) return;
    int r1 = min(r0 + CHUNK, ah);
    float inv = 1.0f / (float)((2 * rad + 1) * (2 * rad + 1));
    float4 s = (float4)(0.0f);
    for (int d = -rad; d <= rad; ++d)
        s = s + hsrc[(size_t)(reflect101_idx(ay0 + r0 + d, H) - hy0) * aw + col];
    for (int r = r0; r < r1; ++r) {
        if (r > r0) {
            int yr = reflect101_idx(ay0 + r + rad, H) - hy0, yl = reflect101_idx(ay0 + r - rad - 1, H) - hy0;
            s = (s + hsrc[(size_t)yr * aw + col]) - hsrc[(size_t)yl * aw + col];
        }
        if (s.y <= 0.0f) { ab[(size_t)r * aw + col] = (float2)(0.0f, 0.0f); }
        else {
            float4 m = s * inv;
            float a = (m.z - m.x * m.y) / ((m.w - m.x * m.x) + eps);
            ab[(size_t)r * aw + col] = (float2)(a, m.y - a * m.x);
        }
    }
}

__kernel void gf2_h_scan(__global const float2* ab, __global float2* dst, const int W,
                         const int ax0, const int ax1, const int aw,
                         const int bx0, const int bw, const int ah, const int rad) {
    __local float2 scan[256], blk[128];
    int lx = get_local_id(0), tile_x0 = get_group_id(0) * 128, ry = get_group_id(1);
    if (ry >= ah) return;
    int need = 128 + 2 * rad;
    size_t arow = (size_t)ry * aw;
    for (int i = lx; i < 256; i += 128) {
        if (i < need) {
            int gx = reflect101_idx(bx0 + tile_x0 + i - rad, W);
            scan[i] = (gx >= ax0 && gx < ax1) ? ab[arow + (gx - ax0)] : (float2)(0.0f, 0.0f);
        } else { scan[i] = (float2)(0.0f, 0.0f); }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    CL_PREFIX_SCAN_128(float2, (float2)(0.0f, 0.0f), scan, blk, lx);
    int col = tile_x0 + lx;
    if (col < bw)
        dst[(size_t)ry * bw + col] = scan[lx + 2 * rad] - ((lx > 0) ? scan[lx - 1] : (float2)(0.0f, 0.0f));
}

__kernel void gf2_v_accum_band(__global const float2* h2, __global const float* gray,
                               __global const float4* base_band, __global float4* acc_b,
                               const int H, const int W, const int ay0, const int ay1,
                               const int by0, const int bx0, const int bh, const int bw, const int rad) {
    int col = get_global_id(0), r0 = get_global_id(1) * CHUNK;
    if (col >= bw || r0 >= bh) return;
    int r1 = min(r0 + CHUNK, bh), gx = bx0 + col;
    float inv = 1.0f / (float)((2 * rad + 1) * (2 * rad + 1));
    float2 s = (float2)(0.0f, 0.0f);
    for (int d = -rad; d <= rad; ++d) {
        int yy = reflect101_idx(by0 + r0 + d, H);
        if (yy >= ay0 && yy < ay1) s = s + h2[(size_t)(yy - ay0) * bw + col];
    }
    for (int r = r0; r < r1; ++r) {
        if (r > r0) {
            int yr = reflect101_idx(by0 + r + rad, H), yl = reflect101_idx(by0 + r - rad - 1, H);
            float2 vr = (yr >= ay0 && yr < ay1) ? h2[(size_t)(yr - ay0) * bw + col] : (float2)(0.0f, 0.0f);
            float2 vl = (yl >= ay0 && yl < ay1) ? h2[(size_t)(yl - ay0) * bw + col] : (float2)(0.0f, 0.0f);
            s = (s + vr) - vl;
        }
        if (s.x != 0.0f || s.y != 0.0f) {
            size_t gp = (size_t)(by0 + r) * W + gx;
            float w = (s.x * inv) * gray[gp] + (s.y * inv);
            float4 ba = base_band[(size_t)r * bw + col], prev = acc_b[gp];
            acc_b[gp] = (float4)(prev.x + ba.x * w, prev.y + ba.y * w, prev.z + ba.z * w, prev.w + w);
        }
    }
}

__kernel void gf4_r7_local_roi(__global const float* gray, __global const int* idx,
                               __global float2* ab, const int H, const int W,
                               const int ay0, const int ax0, const int ah, const int aw,
                               const float eps, const int frame_k) {
    __local float tI[30][30];
    __local uchar tP[30][30];
    __local float4 hsum[30][16];
    __local uint tile_has_p;
    int lx = get_local_id(0), ly = get_local_id(1), tid = ly * 16 + lx;
    int rx0 = get_group_id(0) * 16, ry0 = get_group_id(1) * 16;
    if (tid == 0) tile_has_p = 0u;
    barrier(CLK_LOCAL_MEM_FENCE);
    uint local_any = 0u;
    for (int i = tid; i < 900; i += 256) {
        int dy = i / 30, dx = i - dy * 30;
        size_t pos = (size_t)reflect101_idx(ay0 + ry0 + dy - 7, H) * W + reflect101_idx(ax0 + rx0 + dx - 7, W);
        tI[dy][dx] = gray[pos];
        uchar p = (idx[pos] == frame_k) ? (uchar)1 : (uchar)0;
        tP[dy][dx] = p;
        local_any |= (uint)p;
    }
    if (local_any) tile_has_p = 1u;
    barrier(CLK_LOCAL_MEM_FENCE);
    int rx = rx0 + lx, ry = ry0 + ly;
    if (tile_has_p == 0u) {
        if (rx < aw && ry < ah) ab[(size_t)ry * aw + rx] = (float2)(0.0f, 0.0f);
        return;
    }
    float c = tI[15][15];
    for (int i = tid; i < 480; i += 256) {
        int hy = i >> 4, hx = i & 15;
        float sd = 0.0f, sp = 0.0f, sdp = 0.0f, sd2 = 0.0f;
        for (int k = 0; k < 15; ++k) {
            float d = tI[hy][hx + k] - c, p = (float)tP[hy][hx + k];
            sd += d; sp += p; sdp += d * p; sd2 += d * d;
        }
        hsum[hy][hx] = (float4)(sd, sp, sdp, sd2);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (rx >= aw || ry >= ah) return;
    float4 s = (float4)(0.0f);
    for (int k = 0; k < 15; ++k) s = s + hsum[ly + k][lx];
    if (s.y <= 0.0f) { ab[(size_t)ry * aw + rx] = (float2)(0.0f, 0.0f); return; }
    const float inv = 1.0f / 225.0f;
    float md = s.x * inv, mp = s.y * inv, mdp = s.z * inv, md2 = s.w * inv;
    float a = (mdp - md * mp) / ((md2 - md * md) + eps);
    ab[(size_t)ry * aw + rx] = (float2)(a, mp - a * (c + md));
}

#define DEFINE_GF2_R7_ACCUM_ROI(NAME, SRC_T, CONV_FN) \
__kernel void NAME(__global const float2* ab, __global const SRC_T* src, __global const float* gray, \
                   __global const float4* base_band, __global float4* acc_d, const int H, const int W, \
                   const int C, const int bgr_rev, const int ay0, const int ay1, const int ax0, \
                   const int ax1, const int aw, const int by0, const int bx0, const int bw, \
                   const int dy0, const int dx0, const int dh, const int dw) { \
    __local float2 tAB[30][30], hsum[30][16]; \
    __local uint tile_has_ab; \
    int lx = get_local_id(0), ly = get_local_id(1), tid = ly * 16 + lx; \
    int rx0 = get_group_id(0) * 16, ry0 = get_group_id(1) * 16; \
    if (tid == 0) tile_has_ab = 0u; \
    barrier(CLK_LOCAL_MEM_FENCE); \
    uint local_any = 0u; \
    for (int i = tid; i < 900; i += 256) { \
        int dy = i / 30, dx = i - dy * 30; \
        int yy = reflect101_idx(dy0 + ry0 + dy - 7, H), xx = reflect101_idx(dx0 + rx0 + dx - 7, W); \
        float2 v = (yy >= ay0 && yy < ay1 && xx >= ax0 && xx < ax1) \
                   ? ab[(size_t)(yy - ay0) * aw + (xx - ax0)] : (float2)(0.0f, 0.0f); \
        tAB[dy][dx] = v; \
        if (v.x != 0.0f || v.y != 0.0f) local_any = 1u; \
    } \
    if (local_any) tile_has_ab = 1u; \
    barrier(CLK_LOCAL_MEM_FENCE); \
    if (tile_has_ab == 0u) return; \
    for (int i = tid; i < 480; i += 256) { \
        int hy = i >> 4, hx = i & 15; \
        float2 s = (float2)(0.0f, 0.0f); \
        for (int k = 0; k < 15; ++k) s = s + tAB[hy][hx + k]; \
        hsum[hy][hx] = s; \
    } \
    barrier(CLK_LOCAL_MEM_FENCE); \
    int rx = rx0 + lx, ry = ry0 + ly; \
    if (rx >= dw || ry >= dh) return; \
    float2 s = (float2)(0.0f, 0.0f); \
    for (int k = 0; k < 15; ++k) s = s + hsum[ly + k][lx]; \
    if (s.x == 0.0f && s.y == 0.0f) return; \
    const float inv = 1.0f / 225.0f; \
    int gy = dy0 + ry, gx = dx0 + rx; \
    size_t gp = (size_t)gy * W + gx; \
    float w = (s.x * inv) * gray[gp] + (s.y * inv), c0, c1, c2; \
    CL_LOAD_RGB_F32(src, gp, C, bgr_rev, CONV_FN, c0, c1, c2); \
    float4 ba = base_band[(size_t)(gy - by0) * bw + (gx - bx0)], prev = acc_d[gp]; \
    acc_d[gp] = (float4)(prev.x + (c0 - ba.x) * w, prev.y + (c1 - ba.y) * w, \
                         prev.z + (c2 - ba.z) * w, prev.w + w); \
}

DEFINE_GF2_R7_ACCUM_ROI(gf2_r7_accum_u8, uchar, CL_CONV_U8_01)
DEFINE_GF2_R7_ACCUM_ROI(gf2_r7_accum_u16, ushort, CL_CONV_U16_01)
DEFINE_GF2_R7_ACCUM_ROI(gf2_r7_accum_f32, float, CL_CONV_F32_01)

#define DEFINE_GFF_RECONSTRUCT(NAME, DST_T) \
__kernel void NAME(__global const float4* acc_b, __global const float4* acc_d, \
                   __global DST_T* out, const int start, const int count) { \
    int i = get_global_id(0); \
    if (i >= count) return; \
    int p = start + i; \
    float4 ab = acc_b[p], ad = acc_d[p]; \
    float3 rgb = clamp(((ab.xyz / max(1e-6f, ab.w)) + (ad.xyz / max(1e-6f, ad.w))) * 255.0f, 0.0f, 255.0f); \
    size_t o = (size_t)i * 3; \
    out[o] = (DST_T)rgb.x; out[o + 1] = (DST_T)rgb.y; out[o + 2] = (DST_T)rgb.z; \
}

DEFINE_GFF_RECONSTRUCT(gff_reconstruct_u8, uchar)
DEFINE_GFF_RECONSTRUCT(gff_reconstruct_f32, float)
'''

_KERNEL_NAMES = (
    'gff_sum_lap_u8', 'gff_sum_lap_u16', 'gff_sum_lap_f32',
    'gff_gauss_h_local', 'gff_gauss_v_argmax_local', 'gff_gauss_v_strip', 'gff_argmax_strip',
    'gff_active_bboxes',
    'prep_gray_roi_u8', 'prep_gray_roi_u16', 'prep_gray_roi_f32',
    'copy_base_roi_u8', 'copy_base_roi_u16', 'copy_base_roi_f32',
    'box3_h_scan_u8', 'box3_h_scan_u16', 'box3_h_scan_f32',
    'box3_h_slide_u8', 'box3_h_slide_u16', 'box3_h_slide_f32',
    'box3_v_band', 'gf4_h_scan', 'gf4_v_ab_band', 'gf2_h_scan', 'gf2_v_accum_band',
    'gf4_r7_local_roi', 'gf2_r7_accum_u8', 'gf2_r7_accum_u16', 'gf2_r7_accum_f32',
    'gff_reconstruct_u8', 'gff_reconstruct_f32',
)

_PROGRAM_CACHE = None
_CACHE = ModuleProgramCache(globals(), _KERNEL_NAMES, _GFF_K)
_get_or_build_program = _CACHE.get_or_build
_invalidate_program_cache = _CACHE.invalidate


def _gf_prepare_run_split(gpu, frames, height, width, img_resize, label, should_cancel,
                          progress_callback, need_fn, largest_fn, device_path=False, extra_need=0):
    """``_gf_prepare_run`` variant that reports workspace overflow instead of raising.

    Returns ``(run_info, None)`` when the full-frame workspace fits, or
    ``(None, seed)`` when only the discrete-device workspace budget is exceeded,
    so the caller can plan frame-outer macro strips. Host staging problems and
    unified-memory rejections still raise: with unified memory the budget is
    host-side, where row strips cannot shrink the working set.
    """
    shape, n, count = (height, width, 3), height * width, len(frames)
    total_steps = count * 2
    if progress_callback is not None:
        progress_callback(0, total_steps)
    _check_cancel(should_cancel)
    from utils.image_utils import fuse_output_dtype

    out_dtype = fuse_output_dtype(frames)
    is_u8_out = out_dtype == np.uint8
    out_itemsize = 1 if is_u8_out else 4
    out_bytes = n * 3 * out_itemsize
    readback_bytes = min(max(3 * out_itemsize, out_bytes), _READBACK_BUFFER_BYTES)
    snapshot, host_budget, source_peak, src_bytes, staging = _gf_host_staging(
        frames, shape, img_resize, out_bytes, readback_bytes, label, should_cancel,
    )
    need = need_fn(n, src_bytes, readback_bytes)
    seed = (shape, n, count, total_steps, out_dtype, is_u8_out, out_itemsize, readback_bytes,
            src_bytes, snapshot, host_budget, staging, source_peak)
    if _STRIP_LIMIT_OVERRIDE is not None:
        return None, seed
    unified = bool(getattr(gpu.device, 'host_unified_memory', False))
    if device_path:
        src_bytes, source_peak = ingest_raw_upload_bytes(frames)
        staging = max(source_peak, out_bytes + readback_bytes) + _WORKSPACE_RESERVE_BYTES
        if staging > host_budget:
            raise GpuError(f'{label} staging exceeds the host memory budget '
                           f'({staging >> 20} MiB needed, {host_budget >> 20} MiB available)')
        need = need_fn(n, src_bytes, readback_bytes) + extra_need
    try:
        limit, _unified = _admit_workspace(gpu.device, snapshot, host_budget, staging, need,
                                           largest_fn(n, src_bytes, readback_bytes), label)
    except GpuError:
        if unified:
            raise
        return None, seed
    _, prefetch_slots, ping_pong = _compute_ping_pong(
        gpu.device, count, need, src_bytes, limit, host_budget, staging, source_peak,
    )
    return (shape, n, count, total_steps, out_dtype, is_u8_out, out_itemsize,
            readback_bytes, src_bytes, prefetch_slots, ping_pong), None


def _macro_strip_limit(gpu, snapshot, host_budget, staging, label):
    """VRAM budget the macro-strip planner targets (``_STRIP_LIMIT_OVERRIDE`` for tests)."""
    if _STRIP_LIMIT_OVERRIDE is not None:
        return int(_STRIP_LIMIT_OVERRIDE)
    return _admit_workspace(gpu.device, snapshot, host_budget, staging, 1, 1, label)[0]


def _plan_macro_strip_h(height, width, halo_p2, limit, max_alloc, src_row_bytes=None):
    """Largest 16-aligned strip height (<= height) whose padded strip fits ``limit``.

    The Pass 2 working set is bounded by 92 bytes plus ``src_row_bytes`` per
    padded-strip pixel-row (source, index and gray strips, two float4
    accumulators, the h4/ab/h2 scans and the base band), so the planner sizes
    the strip from that per-row budget. Returns ``None`` when no usable strip
    (at least ``_STRIP_MIN_H`` rows) fits.
    """
    src_rb = 4 * width if src_row_bytes is None else max(4 * width, int(src_row_bytes))
    per_row = 92 * width + src_rb
    rows = (limit - _WORKSPACE_RESERVE_BYTES) // per_row
    rows = min(rows, max_alloc // max(16 * width, src_rb))
    if rows < _STRIP_ALIGN:
        return None
    if height < _STRIP_MIN_H:
        return height if rows >= height else None
    strip_h = min(height, rows - 2 * halo_p2)
    if strip_h < _STRIP_MIN_H:
        return None
    return (strip_h // _STRIP_ALIGN) * _STRIP_ALIGN


class GpuGff(GpuBase):
    """Device-resident OpenCL Guided Filter fusion with band-streamed full-frame Pass 2."""

    _invalidate_cache = staticmethod(_invalidate_program_cache)

    def __init__(self):
        self._init_device(_CACHE, 'OpenCL GPU Guided Filter', min_wg=256, min_local=16384)

    def fuse(self, frames, img_resize, average_filter_size, should_cancel=None, progress_callback=None,
             device_ingest=None):
        extra = (device_ingest,) if device_ingest is not None else ()
        return self._execute_locked(
            should_cancel,
            lambda wrap_cb: self._fuse_locked(frames, img_resize, average_filter_size,
                                              should_cancel, wrap_cb(progress_callback), *extra),
            'OpenCL GPU Guided Filter',
        )

    def _fuse_macro_strip(self, frames, height, width, rad_avg, img_resize, seed,
                          should_cancel, progress_callback):
        """Frame-outer horizontal macro-strip fusion for constrained device memory.

        Every input frame is decoded and uploaded at most twice (once per pass);
        each pass streams padded row strips through small GPU buffers while the
        best-saliency and decision-index maps stay resident on the GPU and the
        float4 accumulators live in disk-backed host frames. Interior rows of
        every strip run the full-frame kernels at coordinates shifted by the pad
        origin, with halos wide enough that no strip-edge reflection can reach
        them, so results are bit-identical to the full-frame pipeline.
        """
        (shape, n, count, total_steps, out_dtype, is_u8_out, out_itemsize,
         readback_bytes, src_bytes, snapshot, host_budget, staging, source_peak) = seed
        src_row_bytes = max(4 * width, (src_bytes + height - 1) // height)
        halo_p1 = _GAUSS_STRIP_HALO
        halo_p2 = max(2 * _DEFAULT_R1, rad_avg)
        limit = _macro_strip_limit(self, snapshot, host_budget, staging, 'Guided Filter GPU')
        strip_h = _plan_macro_strip_h(height, width, halo_p2, limit, int(self.device.max_mem_alloc_size),
                                      src_row_bytes=src_row_bytes)
        if strip_h is None or 8 * height * width > limit:
            raise GpuError('Guided Filter GPU workspace exceeds the device budget')
        ph1 = min(height, strip_h + 2 * halo_p1)
        ph2 = min(height, strip_h + 2 * halo_p2)
        band_h = min(height, _BAND_H)
        strips = [(s, min(height, s + strip_h)) for s in range(0, height, strip_h)]
        prepare_upload = lambda _i, src, c: _prepare_gf_upload(
            src, height, width, img_resize, img_resize is not None, 'Guided Filter', c,
        )
        gkern = cv2.getGaussianKernel(_GAUSS_KSIZE, _DEFAULT_SIGMA_R, cv2.CV_32F).ravel().astype(np.float32)
        strip_need = (92 * width + src_row_bytes) * ph2 + _WORKSPACE_RESERVE_BYTES
        _, prefetch_slots, _ = _compute_ping_pong(
            self.device, count, strip_need, src_row_bytes * ph2, limit, host_budget, staging, source_peak,
        )
        in_flight = False
        src_bufs = ()
        src_buf = idx_buf = idx_strip_buf = gray_buf = None
        t1_buf = t2_buf = v_buf = gkern_buf = None
        acc_b_buf = acc_d_buf = h4_buf = ab_buf = h2_buf = base_band = None
        best_buf = bb_bufs = acc_b_host = acc_d_host = None
        iters = []
        try:
            src_bufs, _uploader = _alloc_upload_ring(self, src_row_bytes * ph2, False)
            src_buf = src_bufs[0]
            # Pass 1: streamed saliency argmax; best/idx stay resident on the GPU.
            best_buf = _rw_buf(self, 4 * n)
            idx_buf = _rw_buf(self, 4 * n)
            t1_buf = _rw_buf(self, 4 * ph1 * width)
            t2_buf = _rw_buf(self, 4 * ph1 * width)
            v_buf = _rw_buf(self, 4 * strip_h * width)
            gkern_buf = self.cl.Buffer(self.ctx, self.mf.READ_ONLY | self.mf.COPY_HOST_PTR, hostbuf=gkern)
            prefetch = _frame_prefetch._iter_prefetched(
                frames, prepare_upload, enabled=prefetch_slots > 0,
                should_cancel=should_cancel, max_in_flight=max(1, prefetch_slots),
                item_bytes=source_peak,
            )
            iters.append(prefetch)
            for index, (host_src, channels, kind, bgr_rev) in prefetch:
                _check_cancel(should_cancel)
                for y0, y1 in strips:
                    py0, py1 = max(0, y0 - halo_p1), min(height, y1 + halo_p1)
                    ph, sh = py1 - py0, y1 - y0
                    in_flight = True
                    self.cl.enqueue_copy(self.q, src_buf, async_upload_view(host_src[py0:py1]), is_blocking=False)
                    self._run(self.k[f'gff_sum_lap_{kind}'], (_round_up(width, 16), _round_up(ph, 16)),
                              src_buf, t1_buf, np.int32(ph), np.int32(width), np.int32(channels),
                              np.int32(bgr_rev), lsize=(16, 16))
                    self._run(self.k['gff_gauss_h_local'], (_round_up(width, 256), ph),
                              t1_buf, t2_buf, gkern_buf, np.int32(ph), np.int32(width), lsize=(256, 1))
                    self._run(self.k['gff_gauss_v_strip'], (_round_up(width, 16), _round_up(sh, 16)),
                              t2_buf, v_buf, gkern_buf, np.int32(ph), np.int32(width),
                              np.int32(y0 - py0), np.int32(sh), lsize=(16, 16))
                    self._run(self.k['gff_argmax_strip'], (width, sh), v_buf, best_buf, idx_buf,
                              np.int32(y0), np.int32(sh), np.int32(width), np.int32(index))
                if progress_callback is not None:
                    progress_callback(index + 1, total_steps)
            bb_bufs = _alloc_fill_bboxes(self, 'gff_active_bboxes', idx_buf, count, height, width)
            bb = tuple(np.empty(count, np.uint32) for _ in range(5))
            for dst_arr, bbox_buf in zip(bb[:-1], bb_bufs[:-1]):
                self.cl.enqueue_copy(self.q, dst_arr, bbox_buf, is_blocking=False)
            self.cl.enqueue_copy(self.q, bb[-1], bb_bufs[-1], is_blocking=True)
            in_flight = False
            _release_buffers(t1_buf, t2_buf, v_buf, gkern_buf, best_buf, bb_bufs)
            t1_buf = t2_buf = v_buf = gkern_buf = best_buf = None
            bb_bufs = None
            # Pass 2: per active frame, only the strips overlapping its filter band.
            active, ymin, ymax, xmin, xmax = bb
            acc_b_host = create_frame((height, width, 4), np.float32)
            acc_d_host = create_frame((height, width, 4), np.float32)
            acc_b_host[...] = 0
            acc_d_host[...] = 0
            idx_strip_buf = _rw_buf(self, 4 * ph2 * width)
            gray_buf = _rw_buf(self, 4 * ph2 * width)
            acc_b_buf = _rw_buf(self, 16 * ph2 * width)
            acc_d_buf = _rw_buf(self, 16 * ph2 * width)
            h4_buf = _rw_buf(self, 16 * ph2 * width)
            ab_buf = _rw_buf(self, 8 * ph2 * width)
            h2_buf = _rw_buf(self, 8 * ph2 * width)
            base_band = _rw_buf(self, 16 * strip_h * width)
            rb_b = np.empty((_READBACK_ROWS, width, 4), np.float32)
            rb_d = np.empty((_READBACK_ROWS, width, 4), np.float32)
            inv_avg = np.float32(1.0 / ((2 * rad_avg + 1) * (2 * rad_avg + 1)))
            local_16, local_128 = (16, 16), (128, 1)
            active_indices = [idx for idx in range(count) if active[idx]]
            act_slots = min(prefetch_slots, max(0, len(active_indices) - 1)) if active_indices else 0
            prefetch = _frame_prefetch._iter_prefetched(
                [frames[idx] for idx in active_indices], prepare_upload, enabled=act_slots > 0,
                should_cancel=should_cancel, max_in_flight=max(1, act_slots), item_bytes=source_peak,
            )
            iters.append(prefetch)
            next_progress = 0
            for pos, (host_src, channels, kind, bgr_rev) in prefetch:
                index = active_indices[pos]
                while next_progress < index:
                    if progress_callback is not None:
                        progress_callback(count + next_progress + 1, total_steps)
                    next_progress += 1
                y0_k, y1_k = int(ymin[index]), int(ymax[index])
                x0_k, x1_k = int(xmin[index]), int(xmax[index])
                ay0, ay1, by0, by1 = _gf_active_bounds(y0_k, y1_k, _DEFAULT_R1, height)
                ax0, ax1, bx0, bx1 = _gf_active_bounds(x0_k, x1_k, _DEFAULT_R1, width)
                day0, day1, dy0, dy1 = _gf_active_bounds(y0_k, y1_k, _DEFAULT_R2, height)
                dax0, dax1, dx0, dx1 = _gf_active_bounds(x0_k, x1_k, _DEFAULT_R2, width)
                aw, bw, daw, dw = ax1 - ax0, bx1 - bx0, dax1 - dax0, dx1 - dx0
                frame_strips = strips[max(0, by0 // strip_h):min(len(strips), (by1 - 1) // strip_h + 1)]
                for y0, y1 in frame_strips:
                    pad_y0 = max(0, y0 - halo_p2)
                    ph = min(height, y1 + halo_p2) - pad_y0
                    iy0, iy1 = y0 - pad_y0, y1 - pad_y0
                    bh = iy1 - iy0
                    by0_l, by1_l = max(iy0, by0 - pad_y0), min(iy1, by1 - pad_y0)
                    dy0_l, dy1_l = max(iy0, dy0 - pad_y0), min(iy1, dy1 - pad_y0)
                    ay0_l, ay1_l = max(0, ay0 - pad_y0), min(ph, ay1 - pad_y0)
                    day0_l, day1_l = max(0, day0 - pad_y0), min(ph, day1 - pad_y0)
                    in_flight = True
                    self.cl.enqueue_copy(self.q, src_buf, async_upload_view(host_src[pad_y0:pad_y0 + ph]),
                                         is_blocking=False)
                    self.cl.enqueue_copy(self.q, idx_strip_buf, idx_buf,
                                         src_offset=pad_y0 * width * 4, byte_count=ph * width * 4)
                    self._run(self.k[f'prep_gray_roi_{kind}'], (width, ph), src_buf, gray_buf,
                              np.int32(ph), np.int32(width), np.int32(channels), np.int32(bgr_rev),
                              np.int32(0), np.int32(0), np.int32(ph), np.int32(width), pad=True)
                    self.cl.enqueue_fill_buffer(self.q, acc_b_buf, np.float32(0.0), iy0 * width * 16, bh * width * 16)
                    self.cl.enqueue_fill_buffer(self.q, acc_d_buf, np.float32(0.0), iy0 * width * 16, bh * width * 16)
                    for b_y0 in range(by0_l, by1_l, band_h):
                        b_y1 = min(by1_l, b_y0 + band_h)
                        bhb = b_y1 - b_y0
                        if rad_avg > 0:
                            hy0_b, hy1_b = _reflect_span(b_y0, b_y1, rad_avg, ph)
                            hh_b = hy1_b - hy0_b
                            if rad_avg <= _SCAN_MAX_RAD:
                                self._run(self.k[f'box3_h_scan_{kind}'], (_round_up(bw, 128), hh_b),
                                          src_buf, h4_buf, np.int32(ph), np.int32(width), np.int32(channels),
                                          np.int32(bgr_rev), np.int32(hy0_b), np.int32(bx0), np.int32(hh_b),
                                          np.int32(bw), np.int32(rad_avg), lsize=local_128)
                            else:
                                self._run(self.k[f'box3_h_slide_{kind}'], (hh_b, _cdiv(bw, _CHUNK)),
                                          src_buf, h4_buf, np.int32(ph), np.int32(width), np.int32(channels),
                                          np.int32(bgr_rev), np.int32(hy0_b), np.int32(bx0), np.int32(hh_b),
                                          np.int32(bw), np.int32(rad_avg), pad=True)
                            self._run(self.k['box3_v_band'], (bw, _cdiv(bhb, _CHUNK)), h4_buf, base_band,
                                      np.int32(ph), np.int32(hy0_b), np.int32(b_y0), np.int32(bhb),
                                      np.int32(bw), np.int32(rad_avg), inv_avg, pad=True)
                        else:
                            self._run(self.k[f'copy_base_roi_{kind}'], (bw, bhb), src_buf, base_band,
                                      np.int32(ph), np.int32(width), np.int32(channels), np.int32(bgr_rev),
                                      np.int32(b_y0), np.int32(bx0), np.int32(bhb), np.int32(bw), pad=True)

                        s1_y0, s1_y1 = _reflect101_span(b_y0, b_y1, _DEFAULT_R1, ph)
                        ab_y0, ab_y1 = max(ay0_l, s1_y0), min(ay1_l, s1_y1)
                        if ab_y0 < ab_y1:
                            ab_h = ab_y1 - ab_y0
                            h4_y0, h4_y1 = _reflect101_span(ab_y0, ab_y1, _DEFAULT_R1, ph)
                            h4_h = h4_y1 - h4_y0
                            self._run(self.k['gf4_h_scan'], (_round_up(aw, 128), h4_h), gray_buf, idx_strip_buf,
                                      h4_buf, np.int32(ph), np.int32(width), np.int32(h4_y0), np.int32(ax0),
                                      np.int32(h4_h), np.int32(aw), np.int32(_DEFAULT_R1), np.int32(index),
                                      lsize=local_128)
                            self._run(self.k['gf4_v_ab_band'], (aw, _cdiv(ab_h, _CHUNK)), h4_buf, ab_buf,
                                      np.int32(ph), np.int32(h4_y0), np.int32(ab_y0), np.int32(ab_h),
                                      np.int32(aw), np.int32(_DEFAULT_R1), np.float32(_DEFAULT_EPS1), pad=True)
                            self._run(self.k['gf2_h_scan'], (_round_up(bw, 128), ab_h), ab_buf, h2_buf,
                                      np.int32(width), np.int32(ax0), np.int32(ax1), np.int32(aw),
                                      np.int32(bx0), np.int32(bw), np.int32(ab_h), np.int32(_DEFAULT_R1),
                                      lsize=local_128)
                            self._run(self.k['gf2_v_accum_band'], (bw, _cdiv(bhb, _CHUNK)), h2_buf, gray_buf,
                                      base_band, acc_b_buf, np.int32(ph), np.int32(width), np.int32(ab_y0),
                                      np.int32(ab_y1), np.int32(b_y0), np.int32(bx0), np.int32(bhb),
                                      np.int32(bw), np.int32(_DEFAULT_R1), pad=True)

                        db_y0, db_y1 = max(b_y0, dy0_l), min(b_y1, dy1_l)
                        if db_y0 < db_y1:
                            dh = db_y1 - db_y0
                            d1_y0, d1_y1 = _reflect101_span(db_y0, db_y1, _DEFAULT_R2, ph)
                            dab_y0, dab_y1 = max(day0_l, d1_y0), min(day1_l, d1_y1)
                            if dab_y0 < dab_y1:
                                dah = dab_y1 - dab_y0
                                self._run(self.k['gf4_r7_local_roi'], (_round_up(daw, 16), _round_up(dah, 16)),
                                          gray_buf, idx_strip_buf, ab_buf, np.int32(ph), np.int32(width),
                                          np.int32(dab_y0), np.int32(dax0), np.int32(dah), np.int32(daw),
                                          np.float32(_DEFAULT_EPS2), np.int32(index), lsize=local_16)
                                self._run(self.k[f'gf2_r7_accum_{kind}'], (_round_up(dw, 16), _round_up(dh, 16)),
                                          ab_buf, src_buf, gray_buf, base_band, acc_d_buf,
                                          np.int32(ph), np.int32(width), np.int32(channels), np.int32(bgr_rev),
                                          np.int32(dab_y0), np.int32(dab_y1), np.int32(dax0), np.int32(dax1),
                                          np.int32(daw), np.int32(b_y0), np.int32(bx0), np.int32(bw),
                                          np.int32(db_y0), np.int32(dx0), np.int32(dh), np.int32(dw), lsize=local_16)
                    in_flight = False
                    for g in range(y0, y1, _READBACK_ROWS):
                        g1 = min(y1, g + _READBACK_ROWS)
                        loc = g - pad_y0
                        self.cl.enqueue_copy(self.q, rb_b[:g1 - g].reshape(-1), acc_b_buf,
                                             src_offset=loc * width * 16, is_blocking=True)
                        self.cl.enqueue_copy(self.q, rb_d[:g1 - g].reshape(-1), acc_d_buf,
                                             src_offset=loc * width * 16, is_blocking=True)
                        acc_b_host[g:g1] += rb_b[:g1 - g]
                        acc_d_host[g:g1] += rb_d[:g1 - g]
                if progress_callback is not None:
                    progress_callback(count + index + 1, total_steps)
                next_progress = index + 1
            while next_progress < count:
                if progress_callback is not None:
                    progress_callback(count + next_progress + 1, total_steps)
                next_progress += 1
            if in_flight:
                self.q.finish()
                in_flight = False
            _release_buffers(src_buf, idx_buf, idx_strip_buf, gray_buf, acc_b_buf, acc_d_buf,
                             h4_buf, ab_buf, h2_buf, base_band)
            src_buf = idx_buf = idx_strip_buf = gray_buf = None
            acc_b_buf = acc_d_buf = h4_buf = ab_buf = h2_buf = base_band = None
            # Finalize in 128-row bands with the gff_reconstruct formula.
            out = create_frame((height, width, 3), out_dtype)
            for row in range(0, height, 128):
                _check_cancel(should_cancel)
                end = min(height, row + 128)
                ab, ad = acc_b_host[row:end], acc_d_host[row:end]
                rgb = (ab[:, :, :3] / np.maximum(ab[:, :, 3], np.float32(1e-6))[:, :, None]
                       + ad[:, :, :3] / np.maximum(ad[:, :, 3], np.float32(1e-6))[:, :, None]) * np.float32(255.0)
                np.clip(rgb, 0, 255, out=rgb)
                out[row:end] = rgb.astype(out_dtype)
            del acc_b_host, acc_d_host
            _check_cancel(should_cancel)
            if progress_callback is not None:
                progress_callback(total_steps, total_steps)
            return out
        except BaseException:
            if in_flight:
                self._drain_queue()
            raise
        finally:
            for prefetch in iters:
                prefetch.close()
            _release_buffers(src_bufs, src_buf, idx_buf, best_buf, idx_strip_buf, bb_bufs, gray_buf,
                             t1_buf, t2_buf, v_buf, gkern_buf,
                             acc_b_buf, acc_d_buf, h4_buf, ab_buf, h2_buf, base_band)

    def _fuse_locked(self, frames, img_resize, average_filter_size, should_cancel, progress_callback,
                     device_ingest=None):
        if not frames:
            raise ValueError('No image data was loaded')
        first_shape = frames[0].shape
        height, width = ((int(img_resize[1]), int(img_resize[0])) if img_resize is not None
                         else (int(first_shape[0]), int(first_shape[1])))
        if min(height, width) < 1:
            raise GpuError('Guided Filter GPU requires non-empty frames')
        device_path = ingest_passthrough_active(device_ingest, frames, img_resize, height, width)
        if device_path:
            work_bytes, code_bytes, _ = ingest_workspace_bytes(
                height, width, max(1 if f.ndim == 2 else int(f.shape[2]) for f in frames),
                is_u8=all(getattr(f, 'dtype', None) == np.uint8 for f in frames))
            source_peak = ingest_raw_upload_bytes(frames)[1]
        else:
            work_bytes = code_bytes = 0
            source_peak = 0

        rad_avg = int(average_filter_size) // 2
        band_h = min(height, _BAND_H)
        h4_rows = min(height, band_h + 2 * max(2 * _DEFAULT_R1, rad_avg))
        s1_rows = min(height, band_h + 2 * _DEFAULT_R1)
        band_scratch = (h4_rows * 16 + s1_rows * 16 + band_h * 16) * width
        run, seed = _gf_prepare_run_split(
            self, frames, height, width, img_resize, 'Guided Filter GPU', should_cancel, progress_callback,
            lambda n_px, sb, rb: max(
                16 * n_px + sb + 5 * len(frames) * 4 + _WORKSPACE_RESERVE_BYTES,
                40 * n_px + band_scratch + max(sb, rb) + _WORKSPACE_RESERVE_BYTES,
            ),
            lambda n_px, sb, rb: max(16 * n_px, h4_rows * width * 16, sb, rb),
            device_path=device_path, extra_need=work_bytes + code_bytes,
        )
        if run is None:
            if getattr(device_ingest, 'is_streaming', False):
                raise GpuError('Guided Filter streaming device ingest requires full-frame GPU workspace')
            return self._fuse_macro_strip(frames, height, width, rad_avg, img_resize, seed,
                                          should_cancel, progress_callback)
        (shape, n, count, total_steps, out_dtype, is_u8_out, out_itemsize,
         readback_bytes, src_bytes, prefetch_slots, ping_pong) = run

        src_bufs = ()
        idx_buf = best_buf = t1_buf = t2_buf = gkern_buf = None
        wins_buf = ymin_buf = ymax_buf = xmin_buf = xmax_buf = None
        acc_b = acc_d = gray_buf = h4_buf = ab_buf = h2_buf = base_band = None
        work_buf = code_buf = None
        uploader = prepared_iter = None
        in_flight = False
        cancel_fn = lambda: _check_cancel(should_cancel)
        if device_path:
            prepare_upload = lambda _i, src, c: prepare_raw_ingest_upload(src, height, width, 'Guided Filter', c)
        else:
            prepare_upload = lambda _i, src, c: _prepare_gf_upload(
                src, height, width, img_resize, img_resize is not None, 'Guided Filter', c,
            )

        try:
            src_bufs, uploader = _alloc_upload_ring(self, src_bytes, ping_pong)
            idx_buf, best_buf, t1_buf, t2_buf = (_rw_buf(self, 4 * n) for _ in range(4))
            gkern = cv2.getGaussianKernel(_GAUSS_KSIZE, _DEFAULT_SIGMA_R, cv2.CV_32F).ravel().astype(np.float32)
            gkern_buf = self.cl.Buffer(self.ctx, self.mf.READ_ONLY | self.mf.COPY_HOST_PTR, hostbuf=gkern)
            if device_path:
                work_buf, code_buf = _rw_buf(self, work_bytes), _rw_buf(self, code_bytes)

            grid_16, grid_gh = (_round_up(width, 16), _round_up(height, 16)), (_round_up(width, 256), height)
            local_16, local_128, local_256 = (16, 16), (128, 1), (256, 1)

            prepared_iter = _frame_prefetch._iter_prefetched(
                frames, prepare_upload, enabled=prefetch_slots > 0,
                should_cancel=should_cancel, max_in_flight=max(1, prefetch_slots),
                item_bytes=source_peak,
            )
            ring = _SlotRing(self.cl, self.q, src_bufs, ping_pong, uploader, cancel_fn)
            for index, (host_src, channels, kind, bgr_rev) in prepared_iter:
                slot, src_buf, wait_upload, upload = ring.begin(index, host_src)
                in_flight = True
                if device_path:
                    src_buf, kind, bgr_rev = run_device_ingest(
                        device_ingest, self.q, src_buf, work_buf, code_buf, host_src, index,
                        height, width, channels, bgr_rev, wait_for=wait_upload)
                    wait_upload = None
                src_done = self._run(
                    self.k[f'gff_sum_lap_{kind}'], grid_16, src_buf, t1_buf, np.int32(height),
                    np.int32(width), np.int32(channels), np.int32(bgr_rev), lsize=local_16, wait_for=wait_upload,
                )
                self._run(self.k['gff_gauss_h_local'], grid_gh, t1_buf, t2_buf, gkern_buf,
                          np.int32(height), np.int32(width), lsize=local_256)
                self._run(self.k['gff_gauss_v_argmax_local'], grid_16, t2_buf, best_buf, idx_buf,
                          gkern_buf, np.int32(height), np.int32(width), np.int32(index), lsize=local_16)
                if not ring.end(slot, src_done, (host_src, upload)):
                    in_flight = False
                    del host_src, upload
                if progress_callback is not None:
                    progress_callback(index + 1, total_steps)
            ring.finish_pass()
            prepared_iter.close()
            prepared_iter = None

            in_flight = True
            wins_buf, ymin_buf, ymax_buf, xmin_buf, xmax_buf = _alloc_fill_bboxes(
                self, 'gff_active_bboxes', idx_buf, count, height, width,
            )
            wins, ymin, ymax, xmin, xmax = (np.empty(count, dtype=np.uint32) for _ in range(5))
            self.cl.enqueue_copy(self.q, wins, wins_buf, is_blocking=False)
            self.cl.enqueue_copy(self.q, ymin, ymin_buf, is_blocking=False)
            self.cl.enqueue_copy(self.q, ymax, ymax_buf, is_blocking=False)
            self.cl.enqueue_copy(self.q, xmin, xmin_buf, is_blocking=False)
            self.cl.enqueue_copy(self.q, xmax, xmax_buf, is_blocking=True)
            in_flight = False
            _release_buffers(best_buf, t1_buf, t2_buf, gkern_buf,
                             wins_buf, ymin_buf, ymax_buf, xmin_buf, xmax_buf)
            best_buf = t1_buf = t2_buf = gkern_buf = wins_buf = ymin_buf = ymax_buf = xmin_buf = xmax_buf = None
            acc_b, acc_d, gray_buf = _rw_buf(self, 16 * n), _rw_buf(self, 16 * n), _rw_buf(self, 4 * n)
            h4_buf, ab_buf = _rw_buf(self, h4_rows * width * 16), _rw_buf(self, s1_rows * width * 8)
            h2_buf, base_band = _rw_buf(self, s1_rows * width * 8), _rw_buf(self, band_h * width * 16)

            in_flight = True
            self.cl.enqueue_fill_buffer(self.q, acc_b, np.float32(0.0), 0, 16 * n)
            self.cl.enqueue_fill_buffer(self.q, acc_d, np.float32(0.0), 0, 16 * n)

            inv_avg = np.float32(1.0 / ((2 * rad_avg + 1) * (2 * rad_avg + 1)))
            active_indices = [idx for idx in range(count) if wins[idx]]
            active_slots = min(prefetch_slots, max(0, len(active_indices) - 1)) if active_indices else 0
            prepared_iter = _frame_prefetch._iter_prefetched(
                [frames[idx] for idx in active_indices], prepare_upload, enabled=active_slots > 0,
                should_cancel=should_cancel, max_in_flight=max(1, active_slots), item_bytes=source_peak,
            )
            ring2 = _SlotRing(self.cl, self.q, src_bufs, ping_pong, uploader, cancel_fn)
            next_progress_idx = 0

            for pos, (host_src, channels, kind, bgr_rev) in prepared_iter:
                index = active_indices[pos]
                while next_progress_idx < index:
                    if progress_callback is not None:
                        progress_callback(count + next_progress_idx + 1, total_steps)
                    next_progress_idx += 1
                slot, src_buf, wait_upload, upload = ring2.begin(pos, host_src)
                in_flight = True
                if device_path:
                    src_buf, kind, bgr_rev = run_device_ingest(
                        device_ingest, self.q, src_buf, work_buf, code_buf, host_src, index,
                        height, width, channels, bgr_rev, wait_for=wait_upload)
                    wait_upload = None
                y0_k, y1_k, x0_k, x1_k = int(ymin[index]), int(ymax[index]), int(xmin[index]), int(xmax[index])
                ay0, ay1, by0, by1 = _gf_active_bounds(y0_k, y1_k, _DEFAULT_R1, height)
                ax0, ax1, bx0, bx1 = _gf_active_bounds(x0_k, x1_k, _DEFAULT_R1, width)
                day0, day1, dy0, dy1 = _gf_active_bounds(y0_k, y1_k, _DEFAULT_R2, height)
                dax0, dax1, dx0, dx1 = _gf_active_bounds(x0_k, x1_k, _DEFAULT_R2, width)
                gy0, gy1 = _reflect101_span(ay0, ay1, _DEFAULT_R1, height)
                gx0, gx1 = _reflect101_span(ax0, ax1, _DEFAULT_R1, width)
                self._run(self.k[f'prep_gray_roi_{kind}'], (gx1 - gx0, gy1 - gy0), src_buf, gray_buf,
                          np.int32(height), np.int32(width), np.int32(channels), np.int32(bgr_rev),
                          np.int32(gy0), np.int32(gx0), np.int32(gy1 - gy0), np.int32(gx1 - gx0),
                          wait_for=wait_upload, pad=True)
                aw, bw, daw, dw = ax1 - ax0, bx1 - bx0, dax1 - dax0, dx1 - dx0
                last_src_ev = None

                for b_y0 in range(by0, by1, band_h):
                    b_y1 = min(by1, b_y0 + band_h)
                    bh = b_y1 - b_y0
                    if rad_avg > 0:
                        hy0_b, hy1_b = _reflect_span(b_y0, b_y1, rad_avg, height)
                        hh_b = hy1_b - hy0_b
                        if rad_avg <= _SCAN_MAX_RAD:
                            self._run(self.k[f'box3_h_scan_{kind}'], (_round_up(bw, 128), hh_b),
                                      src_buf, h4_buf, np.int32(height), np.int32(width), np.int32(channels),
                                      np.int32(bgr_rev), np.int32(hy0_b), np.int32(bx0), np.int32(hh_b),
                                      np.int32(bw), np.int32(rad_avg), lsize=local_128)
                        else:
                            self._run(self.k[f'box3_h_slide_{kind}'], (hh_b, _cdiv(bw, _CHUNK)),
                                      src_buf, h4_buf, np.int32(height), np.int32(width), np.int32(channels),
                                      np.int32(bgr_rev), np.int32(hy0_b), np.int32(bx0), np.int32(hh_b),
                                      np.int32(bw), np.int32(rad_avg), pad=True)
                        last_src_ev = self._run(
                            self.k['box3_v_band'], (bw, _cdiv(bh, _CHUNK)), h4_buf, base_band,
                            np.int32(height), np.int32(hy0_b), np.int32(b_y0), np.int32(bh),
                            np.int32(bw), np.int32(rad_avg), inv_avg, pad=True,
                        )
                    else:
                        last_src_ev = self._run(
                            self.k[f'copy_base_roi_{kind}'], (bw, bh), src_buf, base_band,
                            np.int32(height), np.int32(width), np.int32(channels), np.int32(bgr_rev),
                            np.int32(b_y0), np.int32(bx0), np.int32(bh), np.int32(bw), pad=True,
                        )

                    s1_y0, s1_y1 = _reflect101_span(b_y0, b_y1, _DEFAULT_R1, height)
                    ab_y0, ab_y1 = max(ay0, s1_y0), min(ay1, s1_y1)
                    if ab_y0 < ab_y1:
                        ab_h = ab_y1 - ab_y0
                        h4_y0, h4_y1 = _reflect101_span(ab_y0, ab_y1, _DEFAULT_R1, height)
                        h4_h = h4_y1 - h4_y0
                        self._run(self.k['gf4_h_scan'], (_round_up(aw, 128), h4_h), gray_buf, idx_buf, h4_buf,
                                  np.int32(height), np.int32(width), np.int32(h4_y0), np.int32(ax0),
                                  np.int32(h4_h), np.int32(aw), np.int32(_DEFAULT_R1), np.int32(index), lsize=local_128)
                        self._run(self.k['gf4_v_ab_band'], (aw, _cdiv(ab_h, _CHUNK)), h4_buf, ab_buf,
                                  np.int32(height), np.int32(h4_y0), np.int32(ab_y0), np.int32(ab_h),
                                  np.int32(aw), np.int32(_DEFAULT_R1), np.float32(_DEFAULT_EPS1), pad=True)
                        self._run(self.k['gf2_h_scan'], (_round_up(bw, 128), ab_h), ab_buf, h2_buf,
                                  np.int32(width), np.int32(ax0), np.int32(ax1), np.int32(aw),
                                  np.int32(bx0), np.int32(bw), np.int32(ab_h), np.int32(_DEFAULT_R1), lsize=local_128)
                        self._run(self.k['gf2_v_accum_band'], (bw, _cdiv(bh, _CHUNK)), h2_buf, gray_buf,
                                  base_band, acc_b, np.int32(height), np.int32(width), np.int32(ab_y0),
                                  np.int32(ab_y1), np.int32(b_y0), np.int32(bx0), np.int32(bh),
                                  np.int32(bw), np.int32(_DEFAULT_R1), pad=True)

                    db_y0, db_y1 = max(b_y0, dy0), min(b_y1, dy1)
                    if db_y0 < db_y1:
                        dh = db_y1 - db_y0
                        d1_y0, d1_y1 = _reflect101_span(db_y0, db_y1, _DEFAULT_R2, height)
                        dab_y0, dab_y1 = max(day0, d1_y0), min(day1, d1_y1)
                        if dab_y0 < dab_y1:
                            dah = dab_y1 - dab_y0
                            self._run(self.k['gf4_r7_local_roi'], (_round_up(daw, 16), _round_up(dah, 16)),
                                      gray_buf, idx_buf, ab_buf, np.int32(height), np.int32(width),
                                      np.int32(dab_y0), np.int32(dax0), np.int32(dah), np.int32(daw),
                                      np.float32(_DEFAULT_EPS2), np.int32(index), lsize=local_16)
                            last_src_ev = self._run(
                                self.k[f'gf2_r7_accum_{kind}'], (_round_up(dw, 16), _round_up(dh, 16)),
                                ab_buf, src_buf, gray_buf, base_band, acc_d, np.int32(height), np.int32(width),
                                np.int32(channels), np.int32(bgr_rev), np.int32(dab_y0), np.int32(dab_y1),
                                np.int32(dax0), np.int32(dax1), np.int32(daw), np.int32(b_y0), np.int32(bx0),
                                np.int32(bw), np.int32(db_y0), np.int32(dx0), np.int32(dh), np.int32(dw), lsize=local_16,
                            )

                if not ring2.end(slot, last_src_ev, (host_src, upload)):
                    in_flight = False
                    del host_src, upload
                if progress_callback is not None:
                    progress_callback(count + index + 1, total_steps)
                next_progress_idx = index + 1

            while next_progress_idx < count:
                if progress_callback is not None:
                    progress_callback(count + next_progress_idx + 1, total_steps)
                next_progress_idx += 1

            ring2.finish_pass()
            if in_flight:
                self.q.finish()
                in_flight = False
            if uploader is not None:
                uploader.close()
                uploader = None
            prepared_iter.close()
            prepared_iter = None
            _release_buffers(src_bufs, idx_buf, gray_buf, h4_buf, ab_buf, h2_buf, base_band)
            src_bufs = ()
            idx_buf = gray_buf = h4_buf = ab_buf = h2_buf = base_band = None
            in_flight = True
            out = _gf_readback_output(
                self, shape, n, out_dtype, out_itemsize, readback_bytes,
                self.k['gff_reconstruct_u8' if is_u8_out else 'gff_reconstruct_f32'],
                lambda k, c, sb, db, st, cnt: self._run(k, c, sb, acc_d, db, st, cnt, pad=True),
                acc_b, should_cancel, progress_callback, total_steps,
            )
            in_flight = False
            return out
        except BaseException:
            if in_flight:
                self._drain_queue()
            raise
        finally:
            for obj in (uploader, prepared_iter):
                if obj is not None:
                    obj.close()
            _release_buffers(src_bufs, idx_buf, best_buf, t1_buf, t2_buf, gkern_buf,
                             wins_buf, ymin_buf, ymax_buf, xmin_buf, xmax_buf,
                             acc_b, acc_d, gray_buf, h4_buf, ab_buf, h2_buf, base_band,
                             work_buf, code_buf)
