"""OpenCL GPU fusion for GFG-FGF (opt-in via use_gpu=True on gfgfgf_impl)."""
from __future__ import annotations

import math

import numpy as np

from core.frame_storage import async_upload_view, create_frame
from fusion_methods import _frame_prefetch
from fusion_methods._gpu_ingest_helper import (
    ingest_passthrough_active,
    ingest_raw_upload_bytes,
    ingest_workspace_bytes,
    prepare_raw_ingest_upload,
    run_device_ingest,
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
    _release_buffers,
    _round_up,
)
from fusion_methods.openfocus_ab import _check_cancel

_GFG_THRESHOLD = 0.005
_GF_RADIUS = 5
_GF_EPS = 0.3
_GF_SUB = 4
_TIE_EPS = 1e-6
_CHUNK = 64
_LOCAL_IA_MAX_RAD = 8
_STRIP_ALIGN = 16
_STRIP_MIN_H = 64
_READBACK_ROWS = 128
# Row band for the zero-weight winner scan: bounds the host readback spike
# (whole-frame float32+int32 copies would reach ~700 MB of plain RAM at 8K).
_ZERO_WINNER_BAND = 256
# Test hook: when set, full-frame admission is skipped and macro-strip mode runs
# with this VRAM planning budget instead of probing the device.
_STRIP_LIMIT_OVERRIDE = None

_GFG_K = _CL_PIXEL_LOAD_PRELUDE + r'''
#define CHUNK 64
#define GFG_SAMPLE(src, W, C, sch, CONV_FN, yy, xx) \
    (CONV_FN((C == 1) ? (src)[(size_t)(yy) * (W) + (xx)] : (src)[((size_t)(yy) * (W) + (xx)) * (C) + (sch)]))

#define CL_REDUCE_256(lsum, lid) \
    barrier(CLK_LOCAL_MEM_FENCE); \
    for (int _s = 128; _s > 0; _s >>= 1) { \
        if ((lid) < _s) (lsum)[lid] = (lsum)[lid] + (lsum)[(lid) + _s]; \
        barrier(CLK_LOCAL_MEM_FENCE); \
    }

#define DEFINE_CHAN_SUM(NAME, SRC_T, CONV_FN) \
__kernel void NAME(__global const SRC_T* src, __global float4* wg_sums, \
                   const int n, const int C, const int bgr_rev) { \
    __local float4 lsum[256]; \
    int lid = get_local_id(0), gid = get_global_id(0), stride = get_global_size(0); \
    float3 acc = (float3)(0.0f); \
    for (int i = gid; i < n; i += stride) { \
        float c0, c1, c2; \
        CL_LOAD_RGB_F32(src, i, C, bgr_rev, CONV_FN, c0, c1, c2); \
        acc = acc + (float3)(c0, c1, c2); \
    } \
    lsum[lid] = (float4)(acc, 0.0f); \
    CL_REDUCE_256(lsum, lid); \
    if (lid == 0) wg_sums[get_group_id(0)] = lsum[0]; \
}

#define DEFINE_EXTRACT(NAME, SRC_T, CONV_FN) \
__kernel void NAME(__global const SRC_T* src, __global float* gray, \
                   const int n, const int C, const int ch, const int bgr_rev) { \
    int i = get_global_id(0); \
    if (i >= n) return; \
    int sch = (C > 1 && bgr_rev && ch < 3) ? (2 - ch) : ch; \
    gray[i] = CONV_FN((C == 1) ? src[i] : src[(size_t)i * C + sch]); \
}

__kernel void gfg_scharr_sum(__global const float* gray, __global float* wg_sums,
                             const int H, const int W) {
    __local float lsum[256];
    int lid = get_local_id(0), gid = get_global_id(0), stride = get_global_size(0);
    int ih = H - 2, iw = W - 2, inner = (ih > 0 && iw > 0) ? (ih * iw) : 0;
    float acc = 0.0f;
    for (int idx = gid; idx < inner; idx += stride) {
        int y = 1 + idx / iw, x = 1 + (idx - (y - 1) * iw);
        size_t rm = (size_t)(y - 1) * W, r0 = (size_t)y * W, rp = (size_t)(y + 1) * W;
        float a00 = gray[rm + x - 1], a01 = gray[rm + x], a02 = gray[rm + x + 1];
        float a10 = gray[r0 + x - 1],                     a12 = gray[r0 + x + 1];
        float a20 = gray[rp + x - 1], a21 = gray[rp + x], a22 = gray[rp + x + 1];
        float gx = (-3.0f * a00 - 10.0f * a01 - 3.0f * a02) + (3.0f * a20 + 10.0f * a21 + 3.0f * a22);
        float gy = (-3.0f * a00 + 3.0f * a02) + (-10.0f * a10 + 10.0f * a12) + (-3.0f * a20 + 3.0f * a22);
        acc = acc + (gx * gx + gy * gy);
    }
    lsum[lid] = acc;
    CL_REDUCE_256(lsum, lid);
    if (lid == 0) wg_sums[get_group_id(0)] = lsum[0];
}

__kernel void gfg_scharr_sum_strip(__global const float* gray, __global float* wg_sums,
                                   const int H, const int W, const int y_lo, const int y_hi) {
    __local float lsum[256];
    int lid = get_local_id(0), gid = get_global_id(0), stride = get_global_size(0);
    int iw = W - 2, rows = y_hi - y_lo, inner = (rows > 0 && iw > 0) ? (rows * iw) : 0;
    float acc = 0.0f;
    for (int idx = gid; idx < inner; idx += stride) {
        int y = y_lo + idx / iw, x = 1 + (idx - (y - y_lo) * iw);
        size_t rm = (size_t)(y - 1) * W, r0 = (size_t)y * W, rp = (size_t)(y + 1) * W;
        float a00 = gray[rm + x - 1], a01 = gray[rm + x], a02 = gray[rm + x + 1];
        float a10 = gray[r0 + x - 1],                     a12 = gray[r0 + x + 1];
        float a20 = gray[rp + x - 1], a21 = gray[rp + x], a22 = gray[rp + x + 1];
        float gx = (-3.0f * a00 - 10.0f * a01 - 3.0f * a02) + (3.0f * a20 + 10.0f * a21 + 3.0f * a22);
        float gy = (-3.0f * a00 + 3.0f * a02) + (-10.0f * a10 + 10.0f * a12) + (-3.0f * a20 + 3.0f * a22);
        acc = acc + (gx * gx + gy * gy);
    }
    lsum[lid] = acc;
    CL_REDUCE_256(lsum, lid);
    if (lid == 0) wg_sums[get_group_id(0)] = lsum[0];
}

static inline float gfg_grad3x3(float g00, float g01, float g02, float g10, float c,
                                float g12, float g20, float g21, float g22) {
    const float t1 = 1.0f / 16.0f, t2 = 2.0f / 16.0f, t4 = 4.0f / 16.0f;
    float p = (g00 * t1 + g01 * t2) + g02 * t1;
    p = ((p + g10 * t2) + c * t4) + g12 * t2;
    p = ((p + g20 * t1) + g21 * t2) + g22 * t1;
    return ((fabs(g12 - p) + fabs(g10 - p)) + fabs(g21 - p) + fabs(g01 - p)) * 0.5f;
}

#define DEFINE_EXTRACT_IA_LOCAL(NAME, SRC_T, CONV_FN) \
__kernel void NAME(__global const SRC_T* src, __global float* gray, __global float* ia, \
                   const int H, const int W, const int C, const int ch, const int bgr_rev, \
                   const int rad, const float threshold) { \
    __local float tile[32][32], hsum[32][16]; \
    int lx = get_local_id(0), ly = get_local_id(1), tid = ly * 16 + lx; \
    int gx0 = get_group_id(0) * 16, gy0 = get_group_id(1) * 16; \
    int sch = (C > 1 && bgr_rev && ch < 3) ? (2 - ch) : ch; \
    int halo = (rad > 0) ? rad : 1, dim = 16 + 2 * halo, total = dim * dim; \
    for (int i = tid; i < total; i += 256) { \
        int dy = i / dim, dx = i - dy * dim; \
        int yy = (rad > 0) ? reflect101_idx(gy0 + dy - halo, H) : reflect_idx(gy0 + dy - halo, H); \
        int xx = (rad > 0) ? reflect101_idx(gx0 + dx - halo, W) : reflect_idx(gx0 + dx - halo, W); \
        tile[dy][dx] = GFG_SAMPLE(src, W, C, sch, CONV_FN, yy, xx); \
    } \
    barrier(CLK_LOCAL_MEM_FENCE); \
    int k = 2 * rad + 1; \
    if (rad > 0) { \
        for (int i = tid; i < dim * 16; i += 256) { \
            int hy = i >> 4, hx = i & 15; \
            float s = 0.0f; \
            for (int d = 0; d < k; ++d) s = s + tile[hy][hx + d]; \
            hsum[hy][hx] = s; \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
    } \
    int x = gx0 + lx, y = gy0 + ly; \
    if (x >= W || y >= H) return; \
    int ty = ly + halo, tx = lx + halo; \
    float c = tile[ty][tx]; \
    size_t pos = (size_t)y * W + x; \
    gray[pos] = c; \
    float g00, g01, g02, g10, g12, g20, g21, g22; \
    if (rad == 0 || (x > 0 && x + 1 < W && y > 0 && y + 1 < H)) { \
        g00 = tile[ty - 1][tx - 1]; g01 = tile[ty - 1][tx]; g02 = tile[ty - 1][tx + 1]; \
        g10 = tile[ty][tx - 1];                             g12 = tile[ty][tx + 1]; \
        g20 = tile[ty + 1][tx - 1]; g21 = tile[ty + 1][tx]; g22 = tile[ty + 1][tx + 1]; \
    } else { \
        int ym = reflect_idx(y - 1, H), yp = reflect_idx(y + 1, H); \
        int xm = reflect_idx(x - 1, W), xp = reflect_idx(x + 1, W); \
        g00 = GFG_SAMPLE(src, W, C, sch, CONV_FN, ym, xm); \
        g01 = GFG_SAMPLE(src, W, C, sch, CONV_FN, ym, x); \
        g02 = GFG_SAMPLE(src, W, C, sch, CONV_FN, ym, xp); \
        g10 = GFG_SAMPLE(src, W, C, sch, CONV_FN, y,  xm); \
        g12 = GFG_SAMPLE(src, W, C, sch, CONV_FN, y,  xp); \
        g20 = GFG_SAMPLE(src, W, C, sch, CONV_FN, yp, xm); \
        g21 = GFG_SAMPLE(src, W, C, sch, CONV_FN, yp, x); \
        g22 = GFG_SAMPLE(src, W, C, sch, CONV_FN, yp, xp); \
    } \
    float g = gfg_grad3x3(g00, g01, g02, g10, c, g12, g20, g21, g22); \
    if (g >= threshold) { ia[pos] = g; } \
    else if (rad > 0) { \
        float bs = 0.0f; \
        for (int d = 0; d < k; ++d) bs = bs + hsum[ly + d][lx]; \
        ia[pos] = fabs(c - bs / (float)(k * k)); \
    } else { ia[pos] = 0.0f; } \
}

__kernel void box1_h_scan(__global const float* gray, __global float* dst,
                          const int H, const int W, const int rad) {
    __local float scan[256], blk[128];
    int lx = get_local_id(0), tile_x0 = get_group_id(0) * 128, y = get_group_id(1);
    if (y >= H) return;
    int need = 128 + 2 * rad;
    size_t row = (size_t)y * W;
    for (int i = lx; i < 256; i += 128)
        scan[i] = (i < need) ? gray[row + reflect101_idx(tile_x0 + i - rad, W)] : 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);
    CL_PREFIX_SCAN_128(float, 0.0f, scan, blk, lx);
    int col = tile_x0 + lx;
    if (col < W) dst[row + col] = scan[lx + 2 * rad] - ((lx > 0) ? scan[lx - 1] : 0.0f);
}

__kernel void box1_v_ia_combine(__global const float* gray, __global const float* hsum_buf,
                                __global float* ia, const int H, const int W,
                                const int rad, const float threshold) {
    int x = get_global_id(0), y0 = get_global_id(1) * CHUNK;
    if (x >= W || y0 >= H) return;
    int y1 = min(y0 + CHUNK, H), xm = reflect_idx(x - 1, W), xp = reflect_idx(x + 1, W);
    float inv = 1.0f / (float)((2 * rad + 1) * (2 * rad + 1)), s = 0.0f;
    for (int d = -rad; d <= rad; ++d) s = s + hsum_buf[(size_t)reflect101_idx(y0 + d, H) * W + x];
    for (int y = y0; y < y1; ++y) {
        if (y > y0) {
            int yr = reflect101_idx(y + rad, H), yl = reflect101_idx(y - rad - 1, H);
            s = (s + hsum_buf[(size_t)yr * W + x]) - hsum_buf[(size_t)yl * W + x];
        }
        size_t rm = (size_t)reflect_idx(y - 1, H) * W, r0 = (size_t)y * W, rp = (size_t)reflect_idx(y + 1, H) * W;
        float c = gray[r0 + x];
        float g = gfg_grad3x3(gray[rm + xm], gray[rm + x], gray[rm + xp],
                              gray[r0 + xm], c, gray[r0 + xp],
                              gray[rp + xm], gray[rp + x], gray[rp + xp]);
        ia[r0 + x] = (g >= threshold) ? g : fabs(c - s * inv);
    }
}

__kernel void gfg_area4_down_pair(__global const float* gray, __global const float* pbuf,
                                  __global float4* sub4, const int H, const int W, const int hs, const int ws) {
    int xs = get_global_id(0), ys = get_global_id(1);
    if (xs >= ws || ys >= hs) return;
    int y0 = ys * 4, x0 = xs * 4;
    float sI = 0.0f, sP = 0.0f;
    for (int dy = 0; dy < 4; ++dy) {
        size_t row = (size_t)(y0 + dy) * W + x0;
        sI = sI + ((gray[row] + gray[row + 1]) + (gray[row + 2] + gray[row + 3]));
        sP = sP + ((pbuf[row] + pbuf[row + 1]) + (pbuf[row + 2] + pbuf[row + 3]));
    }
    float iv = sI * (1.0f / 16.0f), pv = sP * (1.0f / 16.0f);
    sub4[(size_t)ys * ws + xs] = (float4)(iv, pv, iv * pv, iv * iv);
}

__kernel void gfg_area_down_pair(__global const float* gray, __global const float* pbuf,
                                 __global float4* sub4, const int H, const int W, const int hs, const int ws) {
    int xs = get_global_id(0), ys = get_global_id(1);
    if (xs >= ws || ys >= hs) return;
    float sy_s = (float)H / (float)hs, sx_s = (float)W / (float)ws;
    float fy0 = (float)ys * sy_s, fy1 = (float)(ys + 1) * sy_s;
    float fx0 = (float)xs * sx_s, fx1 = (float)(xs + 1) * sx_s;
    int y0 = max(0, (int)floor(fy0)), y1 = min(H, (int)ceil(fy1));
    int x0 = max(0, (int)floor(fx0)), x1 = min(W, (int)ceil(fx1));
    size_t ref_pos = (size_t)y0 * W + x0;
    float refI = gray[ref_pos], refP = pbuf[ref_pos], sI = 0.0f, sP = 0.0f, area = 0.0f;
    for (int sy = y0; sy < y1; ++sy) {
        float wy = fmin(fy1, (float)(sy + 1)) - fmax(fy0, (float)sy);
        if (wy <= 0.0f) continue;
        size_t row = (size_t)sy * W;
        for (int sx = x0; sx < x1; ++sx) {
            float wx = fmin(fx1, (float)(sx + 1)) - fmax(fx0, (float)sx);
            if (wx <= 0.0f) continue;
            float wt = wy * wx;
            area = area + wt;
            size_t pos = row + sx;
            sI = sI + (gray[pos] - refI) * wt;
            sP = sP + (pbuf[pos] - refP) * wt;
        }
    }
    float iv = refI + sI / area, pv = refP + sP / area;
    sub4[(size_t)ys * ws + xs] = (float4)(iv, pv, iv * pv, iv * iv);
}

#define DEFINE_AREA4_MASK_ROI(NAME, SRC_T, CONV_FN) \
__kernel void NAME(__global const SRC_T* src, __global const int* idx, __global float4* sub4, \
                   const int H, const int W, const int C, const int ch, const int bgr_rev, \
                   const int sy0, const int sx0, const int sh, const int sw, const int frame_k) { \
    int rx = get_global_id(0), ry = get_global_id(1); \
    if (rx >= sw || ry >= sh) return; \
    int y0 = (sy0 + ry) * 4, x0 = (sx0 + rx) * 4, cnt = 0; \
    int sch = (C > 1 && bgr_rev && ch < 3) ? (2 - ch) : ch; \
    float sI = 0.0f; \
    for (int dy = 0; dy < 4; ++dy) { \
        size_t row = (size_t)(y0 + dy) * W + x0; \
        for (int dx = 0; dx < 4; ++dx) { \
            size_t p = row + dx; \
            sI = sI + CONV_FN((C == 1) ? src[p] : src[p * C + sch]); \
            if (idx[p] == frame_k) ++cnt; \
        } \
    } \
    float iv = sI * (1.0f / 16.0f), pv = (float)cnt * (1.0f / 16.0f); \
    sub4[(size_t)ry * sw + rx] = (float4)(iv, pv, iv * pv, iv * iv); \
}

#define DEFINE_AREA_MASK_ROI(NAME, SRC_T, CONV_FN) \
__kernel void NAME(__global const SRC_T* src, __global const int* idx, __global float4* sub4, \
                   const int H, const int W, const int C, const int ch, const int bgr_rev, \
                   const int hs, const int ws, \
                   const int sy0, const int sx0, const int sh, const int sw, const int frame_k) { \
    int rx = get_global_id(0), ry = get_global_id(1); \
    if (rx >= sw || ry >= sh) return; \
    int xs = sx0 + rx, ys = sy0 + ry, sch = (C > 1 && bgr_rev && ch < 3) ? (2 - ch) : ch; \
    float sy_s = (float)H / (float)hs, sx_s = (float)W / (float)ws; \
    float fy0 = (float)ys * sy_s, fy1 = (float)(ys + 1) * sy_s; \
    float fx0 = (float)xs * sx_s, fx1 = (float)(xs + 1) * sx_s; \
    int y0 = max(0, (int)floor(fy0)), y1 = min(H, (int)ceil(fy1)); \
    int x0 = max(0, (int)floor(fx0)), x1 = min(W, (int)ceil(fx1)); \
    float refI = GFG_SAMPLE(src, W, C, sch, CONV_FN, y0, x0), sI = 0.0f, sP = 0.0f, area = 0.0f; \
    for (int sy = y0; sy < y1; ++sy) { \
        float wy = fmin(fy1, (float)(sy + 1)) - fmax(fy0, (float)sy); \
        if (wy <= 0.0f) continue; \
        size_t row = (size_t)sy * W; \
        for (int sx = x0; sx < x1; ++sx) { \
            float wx = fmin(fx1, (float)(sx + 1)) - fmax(fx0, (float)sx); \
            if (wx <= 0.0f) continue; \
            float wt = wy * wx; \
            area = area + wt; \
            size_t pos = row + sx; \
            sI = sI + (CONV_FN((C == 1) ? src[pos] : src[pos * C + sch]) - refI) * wt; \
            if (idx[pos] == frame_k) sP = sP + wt; \
        } \
    } \
    sub4[(size_t)ry * sw + rx] = (float4)(refI + sI / area, sP / area, (refI + sI / area) * (sP / area), \
                                          (refI + sI / area) * (refI + sI / area)); \
}

__kernel void gfg_fgf_sub_ab_roi(__global const float4* sub4, __global float2* ab,
                                 const int hs, const int ws,
                                 const int sub_y0, const int sub_x0, const int sub_w,
                                 const int ay0, const int ax0, const int ah, const int aw,
                                 const int rad, const float eps) {
    int rx = get_global_id(0), ry = get_global_id(1);
    if (rx >= aw || ry >= ah) return;
    int x = ax0 + rx, y = ay0 + ry, k = 2 * rad + 1;
    float inv = 1.0f / (float)(k * k);
    float4 c = sub4[(size_t)(y - sub_y0) * sub_w + (x - sub_x0)];
    float refI = c.x, refP = c.y, sI = 0.0f, sP = 0.0f, sIP = 0.0f, sII = 0.0f, sumP_raw = 0.0f;
    for (int dy = -rad; dy <= rad; ++dy) {
        size_t row = (size_t)(reflect101_idx(y + dy, hs) - sub_y0) * sub_w;
        for (int dx = -rad; dx <= rad; ++dx) {
            float4 v = sub4[row + (reflect101_idx(x + dx, ws) - sub_x0)];
            sumP_raw = sumP_raw + v.y;
            float dI = v.x - refI, dP = v.y - refP;
            sI = sI + dI; sP = sP + dP; sIP = sIP + dI * dP; sII = sII + dI * dI;
        }
    }
    if (sumP_raw == 0.0f) { ab[(size_t)ry * aw + rx] = (float2)(0.0f); return; }
    float mdI = sI * inv, mdP = sP * inv;
    float a = (sIP * inv - mdI * mdP) / ((sII * inv - mdI * mdI) + eps);
    ab[(size_t)ry * aw + rx] = (float2)(a, (refP + mdP) - a * (refI + mdI));
}

__kernel void gfg_fgf_sub_mean_ab_roi(__global const float2* ab, __global float2* mab,
                                      const int hs, const int ws,
                                      const int ay0, const int ay1, const int ax0, const int ax1, const int aw,
                                      const int my0, const int mx0, const int mh, const int mw, const int rad) {
    int rx = get_global_id(0), ry = get_global_id(1);
    if (rx >= mw || ry >= mh) return;
    int x = mx0 + rx, y = my0 + ry, k = 2 * rad + 1;
    float inv = 1.0f / (float)(k * k);
    float2 ref = (y >= ay0 && y < ay1 && x >= ax0 && x < ax1)
                 ? ab[(size_t)(y - ay0) * aw + (x - ax0)] : (float2)(0.0f);
    float2 s = (float2)(0.0f);
    for (int dy = -rad; dy <= rad; ++dy) {
        int yy = reflect101_idx(y + dy, hs), row_ok = (yy >= ay0 && yy < ay1);
        size_t row = row_ok ? (size_t)(yy - ay0) * aw : 0;
        for (int dx = -rad; dx <= rad; ++dx) {
            int xx = reflect101_idx(x + dx, ws);
            s = s + (((row_ok && xx >= ax0 && xx < ax1) ? ab[row + (xx - ax0)] : (float2)(0.0f)) - ref);
        }
    }
    mab[(size_t)ry * mw + rx] = ref + s * inv;
}

static inline float2 sample_bilinear_roi(__global const float2* mab, const int hs, const int ws,
                                         const int my0, const int my1, const int mx0, const int mx1,
                                         const int mw, const int H, const int W, const int x, const int y) {
    float fy = ((float)y + 0.5f) * ((float)hs / (float)H) - 0.5f;
    float fx = ((float)x + 0.5f) * ((float)ws / (float)W) - 0.5f;
    int y0 = (int)floor(fy), x0 = (int)floor(fx);
    float dy = fy - (float)y0, dx = fx - (float)x0;
    if (y0 < 0) { y0 = 0; dy = 0.0f; }
    if (x0 < 0) { x0 = 0; dx = 0.0f; }
    int y1 = min(y0 + 1, hs - 1), x1 = min(x0 + 1, ws - 1);
    if (y0 >= hs - 1) { y0 = y1 = hs - 1; dy = 0.0f; }
    if (x0 >= ws - 1) { x0 = x1 = ws - 1; dx = 0.0f; }
    float2 z = (float2)(0.0f);
    float2 c00 = (y0 >= my0 && y0 < my1 && x0 >= mx0 && x0 < mx1) ? mab[(size_t)(y0 - my0) * mw + (x0 - mx0)] : z;
    float2 c01 = (y0 >= my0 && y0 < my1 && x1 >= mx0 && x1 < mx1) ? mab[(size_t)(y0 - my0) * mw + (x1 - mx0)] : z;
    float2 c10 = (y1 >= my0 && y1 < my1 && x0 >= mx0 && x0 < mx1) ? mab[(size_t)(y1 - my0) * mw + (x0 - mx0)] : z;
    float2 c11 = (y1 >= my0 && y1 < my1 && x1 >= mx0 && x1 < mx1) ? mab[(size_t)(y1 - my0) * mw + (x1 - mx0)] : z;
    float2 r0 = c00 + (c01 - c00) * dx, r1 = c10 + (c11 - c10) * dx;
    return r0 + (r1 - r0) * dy;
}

__kernel void gfg_up_sobel_decision_local(__global const float2* mab, __global const float* gray,
                                          __global float* val, __global float* sob_best, __global int* idx,
                                          const int H, const int W, const int hs, const int ws,
                                          const int frame_k, const float tie_eps, const int first_valid) {
    __local float tile[18][18];
    int lx = get_local_id(0), ly = get_local_id(1), tid = ly * 16 + lx;
    int gx0 = get_group_id(0) * 16, gy0 = get_group_id(1) * 16;
    for (int i = tid; i < 324; i += 256) {
        int dy = i / 18, dx = i - dy * 18;
        int yy = reflect101_idx(gy0 + dy - 1, H), xx = reflect101_idx(gx0 + dx - 1, W);
        float2 ab = sample_bilinear_roi(mab, hs, ws, 0, hs, 0, ws, ws, H, W, xx, yy);
        tile[dy][dx] = ab.x * gray[(size_t)yy * W + xx] + ab.y;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    int x = gx0 + lx, y = gy0 + ly;
    if (x >= W || y >= H) return;
    float a00 = tile[ly][lx],     a01 = tile[ly][lx + 1],     a02 = tile[ly][lx + 2];
    float a10 = tile[ly + 1][lx], a11 = tile[ly + 1][lx + 1], a12 = tile[ly + 1][lx + 2];
    float a20 = tile[ly + 2][lx], a21 = tile[ly + 2][lx + 1], a22 = tile[ly + 2][lx + 2];
    float gx = ((a02 - a00) + (a22 - a20)) + 2.0f * (a12 - a10);
    float gy = ((a20 + a22) + 2.0f * a21) - ((a00 + a02) + 2.0f * a01);
    float s = fabs(gx) + fabs(gy);
    size_t pos = (size_t)y * W + x;
    if (first_valid || (a11 - val[pos]) > tie_eps || (fabs(a11 - val[pos]) <= tie_eps && s > sob_best[pos])) {
        val[pos] = a11; sob_best[pos] = s; idx[pos] = frame_k;
    }
}

__kernel void gfg_up_sobel_value_strip(__global const float2* mab, __global const float* gray,
                                       __global float* val_out, __global float* sob_out,
                                       const int H, const int W, const int hs, const int ws,
                                       const int iy0, const int sh) {
    __local float tile[18][18];
    int lx = get_local_id(0), ly = get_local_id(1), tid = ly * 16 + lx;
    int gx0 = get_group_id(0) * 16, gy0 = get_group_id(1) * 16;
    for (int i = tid; i < 324; i += 256) {
        int dy = i / 18, dx = i - dy * 18;
        int yy = reflect101_idx(iy0 + gy0 + dy - 1, H), xx = reflect101_idx(gx0 + dx - 1, W);
        float2 ab = sample_bilinear_roi(mab, hs, ws, 0, hs, 0, ws, ws, H, W, xx, yy);
        tile[dy][dx] = ab.x * gray[(size_t)yy * W + xx] + ab.y;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    int x = gx0 + lx, y = iy0 + gy0 + ly;
    if (x >= W || y >= iy0 + sh) return;
    float a00 = tile[ly][lx],     a01 = tile[ly][lx + 1],     a02 = tile[ly][lx + 2];
    float a10 = tile[ly + 1][lx], a11 = tile[ly + 1][lx + 1], a12 = tile[ly + 1][lx + 2];
    float a20 = tile[ly + 2][lx], a21 = tile[ly + 2][lx + 1], a22 = tile[ly + 2][lx + 2];
    float gx = ((a02 - a00) + (a22 - a20)) + 2.0f * (a12 - a10);
    float gy = ((a20 + a22) + 2.0f * a21) - ((a00 + a02) + 2.0f * a01);
    float s = fabs(gx) + fabs(gy);
    size_t pos = (size_t)(y - iy0) * W + x;
    val_out[pos] = a11;
    sob_out[pos] = s;
}

DEFINE_ACTIVE_BBOXES(gfg_active_bboxes)

#define DEFINE_UP_ACCUM_ROI(NAME, SRC_T, CONV_FN) \
__kernel void NAME(__global const float2* mab, __global const SRC_T* src, __global float4* acc, \
                   const int H, const int W, const int C, const int ch, const int bgr_rev, \
                   const int hs, const int ws, const int my0, const int my1, const int mx0, \
                   const int mx1, const int mw, const int oy0, const int ox0, const int oh, const int ow) { \
    int rx = get_global_id(0), ry = get_global_id(1); \
    if (rx >= ow || ry >= oh) return; \
    int x = ox0 + rx, y = oy0 + ry; \
    float2 ab = sample_bilinear_roi(mab, hs, ws, my0, my1, mx0, mx1, mw, H, W, x, y); \
    if (ab.x == 0.0f && ab.y == 0.0f) return; \
    size_t pos = (size_t)y * W + x; \
    float c0, c1, c2; \
    CL_LOAD_RGB_F32(src, pos, C, bgr_rev, CONV_FN, c0, c1, c2); \
    float g = (C == 1 || ch == 0) ? c0 : ((ch == 1) ? c1 : c2); \
    float w = ab.x * g + ab.y; \
    float4 prev = acc[pos]; \
    acc[pos] = (float4)(prev.x + c0 * w, prev.y + c1 * w, prev.z + c2 * w, prev.w + w); \
}

__kernel void gfg_count_zero(__global const float4* acc, __global uint* zero_cnt, const int n) {
    int i = get_global_id(0);
    if (i < n && acc[i].w <= 1e-6f) atomic_inc(zero_cnt);
}

#define DEFINE_FILL_ZERO(NAME, SRC_T, CONV_FN) \
__kernel void NAME(__global const SRC_T* src, __global const int* idx, __global float4* acc, \
                   const int n, const int C, const int bgr_rev, const int frame_k) { \
    int i = get_global_id(0); \
    if (i >= n || acc[i].w > 1e-6f || idx[i] != frame_k) return; \
    float c0, c1, c2; \
    CL_LOAD_RGB_F32(src, i, C, bgr_rev, CONV_FN, c0, c1, c2); \
    acc[i] = (float4)(c0, c1, c2, 1.0f); \
}

#define DEFINE_GFG_TYPED(SFX, SRC_T, CONV_FN) \
    DEFINE_CHAN_SUM(gfg_chan_sum_##SFX, SRC_T, CONV_FN) \
    DEFINE_EXTRACT(gfg_extract_##SFX, SRC_T, CONV_FN) \
    DEFINE_EXTRACT_IA_LOCAL(gfg_extract_ia_local_##SFX, SRC_T, CONV_FN) \
    DEFINE_AREA4_MASK_ROI(gfg_area4_mask_roi_##SFX, SRC_T, CONV_FN) \
    DEFINE_AREA_MASK_ROI(gfg_area_mask_roi_##SFX, SRC_T, CONV_FN) \
    DEFINE_UP_ACCUM_ROI(gfg_up_accum_roi_##SFX, SRC_T, CONV_FN) \
    DEFINE_FILL_ZERO(gfg_fill_zero_##SFX, SRC_T, CONV_FN)

DEFINE_GFG_TYPED(u8, uchar, CL_CONV_U8_01)
DEFINE_GFG_TYPED(u16, ushort, CL_CONV_U16_01)
DEFINE_GFG_TYPED(f32, float, CL_CONV_F32_01)

#define DEFINE_GFG_NORMALIZE(NAME, DST_T) \
__kernel void NAME(__global const float4* acc, __global DST_T* out, const int start, const int count) { \
    int i = get_global_id(0); \
    if (i >= count) return; \
    float4 v = acc[start + i]; \
    float3 rgb = clamp(((v.w > 1e-6f) ? (v.xyz / v.w) : v.xyz) * 255.0f, 0.0f, 255.0f); \
    size_t o = (size_t)i * 3; \
    out[o] = (DST_T)rgb.x; out[o + 1] = (DST_T)rgb.y; out[o + 2] = (DST_T)rgb.z; \
}

DEFINE_GFG_NORMALIZE(gfg_normalize_u8, uchar)
DEFINE_GFG_NORMALIZE(gfg_normalize_f32, float)
'''

_KERNEL_NAMES = (
    'gfg_chan_sum_u8', 'gfg_chan_sum_u16', 'gfg_chan_sum_f32',
    'gfg_extract_u8', 'gfg_extract_u16', 'gfg_extract_f32', 'gfg_scharr_sum',
    'gfg_extract_ia_local_u8', 'gfg_extract_ia_local_u16', 'gfg_extract_ia_local_f32',
    'box1_h_scan', 'box1_v_ia_combine', 'gfg_area4_down_pair', 'gfg_area_down_pair',
    'gfg_area4_mask_roi_u8', 'gfg_area4_mask_roi_u16', 'gfg_area4_mask_roi_f32',
    'gfg_area_mask_roi_u8', 'gfg_area_mask_roi_u16', 'gfg_area_mask_roi_f32',
    'gfg_fgf_sub_ab_roi', 'gfg_fgf_sub_mean_ab_roi', 'gfg_up_sobel_decision_local',
    'gfg_scharr_sum_strip', 'gfg_up_sobel_value_strip', 'gfg_active_bboxes',
    'gfg_up_accum_roi_u8', 'gfg_up_accum_roi_u16', 'gfg_up_accum_roi_f32', 'gfg_count_zero',
    'gfg_fill_zero_u8', 'gfg_fill_zero_u16', 'gfg_fill_zero_f32',
    'gfg_normalize_u8', 'gfg_normalize_f32',
)

_PROGRAM_CACHE = None
_CACHE = ModuleProgramCache(globals(), _KERNEL_NAMES, _GFG_K)
_get_or_build_program = _CACHE.get_or_build
_invalidate_program_cache = _CACHE.invalidate


def _gf_prepare_run_split(gpu, frames, height, width, img_resize, label, should_cancel,
                          progress_callback, need_fn, largest_fn, *, device_raw=None):
    """``_gf_prepare_run`` variant that reports workspace overflow instead of raising.

    ``device_raw`` carries ``(src_bytes, source_peak)`` when GPU-resident raw
    ingest passthrough sizes the source ring from raw source bytes instead of
    host-staged uploads.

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
    if device_raw is not None:
        src_bytes, source_peak = device_raw
        staging = max(source_peak, out_bytes + readback_bytes) + _WORKSPACE_RESERVE_BYTES
        if staging > host_budget:
            raise GpuError(f'{label} staging exceeds the host memory budget '
                           f'({staging >> 20} MiB needed, {host_budget >> 20} MiB available)')
    need = need_fn(n, src_bytes, readback_bytes)
    seed = (shape, n, count, total_steps, out_dtype, is_u8_out, out_itemsize, readback_bytes,
            src_bytes, snapshot, host_budget, staging, source_peak)
    if _STRIP_LIMIT_OVERRIDE is not None:
        return None, seed
    unified = bool(getattr(gpu.device, 'host_unified_memory', False))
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
            readback_bytes, src_bytes, source_peak, prefetch_slots, ping_pong), None


def _macro_strip_limit(gpu, snapshot, host_budget, staging, label):
    """VRAM budget the macro-strip planner targets (``_STRIP_LIMIT_OVERRIDE`` for tests)."""
    if _STRIP_LIMIT_OVERRIDE is not None:
        return int(_STRIP_LIMIT_OVERRIDE)
    return _admit_workspace(gpu.device, snapshot, host_budget, staging, 1, 1, label)[0]


def _plan_macro_strip_h(height, width, halo, limit, max_alloc, src_row_bytes=None):
    """Largest 16-aligned strip height (<= height) whose padded strip fits ``limit``.

    The Pass 2 working set is bounded by 28 bytes plus ``src_row_bytes`` per
    padded-strip pixel-row (source and index strips, the sub-resolution
    sub4/ab/mab windows and the float4 accumulator), so the planner sizes the
    strip from that per-row budget. Returns ``None`` when no usable strip
    (at least ``_STRIP_MIN_H`` rows) fits.
    """
    src_rb = 4 * width if src_row_bytes is None else max(4 * width, int(src_row_bytes))
    per_row = 28 * width + src_rb
    rows = (limit - _WORKSPACE_RESERVE_BYTES) // per_row
    rows = min(rows, max_alloc // max(16 * width, src_rb))
    if rows < _STRIP_ALIGN:
        return None
    if height < _STRIP_MIN_H:
        return height if rows >= height else None
    strip_h = min(height, rows - 2 * halo)
    if strip_h < _STRIP_MIN_H:
        return None
    return (strip_h // _STRIP_ALIGN) * _STRIP_ALIGN


class GpuGfg(GpuBase):
    """Device-resident OpenCL GFG-FGF fusion with fused local kernels & ROI Pass 3."""

    _invalidate_cache = staticmethod(_invalidate_program_cache)

    def __init__(self):
        self._init_device(_CACHE, 'OpenCL GPU GFG-FGF', min_wg=256, min_local=8192)

    def fuse(self, frames, img_resize, kernel_size, min_frame_focus,
             should_cancel=None, progress_callback=None, device_ingest=None):
        extra = (device_ingest,) if device_ingest is not None else ()
        return self._execute_locked(
            should_cancel,
            lambda wrap_cb: self._fuse_locked(frames, img_resize, kernel_size, min_frame_focus,
                                              should_cancel, wrap_cb(progress_callback), *extra),
            'OpenCL GPU GFG-FGF',
        )

    def _active_bboxes_from_host(self, idx_host, count, height, width, should_cancel):
        """Merge the active-bbox kernel over row bands of a host index map.

        Runs the same kernel the full-frame pipeline uses on each uploaded band
        and merges the per-band results, so wins and bounding boxes match the
        full-frame kernel without materializing the index map on the device.
        """
        band_h = min(height, _READBACK_ROWS * 4)
        bufs = tuple(_rw_buf(self, count * 4) for _ in range(5))
        idx_buf = _rw_buf(self, band_h * width * 4)
        host = tuple(np.empty(count, np.uint32) for _ in range(5))
        active = np.zeros(count, bool)
        ymin = np.full(count, height, np.int32)
        ymax = np.full(count, -1, np.int32)
        xmin = np.full(count, width, np.int32)
        xmax = np.full(count, -1, np.int32)
        try:
            for by0 in range(0, height, band_h):
                by1 = min(height, by0 + band_h)
                _check_cancel(should_cancel)
                for buf, fill in zip(bufs, (0, by1 - by0, 0, width, 0)):
                    self.cl.enqueue_fill_buffer(self.q, buf, np.uint32(fill), 0, count * 4)
                self.cl.enqueue_copy(self.q, idx_buf, async_upload_view(idx_host[by0:by1]), is_blocking=False)
                self._run(self.k['gfg_active_bboxes'], (width, by1 - by0), idx_buf, *bufs,
                          np.int32(by1 - by0), np.int32(width), pad=True)
                for buf, out in zip(bufs, host):
                    self.cl.enqueue_copy(self.q, out, buf, is_blocking=True)
                present = host[0] > 0
                np.logical_or(active, present, out=active)
                np.minimum(ymin, (by0 + host[1]).astype(np.int32), out=ymin, where=present)
                np.maximum(ymax, (by0 + host[2]).astype(np.int32), out=ymax, where=present)
                np.minimum(xmin, host[3].astype(np.int32), out=xmin, where=present)
                np.maximum(xmax, host[4].astype(np.int32), out=xmax, where=present)
        finally:
            _release_buffers(*bufs, idx_buf)
        return active, ymin, ymax, xmin, xmax

    def _fuse_macro_strip(self, frames, height, width, img_resize, rad_mean, min_frame_focus,
                          seed, should_cancel, progress_callback):
        """Frame-outer horizontal macro-strip fusion for constrained device memory.

        Every input frame is decoded and uploaded at most twice (once per pass);
        each pass streams padded row strips through small GPU buffers while the
        per-pixel state (focus decision, index map, float4 accumulator) lives in
        disk-backed host frames. Interior rows of every strip run the full-frame
        kernels at coordinates shifted by the 4-aligned pad origin, with halos
        wide enough that no strip-edge reflection can reach them, so results
        match the full-frame pipeline within float rounding.
        """
        if height % _GF_SUB or width % _GF_SUB:
            raise GpuError('GFG-FGF GPU macro-strip requires 4-divisible dimensions')
        (shape, n, count, total_steps, out_dtype, is_u8_out, out_itemsize,
         readback_bytes, src_bytes, snapshot, host_budget, staging, source_peak) = seed
        src_row_bytes = max(4 * width, (src_bytes + height - 1) // height)
        halo = ((max(24, rad_mean + 16) + 3) // 4) * 4
        limit = _macro_strip_limit(self, snapshot, host_budget, staging, 'GFG-FGF GPU')
        strip_h = _plan_macro_strip_h(height, width, halo, limit, int(self.device.max_mem_alloc_size),
                                      src_row_bytes=src_row_bytes)
        if strip_h is None:
            raise GpuError('GFG-FGF GPU workspace exceeds the device budget')
        ph = min(height, strip_h + 2 * halo)
        hs_s, ws = ph // _GF_SUB, width // _GF_SUB
        h_sub, w_sub = height // _GF_SUB, width // _GF_SUB
        r_sub = max(1, _GF_RADIUS // _GF_SUB)
        strips = [(s, min(height, s + strip_h)) for s in range(0, height, strip_h)]
        resize = (img_resize is not None
                  and (int(frames[0].shape[1]), int(frames[0].shape[0])) != img_resize)
        prepare_upload = lambda _i, src, c: _prepare_gf_upload(
            src, height, width, img_resize, resize, 'GFG-FGF', c,
        )

        def emit_progress(base, upto):
            if progress_callback is not None:
                for step in range(base, upto):
                    progress_callback(step + 1, total_steps)

        strip_need = (28 * width + src_row_bytes) * ph + _WORKSPACE_RESERVE_BYTES
        _, prefetch_slots, _ = _compute_ping_pong(
            self.device, count, strip_need, src_row_bytes * ph, limit, host_budget, staging, source_peak,
        )
        in_flight = False
        src_bufs = ()
        src_full_buf = src_buf = idx_buf = gray_buf = ia_buf = t1_buf = None
        sub4_buf = ab_buf = mab_buf = val_buf = sob_buf = wg_buf = acc_buf = None
        val_host = sob_host = idx_host = acc_host = None
        iters = []
        try:
            src_bufs, _ = _alloc_upload_ring(self, src_row_bytes * ph, False)
            src_buf = src_bufs[0]
            gray_buf = _rw_buf(self, 4 * ph * width)
            ia_buf = _rw_buf(self, 4 * ph * width)
            t1_buf = _rw_buf(self, 4 * ph * width) if rad_mean > _LOCAL_IA_MAX_RAD else None
            sub4_buf = _rw_buf(self, 16 * hs_s * ws)
            ab_buf = _rw_buf(self, 8 * hs_s * ws)
            mab_buf = _rw_buf(self, 8 * hs_s * ws)
            val_buf = _rw_buf(self, 4 * strip_h * width)
            sob_buf = _rw_buf(self, 4 * strip_h * width)
            wg_buf = self.cl.Buffer(self.ctx, self.mf.WRITE_ONLY, 4096)
            idx_buf = _rw_buf(self, 4 * ph * width)
            acc_buf = _rw_buf(self, 16 * ph * width)
            a11_host = np.empty((_READBACK_ROWS, width), np.float32)
            sob_row = np.empty((_READBACK_ROWS, width), np.float32)
            rb = np.empty((_READBACK_ROWS, width, 4), np.float32)
            acc_band = np.empty((_READBACK_ROWS, width, 4), np.float32)

            # Channel selection: one full-frame upload of frame 0, exactly as the full-frame pass.
            red_groups = max(1, min(256, _cdiv(n, 256)))
            host0, ch0, kind0, rev0 = prepare_upload(0, frames[0], should_cancel)
            # A device-ingest seed sizes src_bytes from raw bytes; the host-staged
            # frame 0 upload may still be larger.
            src_full_buf = self.cl.Buffer(self.ctx, self.mf.READ_ONLY, max(src_bytes, int(host0.nbytes)))
            in_flight = True
            self.cl.enqueue_copy(self.q, src_full_buf, async_upload_view(host0), is_blocking=False)
            self._run(self.k[f'gfg_chan_sum_{kind0}'], red_groups * 256,
                      src_full_buf, wg_buf, np.int32(n), np.int32(ch0), np.int32(rev0), lsize=256)
            wg4_host = np.empty((red_groups, 4), dtype=np.float32)
            self.cl.enqueue_copy(self.q, wg4_host, wg_buf, is_blocking=True)
            in_flight = False
            channel_idx = int(np.argmax(wg4_host[:, :3].sum(axis=0, dtype=np.float64)))
            _release_buffers(src_full_buf)
            src_full_buf = None
            del host0, wg4_host

            scale = float(min_frame_focus)
            focus_vals, max_focus = None, 1.0
            if scale > 0.0:
                sc_groups = max(1, min(256, _cdiv(max(1, (height - 2) * (width - 2)), 256)))
                sc_host = np.empty(sc_groups, dtype=np.float32)
                focus_vals = np.zeros(count, dtype=np.float32)
                focus_iter = _frame_prefetch._iter_prefetched(
                    frames, prepare_upload, enabled=False, should_cancel=should_cancel, max_in_flight=1)
                iters.append(focus_iter)
                for index, (host_src, cur_ch, cur_kind, cur_rev) in focus_iter:
                    _check_cancel(should_cancel)
                    total = 0.0
                    for y0, y1 in strips:
                        py0, py1 = max(0, y0 - halo), min(height, y1 + halo)
                        strip_ph = py1 - py0
                        in_flight = True
                        self.cl.enqueue_copy(self.q, src_buf, async_upload_view(host_src[py0:py1]),
                                             is_blocking=False)
                        self._run(self.k[f'gfg_extract_{cur_kind}'], strip_ph * width, src_buf, gray_buf,
                                  np.int32(strip_ph * width), np.int32(cur_ch), np.int32(channel_idx),
                                  np.int32(cur_rev), pad=True)
                        self._run(self.k['gfg_scharr_sum_strip'], sc_groups * 256, gray_buf, wg_buf,
                                  np.int32(strip_ph), np.int32(width),
                                  np.int32(max(1, y0) - py0), np.int32(min(height - 1, y1) - py0), lsize=256)
                        self.cl.enqueue_copy(self.q, sc_host[:sc_groups], wg_buf, is_blocking=True)
                        in_flight = False
                        total += float(sc_host[:sc_groups].sum(dtype=np.float64))
                    focus_vals[index] = total / ((height - 2) * (width - 2))
                max_focus = float(np.max(focus_vals)) or 1.0

            # Pass 1: streamed focus decision; val/sob/idx live in host frames.
            valid_indices = [idx for idx in range(count)
                             if not (scale > 0.0 and focus_vals[idx] < scale * max_focus)]
            val_host = create_frame((height, width), np.float32)
            sob_host = create_frame((height, width), np.float32)
            idx_host = create_frame((height, width), np.int32)
            first_valid = True
            prefetch = _frame_prefetch._iter_prefetched(
                [frames[idx] for idx in valid_indices], prepare_upload, enabled=prefetch_slots > 0,
                should_cancel=should_cancel, max_in_flight=max(1, prefetch_slots),
            )
            iters.append(prefetch)
            next_progress = 0
            for pos, (host_src, cur_ch, cur_kind, cur_rev) in prefetch:
                index = valid_indices[pos]
                emit_progress(next_progress, index)
                for y0, y1 in strips:
                    py0, py1 = max(0, y0 - halo), min(height, y1 + halo)
                    strip_ph = py1 - py0
                    strip_hs = strip_ph // _GF_SUB
                    iy0, sh = y0 - py0, y1 - y0
                    in_flight = True
                    self.cl.enqueue_copy(self.q, src_buf, async_upload_view(host_src[py0:py1]),
                                         is_blocking=False)
                    if rad_mean <= _LOCAL_IA_MAX_RAD:
                        self._run(self.k[f'gfg_extract_ia_local_{cur_kind}'],
                                  (_round_up(width, 16), _round_up(strip_ph, 16)), src_buf, gray_buf, ia_buf,
                                  np.int32(strip_ph), np.int32(width), np.int32(cur_ch), np.int32(channel_idx),
                                  np.int32(cur_rev), np.int32(rad_mean), np.float32(_GFG_THRESHOLD),
                                  lsize=(16, 16))
                    else:
                        self._run(self.k[f'gfg_extract_{cur_kind}'], strip_ph * width, src_buf, gray_buf,
                                  np.int32(strip_ph * width), np.int32(cur_ch), np.int32(channel_idx),
                                  np.int32(cur_rev), pad=True)
                        self._run(self.k['box1_h_scan'], (_round_up(width, 128), strip_ph), gray_buf, t1_buf,
                                  np.int32(strip_ph), np.int32(width), np.int32(rad_mean), lsize=(128, 1))
                        self._run(self.k['box1_v_ia_combine'], (width, _cdiv(strip_ph, _CHUNK)), gray_buf,
                                  t1_buf, ia_buf, np.int32(strip_ph), np.int32(width),
                                  np.int32(rad_mean), np.float32(_GFG_THRESHOLD), pad=True)
                    self._run(self.k['gfg_area4_down_pair'], (ws, strip_hs), gray_buf, ia_buf, sub4_buf,
                              np.int32(strip_ph), np.int32(width), np.int32(strip_hs), np.int32(ws), pad=True)
                    self._run(self.k['gfg_fgf_sub_ab_roi'], (ws, strip_hs), sub4_buf, ab_buf,
                              np.int32(strip_hs), np.int32(ws), np.int32(0), np.int32(0), np.int32(ws),
                              np.int32(0), np.int32(0), np.int32(strip_hs), np.int32(ws),
                              np.int32(r_sub), np.float32(_GF_EPS), pad=True)
                    self._run(self.k['gfg_fgf_sub_mean_ab_roi'], (ws, strip_hs), ab_buf, mab_buf,
                              np.int32(strip_hs), np.int32(ws), np.int32(0), np.int32(strip_hs),
                              np.int32(0), np.int32(ws), np.int32(ws),
                              np.int32(0), np.int32(0), np.int32(strip_hs), np.int32(ws), np.int32(r_sub), pad=True)
                    self._run(self.k['gfg_up_sobel_value_strip'], (_round_up(width, 16), _round_up(sh, 16)),
                              mab_buf, gray_buf, val_buf, sob_buf, np.int32(strip_ph), np.int32(width),
                              np.int32(strip_hs), np.int32(ws), np.int32(iy0), np.int32(sh), lsize=(16, 16))
                    in_flight = False
                    for rc in range(0, sh, _READBACK_ROWS):
                        rc1 = min(sh, rc + _READBACK_ROWS)
                        rows = rc1 - rc
                        self.cl.enqueue_copy(self.q, a11_host[:rows].reshape(-1), val_buf,
                                             src_offset=rc * width * 4, is_blocking=True)
                        self.cl.enqueue_copy(self.q, sob_row[:rows].reshape(-1), sob_buf,
                                             src_offset=rc * width * 4, is_blocking=True)
                        block = slice(y0 + rc, y0 + rc1)
                        if first_valid:
                            val_host[block] = a11_host[:rows]
                            sob_host[block] = sob_row[:rows]
                            idx_host[block] = index
                        else:
                            diff = a11_host[:rows] - val_host[block]
                            win = ((diff > _TIE_EPS)
                                   | ((np.abs(diff) <= _TIE_EPS) & (sob_row[:rows] > sob_host[block])))
                            np.copyto(val_host[block], a11_host[:rows], where=win)
                            np.copyto(sob_host[block], sob_row[:rows], where=win)
                            np.copyto(idx_host[block], index, where=win)
                first_valid = False
                emit_progress(index, index + 1)
                next_progress = index + 1
            emit_progress(next_progress, count)
            if first_valid:
                idx_host[...] = 0

            # Pass 2: per active frame, only the strips overlapping its output band.
            active, ymin, ymax, xmin, xmax = self._active_bboxes_from_host(
                idx_host, count, height, width, should_cancel)
            del val_host, sob_host
            acc_host = create_frame((height, width, 4), np.float32)
            acc_host[...] = 0
            active_indices = [idx for idx in range(count) if active[idx]]
            act_slots = min(prefetch_slots, max(0, len(active_indices) - 1)) if active_indices else 0
            prefetch = _frame_prefetch._iter_prefetched(
                [frames[idx] for idx in active_indices], prepare_upload, enabled=act_slots > 0,
                should_cancel=should_cancel, max_in_flight=max(1, act_slots),
            )
            iters.append(prefetch)
            next_progress = 0
            for pos, (host_src, cur_ch, cur_kind, cur_rev) in prefetch:
                index = active_indices[pos]
                emit_progress(count + next_progress, count + index)
                y0_k, y1_k = int(ymin[index]), int(ymax[index])
                x0_k, x1_k = int(xmin[index]), int(xmax[index])
                win_sy0 = max(0, (y0_k * h_sub) // height)
                win_sy1 = min(h_sub, ((y1_k + 1) * h_sub + height - 1) // height)
                win_sx0 = max(0, (x0_k * w_sub) // width)
                win_sx1 = min(w_sub, ((x1_k + 1) * w_sub + width - 1) // width)
                say0, say1, smy0, smy1 = _gf_active_bounds(win_sy0, max(win_sy0, win_sy1 - 1), r_sub, h_sub)
                sax0, sax1, smx0, smx1 = _gf_active_bounds(win_sx0, max(win_sx0, win_sx1 - 1), r_sub, w_sub)
                out_y0 = max(0, int(math.floor((smy0 - 0.5) * height / h_sub)) - 1)
                out_y1 = min(height, int(math.ceil((smy1 + 0.5) * height / h_sub)) + 1)
                frame_strips = strips[max(0, out_y0 // strip_h):min(len(strips), (out_y1 - 1) // strip_h + 1)]
                for y0, y1 in frame_strips:
                    pad_y0 = max(0, y0 - halo)
                    strip_ph = min(height, y1 + halo) - pad_y0
                    iy0, iy1 = y0 - pad_y0, y1 - pad_y0
                    strip_hs = strip_ph // _GF_SUB
                    q_lo, q_hi = iy0 // _GF_SUB, iy1 // _GF_SUB
                    m_lo, m_hi = max(0, q_lo - 1), min(strip_hs, q_hi + 1)
                    a_lo, a_hi = max(0, q_lo - 2), min(strip_hs, q_hi + 2)
                    s4_lo, s4_hi = max(0, q_lo - 3), min(strip_hs, q_hi + 3)
                    in_flight = True
                    self.cl.enqueue_copy(self.q, src_buf, async_upload_view(host_src[pad_y0:pad_y0 + strip_ph]),
                                         is_blocking=False)
                    self.cl.enqueue_copy(self.q, idx_buf, async_upload_view(idx_host[pad_y0:pad_y0 + strip_ph]),
                                         is_blocking=False)
                    self._run(self.k[f'gfg_area4_mask_roi_{cur_kind}'], (ws, s4_hi - s4_lo),
                              src_buf, idx_buf, sub4_buf, np.int32(strip_ph), np.int32(width),
                              np.int32(cur_ch), np.int32(channel_idx), np.int32(cur_rev),
                              np.int32(s4_lo), np.int32(0), np.int32(s4_hi - s4_lo), np.int32(ws),
                              np.int32(index), pad=True)
                    self._run(self.k['gfg_fgf_sub_ab_roi'], (ws, a_hi - a_lo), sub4_buf, ab_buf,
                              np.int32(strip_hs), np.int32(ws), np.int32(s4_lo), np.int32(0), np.int32(ws),
                              np.int32(a_lo), np.int32(0), np.int32(a_hi - a_lo), np.int32(ws),
                              np.int32(r_sub), np.float32(_GF_EPS), pad=True)
                    self._run(self.k['gfg_fgf_sub_mean_ab_roi'], (ws, m_hi - m_lo), ab_buf, mab_buf,
                              np.int32(strip_hs), np.int32(ws), np.int32(a_lo), np.int32(a_hi),
                              np.int32(0), np.int32(ws), np.int32(ws),
                              np.int32(m_lo), np.int32(0), np.int32(m_hi - m_lo), np.int32(ws), np.int32(r_sub), pad=True)
                    self.cl.enqueue_fill_buffer(self.q, acc_buf, np.float32(0.0), iy0 * width * 16,
                                                (iy1 - iy0) * width * 16)
                    self._run(self.k[f'gfg_up_accum_roi_{cur_kind}'], (width, iy1 - iy0),
                              mab_buf, src_buf, acc_buf, np.int32(strip_ph), np.int32(width),
                              np.int32(cur_ch), np.int32(channel_idx), np.int32(cur_rev),
                              np.int32(strip_hs), np.int32(ws), np.int32(m_lo), np.int32(m_hi),
                              np.int32(0), np.int32(ws), np.int32(ws),
                              np.int32(iy0), np.int32(0), np.int32(iy1 - iy0), np.int32(width), pad=True)
                    in_flight = False
                    for g in range(y0, y1, _READBACK_ROWS):
                        g1 = min(y1, g + _READBACK_ROWS)
                        self.cl.enqueue_copy(self.q, rb[:g1 - g].reshape(-1), acc_buf,
                                             src_offset=(g - pad_y0) * width * 16, is_blocking=True)
                        acc_host[g:g1] += rb[:g1 - g]
                emit_progress(count + index, count + index + 1)
                next_progress = index + 1
            emit_progress(count + next_progress, count * 2)
            _release_buffers(src_buf, idx_buf, gray_buf, ia_buf, t1_buf, val_buf, sob_buf, wg_buf, acc_buf)
            src_buf = idx_buf = gray_buf = ia_buf = t1_buf = val_buf = sob_buf = wg_buf = acc_buf = None

            # Zero-weight fallback and normalization in 128-row host bands.
            zero_bands = []
            for row in range(0, height, _READBACK_ROWS):
                _check_cancel(should_cancel)
                end = min(height, row + _READBACK_ROWS)
                den = np.asarray(acc_host[row:end, :, 3])
                zm = den <= 1e-6
                if zm.any():
                    zero_bands.append((row, end, np.unique(np.asarray(idx_host[row:end][zm]))))
            if zero_bands:
                src_z = self.cl.Buffer(self.ctx, self.mf.READ_ONLY, src_row_bytes * _READBACK_ROWS)
                idx_z = _rw_buf(self, 4 * _READBACK_ROWS * width)
                acc_z = _rw_buf(self, 16 * _READBACK_ROWS * width)
                try:
                    for row, end, winners in zero_bands:
                        for k in winners:
                            _check_cancel(should_cancel)
                            host_src, cur_ch, cur_kind, cur_rev = prepare_upload(int(k), frames[int(k)],
                                                                                 should_cancel)
                            in_flight = True
                            self.cl.enqueue_copy(self.q, src_z, async_upload_view(host_src[row:end]),
                                                 is_blocking=True)
                            self.cl.enqueue_copy(self.q, idx_z, async_upload_view(idx_host[row:end]),
                                                 is_blocking=True)
                            acc_band[:end - row] = acc_host[row:end]
                            self.cl.enqueue_copy(self.q, acc_z, acc_band[:end - row], is_blocking=True)
                            self._run(self.k[f'gfg_fill_zero_{cur_kind}'], (end - row) * width, src_z, idx_z,
                                      acc_z, np.int32((end - row) * width), np.int32(cur_ch),
                                      np.int32(cur_rev), np.int32(int(k)), pad=True)
                            self.cl.enqueue_copy(self.q, acc_band[:end - row].reshape(-1), acc_z,
                                                 is_blocking=True)
                            in_flight = False
                            acc_host[row:end] = acc_band[:end - row]
                            del host_src
                finally:
                    _release_buffers(src_z, idx_z, acc_z)
            out = create_frame((height, width, 3), out_dtype)
            for row in range(0, height, _READBACK_ROWS):
                _check_cancel(should_cancel)
                end = min(height, row + _READBACK_ROWS)
                v = acc_host[row:end]
                den = v[:, :, 3]
                rgb = v[:, :, :3].astype(np.float32, copy=True)
                np.divide(v[:, :, :3], den[:, :, None], out=rgb, where=(den > 1e-6)[:, :, None])
                rgb *= np.float32(255.0)
                np.clip(rgb, 0, 255, out=rgb)
                out[row:end] = rgb.astype(out_dtype)
            del idx_host, acc_host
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
            _release_buffers(src_bufs, src_full_buf, src_buf, idx_buf, gray_buf, ia_buf, t1_buf,
                             sub4_buf, ab_buf, mab_buf, val_buf, sob_buf, wg_buf, acc_buf)

    def _fuse_locked(self, frames, img_resize, kernel_size, min_frame_focus,
                     should_cancel, progress_callback, device_ingest=None):
        if not frames:
            raise ValueError('Input stack is empty')
        mean_ksize = int(kernel_size)
        if mean_ksize < 1 or (mean_ksize > 1 and mean_ksize % 2 == 0):
            raise GpuError('GFG-FGF GPU requires kernel_size == 1 or positive odd integer')
        rad_mean = mean_ksize // 2
        if rad_mean > 64:
            raise GpuError('GFG-FGF GPU requires kernel_size <= 129')

        first_shape = frames[0].shape
        height, width = ((int(img_resize[1]), int(img_resize[0])) if img_resize is not None
                         else (int(first_shape[0]), int(first_shape[1])))
        h_sub, w_sub = height // _GF_SUB, width // _GF_SUB
        if h_sub < 1 or w_sub < 1:
            raise GpuError('GFG-FGF GPU requires images at least 4x4')
        n_sub = h_sub * w_sub
        n_mult = 24 if rad_mean > _LOCAL_IA_MAX_RAD else 20
        device_path = ingest_passthrough_active(device_ingest, frames, img_resize, height, width)
        work_bytes = code_bytes = 0
        device_raw = None
        if device_path:
            all_u8 = all(getattr(f, 'dtype', None) == np.uint8 for f in frames)
            device_ch = max(1 if f.ndim == 2 else int(f.shape[2]) for f in frames)
            work_bytes, code_bytes, _ = ingest_workspace_bytes(height, width, device_ch, is_u8=all_u8)
            device_raw = ingest_raw_upload_bytes(frames)
        run, seed = _gf_prepare_run_split(
            self, frames, height, width, img_resize, 'GFG-FGF GPU', should_cancel, progress_callback,
            lambda n_px, sb, rb: n_mult * n_px + 32 * n_sub + max(sb, rb) + 5 * len(frames) * 4
            + _WORKSPACE_RESERVE_BYTES + work_bytes + code_bytes,
            lambda n_px, sb, rb: max(16 * n_px, sb, rb, work_bytes + code_bytes),
            device_raw=device_raw,
        )
        if run is None:
            if getattr(device_ingest, 'is_streaming', False):
                raise GpuError('GFG-FGF streaming device ingest requires full-frame GPU workspace')
            return self._fuse_macro_strip(frames, height, width, img_resize, rad_mean, min_frame_focus,
                                          seed, should_cancel, progress_callback)
        (shape, n, count, total_steps, out_dtype, is_u8_out, out_itemsize,
         readback_bytes, src_bytes, source_peak, prefetch_slots, ping_pong) = run

        resize = (img_resize is not None and (int(first_shape[1]), int(first_shape[0])) != img_resize)
        exact_div4 = (height % _GF_SUB == 0) and (width % _GF_SUB == 0)
        if device_path:
            prepare_upload = lambda _i, src, c: prepare_raw_ingest_upload(
                src, height, width, 'GFG-FGF', c,
            )
        else:
            prepare_upload = lambda _i, src, c: _prepare_gf_upload(
                src, height, width, img_resize, resize, 'GFG-FGF', c,
            )

        def emit_progress(base, upto):
            if progress_callback is not None:
                for step in range(base, upto):
                    progress_callback(step + 1, total_steps)

        src_bufs = ()
        gray_buf = ia_buf = t1_buf = val_buf = sob_buf = idx_buf = None
        sub4_buf = ab_buf = mab_buf = wg4_buf = sc_buf = None
        wins_buf = ymin_buf = ymax_buf = xmin_buf = xmax_buf = acc_buf = zcnt_buf = None
        work_buf = code_buf = None
        uploader = prepared_iter = None
        in_flight = False
        cancel_fn = lambda: _check_cancel(should_cancel)

        try:
            src_bufs, uploader = _alloc_upload_ring(self, src_bytes, ping_pong)
            if device_path:
                work_buf = _rw_buf(self, work_bytes)
                code_buf = _rw_buf(self, code_bytes)
            gray_buf, ia_buf, val_buf, sob_buf, idx_buf = (_rw_buf(self, 4 * n) for _ in range(5))
            t1_buf = _rw_buf(self, 4 * n) if rad_mean > _LOCAL_IA_MAX_RAD else None
            sub4_buf, ab_buf, mab_buf = _rw_buf(self, 16 * n_sub), _rw_buf(self, 8 * n_sub), _rw_buf(self, 8 * n_sub)

            red_groups = max(1, min(256, _cdiv(n, 256)))
            wg4_buf = self.cl.Buffer(self.ctx, self.mf.WRITE_ONLY, red_groups * 16)
            host0, ch0, kind0, rev0 = prepare_upload(0, frames[0], should_cancel)
            in_flight = True
            self.cl.enqueue_copy(self.q, src_bufs[0], async_upload_view(host0), is_blocking=False)
            self._run(self.k[f'gfg_chan_sum_{kind0}'], red_groups * 256,
                      src_bufs[0], wg4_buf, np.int32(n), np.int32(ch0), np.int32(rev0), lsize=256)
            wg4_host = np.empty((red_groups, 4), dtype=np.float32)
            self.cl.enqueue_copy(self.q, wg4_host, wg4_buf, is_blocking=True)
            in_flight = False
            channel_idx = int(np.argmax(wg4_host[:, :3].sum(axis=0, dtype=np.float64)))
            _release_buffers(wg4_buf)
            wg4_buf = None
            del wg4_host

            scale = float(min_frame_focus)
            focus_vals, max_focus = None, 1.0
            if scale > 0.0:
                sc_groups = max(1, min(256, _cdiv(max(1, (height - 2) * (width - 2)), 256)))
                sc_buf = self.cl.Buffer(self.ctx, self.mf.WRITE_ONLY, sc_groups * 4)
                sc_host = np.empty(sc_groups, dtype=np.float32)
                focus_vals = np.zeros(count, dtype=np.float32)
                for index in range(count):
                    h_src = None
                    if index == 0:
                        cur_ch, cur_kind, cur_rev, focus_src = ch0, kind0, rev0, host0
                    else:
                        h_src, cur_ch, cur_kind, cur_rev = prepare_upload(index, frames[index], should_cancel)
                        focus_src = h_src
                        in_flight = True
                        self.cl.enqueue_copy(self.q, src_bufs[0], async_upload_view(h_src), is_blocking=False)
                    focus_buf = src_bufs[0]
                    if device_path:
                        focus_buf, cur_kind, cur_rev = run_device_ingest(
                            device_ingest, self.q, src_bufs[0], work_buf, code_buf, focus_src,
                            index, height, width, cur_ch, cur_rev)
                    in_flight = True
                    self._run(self.k[f'gfg_extract_{cur_kind}'], n, focus_buf, gray_buf,
                              np.int32(n), np.int32(cur_ch), np.int32(channel_idx),
                              np.int32(cur_rev), pad=True)
                    if height > 2 and width > 2:
                        self._run(self.k['gfg_scharr_sum'], sc_groups * 256, gray_buf, sc_buf,
                                  np.int32(height), np.int32(width), lsize=256)
                        self.cl.enqueue_copy(self.q, sc_host, sc_buf, is_blocking=True)
                        focus_vals[index] = float(sc_host.sum(dtype=np.float64)) / ((height - 2) * (width - 2))
                    else:
                        self.q.finish()
                    in_flight = False
                    if h_src is not None:
                        del h_src
                _release_buffers(sc_buf)
                sc_buf = None
                del sc_host
                max_focus = float(np.max(focus_vals)) or 1.0

            grid_16, local_16, local_128 = (_round_up(width, 16), _round_up(height, 16)), (16, 16), (128, 1)
            r_sub = max(1, _GF_RADIUS // _GF_SUB)

            valid_indices = [idx for idx in range(count) if not (scale > 0.0 and focus_vals[idx] < scale * max_focus)]
            rest_indices = [idx for idx in valid_indices if idx > 0]
            rest_slots = min(prefetch_slots, max(0, len(rest_indices) - 1)) if rest_indices else 0
            prepared_iter = _frame_prefetch._iter_prefetched(
                [frames[idx] for idx in rest_indices], prepare_upload, enabled=rest_slots > 0,
                should_cancel=should_cancel, max_in_flight=max(1, rest_slots),
                item_bytes=source_peak,
            )

            def _iter_pass2():
                if valid_indices and valid_indices[0] == 0:
                    yield 0, (host0, ch0, kind0, rev0), (scale <= 0.0)
                for pos, item in prepared_iter:
                    yield rest_indices[pos], item, False

            def _run_sub_gf(sub_y0, sub_x0, sub_w, ay0, ay1, ax0, ax1, my0, mx0, mh, mw):
                ah, aw = ay1 - ay0, ax1 - ax0
                self._run(self.k['gfg_fgf_sub_ab_roi'], (aw, ah), sub4_buf, ab_buf, np.int32(h_sub),
                          np.int32(w_sub), np.int32(sub_y0), np.int32(sub_x0), np.int32(sub_w),
                          np.int32(ay0), np.int32(ax0), np.int32(ah), np.int32(aw),
                          np.int32(r_sub), np.float32(_GF_EPS), pad=True)
                self._run(self.k['gfg_fgf_sub_mean_ab_roi'], (mw, mh), ab_buf, mab_buf,
                          np.int32(h_sub), np.int32(w_sub), np.int32(ay0), np.int32(ay1),
                          np.int32(ax0), np.int32(ax1), np.int32(aw),
                          np.int32(my0), np.int32(mx0), np.int32(mh), np.int32(mw), np.int32(r_sub), pad=True)

            ring2 = _SlotRing(self.cl, self.q, src_bufs, ping_pong, uploader, cancel_fn)
            first_valid, next_progress = True, 0
            for step_pos, (index, (h_src, cur_ch, cur_kind, cur_rev), already_on_gpu) in enumerate(_iter_pass2()):
                emit_progress(next_progress, index)
                slot, src_buf, wait_upload, upload = ring2.begin(step_pos, h_src, already_on_gpu=already_on_gpu)
                in_flight = True
                if device_path:
                    src_buf, cur_kind, cur_rev = run_device_ingest(
                        device_ingest, self.q, src_buf, work_buf, code_buf, h_src,
                        index, height, width, cur_ch, cur_rev, wait_for=wait_upload)
                    wait_upload = None
                if rad_mean <= _LOCAL_IA_MAX_RAD:
                    src_done = self._run(
                        self.k[f'gfg_extract_ia_local_{cur_kind}'], grid_16, src_buf, gray_buf, ia_buf,
                        np.int32(height), np.int32(width), np.int32(cur_ch), np.int32(channel_idx),
                        np.int32(cur_rev), np.int32(rad_mean), np.float32(_GFG_THRESHOLD),
                        lsize=local_16, wait_for=wait_upload,
                    )
                else:
                    src_done = self._run(
                        self.k[f'gfg_extract_{cur_kind}'], n, src_buf, gray_buf, np.int32(n),
                        np.int32(cur_ch), np.int32(channel_idx), np.int32(cur_rev), wait_for=wait_upload, pad=True,
                    )
                    self._run(self.k['box1_h_scan'], (_round_up(width, 128), height), gray_buf, t1_buf,
                              np.int32(height), np.int32(width), np.int32(rad_mean), lsize=local_128)
                    self._run(self.k['box1_v_ia_combine'], (width, _cdiv(height, _CHUNK)), gray_buf, t1_buf,
                              ia_buf, np.int32(height), np.int32(width),
                              np.int32(rad_mean), np.float32(_GFG_THRESHOLD), pad=True)
                down_kern = 'gfg_area4_down_pair' if exact_div4 else 'gfg_area_down_pair'
                self._run(self.k[down_kern], (w_sub, h_sub), gray_buf, ia_buf, sub4_buf,
                          np.int32(height), np.int32(width), np.int32(h_sub), np.int32(w_sub), pad=True)
                _run_sub_gf(0, 0, w_sub, 0, h_sub, 0, w_sub, 0, 0, h_sub, w_sub)
                self._run(self.k['gfg_up_sobel_decision_local'], grid_16, mab_buf, gray_buf, val_buf,
                          sob_buf, idx_buf, np.int32(height), np.int32(width), np.int32(h_sub),
                          np.int32(w_sub), np.int32(index), np.float32(_TIE_EPS),
                          np.int32(1 if first_valid else 0), lsize=local_16)
                first_valid = False
                if not ring2.end(slot, src_done, (h_src, upload)):
                    in_flight = False
                    del h_src, upload
                if index == 0:
                    host0 = None
                emit_progress(index, index + 1)
                next_progress = index + 1

            host0 = None
            emit_progress(next_progress, count)
            ring2.finish_pass()
            in_flight = False
            prepared_iter.close()
            prepared_iter = None
            if first_valid:
                in_flight = True
                self.cl.enqueue_fill_buffer(self.q, idx_buf, np.int32(0), 0, 4 * n)
            _release_buffers(val_buf, sob_buf, ia_buf, t1_buf, gray_buf)
            val_buf = sob_buf = ia_buf = t1_buf = gray_buf = None

            in_flight = True
            wins_buf, ymin_buf, ymax_buf, xmin_buf, xmax_buf = _alloc_fill_bboxes(
                self, 'gfg_active_bboxes', idx_buf, count, height, width,
            )
            wins, ymin, ymax, xmin, xmax = (np.empty(count, dtype=np.uint32) for _ in range(5))
            self.cl.enqueue_copy(self.q, wins, wins_buf, is_blocking=False)
            self.cl.enqueue_copy(self.q, ymin, ymin_buf, is_blocking=False)
            self.cl.enqueue_copy(self.q, ymax, ymax_buf, is_blocking=False)
            self.cl.enqueue_copy(self.q, xmin, xmin_buf, is_blocking=False)
            self.cl.enqueue_copy(self.q, xmax, xmax_buf, is_blocking=True)
            in_flight = False
            _release_buffers(wins_buf, ymin_buf, ymax_buf, xmin_buf, xmax_buf)
            wins_buf = ymin_buf = ymax_buf = xmin_buf = xmax_buf = None
            acc_buf = _rw_buf(self, 16 * n)
            in_flight = True
            self.cl.enqueue_fill_buffer(self.q, acc_buf, np.float32(0.0), 0, 16 * n)

            active_indices = [idx for idx in range(count) if wins[idx]]
            act_slots = min(prefetch_slots, max(0, len(active_indices) - 1)) if active_indices else 0
            prepared_iter = _frame_prefetch._iter_prefetched(
                [frames[idx] for idx in active_indices], prepare_upload, enabled=act_slots > 0,
                should_cancel=should_cancel, max_in_flight=max(1, act_slots),
                item_bytes=source_peak,
            )
            ring3 = _SlotRing(self.cl, self.q, src_bufs, ping_pong, uploader, cancel_fn)
            next_progress = 0

            for pos, (h_src, cur_ch, cur_kind, cur_rev) in prepared_iter:
                index = active_indices[pos]
                emit_progress(count + next_progress, count + index)
                slot, src_buf, wait_upload, upload = ring3.begin(pos, h_src)
                in_flight = True
                if device_path:
                    src_buf, cur_kind, cur_rev = run_device_ingest(
                        device_ingest, self.q, src_buf, work_buf, code_buf, h_src,
                        index, height, width, cur_ch, cur_rev, wait_for=wait_upload)
                    wait_upload = None

                y0_k, y1_k, x0_k, x1_k = int(ymin[index]), int(ymax[index]), int(xmin[index]), int(xmax[index])
                win_sy0 = max(0, (y0_k * h_sub) // height)
                win_sy1 = min(h_sub, ((y1_k + 1) * h_sub + height - 1) // height)
                win_sx0 = max(0, (x0_k * w_sub) // width)
                win_sx1 = min(w_sub, ((x1_k + 1) * w_sub + width - 1) // width)

                say0, say1, smy0, smy1 = _gf_active_bounds(win_sy0, max(win_sy0, win_sy1 - 1), r_sub, h_sub)
                sax0, sax1, smx0, smx1 = _gf_active_bounds(win_sx0, max(win_sx0, win_sx1 - 1), r_sub, w_sub)
                sub_y0, sub_y1 = _reflect101_span(say0, say1, r_sub, h_sub)
                sub_x0, sub_x1 = _reflect101_span(sax0, sax1, r_sub, w_sub)
                sub_h, sub_w = sub_y1 - sub_y0, sub_x1 - sub_x0
                smh, smw = smy1 - smy0, smx1 - smx0

                out_y0 = max(0, int(math.floor((smy0 - 0.5) * height / h_sub)) - 1)
                out_y1 = min(height, int(math.ceil((smy1 + 0.5) * height / h_sub)) + 1)
                out_x0 = max(0, int(math.floor((smx0 - 0.5) * width / w_sub)) - 1)
                out_x1 = min(width, int(math.ceil((smx1 + 0.5) * width / w_sub)) + 1)

                roi_args = (np.int32(sub_y0), np.int32(sub_x0), np.int32(sub_h), np.int32(sub_w), np.int32(index))
                if exact_div4:
                    self._run(self.k[f'gfg_area4_mask_roi_{cur_kind}'], (sub_w, sub_h),
                              src_buf, idx_buf, sub4_buf, np.int32(height), np.int32(width),
                              np.int32(cur_ch), np.int32(channel_idx), np.int32(cur_rev),
                              *roi_args, wait_for=wait_upload, pad=True)
                else:
                    self._run(self.k[f'gfg_area_mask_roi_{cur_kind}'], (sub_w, sub_h),
                              src_buf, idx_buf, sub4_buf, np.int32(height), np.int32(width),
                              np.int32(cur_ch), np.int32(channel_idx), np.int32(cur_rev),
                              np.int32(h_sub), np.int32(w_sub), *roi_args, wait_for=wait_upload, pad=True)
                _run_sub_gf(sub_y0, sub_x0, sub_w, say0, say1, sax0, sax1, smy0, smx0, smh, smw)
                last_ev = self._run(
                    self.k[f'gfg_up_accum_roi_{cur_kind}'], (out_x1 - out_x0, out_y1 - out_y0),
                    mab_buf, src_buf, acc_buf, np.int32(height), np.int32(width), np.int32(cur_ch),
                    np.int32(channel_idx), np.int32(cur_rev), np.int32(h_sub), np.int32(w_sub),
                    np.int32(smy0), np.int32(smy1), np.int32(smx0), np.int32(smx1), np.int32(smw),
                    np.int32(out_y0), np.int32(out_x0), np.int32(out_y1 - out_y0), np.int32(out_x1 - out_x0),
                    pad=True,
                )
                if not ring3.end(slot, last_ev, (h_src, upload)):
                    in_flight = False
                    del h_src, upload
                emit_progress(count + index, count + index + 1)
                next_progress = index + 1

            emit_progress(count + next_progress, count * 2)
            ring3.finish_pass()
            if in_flight:
                self.q.finish()
                in_flight = False
            if uploader is not None:
                uploader.close()
                uploader = None
            prepared_iter.close()
            prepared_iter = None
            _release_buffers(sub4_buf, ab_buf, mab_buf)
            sub4_buf = ab_buf = mab_buf = None

            zcnt_buf = self.cl.Buffer(self.ctx, self.mf.READ_WRITE, 4)
            in_flight = True
            self.cl.enqueue_fill_buffer(self.q, zcnt_buf, np.uint32(0), 0, 4)
            self._run(self.k['gfg_count_zero'], n, acc_buf, zcnt_buf, np.int32(n), pad=True)
            zcnt = np.empty(1, dtype=np.uint32)
            self.cl.enqueue_copy(self.q, zcnt, zcnt_buf, is_blocking=True)
            in_flight = False
            _release_buffers(zcnt_buf)
            zcnt_buf = None
            if int(zcnt[0]) > 0:
                # Row-band readback keeps the winner scan's host spike at a
                # couple of bands (~40 MB at 8K) instead of whole frames.
                host_acc = np.empty((_ZERO_WINNER_BAND, width, 4), dtype=np.float32)
                host_idx = np.empty((_ZERO_WINNER_BAND, width), dtype=np.int32)
                found = []
                for y0 in range(0, height, _ZERO_WINNER_BAND):
                    rows = min(_ZERO_WINNER_BAND, height - y0)
                    in_flight = True
                    self.cl.enqueue_copy(self.q, host_acc[:rows].reshape(-1), acc_buf,
                                         src_offset=y0 * width * 16, is_blocking=True)
                    self.cl.enqueue_copy(self.q, host_idx[:rows].reshape(-1), idx_buf,
                                         src_offset=y0 * width * 4, is_blocking=True)
                    in_flight = False
                    zero = host_idx[:rows][host_acc[:rows, :, 3] <= 1e-6]
                    if zero.size:
                        found.append(np.unique(zero))
                del host_acc, host_idx
                zero_winners = np.unique(np.concatenate(found)) if found else np.zeros(0, dtype=np.int32)
                for k in zero_winners:
                    _check_cancel(should_cancel)
                    h_src, cur_ch, cur_kind, cur_rev = prepare_upload(int(k), frames[int(k)], should_cancel)
                    in_flight = True
                    self.cl.enqueue_copy(self.q, src_bufs[0], async_upload_view(h_src), is_blocking=True)
                    fill_src = src_bufs[0]
                    if device_path:
                        fill_src, cur_kind, cur_rev = run_device_ingest(
                            device_ingest, self.q, src_bufs[0], work_buf, code_buf, h_src,
                            int(k), height, width, cur_ch, cur_rev)
                    self._run(self.k[f'gfg_fill_zero_{cur_kind}'], n, fill_src, idx_buf, acc_buf,
                              np.int32(n), np.int32(cur_ch), np.int32(cur_rev), np.int32(int(k)), pad=True)
                    del h_src
                self.q.finish()
                in_flight = False

            _release_buffers(src_bufs, idx_buf)
            src_bufs, idx_buf = (), None
            in_flight = True
            out = _gf_readback_output(
                self, shape, n, out_dtype, out_itemsize, readback_bytes,
                self.k['gfg_normalize_u8' if is_u8_out else 'gfg_normalize_f32'],
                lambda k, c, sb, db, st, cnt: self._run(k, c, sb, db, st, cnt, pad=True),
                acc_buf, should_cancel, progress_callback, total_steps,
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
            _release_buffers(src_bufs, gray_buf, ia_buf, t1_buf, val_buf, sob_buf, idx_buf,
                             sub4_buf, ab_buf, mab_buf, wg4_buf, sc_buf,
                             wins_buf, ymin_buf, ymax_buf, xmin_buf, xmax_buf, acc_buf, zcnt_buf,
                             work_buf, code_buf)
