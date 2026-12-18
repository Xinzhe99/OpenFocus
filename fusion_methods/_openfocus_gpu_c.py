from __future__ import annotations

import numpy as np

from fusion_methods import _frame_prefetch
from fusion_methods._openfocus_gpu import _alloc_upload_ring, _run_transpose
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
    _readback_chunks,
    _release_buffers,
)
from fusion_methods._openfocus_pyramid import _SOFT_MERGE_LEVEL
from fusion_methods.openfocus_ab import _check_cancel
from fusion_methods.openfocus_bc import _pyramid_levels, _source_codes

_KERNEL_NAMES = (
    'c_norm', 'c_down_packed', 'c_down_2d',
    'c_first_packed', 'c_weight_packed', 'c_merge_packed',
    'c_detail_first', 'c_detail_unfiltered', 'c_detail_w', 'c_detail_weight_only',
    'c_accum_coarsest', 'c_collapse', 'c_merge', 'c_merge_soft', 'c_out_u8', 'c_out_f32',
    'transpose_u16', 'filt', 'sample_focus_plane',
)

_PROGRAM_CACHE = None

_C_K = r'''
#pragma OPENCL FP_CONTRACT OFF
__constant float C_DOWN[4] = {0.125f, 0.375f, 0.375f, 0.125f};
__constant float C_EVEN[5] = {0.019027505f, 0.318410337f, 0.559359729f, 0.103202470f, 0.0f};
__constant float C_ODD[5]  = {0.0f, 0.103202470f, 0.559359729f, 0.318410337f, 0.019027505f};

static inline float c_divide(float numerator, float denominator) {
#ifdef C_SOFTWARE_FP32_DIVIDE
    if (denominator == 1.0f || numerator == 0.0f) return numerator;
    uint n = as_uint(numerator), d = as_uint(denominator);
    int ne = (n >> 23) & 255u, de = (d >> 23) & 255u;
    if (ne == 0 || ne == 255 || de == 0 || de == 255) return numerator / denominator;
    uint ns = 0x800000u | (n & 0x7fffffu), ds = 0x800000u | (d & 0x7fffffu);
    int exponent = ne - de + 127;
    if (ns < ds) { ns <<= 1; --exponent; }
    if (exponent <= 0 || exponent >= 255) return numerator / denominator;
    ulong dividend = (ulong)ns << 23;
    uint quotient = (uint)(dividend / ds);
    uint twice_rem = (uint)(dividend - (ulong)quotient * ds) << 1;
    if (twice_rem > ds || (twice_rem == ds && (quotient & 1u))) ++quotient;
    return as_float(((n ^ d) & 0x80000000u) | (((uint)(exponent - 1) << 23) + quotient));
#else
    return numerator / denominator;
#endif
}

static inline float c_source_value(__global const uchar* src, size_t k, int c, int C,
                                   int u8, int reverse, float factor) {
    size_t i = k * (size_t)C + (size_t)(reverse && C == 3 ? 2 - c : c);
    if (u8 >= 2) {
        float maxv = (u8 == 2) ? 255.0f : 65535.0f;
        return clamp(rint(((__global const float*)src)[i] * maxv), 0.0f, maxv) * factor;
    }
    return (u8 ? (float)src[i] : (float)((__global const ushort*)src)[i]) * factor;
}

__kernel void c_norm(__global const uchar* src, __global float* dst,
                     const float factor, const int u8, const int reverse, const int C) {
    size_t k = (size_t)get_global_id(0);
    for (int c = 0; c < C; c++) dst[k * (size_t)C + (size_t)c] = c_source_value(src, k, c, C, u8, reverse, factor);
}

// Half-resolution 4-tap reduction. A shared-memory separable tile was measured
// against this direct form on the 12MP case and lost (0.186 vs 0.153 ms at C=1,
// 0.530 vs 0.382 ms at C=3): the overlapping 4x4 window already hits in cache,
// and the extra barriers and shared traffic cost more than the saved loads.
#define DEFINE_C_DOWN(NAME, PARAMS, LOAD_EXPR) \
__kernel void NAME(PARAMS, const int W, const int H, const int OW, const int OH, const int C) { \
    int ox = get_global_id(0), oy = get_global_id(1); \
    if (ox >= OW || oy >= OH) return; \
    size_t ok = (size_t)oy * (size_t)OW + (size_t)ox; \
    for (int c = 0; c < C; c++) { \
        float v = 0.0f; \
        for (int ky = 0; ky < 4; ky++) { \
            int sy = min(H - 1, max(0, 2 * oy + ky - 1)); \
            float hv = 0.0f; \
            for (int kx = 0; kx < 4; kx++) { \
                int sx = min(W - 1, max(0, 2 * ox + kx - 1)); \
                hv = hv + (LOAD_EXPR) * C_DOWN[kx]; \
            } \
            v = v + hv * C_DOWN[ky]; \
        } \
        dst[ok * (size_t)C + (size_t)c] = v; \
    } \
}

#define C_DOWN_PACKED_P __global const uchar* src, __global float* dst, const float factor, const int u8, const int reverse
#define C_DOWN_2D_P __global const float* s, __global float* dst
DEFINE_C_DOWN(c_down_packed, C_DOWN_PACKED_P, c_source_value(src, (size_t)sy * (size_t)W + (size_t)sx, c, C, u8, reverse, factor))
DEFINE_C_DOWN(c_down_2d, C_DOWN_2D_P, s[((size_t)sy * (size_t)W + (size_t)sx) * (size_t)C + (size_t)c])

// 5-tap separable upsample shared by every detail and merge kernel. A work-group
// covers one 32x8 output tile; the horizontal pass is evaluated once per coarse
// row and column into local memory for both x-parities, then every output pixel
// runs only the vertical pass. Interior pixels keep the original division-free
// expression and border pixels keep the original normalized expression, with the
// same accumulation order, so the result is bit-identical to the direct 5x5 sum.
#define C_TILE_X 32
#define C_TILE_Y 8
#define C_UP_NCW (C_TILE_X / 2 + 4)
#define C_UP_NCH (C_TILE_Y / 2 + 4)
#define C_UP_TOTAL (C_UP_NCW * C_UP_NCH * 2)

static inline float c_up_total(const __constant float* w, int origin, int length) {
    if (origin >= 0 && origin <= length - 5) return 1.0f;
    float total = 0.0f;
    for (int k = 0; k < 5; k++) { int i = origin + k; if (i >= 0 && i < length) total = total + w[k]; }
    return total;
}

static inline void c_up_fill(__local float* h, __global const float* coarse,
                             int cx0, int cy0, int SW, int SH, int C, int c,
                             int tid, int nthreads) {
    for (int t = tid; t < C_UP_NCW * C_UP_NCH; t += nthreads) {
        int col = t % C_UP_NCW, row = t / C_UP_NCW;
        int cx = cx0 + col, cy = cy0 + row;
        float h_even = 0.0f, h_odd = 0.0f;
        if (cy >= 0 && cy < SH) {
            const __global float* base = coarse + ((size_t)cy * (size_t)SW) * (size_t)C + (size_t)c;
            for (int kx = 0; kx < 5; kx++) {
                int ix = cx + kx;
                if (ix >= 0 && ix < SW) {
                    float v = base[(size_t)ix * (size_t)C];
                    h_even = h_even + v * C_EVEN[kx];
                    h_odd = h_odd + v * C_ODD[kx];
                }
            }
        }
        h[t * 2] = h_even;
        h[t * 2 + 1] = h_odd;
    }
}

static inline float c_up_sample(const __local float* h, int x, int y,
                                int SW, int SH, int cx0, int cy0) {
    int sx = (x >> 1) - 2, sy = (y >> 1) - 2;
    int col = sx - cx0, parity = x & 1;
    const __constant float* wy = (y & 1) ? C_ODD : C_EVEN;
    if (sx >= 0 && sx <= SW - 5 && sy >= 0 && sy <= SH - 5) {
        float sum = 0.0f;
        for (int ky = 0; ky < 5; ky++) {
            float hv = h[((sy + ky - cy0) * C_UP_NCW + col) * 2 + parity];
            sum = sum + hv * wy[ky];
        }
        return sum;
    }
    const __constant float* wx = parity ? C_ODD : C_EVEN;
    float tx = c_up_total(wx, sx, SW), ty = c_up_total(wy, sy, SH);
    float value = 0.0f;
    for (int ky = 0; ky < 5; ky++) {
        int iy = sy + ky;
        if (iy >= 0 && iy < SH) {
            float hv = h[((iy - cy0) * C_UP_NCW + col) * 2 + parity];
            value = value + c_divide(hv, tx) * wy[ky];
        }
    }
    return c_divide(value, ty);
}

static inline float c_up_value_direct(__global const float* s, const __constant float* w,
                                      size_t offset, int stride, int origin, int length, float total) {
    float value = 0.0f;
    for (int k = 0; k < 5; k++) { int i = origin + k; if (i >= 0 && i < length) value = value + s[offset + (size_t)i * (size_t)stride] * w[k]; }
    return c_divide(value, total);
}

static inline float c_up_2d_direct(__global const float* coarse, const __constant float* wx,
                                   const __constant float* wy, float tx, float ty,
                                   int sx, int sy, int SW, int SH, int c, int C) {
    if (sx >= 0 && sx <= SW - 5 && sy >= 0 && sy <= SH - 5) {
        size_t row_stride = (size_t)SW * (size_t)C;
        const __global float* start = coarse + (size_t)sy * row_stride + (size_t)sx * (size_t)C + (size_t)c;
        float sum = 0.0f;
        for (int ky = 0; ky < 5; ky++) {
            const __global float* row = start + (size_t)ky * row_stride;
            float hv = 0.0f;
            for (int kx = 0; kx < 5; kx++) hv = hv + row[(size_t)kx * (size_t)C] * wx[kx];
            sum = sum + hv * wy[ky];
        }
        return sum;
    }
    float value = 0.0f;
    for (int ky = 0; ky < 5; ky++) {
        int iy = sy + ky;
        if (iy >= 0 && iy < SH)
            value = value + c_up_value_direct(coarse, wx, (size_t)iy * (size_t)SW * (size_t)C + (size_t)c, C, sx, SW, tx) * wy[ky];
    }
    return c_divide(value, ty);
}

#define C_SETUP_TAPS(x, y, SW, SH) \
    const __constant float* wx = ((x) & 1) ? C_ODD : C_EVEN; \
    const __constant float* wy = ((y) & 1) ? C_ODD : C_EVEN; \
    int sx = ((x) >> 1) - 2, sy = ((y) >> 1) - 2;

static inline ushort c_weight(float st, int x, int y, int W, int H, int C) {
    if (C == 1) st = st * 3.0f; else if (C == 2) st = st * 1.5f;
    int border = (H > 2 && (y == 0 || y == H - 1)) || (W > 2 && (x == 0 || x == W - 1));
    return border ? 0 : (ushort)min(65535, (int)(st * 21845.0f));
}

__kernel void c_first_packed(__global const uchar* src, __global const float* coarse,
                             __global float* acc, __global ushort* best, __global ushort* winner,
                             const float factor, const int u8, const int reverse,
                             const int W, const int H, const int SW, const int SH, const int C) {
    int x = get_global_id(0), y = get_global_id(1);
    int tid = get_local_id(1) * C_TILE_X + get_local_id(0);
    int cx0 = ((get_group_id(0) * C_TILE_X) >> 1) - 2;
    int cy0 = ((get_group_id(1) * C_TILE_Y) >> 1) - 2;
    int active = x < W && y < H;
    size_t k = (size_t)y * (size_t)W + (size_t)x;
    __local float hbuf[C_UP_TOTAL];
    float st = 0.0f;
    for (int c = 0; c < C; c++) {
        c_up_fill(hbuf, coarse, cx0, cy0, SW, SH, C, c, tid, C_TILE_X * C_TILE_Y);
        barrier(CLK_LOCAL_MEM_FENCE);
        float v = 0.0f;
        if (active) {
            float lo = c_up_sample(hbuf, x, y, SW, SH, cx0, cy0);
            v = c_source_value(src, k, c, C, u8, reverse, factor) - lo;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (active) {
            acc[k * (size_t)C + (size_t)c] = v;
            if (c < 3) st = st + fabs(v);
        }
    }
    if (active) {
        best[k] = c_weight(st, x, y, W, H, C);
        if (winner) winner[k] = 0;
    }
}

__kernel void c_weight_packed(__global const uchar* src, __global const float* coarse,
                              __global ushort* weight, const float factor, const int u8, const int reverse,
                              const int W, const int H, const int SW, const int SH, const int C) {
    int x = get_global_id(0), y = get_global_id(1);
    int tid = get_local_id(1) * C_TILE_X + get_local_id(0);
    int cx0 = ((get_group_id(0) * C_TILE_X) >> 1) - 2;
    int cy0 = ((get_group_id(1) * C_TILE_Y) >> 1) - 2;
    int active = x < W && y < H;
    size_t k = (size_t)y * (size_t)W + (size_t)x;
    __local float hbuf[C_UP_TOTAL];
    float st = 0.0f;
    for (int c = 0; c < min(C, 3); c++) {
        c_up_fill(hbuf, coarse, cx0, cy0, SW, SH, C, c, tid, C_TILE_X * C_TILE_Y);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (active) {
            float lo = c_up_sample(hbuf, x, y, SW, SH, cx0, cy0);
            st = st + fabs(c_source_value(src, k, c, C, u8, reverse, factor) - lo);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (active) weight[k] = c_weight(st, x, y, W, H, C);
}

__kernel void c_merge_packed(__global const uchar* src, __global const float* coarse,
                             __global const ushort* weight, __global float* acc, __global ushort* best,
                             __global ushort* winner, const int index, const float factor, const int u8,
                             const int reverse, const int W, const int H, const int SW, const int SH, const int C,
                             const int noise_floor) {
    int x = get_global_id(0), y = get_global_id(1);
    if (weight) {
        // Filtered score rejects most pixels, so keep the direct per-pixel form
        // with its early exit instead of paying a tile fill for everyone.
        if (x >= W || y >= H) return;
        size_t k = (size_t)y * (size_t)W + (size_t)x;
        ushort score = weight[k], prev = best[k];
        int soft = (noise_floor > 0 && index != 0 && prev <= (ushort)noise_floor && score <= (ushort)noise_floor
                    && (uint)score * 3u >= (uint)prev * 2u && (uint)prev * 3u >= (uint)score * 2u);
        if (index != 0 && !soft && score <= prev) return;
        C_SETUP_TAPS(x, y, SW, SH)
        float tx = c_up_total(wx, sx, SW), ty = c_up_total(wy, sy, SH);
        if (soft) {
            float inv = 1.0f / (float)(index + 1);
            if (score > prev) { best[k] = score; if (winner) winner[k] = (ushort)index; }
            for (int c = 0; c < C; c++) {
                float lo = c_up_2d_direct(coarse, wx, wy, tx, ty, sx, sy, SW, SH, c, C);
                float d = c_source_value(src, k, c, C, u8, reverse, factor) - lo;
                size_t ai = k * (size_t)C + (size_t)c;
                acc[ai] += (d - acc[ai]) * inv;
            }
        } else {
            best[k] = score;
            if (winner) winner[k] = (ushort)index;
            for (int c = 0; c < C; c++) {
                float lo = c_up_2d_direct(coarse, wx, wy, tx, ty, sx, sy, SW, SH, c, C);
                acc[k * (size_t)C + (size_t)c] = c_source_value(src, k, c, C, u8, reverse, factor) - lo;
            }
        }
        return;
    }
    int tid = get_local_id(1) * C_TILE_X + get_local_id(0);
    int cx0 = ((get_group_id(0) * C_TILE_X) >> 1) - 2;
    int cy0 = ((get_group_id(1) * C_TILE_Y) >> 1) - 2;
    int active = x < W && y < H;
    size_t k = (size_t)y * (size_t)W + (size_t)x;
    __local float hbuf[C_UP_TOTAL];
    int colors = min(C, 3), skip = 0;
    float detail[3], st = 0.0f;
    for (int c = 0; c < colors; c++) {
        c_up_fill(hbuf, coarse, cx0, cy0, SW, SH, C, c, tid, C_TILE_X * C_TILE_Y);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (active) {
            float lo = c_up_sample(hbuf, x, y, SW, SH, cx0, cy0);
            detail[c] = c_source_value(src, k, c, C, u8, reverse, factor) - lo;
            st = st + fabs(detail[c]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    ushort score = 0, prev = 0;
    int soft = 0;
    if (active) {
        score = c_weight(st, x, y, W, H, C);
        prev = best[k];
        soft = noise_floor > 0 && index != 0 && prev <= (ushort)noise_floor && score <= (ushort)noise_floor
               && (uint)score * 3u >= (uint)prev * 2u && (uint)prev * 3u >= (uint)score * 2u;
        skip = index != 0 && !soft && score <= prev;
    }
    float inv = 1.0f / (float)(index + 1);
    if (active && !skip) {
        if (soft) {
            if (score > prev) { best[k] = score; if (winner) winner[k] = (ushort)index; }
            for (int c = 0; c < colors; c++) {
                size_t ai = k * (size_t)C + (size_t)c;
                acc[ai] += (detail[c] - acc[ai]) * inv;
            }
        } else {
            best[k] = score;
            if (winner) winner[k] = (ushort)index;
            for (int c = 0; c < colors; c++) acc[k * (size_t)C + (size_t)c] = detail[c];
        }
    }
    for (int c = colors; c < C; c++) {
        c_up_fill(hbuf, coarse, cx0, cy0, SW, SH, C, c, tid, C_TILE_X * C_TILE_Y);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (active && !skip) {
            float lo = c_up_sample(hbuf, x, y, SW, SH, cx0, cy0);
            float d = c_source_value(src, k, c, C, u8, reverse, factor) - lo;
            size_t ai = k * (size_t)C + (size_t)c;
            if (soft) acc[ai] += (d - acc[ai]) * inv;
            else acc[ai] = d;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

__kernel void c_detail_first(__global const float* fine, __global const float* coarse,
                             __global float* acc, __global ushort* best,
                             const int W, const int H, const int SW, const int SH, const int C) {
    int x = get_global_id(0), y = get_global_id(1);
    int tid = get_local_id(1) * C_TILE_X + get_local_id(0);
    int cx0 = ((get_group_id(0) * C_TILE_X) >> 1) - 2;
    int cy0 = ((get_group_id(1) * C_TILE_Y) >> 1) - 2;
    int active = x < W && y < H;
    size_t k = (size_t)y * (size_t)W + (size_t)x;
    __local float hbuf[C_UP_TOTAL];
    float st = 0.0f;
    for (int c = 0; c < C; c++) {
        c_up_fill(hbuf, coarse, cx0, cy0, SW, SH, C, c, tid, C_TILE_X * C_TILE_Y);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (active) {
            size_t i = k * (size_t)C + (size_t)c;
            float lo = c_up_sample(hbuf, x, y, SW, SH, cx0, cy0);
            float v = fine[i] - lo;
            acc[i] = v;
            if (c < 3) st = st + fabs(v);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (active) best[k] = c_weight(st, x, y, W, H, C);
}

__kernel void c_detail_unfiltered(__global const float* fine, __global const float* coarse,
                                  __global float* acc, __global ushort* best, const int first,
                                  const int W, const int H, const int SW, const int SH, const int C) {
    int x = get_global_id(0), y = get_global_id(1);
    int tid = get_local_id(1) * C_TILE_X + get_local_id(0);
    int cx0 = ((get_group_id(0) * C_TILE_X) >> 1) - 2;
    int cy0 = ((get_group_id(1) * C_TILE_Y) >> 1) - 2;
    int active = x < W && y < H, colors = min(C, 3);
    size_t k = (size_t)y * (size_t)W + (size_t)x;
    __local float hbuf[C_UP_TOTAL];
    float detail[3], st = 0.0f;
    for (int c = 0; c < colors; c++) {
        c_up_fill(hbuf, coarse, cx0, cy0, SW, SH, C, c, tid, C_TILE_X * C_TILE_Y);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (active) {
            float lo = c_up_sample(hbuf, x, y, SW, SH, cx0, cy0);
            detail[c] = fine[k * (size_t)C + (size_t)c] - lo;
            st = st + fabs(detail[c]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    ushort score = 0;
    if (active) score = c_weight(st, x, y, W, H, C);
    int skip = active && !first && score <= best[k];
    if (active && !skip) {
        best[k] = score;
        for (int c = 0; c < colors; c++) acc[k * (size_t)C + (size_t)c] = detail[c];
    }
    for (int c = colors; c < C; c++) {
        c_up_fill(hbuf, coarse, cx0, cy0, SW, SH, C, c, tid, C_TILE_X * C_TILE_Y);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (active && !skip) {
            float lo = c_up_sample(hbuf, x, y, SW, SH, cx0, cy0);
            size_t ai = k * (size_t)C + (size_t)c;
            acc[ai] = fine[ai] - lo;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

__kernel void c_detail_w(__global float* fine, __global const float* coarse, __global ushort* weight,
                         const int W, const int H, const int SW, const int SH, const int C) {
    int x = get_global_id(0), y = get_global_id(1);
    int tid = get_local_id(1) * C_TILE_X + get_local_id(0);
    int cx0 = ((get_group_id(0) * C_TILE_X) >> 1) - 2;
    int cy0 = ((get_group_id(1) * C_TILE_Y) >> 1) - 2;
    int active = x < W && y < H;
    size_t k = (size_t)y * (size_t)W + (size_t)x;
    __local float hbuf[C_UP_TOTAL];
    float st = 0.0f;
    for (int c = 0; c < C; c++) {
        c_up_fill(hbuf, coarse, cx0, cy0, SW, SH, C, c, tid, C_TILE_X * C_TILE_Y);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (active) {
            size_t i = k * (size_t)C + (size_t)c;
            float lo = c_up_sample(hbuf, x, y, SW, SH, cx0, cy0);
            float v = fine[i] - lo;
            fine[i] = v;
            if (c < 3) st = st + fabs(v);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (active) weight[k] = c_weight(st, x, y, W, H, C);
}

__kernel void c_detail_weight_only(__global const float* fine, __global const float* coarse,
                                   __global ushort* weight,
                                   const int W, const int H, const int SW, const int SH, const int C) {
    int x = get_global_id(0), y = get_global_id(1);
    int tid = get_local_id(1) * C_TILE_X + get_local_id(0);
    int cx0 = ((get_group_id(0) * C_TILE_X) >> 1) - 2;
    int cy0 = ((get_group_id(1) * C_TILE_Y) >> 1) - 2;
    int active = x < W && y < H;
    size_t k = (size_t)y * (size_t)W + (size_t)x;
    __local float hbuf[C_UP_TOTAL];
    float st = 0.0f;
    for (int c = 0; c < min(C, 3); c++) {
        c_up_fill(hbuf, coarse, cx0, cy0, SW, SH, C, c, tid, C_TILE_X * C_TILE_Y);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (active) {
            float lo = c_up_sample(hbuf, x, y, SW, SH, cx0, cy0);
            st = st + fabs(fine[k * (size_t)C + (size_t)c] - lo);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (active) weight[k] = c_weight(st, x, y, W, H, C);
}

__kernel void c_accum_coarsest(__global const float* coarse, __global const ushort* last_w,
                               __global float* coarsest, __global float* coarsest_w,
                               const int W, const int H, const int CW, const int CH,
                               const int C, const int first) {
    int ox = get_global_id(0), oy = get_global_id(1);
    if (ox >= CW || oy >= CH) return;
    int y0 = min(2 * oy, H - 1), y1 = min(2 * oy + 1, H - 1);
    int x0 = min(2 * ox, W - 1), x1 = min(2 * ox + 1, W - 1);
    float w = 0.25f * ((float)last_w[(size_t)y0 * (size_t)W + (size_t)x0]
                       + (float)last_w[(size_t)y0 * (size_t)W + (size_t)x1]
                       + (float)last_w[(size_t)y1 * (size_t)W + (size_t)x0]
                       + (float)last_w[(size_t)y1 * (size_t)W + (size_t)x1]) + 1.0f;
    size_t k = (size_t)oy * (size_t)CW + (size_t)ox;
    if (first) {
        coarsest_w[k] = w;
        for (int c = 0; c < C; c++) coarsest[k * (size_t)C + (size_t)c] = coarse[k * (size_t)C + (size_t)c];
        return;
    }
    float total = coarsest_w[k] + w;
    coarsest_w[k] = total;
    float alpha = c_divide(w, total);
    for (int c = 0; c < C; c++) {
        size_t ai = k * (size_t)C + (size_t)c;
        float cur = coarsest[ai];
        coarsest[ai] = cur + (coarse[ai] - cur) * alpha;
    }
}

__kernel void c_merge(__global const float* detail, __global const ushort* weight,
                      __global float* acc, __global ushort* best,
                      const int first, const int W, const int H, const int C) {
    int x = get_global_id(0), y = get_global_id(1);
    if (x >= W || y >= H) return;
    size_t k = (size_t)y * (size_t)W + (size_t)x;
    ushort w = weight[k];
    if (first || w > best[k]) { best[k] = w; for (int c = 0; c < C; c++) acc[k * (size_t)C + (size_t)c] = detail[k * (size_t)C + (size_t)c]; }
}

__kernel void c_merge_soft(__global const float* detail, __global const ushort* weight,
                           __global float* acc, __global float* wsum,
                           const int first, const int W, const int H, const int C) {
    int x = get_global_id(0), y = get_global_id(1);
    if (x >= W || y >= H) return;
    size_t k = (size_t)y * (size_t)W + (size_t)x;
    float wn = (float)weight[k] * (1.0f / 65535.0f) + 1e-4f;
    float wn2 = wn * wn;
    float w = wn2 * wn2;
    if (first) {
        wsum[k] = w;
        for (int c = 0; c < C; c++) acc[k * (size_t)C + (size_t)c] = detail[k * (size_t)C + (size_t)c];
        return;
    }
    float total = wsum[k] + w;
    wsum[k] = total;
    float alpha = c_divide(w, total);
    for (int c = 0; c < C; c++) {
        size_t ai = k * (size_t)C + (size_t)c;
        float cur = acc[ai];
        acc[ai] = cur + (detail[ai] - cur) * alpha;
    }
}

__kernel void c_collapse(__global float* detail, __global const float* coarse,
                         const int W, const int H, const int SW, const int SH, const int C) {
    int x = get_global_id(0), y = get_global_id(1);
    int tid = get_local_id(1) * C_TILE_X + get_local_id(0);
    int cx0 = ((get_group_id(0) * C_TILE_X) >> 1) - 2;
    int cy0 = ((get_group_id(1) * C_TILE_Y) >> 1) - 2;
    int active = x < W && y < H;
    __local float hbuf[C_UP_TOTAL];
    for (int c = 0; c < C; c++) {
        c_up_fill(hbuf, coarse, cx0, cy0, SW, SH, C, c, tid, C_TILE_X * C_TILE_Y);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (active) {
            size_t i = ((size_t)y * (size_t)W + (size_t)x) * (size_t)C + (size_t)c;
            float v = c_up_sample(hbuf, x, y, SW, SH, cx0, cy0);
            detail[i] = detail[i] + v;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

__kernel void c_out_u8(__global const float* src, __global uchar* dst, const int start, const int n) {
    int i = get_global_id(0);
    if (i < n) dst[i] = (uchar)((int)(fmin(1.0f, fmax(0.0f, src[(size_t)start + (size_t)i])) * 65535.0f) >> 8);
}

__kernel void c_out_f32(__global const float* src, __global float* dst, const int start, const int n) {
    int i = get_global_id(0);
    if (i < n) dst[i] = rint(fmin(1.0f, fmax(0.0f, src[(size_t)start + (size_t)i])) * 65535.0f) * (1.0f / 257.0f);
}
'''

def _c_program_source(opts):
    from core.precision import FAST, precision_mode
    # fast mode always uses hardware division; the software emulation exists
    # only to reproduce correctly rounded results on devices without the
    # correctly-rounded divide/sqrt capability.
    divide = '' if (opts or precision_mode() == FAST) else '#define C_SOFTWARE_FP32_DIVIDE\n'
    return divide + _C_K + _PREVIEW_KERNEL.format(type='ushort')


_CACHE = ModuleProgramCache(
    globals(), _KERNEL_NAMES, _c_program_source,
    filter_program=True,
)
_get_or_build_program = _CACHE.get_or_build
_invalidate_program_cache = _CACHE.invalidate
_UP_TILE = (32, 8)
_L0_NOISE_FLOOR = 640


class GpuC(GpuBase):
    """Device-resident C pyramid fusion with bounded, in-order scratch reuse."""

    _invalidate_cache = staticmethod(_invalidate_program_cache)

    def __init__(self):
        from core.precision import precision_mode
        self._init_device(_CACHE, 'OpenCL GPU C', variant=precision_mode())

    def _f32(self, pixels, channels):
        return self.cl.Buffer(self.ctx, self.mf.READ_WRITE, pixels * channels * 4)

    def _u16(self, pixels):
        return self.cl.Buffer(self.ctx, self.mf.READ_WRITE, pixels * 2)

    def _filt(self, src, dst, first, h, w, count, q, t):
        self._run(self.k['filt'], (w,), src, dst, first,
                  np.int32(h), np.int32(w), np.int32(count), np.uint32(q), np.uint32(t), pad=True)

    def _run_tiled(self, kernel, w, h, tile, *args, wait_for=None):
        tw, th = tile
        gsize = ((w + tw - 1) // tw * tw, (h + th - 1) // th * th)
        return self._run(kernel, gsize, *args, lsize=(tw, th), wait_for=wait_for)


    def _filter_w(self, weight, scratch, h, w, config):
        """Device-side openfocus_depth._filter: axis 1 (horizontal) then 0."""
        if config is None:
            return
        count_h, count_v, q, t = config
        _run_transpose(self.q, self.k['transpose_u16'], self._tiled_transpose, weight, scratch, w, h)
        self._filt(scratch, scratch, weight, w, h, count_h, q, t)
        _run_transpose(self.q, self.k['transpose_u16'], self._tiled_transpose, scratch, weight, h, w)
        self._filt(weight, weight, scratch, h, w, count_v, q, t)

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

        height, width = shape[0], shape[1]
        is_gray = len(shape) == 2
        channels = 1 if is_gray else shape[2]
        is_u8 = all(getattr(f, 'dtype', None) == np.uint8 for f in frames)
        levels = _pyramid_levels(height, width)
        detail_levels = list(zip(levels, levels[1:]))
        count = len(frames)
        total = count + 1
        if progress_callback is not None:
            progress_callback(0, total)
        parameter = np.float32(max(0.0, (float(smoothing) - 1.0) / 5.0))
        out_dtype = np.uint8 if is_u8 else np.float32
        out_bytes = 1 if is_u8 else 4

        from core.precision import is_fast
        device_path = (
            device_ingest is not None and device_ingest.chain is not None and is_fast()
            and img_resize is None
            and bool(detail_levels) and channels <= 4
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
            if img_resize is None and frame.dtype in (np.uint8, np.uint16):
                if isinstance(frame, np.ndarray):
                    packed = (frame.flags.c_contiguous
                              or (frame.ndim == 3 and frame.shape[2] == 3
                                  and frame[..., ::-1].flags.c_contiguous))
                    working = frame.nbytes * (1 if packed else 2)
                elif type(frame) is SourceFrame:
                    # The resolution estimate already carries the decoded
                    # buffer and the upload is a zero-copy view; only a
                    # source needing a packed conversion costs an extra frame.
                    working = 0 if frame._rgb_tiff_offset is None else frame.nbytes
                else:
                    # Processed wrappers (crops, scaled previews) resolve to
                    # an array that may still need a packing copy for upload.
                    working = frame.nbytes * 2
            else:
                row_samples = max(min(frame.shape[0], 128) * int(np.prod(frame.shape[1:])),
                                  min(height, 128) * width * channels)
                conversion = frame.size * 4 if img_resize is None else 8 * (frame.size + n)
                working = max(n * 8, conversion + row_samples * 16)
            source_peak = max(source_peak, resolution + working)

        readback_bytes = min(max(1, n * out_bytes), _READBACK_BUFFER_BYTES)
        readback = max(n * out_bytes + readback_bytes,
                       n * out_bytes + 4 * full_size if focus_callback is not None else 0)
        staging = max(source_peak, readback) + _WORKSPACE_RESERVE_BYTES
        if staging > host_budget:
            raise GpuError(f'OpenFocus C GPU staging exceeds the host memory budget '
                           f'(need {staging:,} bytes, limit {host_budget:,} bytes)')

        detail_sizes = [h * w for (h, w), _ in detail_levels]
        has_soft = len(detail_levels) > _SOFT_MERGE_LEVEL
        maxima_sizes = [size for lv, size in enumerate(detail_sizes) if lv < _SOFT_MERGE_LEVEL]
        soft_sizes = [size for lv, size in enumerate(detail_sizes) if lv >= _SOFT_MERGE_LEVEL]
        coarsest_size = levels[-1][0] * levels[-1][1]
        rolling_sizes = tuple(h * w for h, w in levels[1:3])
        use_filter = bool(detail_levels and parameter > 0)
        filter_planes = 1 if use_filter else 0
        keep_winner = focus_callback is not None and bool(detail_levels)
        weight_size = full_size if (use_filter and count > 1) else (detail_sizes[_SOFT_MERGE_LEVEL] if has_soft else 0)
        last_w_size = detail_sizes[-1] if (detail_levels and not use_filter and not has_soft) else 0
        coarsest_w_size = coarsest_size if detail_levels else 0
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
        buffers = (
            *(4 * channels * size for size in (*detail_sizes, *rolling_sizes, coarsest_size)),
            *((4 * coarsest_w_size,) if coarsest_w_size else ()),
            *(2 * size for size in maxima_sizes),
            *(4 * size for size in soft_sizes),
            *((2 * weight_size,) if weight_size else ()),
            *((2 * last_w_size,) if last_w_size else ()),
            *((2 * full_size,) * (filter_planes + keep_winner)),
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
                raise GpuError(f'OpenFocus C GPU free memory is unknown (need {need:,} bytes of device workspace)')
            free_vram, total_vram = memory
            snapshot = replace(snapshot, free_vram=free_vram, total_vram=total_vram)
            policy_limit = resource_policy.vram_budget(snapshot)
        limit = min(device_cap, policy_limit)
        if need > limit:
            policy_reason = (
                f'shared host memory after staging {policy_limit:,} bytes, '
                f'host budget {host_budget:,} bytes, staging {staging:,} bytes'
                if unified_memory else
                f'verified free VRAM {free_vram:,} of {total_vram:,} bytes, VRAM policy budget {policy_limit:,} bytes'
            )
            raise GpuError(f'OpenFocus C GPU workspace exceeds the device budget (need {need:,} bytes, '
                           f'limit {limit:,} bytes, {policy_reason}, OpenCL half-total cap {device_cap:,} bytes)')
        log_debug('openfocus_c.gpu_admitted', shape=shape, workspace_bytes=need, device_budget_bytes=limit,
                  largest_buffer_bytes=largest, max_allocation_bytes=single, free_vram_bytes=free_vram,
                  total_vram_bytes=total_vram, staging_bytes=staging, host_budget_bytes=host_budget)

        accumulators = maxima = soft_wsums = coarsest = coarsest_w = rolling = weight = last_w_buf = winner = filter_scratch = dst = None
        device_work = device_codes = base_small = out_dev = None
        srcs, reader, prepared_iter, uploader, in_flight = (), None, None, None, False
        try:
            accumulators = [self._f32(size, channels) for size in detail_sizes]
            maxima = [self._u16(size) if lv < _SOFT_MERGE_LEVEL else None for lv, size in enumerate(detail_sizes)]
            soft_wsums = [self._f32(size, 1) if lv >= _SOFT_MERGE_LEVEL else None for lv, size in enumerate(detail_sizes)]
            coarsest = self._f32(coarsest_size, channels)
            coarsest_w = self._f32(coarsest_w_size, 1) if coarsest_w_size else None
            rolling = tuple(self._f32(size, channels) for size in rolling_sizes)
            weight = self._u16(weight_size) if weight_size else None
            last_w_buf = self._u16(last_w_size) if last_w_size else None
            winner = self._u16(full_size) if keep_winner else None
            filter_scratch = self._u16(full_size) if filter_planes else None
            filter_configs = []
            if use_filter:
                from fusion_methods.openfocus_depth import _weight
                for (h, w), _ in detail_levels:
                    r = np.float32(np.float32(max(h, w)) * parameter / np.float32(100))
                    if r != 0:
                        q = int(_weight(r))
                        filter_configs.append((max(1, min(int(r), w)), max(1, min(int(r), h)),
                                               q, (4096 - q) >> 1))
                    else:
                        filter_configs.append(None)

            _, prefetch_slots, ping_pong = _compute_ping_pong(
                self.device, total, need, upload_bytes, limit, host_budget, staging,
                source_peak, enabled=bool(detail_levels),
            )
            srcs, uploader = _alloc_upload_ring(self, upload_bytes, ping_pong)
            if device_path:
                device_work = self._f32(full_size, channels)
                if base_small_bytes:
                    base_small = self.cl.Buffer(self.ctx, self.mf.READ_WRITE, base_small_bytes)
                if device_epilogue is not None:
                    out_dev = self.cl.Buffer(self.ctx, self.mf.WRITE_ONLY, max(1, ws[2]))
            if live_preview is not None and detail_levels:
                reader = _PreviewPlaneReader(self.cl, self.ctx, self.q, self.k['sample_focus_plane'],
                                             (height, width), np.uint16)

            def prepare_frame(index, frame, cancelled):
                _check_cancel(cancelled)
                with without_source_cache_growth(), without_storing_resolved_frames():
                    if device_path and device_ingest.passthrough and frame.dtype in (np.uint8, np.uint16):
                        from core._device_ingest_handoff import raw_source_pixels
                        pixels = raw_source_pixels(frame, should_cancel=cancelled)
                        scale = 256 if frame.dtype == np.uint8 else 1
                    else:
                        pixels, scale = _source_codes(frame, img_resize, cancelled)
                if raw_shape is not None:
                    rh, rw = raw_shape
                    if pixels.shape[0] < rh or pixels.shape[1] < rw or pixels.ndim < 2:
                        raise ValueError('OpenFocus C passthrough needs a full raw frame')
                elif tuple(pixels.shape) != tuple(shape):
                    raise ValueError('OpenFocus C requires frames with matching shapes')
                if not detail_levels and index > 0:
                    del pixels
                    return None
                pix_u8 = pixels.dtype == np.uint8
                codes, bgr_rev = _prepare_gpu_upload(pixels, np.uint8 if pix_u8 else np.uint16)
                del pixels
                return codes, scale, pix_u8, bgr_rev

            prepared_iter = _frame_prefetch._iter_prefetched(
                frames, prepare_frame, enabled=prefetch_slots > 0,
                should_cancel=should_cancel, max_in_flight=max(1, prefetch_slots),
                item_bytes=source_peak,
            )
            ring = _SlotRing(self.cl, self.q, srcs, ping_pong, uploader, lambda: _check_cancel(should_cancel))
            for index, item in prepared_iter:
                _check_cancel(should_cancel)
                if item is None:
                    if progress_callback is not None:
                        progress_callback(index + 1, total)
                    continue
                codes, scale, pix_u8, bgr_rev = item
                slot, src, wait_upload, upload = ring.begin(index, codes)
                up_h, up_w = codes.shape[:2]
                in_flight = True
                packing = (np.float32(scale / (65280.0 if is_u8 else 65535.0)),
                           np.int32(pix_u8), np.int32(bgr_rev))
                ingest_event = None
                if device_path:
                    chain = device_ingest.chain
                    ingest_event = chain.ingest_and_capture_base(
                        self.q, src, device_work,
                        src_shape=(up_h, up_w, channels), dst_shape=(height, width),
                        src_dtype=codes.dtype, matrix=device_ingest.matrix(index),
                        gain=device_ingest.gain(index),
                        interpolation=device_ingest.interpolation,
                        reverse_rgb=bool(bgr_rev), wait_for=wait_upload,
                        base_small_dev_buf=(base_small if (base_small is not None
                                and device_base_index is not None and index == device_base_index)
                                else None),
                        base_scale=device_epilogue.base_scale if device_epilogue is not None else 8,
                    )
                    src = device_work
                    packing = (packing[0], np.int32(2 if pix_u8 else 3), np.int32(bgr_rev))
                    wait_upload = None
                last_event = src_done_event = None
                if not detail_levels:
                    last_event = src_done_event = self._run(
                        self.k['c_norm'], full_size, src, coarsest, *packing, np.int32(channels),
                        wait_for=wait_upload,
                    )

                last_detail_level = len(detail_levels) - 1
                for level, ((h, w), (ch, cw)) in enumerate(detail_levels):
                    _check_cancel(should_cancel)
                    coarse = rolling[level % 2]
                    up_dims = tuple(map(np.int32, (w, h, cw, ch, channels)))
                    w_arg, h_arg, _, _, c_arg = up_dims
                    f_cfg = filter_configs[level] if use_filter else None
                    if level == 0:
                        self._run(self.k['c_down_packed'], (cw, ch), src, coarse, *packing,
                                  *up_dims, wait_for=wait_upload, pad=True)
                        if f_cfg is not None and index == 0:
                            src_done_event = self._run_tiled(self.k['c_first_packed'], w, h, _UP_TILE, src, coarse,
                                                             accumulators[0], maxima[0], winner, *packing, *up_dims)
                            self._filter_w(maxima[0], filter_scratch, h, w, f_cfg)
                            last_event = None
                            coarsest_w_src = maxima[0]
                        elif f_cfg is not None:
                            self._run_tiled(self.k['c_weight_packed'], w, h, _UP_TILE, src, coarse, weight, *packing, *up_dims)
                            self._filter_w(weight, filter_scratch, h, w, f_cfg)
                            src_done_event = last_event = self._run_tiled(
                                self.k['c_merge_packed'], w, h, _UP_TILE, src, coarse, weight, accumulators[0],
                                maxima[0], winner, np.int32(index), *packing, *up_dims,
                                np.int32(_L0_NOISE_FLOOR),
                            )
                            coarsest_w_src = weight
                        else:
                            if level == last_detail_level:
                                self._run_tiled(self.k['c_weight_packed'], w, h, _UP_TILE, src, coarse, last_w_buf, *packing, *up_dims)
                            src_done_event = last_event = self._run_tiled(
                                self.k['c_merge_packed'], w, h, _UP_TILE, src, coarse, None, accumulators[0],
                                maxima[0], winner, np.int32(index), *packing, *up_dims,
                                np.int32(_L0_NOISE_FLOOR),
                            )
                            coarsest_w_src = last_w_buf
                    elif level >= _SOFT_MERGE_LEVEL:
                        fine = rolling[(level - 1) % 2]
                        self._run(self.k['c_down_2d'], (cw, ch), fine, coarse, *up_dims, pad=True)
                        self._run_tiled(self.k['c_detail_w'], w, h, _UP_TILE, fine, coarse, weight, *up_dims)
                        if f_cfg is not None:
                            self._filter_w(weight, filter_scratch, h, w, f_cfg)
                        last_event = self._run(self.k['c_merge_soft'], (w, h), fine, weight,
                                               accumulators[level], soft_wsums[level], np.int32(index == 0),
                                               w_arg, h_arg, c_arg, pad=True)
                        coarsest_w_src = weight
                    else:
                        fine = rolling[(level - 1) % 2]
                        self._run(self.k['c_down_2d'], (cw, ch), fine, coarse, *up_dims, pad=True)
                        if f_cfg is not None and index == 0:
                            self._run_tiled(self.k['c_detail_first'], w, h, _UP_TILE, fine, coarse,
                                            accumulators[level], maxima[level], *up_dims)
                            self._filter_w(maxima[level], filter_scratch, h, w, f_cfg)
                            last_event = None
                            coarsest_w_src = maxima[level]
                        elif f_cfg is not None:
                            self._run_tiled(self.k['c_detail_w'], w, h, _UP_TILE, fine, coarse, weight, *up_dims)
                            self._filter_w(weight, filter_scratch, h, w, f_cfg)
                            last_event = self._run(self.k['c_merge'], (w, h), fine, weight,
                                                   accumulators[level], maxima[level], np.int32(0),
                                                   w_arg, h_arg, c_arg, pad=True)
                            coarsest_w_src = weight
                        else:
                            if level == last_detail_level:
                                self._run_tiled(self.k['c_detail_weight_only'], w, h, _UP_TILE, fine, coarse,
                                                last_w_buf, *up_dims)
                            last_event = self._run_tiled(self.k['c_detail_unfiltered'], w, h, _UP_TILE, fine, coarse,
                                                         accumulators[level], maxima[level], np.int32(index == 0), *up_dims)
                            coarsest_w_src = last_w_buf
                    if level == last_detail_level:
                        last_event = self._run(self.k['c_accum_coarsest'], (cw, ch), coarse, coarsest_w_src,
                                               coarsest, coarsest_w, *up_dims, np.int32(index == 0), pad=True)
                slot_ev = ingest_event if ingest_event is not None else (
                    src_done_event if src_done_event is not None else last_event)
                deferred = ring.end(slot, slot_ev, (codes, item, upload), keep_pinned_only=True)
                if not deferred:
                    in_flight = False
                if reader is not None and live_preview.tracks():
                    if live_preview.ready():
                        ring.wait_slot(slot) if deferred else _check_cancel(should_cancel)
                    reader.track_best(maxima[0], index, count, live_preview)
                elif not deferred and reader is None and live_preview is not None and not detail_levels:
                    live_preview.show_positions(np.zeros((height, width), np.uint8), index, count, 1)
                if not deferred:
                    del codes, item, upload
                if progress_callback is not None:
                    progress_callback(index + 1, total)

            ring.finish_pass()
            in_flight = False
            if uploader is not None:
                uploader.close()
                uploader = None
            _release_buffers(srcs)
            srcs = None

            result = coarsest
            in_flight = True
            for ((h, w), (ch, cw)), detail in zip(reversed(detail_levels), reversed(accumulators)):
                _check_cancel(should_cancel)
                self._run_tiled(self.k['c_collapse'], w, h, _UP_TILE, detail, result,
                            np.int32(w), np.int32(h), np.int32(cw), np.int32(ch), np.int32(channels))
                result = detail

            out = np.empty((height, width, channels), out_dtype)
            if device_path and device_epilogue is not None:
                chain = device_epilogue.chain or device_ingest.chain
                # The C pyramid accumulates normalized values; the epilogue works
                # on the 0..255 fused scale, so convert on the device first.
                # device_work (its per-frame ingest use is finished once the ring
                # drained) doubles as the epilogue input on the same ordered queue.
                self._run(self.k['c_out_f32'], (n,), result, device_work, np.int32(0), np.int32(n), pad=True)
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
                dst = self.cl.Buffer(self.ctx, self.mf.WRITE_ONLY, readback_bytes)
                _readback_chunks(self.cl, self.q, dst, out.reshape(-1), n, max(1, readback_bytes // out_bytes),
                                 self.k['c_out_u8' if is_u8 else 'c_out_f32'], self._run, result, should_cancel)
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
                focus_callback(positions, count - 1)
            return out[:, :, 0] if is_gray else out
        except BaseException:
            if in_flight:
                self._drain_queue()
            raise
        finally:
            for obj in (uploader, prepared_iter, reader):
                if obj is not None:
                    obj.close()
            _release_buffers(accumulators, maxima, soft_wsums, coarsest, coarsest_w, rolling, weight, last_w_buf,
                             winner, filter_scratch, srcs, dst, device_work, device_codes, base_small, out_dev)
