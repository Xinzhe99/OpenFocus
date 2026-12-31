"""OpenCL ingest, exposure-mean and post-epilogue kernels (V3 Slice B3+B4).

Three device-resident stages share one float working buffer:

* ``k_opencl_ingest`` - uploads an unwarped frame once and, in a single kernel,
  samples it into the common-crop coordinate space (bilinear or bicubic),
  multiplies the per-channel exposure gain and writes the fusion working
  buffer.  No host round trip, no 128-row CPU exposure loop.
* ``k_opencl_exposure_mean`` - workgroup reduction computing one mean per
  ingested frame on the device; the host only folds a few hundred partial sums.
* ``k_opencl_post_epilogue`` - 1/8 downsample + sigma/8 blur + delta upsample
  (``base_correct``), 7x7/9x9 separable Gaussian unsharp mask in local memory
  (``sharpen_output``) and output quantization, with exactly one device->host
  readback of the final output.

Every entry point raises :class:`GpuError` when OpenCL is unavailable or a
kernel fails, so callers can fall back to their CPU path.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from fusion_methods._openfocus_gpu_base import (
    GpuBase,
    GpuError,
    ModuleProgramCache,
    _check_cancel,
    _enqueue_kernel,
)

_TILE = 16
_HALO = 4
_EDGE = _TILE + 2 * _HALO
_MAX_CHANNELS = 4
_LOCAL_MEM = (_EDGE * _EDGE + _EDGE * _TILE) * 4
_EPILOGUE_KERNELS = ('k_opencl_post_epilogue', 'k_opencl_post_epilogue_u8',
                     'k_opencl_post_epilogue_u16')
_FLAT_EPILOGUE_KERNELS = ('k_opencl_post_flat_f32', 'k_opencl_post_flat_u8',
                          'k_opencl_post_flat_u16')

_KERNELS = r'''
#define TILE 16
#define HALO 4
#define EDGE (TILE + 2 * HALO)

static int reflect101(int p, int n) {
    if (n <= 1) return 0;
    int period = 2 * n - 2;
    p %= period;
    if (p < 0) p += period;
    return p >= n ? period - p : p;
}

static float channel_gain(const float4 gain, int c) {
    return c == 0 ? gain.x : (c == 1 ? gain.y : (c == 2 ? gain.z : gain.w));
}

// OpenCV-compatible bilinear (float weights) with zero or replicated border.
#define SAMPLE_BILINEAR(NAME, T, CONV) \
static float NAME(__global const T* src, int H, int W, int C, int c, float sx, float sy, int border_replicate) { \
    int ix = (int)floor(sx), iy = (int)floor(sy); \
    float fx = sx - (float)ix, fy = sy - (float)iy; \
    float v00 = 0.0f, v01 = 0.0f, v10 = 0.0f, v11 = 0.0f; \
    if (border_replicate) { \
        int x0 = clamp(ix, 0, W - 1), x1 = clamp(ix + 1, 0, W - 1); \
        int y0 = clamp(iy, 0, H - 1), y1 = clamp(iy + 1, 0, H - 1); \
        v00 = CONV(src[((size_t)y0 * W + x0) * C + c]); \
        v01 = CONV(src[((size_t)y0 * W + x1) * C + c]); \
        v10 = CONV(src[((size_t)y1 * W + x0) * C + c]); \
        v11 = CONV(src[((size_t)y1 * W + x1) * C + c]); \
    } else { \
        if (ix >= 0 && iy >= 0 && ix < W && iy < H) \
            v00 = CONV(src[((size_t)iy * W + ix) * C + c]); \
        if (ix + 1 >= 0 && iy >= 0 && ix + 1 < W && iy < H) \
            v01 = CONV(src[((size_t)iy * W + ix + 1) * C + c]); \
        if (ix >= 0 && iy + 1 >= 0 && ix < W && iy + 1 < H) \
            v10 = CONV(src[((size_t)(iy + 1) * W + ix) * C + c]); \
        if (ix + 1 >= 0 && iy + 1 >= 0 && ix + 1 < W && iy + 1 < H) \
            v11 = CONV(src[((size_t)(iy + 1) * W + ix + 1) * C + c]); \
    } \
    float top = v00 + (v01 - v00) * fx; \
    float bottom = v10 + (v11 - v10) * fx; \
    return top + (bottom - top) * fy; \
}

#define CUBIC_A (-0.75f)
static float cubic_weight(float x) {
    x = fabs(x);
    if (x <= 1.0f) return ((CUBIC_A + 2.0f) * x - (CUBIC_A + 3.0f)) * x * x + 1.0f;
    if (x < 2.0f) return (((x - 5.0f) * x + 8.0f) * x - 4.0f) * CUBIC_A;
    return 0.0f;
}

// OpenCV-compatible bicubic (Catmull-Rom, A = -0.75) with zero or replicated border.
#define SAMPLE_BICUBIC(NAME, T, CONV) \
static float NAME(__global const T* src, int H, int W, int C, int c, float sx, float sy, int border_replicate) { \
    int ix = (int)floor(sx), iy = (int)floor(sy); \
    float fx = sx - (float)ix, fy = sy - (float)iy; \
    float acc = 0.0f; \
    for (int j = -1; j <= 2; ++j) { \
        int yy = iy + j; \
        float wy = cubic_weight((float)j - fy); \
        if (border_replicate) { yy = clamp(yy, 0, H - 1); } \
        else if (yy < 0 || yy >= H) continue; \
        float row = 0.0f; \
        for (int i = -1; i <= 2; ++i) { \
            int xx = ix + i; \
            if (border_replicate) { xx = clamp(xx, 0, W - 1); } \
            else if (xx < 0 || xx >= W) continue; \
            row += cubic_weight((float)i - fx) * CONV(src[((size_t)yy * W + xx) * C + c]); \
        } \
        acc += wy * row; \
    } \
    return acc; \
}

SAMPLE_BILINEAR(sample_bilin_u8, uchar, CL_CONV_U8)
SAMPLE_BILINEAR(sample_bilin_u16, ushort, CL_CONV_U16)
SAMPLE_BILINEAR(sample_bilin_f32, float, CL_CONV_F32)
SAMPLE_BICUBIC(sample_bicubic_u8, uchar, CL_CONV_U8)
SAMPLE_BICUBIC(sample_bicubic_u16, ushort, CL_CONV_U16)
SAMPLE_BICUBIC(sample_bicubic_f32, float, CL_CONV_F32)

#define DEFINE_INGEST(NAME, T, BILIN, BICUB) \
__kernel void NAME(__global const T* src, __global float* dst, __constant float* M, \
                   const float4 gain, const int H, const int W, const int C, \
                   const int OW, const int OH, const int interp, const float hi, \
                   const int border_replicate) { \
    int x = get_global_id(0), y = get_global_id(1); \
    if (x >= OW || y >= OH) return; \
    float w = M[6] * x + M[7] * y + M[8]; \
    float inv = fabs(w) < 1e-10f ? 1e10f : 1.0f / w; \
    float sx = (M[0] * x + M[1] * y + M[2]) * inv; \
    float sy = (M[3] * x + M[4] * y + M[5]) * inv; \
    for (int c = 0; c < C; ++c) { \
        float v = interp == 0 ? BILIN(src, H, W, C, c, sx, sy, border_replicate) \
                             : BICUB(src, H, W, C, c, sx, sy, border_replicate); \
        dst[((size_t)y * OW + x) * C + c] = clamp(v * channel_gain(gain, c), 0.0f, hi); \
    } \
}

DEFINE_INGEST(k_opencl_ingest_u8, uchar, sample_bilin_u8, sample_bicubic_u8)
DEFINE_INGEST(k_opencl_ingest_u16, ushort, sample_bilin_u16, sample_bicubic_u16)
DEFINE_INGEST(k_opencl_ingest_f32, float, sample_bilin_f32, sample_bicubic_f32)

#define DEFINE_INGEST_IDENTITY(NAME, T, CONV) \
__kernel void NAME(__global const T* src, __global float* dst, \
                   const float4 gain, const ulong n_pixels, const int C, const float hi) { \
    size_t k = get_global_id(0); \
    if (k >= (size_t)n_pixels) return; \
    size_t base = k * (size_t)C; \
    for (int c = 0; c < C; ++c) { \
        dst[base + c] = clamp(CONV(src[base + c]) * channel_gain(gain, c), 0.0f, hi); \
    } \
}

DEFINE_INGEST_IDENTITY(k_opencl_ingest_identity_u8, uchar, CL_CONV_U8)
DEFINE_INGEST_IDENTITY(k_opencl_ingest_identity_u16, ushort, CL_CONV_U16)
DEFINE_INGEST_IDENTITY(k_opencl_ingest_identity_f32, float, CL_CONV_F32)

#define DEFINE_PACK_IDENTITY(NAME, T, MAXV) \
__kernel void NAME(__global const T* src, __global T* dst, \
                   const float4 gain, const ulong n_pixels, const int C, const int reverse) { \
    size_t k = get_global_id(0); \
    if (k >= (size_t)n_pixels) return; \
    size_t base = k * (size_t)C; \
    for (int c = 0; c < C; ++c) { \
        int sc = (reverse && C == 3) ? (2 - c) : c; \
        float v = rint(clamp((float)src[base + sc] * channel_gain(gain, sc), 0.0f, (MAXV))); \
        dst[base + c] = (T)clamp(v, 0.0f, (MAXV)); \
    } \
}

DEFINE_PACK_IDENTITY(k_opencl_pack_identity_u8, uchar, 255.0f)
DEFINE_PACK_IDENTITY(k_opencl_pack_identity_u16, ushort, 65535.0f)

__kernel void k_opencl_exposure_mean(__global const float* src, __global float* partials,
                                     __local float* scratch, const int N) {
    int lid = get_local_id(0), lsz = get_local_size(0);
    float acc = 0.0f;
    for (int i = get_global_id(0); i < N; i += get_global_size(0)) acc += src[i];
    scratch[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = lsz >> 1; s > 0; s >>= 1) {
        if (lid < s) scratch[lid] += scratch[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) partials[get_group_id(0)] = scratch[0];
}

// Exact INTER_AREA box average (fractional weights at the far edges), split
// into two coalesced passes: rows first, then columns with the weight divide.
__kernel void k_area_h(__global const float* src, __global float* tmp,
                       const int H, const int W, const int C, const int DW, const int reverse) {
    // A 256-thread group streams 256 contiguous source pixels into local
    // memory (fully coalesced) and reduces them into 32 output pixels.
    __local float buf[256 + 9];
    int seg = get_group_id(0), y = get_group_id(1), c = get_group_id(2);
    int sc = (reverse && C == 3) ? (2 - c) : c;
    int lid = get_local_id(0);
    int base = seg * 256;
    for (int i = lid; i < 256 + 9; i += 256) {
        int xx = base + i;
        buf[i] = xx < W ? src[((size_t)y * W + xx) * C + sc] : 0.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    int x = seg * 32 + lid;
    if (lid >= 32 || x >= DW) return;
    float sx0 = (float)x * W / DW, sx1 = (float)(x + 1) * W / DW;
    float acc = 0.0f;
    for (int xx = (int)sx0; xx < (int)ceil(sx1); ++xx) {
        float wx = fmin(sx1, xx + 1.0f) - fmax(sx0, (float)xx);
        if (wx <= 0.0f) continue;
        acc += wx * buf[xx - base];
    }
    tmp[((size_t)y * DW + x) * C + c] = acc;
}

__kernel void k_area_v(__global const float* tmp, __global float* dst,
                       const int H, const int W, const int C, const int DH, const int DW,
                       const float mul) {
    int x = get_global_id(0), y = get_global_id(1), c = get_global_id(2);
    if (x >= DW || y >= DH) return;
    float sx0 = (float)x * W / DW, sx1 = (float)(x + 1) * W / DW;
    float wsum_x = 0.0f;
    for (int xx = (int)sx0; xx < (int)ceil(sx1); ++xx)
        wsum_x += fmin(sx1, xx + 1.0f) - fmax(sx0, (float)xx);
    float sy0 = (float)y * H / DH, sy1 = (float)(y + 1) * H / DH;
    float acc = 0.0f, wsum_y = 0.0f;
    for (int yy = (int)sy0; yy < (int)ceil(sy1); ++yy) {
        float wy = fmin(sy1, yy + 1.0f) - fmax(sy0, (float)yy);
        if (wy <= 0.0f) continue;
        acc += wy * tmp[((size_t)yy * DW + x) * C + c];
        wsum_y += wy;
    }
    dst[((size_t)y * DW + x) * C + c] = acc / (wsum_x * wsum_y) * mul;
}

__kernel void k_blur_h(__global const float* src, __global float* dst, __constant float* kern,
                       const int R, const int H, const int W, const int C) {
    int x = get_global_id(0), y = get_global_id(1), c = get_global_id(2);
    if (x >= W || y >= H) return;
    float acc = 0.0f;
    for (int d = -R; d <= R; ++d)
        acc += kern[d + R] * src[((size_t)y * W + reflect101(x + d, W)) * C + c];
    dst[((size_t)y * W + x) * C + c] = acc;
}

__kernel void k_blur_v(__global const float* src, __global float* dst, __constant float* kern,
                       const int R, const int H, const int W, const int C) {
    int x = get_global_id(0), y = get_global_id(1), c = get_global_id(2);
    if (x >= W || y >= H) return;
    float acc = 0.0f;
    for (int d = -R; d <= R; ++d)
        acc += kern[d + R] * src[((size_t)reflect101(y + d, H) * W + x) * C + c];
    dst[((size_t)y * W + x) * C + c] = acc;
}

__kernel void k_delta(__global float* base, __global float* fused, const int N) {
    int i = get_global_id(0);
    if (i < N) fused[i] = base[i] - fused[i];
}


// Final quantization fused into the register-resident epilogue store: the
// float32 intermediate buffer and the separate quantize dispatch disappear.
// Kept identical to the former k_quantize rounding (u16 factor 65535/255 = 257).
#define EPI_STORE_F32(v) (v)
#define EPI_STORE_U8(v) ((uchar)clamp(rint(v), 0.0f, 255.0f))
#define EPI_STORE_U16(v) ((ushort)clamp(rint((v) * 257.0f), 0.0f, 65535.0f))

// One channel at a time reuses a single EDGE x EDGE tile plus the horizontal
// scratch block, so shared memory is ~3.8 KB instead of C * that.
#define DEFINE_EPILOGUE(NAME, T, STORE) \
__kernel __attribute__((reqd_work_group_size(TILE, TILE, 1))) void NAME(__global const float* fused, __global const float* delta, \
                   __global T* out, __constant float* kern, \
                   const int H, const int W, const int C, \
                   const int SH, const int SW, \
                   const float scale_x, const float scale_y, \
                   const int has_delta, const float amount) { \
    __local float tile[EDGE][EDGE]; \
    __local float htmp[EDGE][TILE]; \
    __local int dxi[EDGE], dyi[EDGE]; \
    __local float dxf[EDGE], dyf[EDGE]; \
    int lx = get_local_id(0), ly = get_local_id(1); \
    int gx0 = get_group_id(0) * TILE, gy0 = get_group_id(1) * TILE; \
    int tid = ly * TILE + lx; \
    int x = gx0 + lx, y = gy0 + ly; \
    int inside = (x < W && y < H); \
    if (has_delta) { \
        if (tid < EDGE) { \
            float sx = (gx0 + tid - HALO + 0.5f) * scale_x - 0.5f; \
            int ix = (int)floor(sx); \
            float fx = sx - (float)ix; \
            if (ix < 0) { ix = 0; fx = 0.0f; } \
            if (ix >= SW - 1) { ix = SW - 1; fx = 0.0f; } \
            dxi[tid] = ix; dxf[tid] = fx; \
            float sy = (gy0 + tid - HALO + 0.5f) * scale_y - 0.5f; \
            int iy = (int)floor(sy); \
            float fy = sy - (float)iy; \
            if (iy < 0) { iy = 0; fy = 0.0f; } \
            if (iy >= SH - 1) { iy = SH - 1; fy = 0.0f; } \
            dyi[tid] = iy; dyf[tid] = fy; \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
    } \
    for (int c = 0; c < C; ++c) { \
        for (int i = tid; i < EDGE * EDGE; i += TILE * TILE) { \
            int dy = i / EDGE, dx = i - dy * EDGE; \
            int gx = gx0 + dx - HALO, gy = gy0 + dy - HALO; \
            int rx = (gx >= 0 && gx < W) ? gx : reflect101(gx, W); \
            int ry = (gy >= 0 && gy < H) ? gy : reflect101(gy, H); \
            float v = fused[((size_t)ry * W + rx) * C + c]; \
            if (has_delta) { \
                int ix = dxi[dx], iy = dyi[dy]; \
                int ix1 = min(ix + 1, SW - 1), iy1 = min(iy + 1, SH - 1); \
                float fx = dxf[dx], fy = dyf[dy]; \
                float v00 = delta[((size_t)iy * SW + ix) * C + c]; \
                float v01 = delta[((size_t)iy * SW + ix1) * C + c]; \
                float v10 = delta[((size_t)iy1 * SW + ix) * C + c]; \
                float v11 = delta[((size_t)iy1 * SW + ix1) * C + c]; \
                float top = v00 + (v01 - v00) * fx; \
                float bottom = v10 + (v11 - v10) * fx; \
                v = clamp(v + top + (bottom - top) * fy, 0.0f, 255.0f); \
            } \
            tile[dy][dx] = v; \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        if (amount != 0.0f) { \
            for (int i = tid; i < EDGE * TILE; i += TILE * TILE) { \
                int dy = i / TILE, tx = i - dy * TILE; \
                float acc = 0.0f; \
                for (int d = -HALO; d <= HALO; ++d) \
                    acc += kern[d + HALO] * tile[dy][tx + HALO + d]; \
                htmp[dy][tx] = acc; \
            } \
            barrier(CLK_LOCAL_MEM_FENCE); \
        } \
        if (inside) { \
            float v = tile[ly + HALO][lx + HALO]; \
            if (amount != 0.0f) { \
                float blur = 0.0f; \
                for (int d = -HALO; d <= HALO; ++d) \
                    blur += kern[d + HALO] * htmp[ly + HALO + d][lx]; \
                v = v + amount * (v - blur); \
            } \
            out[((size_t)y * W + x) * C + c] = STORE(v); \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
    } \
}

DEFINE_EPILOGUE(k_opencl_post_epilogue, float, EPI_STORE_F32)
DEFINE_EPILOGUE(k_opencl_post_epilogue_u8, uchar, EPI_STORE_U8)
DEFINE_EPILOGUE(k_opencl_post_epilogue_u16, ushort, EPI_STORE_U16)

#define DEFINE_FLAT_EPILOGUE(NAME, OUT_T, STORE) \
__kernel void NAME(__global const float* fused, __global OUT_T* out, const ulong n) { \
    size_t i = get_global_id(0); \
    if (i < (size_t)n) out[i] = STORE(fused[i]); \
}

DEFINE_FLAT_EPILOGUE(k_opencl_post_flat_f32, float, EPI_STORE_F32)
DEFINE_FLAT_EPILOGUE(k_opencl_post_flat_u8, uchar, EPI_STORE_U8)
DEFINE_FLAT_EPILOGUE(k_opencl_post_flat_u16, ushort, EPI_STORE_U16)

// Device-only bridge from the normalized ingest buffer back to the fused
// source code representation the A/B/C kernels already consume.
#define DEFINE_PACK(NAME, T, MAXV) \
__kernel void NAME(__global const float* src, __global T* dst, \
                   const ulong n, const int C, const int reverse) { \
    size_t k = get_global_id(0); \
    if (k >= (size_t)n) return; \
    for (int c = 0; c < C; ++c) { \
        int sc = (reverse && C == 3) ? (2 - c) : c; \
        float v = rint(src[k * (size_t)C + sc] * (MAXV)); \
        dst[k * (size_t)C + c] = (T)clamp(v, 0.0f, (MAXV)); \
    } \
}

DEFINE_PACK(k_pack_u8, uchar, 255.0f)
DEFINE_PACK(k_pack_u16, ushort, 65535.0f)
'''

_KERNEL_NAMES = (
    'k_opencl_ingest_u8', 'k_opencl_ingest_u16', 'k_opencl_ingest_f32',
    'k_opencl_ingest_identity_u8', 'k_opencl_ingest_identity_u16', 'k_opencl_ingest_identity_f32',
    'k_opencl_pack_identity_u8', 'k_opencl_pack_identity_u16',
    'k_opencl_exposure_mean', 'k_area_h', 'k_area_v', 'k_blur_h', 'k_blur_v', 'k_delta',
    'k_opencl_post_epilogue', 'k_opencl_post_epilogue_u8', 'k_opencl_post_epilogue_u16',
    'k_opencl_post_flat_f32', 'k_opencl_post_flat_u8', 'k_opencl_post_flat_u16',
    'k_pack_u8', 'k_pack_u16',
)


def _program_source(options=None):
    from fusion_methods._openfocus_gpu_base import _CL_PIXEL_LOAD_PRELUDE
    convert = r'''
#define CL_CONV_U8(x) ((float)(x))
#define CL_CONV_U16(x) ((float)(x))
#define CL_CONV_F32(x) ((float)(x))
'''
    return _CL_PIXEL_LOAD_PRELUDE + convert + _KERNELS


_CACHE = ModuleProgramCache(globals(), _KERNEL_NAMES, _program_source)


_EYE3_F64 = np.eye(3, dtype=np.float64)


def _identity_matrix() -> np.ndarray:
    return np.eye(3, dtype=np.float32).reshape(-1)


def _is_identity_matrix(matrix) -> bool:
    if matrix is None:
        return True
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.size != 9:
        return False
    m = arr.reshape(3, 3)
    w = float(m[2, 2])
    if not math.isfinite(w) or abs(w) <= 1e-12:
        return False
    return bool(np.allclose(m / w, _EYE3_F64, atol=1e-12, rtol=0.0))


def _gain_vector(gain, *, reverse: bool = False) -> np.ndarray:
    if gain is None:
        return np.ones(4, np.float32)
    values = [float(v) for v in gain] if isinstance(gain, (tuple, list, np.ndarray)) else [float(gain)]
    if not values:
        values = [1.0]
    while len(values) < 3:
        values.append(values[-1])
    if len(values) < 4:
        values.append(1.0)
    if reverse:
        values[0], values[2] = values[2], values[0]
    return np.asarray(values[:4], np.float32)


def is_identity_ingest(src_shape, dst_shape, matrix, gain) -> bool:
    """True when ingest is a pixel-identical copy onto the same grid.

    Requires matching height/width, an identity homography (2x3 or 3x3,
    homogeneous scale allowed) and unit per-channel exposure gain.
    """
    try:
        src_hw = tuple(src_shape[:2])
        dst_hw = tuple(dst_shape[:2])
    except TypeError:
        return False
    if len(src_hw) != 2 or len(dst_hw) != 2 or src_hw != dst_hw:
        return False
    if matrix is not None:
        try:
            arr = np.asarray(matrix, dtype=np.float64)
        except (TypeError, ValueError):
            return False
        if arr.size == 6:
            expected = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], np.float64)
            if not np.allclose(arr.reshape(2, 3), expected, atol=1e-7, rtol=0.0):
                return False
        elif arr.size == 9:
            m = arr.reshape(3, 3)
            if not np.all(np.isfinite(m)):
                return False
            w = float(m[2, 2])
            if abs(w) <= 1e-12:
                return False
            if not np.allclose(m / w, _EYE3_F64, atol=1e-7, rtol=0.0):
                return False
        else:
            return False
    if gain is None:
        return True
    try:
        values = np.asarray(gain, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return False
    if values.size > 4:
        return False
    if values.size == 0:
        return True
    return bool(np.all(np.isfinite(values))
                and np.allclose(values, 1.0, atol=1e-7, rtol=0.0))


def _gaussian_radius(sigma: float, eight_bit: bool = False) -> int:
    # GaussianBlur(ksize=(0,0)): ksize = cvRound(sigma*(3|4)*2+1)|1.
    taps = int(round((6.0 if eight_bit else 8.0) * float(sigma) + 1.0)) | 1
    return (taps - 1) // 2


def _gaussian_kernel(radius: int, sigma: float) -> np.ndarray:
    import cv2
    return cv2.getGaussianKernel(2 * radius + 1, sigma).astype(np.float32).reshape(-1)


def _dtype_tag(dtype) -> str:
    dtype = np.dtype(dtype)
    if dtype == np.uint8:
        return 'u8'
    if dtype == np.uint16:
        return 'u16'
    if dtype.kind == 'f':
        return 'f32'
    raise GpuError(f'Unsupported frame dtype {dtype}')


@dataclass
class DeviceIngestPlan:
    """Per-frame warp/exposure work handed to the resident GPU fusion kernels."""

    matrices: list = field(default_factory=list)       # 3x3 inverse homographies (crop -> source)
    crop_rect: tuple | None = None                     # (x, y, w, h) or None for the full frame
    exposure_gains: list = field(default_factory=list)
    interpolation: str = 'bicubic'
    passthrough: bool = False
    border_replicate: bool = False
    chain: GpuPostChain | None = None

    def matrix(self, index: int):
        if not self.matrices:
            return None
        return self.matrices[min(index, len(self.matrices) - 1)]

    def gain(self, index: int):
        """The photo's gain. One that was open when the plan was made is known once the raw pixels are read."""
        if not self.exposure_gains:
            return None
        gain = self.exposure_gains[min(index, len(self.exposure_gains) - 1)]
        if hasattr(gain, 'target'):
            if gain.gain is None:
                raise RuntimeError(f'Photo {index + 1} was not read before its exposure gain was needed')
            return gain.gain
        return gain

    def dst_shape(self, height: int, width: int) -> tuple:
        if self.crop_rect is None:
            return int(height), int(width)
        return int(self.crop_rect[3]), int(self.crop_rect[2])


@dataclass
class DeviceEpiloguePlan:
    """Base correction, sharpening and quantization kept on the device."""

    base_frame_index: int | None = None
    base_sigma: float = 32.0
    base_scale: int = 8
    sharpen_strength: int = 0
    out_dtype: np.dtype = np.dtype(np.uint8)
    chain: GpuPostChain | None = None
    applied: bool = False

    def out_mode(self) -> int:
        dtype = np.dtype(self.out_dtype)
        if dtype.kind == 'f':
            return 0
        return 1 if dtype == np.uint8 else 2

    def base_small_shape(self, height: int, width: int, channels: int) -> tuple:
        scale = max(1, int(self.base_scale))
        return max(1, int(height) // scale), max(1, int(width) // scale), int(channels)


def device_workspace_sizes(ingest, epilogue, height: int, width: int, channels: int,
                           code_bytes: int) -> tuple[int, ...]:
    """One entry per independent device workspace buffer, in allocation order.

    The ABC device paths ingest every frame into a shared float32 working
    plane, pack the fused codes into an encoded plane and optionally keep
    base correction + sharpening + quantization on the device.  Returns ``()``
    when the device path is off (no ingest plan or no chain).  Otherwise, with
    ``n = height * width * channels``:

    * ``n * 4`` — the float32 working plane;
    * ``n * code_bytes`` — the encoded code plane (A passes 2, C its per-sample
      input byte count);
    * ``n * out_dtype.itemsize`` — the quantized output plane, epilogue only;
    * three small planes of ``prod(base_small_shape(...)) * 4`` bytes each
      (base, fused_small, scratch), only when a base frame exists.

    Callers budget the sum against the VRAM policy and check the maximum
    against the OpenCL single-allocation limit — the sum is not one
    allocation.  The tiny Gaussian kernels and ingest matrices stay covered by
    the workspace reserve.
    """
    if ingest is None or ingest.chain is None:
        return ()
    n = int(height) * int(width) * int(channels)
    sizes = [n * 4, n * int(code_bytes)]
    if epilogue is not None:
        sizes.append(n * int(np.dtype(epilogue.out_dtype).itemsize))
        if epilogue.base_frame_index is not None:
            small = math.prod(epilogue.base_small_shape(height, width, channels)) * 4
            sizes.extend((small, small, small))
    return tuple(sizes)


class GpuPostChain(GpuBase):
    """Device-resident ingest -> exposure-mean -> epilogue chain with transfer counters."""

    def __init__(self):
        self.frame_uploads = 0
        self.frames_seen = 0
        self.epilogue_uploads = 0
        self.readbacks = 0
        self.epilogue_applied = False
        self._init_device(_CACHE, 'OpenCL GPU post', min_local=_LOCAL_MEM)

    @property
    def gpu_upload_count_per_frame(self) -> float:
        """Raw-frame uploads per ingested frame (1.0 on the zero-roundtrip path)."""
        return self.frame_uploads / self.frames_seen if self.frames_seen else 0.0

    @property
    def gpu_readback_count(self) -> int:
        """Host readbacks issued by this chain (1 for a whole render)."""
        return self.readbacks

    def _ensure_device(self):
        if getattr(self, 'ctx', None) is None:
            self._init_device(_CACHE, 'OpenCL GPU post', min_local=_LOCAL_MEM)

    def _run_on(self, queue, kernel, gsize, *args, lsize=None, wait_for=None):
        """Enqueue on the caller's queue so A/B/C and the chain stay ordered."""
        return _enqueue_kernel(kernel, queue if queue is not None else self.q,
                               gsize if isinstance(gsize, tuple) else (gsize,),
                               (lsize,) if isinstance(lsize, int) else lsize, *args,
                               wait_for=wait_for, pad=lsize is None)

    def ingest_to_device_buffer(self, queue, src_dev_buf, dst_dev_buf, *,
                                src_shape, dst_shape, src_dtype,
                                matrix=None, gain=None, interpolation='bicubic',
                                reverse_gain=False, border_replicate=False, wait_for=None):
        """Warp + expose + normalize one raw device frame into a working buffer.

        ``src_dev_buf`` holds the raw frame already uploaded to this chain's
        context; ``dst_dev_buf`` is the float32 fusion working buffer.  Nothing
        crosses PCIe and no NumPy array is accepted or returned.
        """
        self._ensure_device()
        src_dtype = np.dtype(src_dtype)
        height, width, channels = (int(v) for v in src_shape)
        dst_height, dst_width = (int(v) for v in dst_shape)
        if channels < 1 or channels > _MAX_CHANNELS:
            raise GpuError(f'Unsupported channel count {channels}')
        if height == dst_height and width == dst_width and _is_identity_matrix(matrix):
            peak = 1.0 if src_dtype.kind == 'f' else float(np.iinfo(src_dtype).max)
            gain_vec = _gain_vector(gain, reverse=bool(reverse_gain and channels == 3)) / np.float32(peak)
            n_pixels = height * width
            event = self._run_on(
                queue, self.k[f'k_opencl_ingest_identity_{_dtype_tag(src_dtype)}'], (n_pixels,),
                src_dev_buf, dst_dev_buf, gain_vec, np.uint64(n_pixels), np.int32(channels),
                np.float32(1.0), wait_for=wait_for)
            self.frames_seen += 1
            return event
        if interpolation == 'lanczos' and matrix is not None and src_dtype in (np.uint8, np.uint16) \
                and 1 <= channels <= _MAX_CHANNELS:
            # Exact Lanczos4: device warp + exposure into the [0, 1] working plane.
            peak = float(np.iinfo(np.dtype(src_dtype)).max)
            gain_vec = _gain_vector(gain, reverse=bool(reverse_gain and channels == 3)) / np.float32(peak)
            from fusion_methods._openfocus_gpu_lanczos import run_lanczos_ingest
            event = run_lanczos_ingest(self, queue, src_dev_buf, dst_dev_buf,
                                       src_shape=src_shape, dst_shape=dst_shape, src_dtype=src_dtype,
                                       matrix=matrix, gain=gain_vec, hi=np.float32(1.0),
                                       border_replicate=border_replicate, wait_for=wait_for)
            self.frames_seen += 1
            return event
        matrix_arr = np.ascontiguousarray(np.asarray(
            _identity_matrix() if matrix is None else matrix, np.float32)).reshape(-1)
        if matrix_arr.size != 9:
            raise GpuError('ingest matrix must be a 3x3 homography')
        m_buf = self._buffer(36, self.mf.READ_ONLY | self.mf.COPY_HOST_PTR, hostbuf=matrix_arr)
        try:
            # Normalize the raw integer range into [0, 1] on the way through.
            peak = 1.0 if src_dtype.kind == 'f' else float(np.iinfo(src_dtype).max)
            gain_vec = _gain_vector(gain, reverse=bool(reverse_gain and channels == 3)) / np.float32(peak)
            event = self._run_on(
                queue, self.k[f'k_opencl_ingest_{_dtype_tag(src_dtype)}'], (dst_width, dst_height),
                src_dev_buf, dst_dev_buf, m_buf, gain_vec,
                np.int32(height), np.int32(width), np.int32(channels),
                np.int32(dst_width), np.int32(dst_height),
                np.int32(0 if interpolation == 'linear' else 1), np.float32(1.0),
                np.int32(1 if border_replicate else 0),
                wait_for=wait_for)
            self.frames_seen += 1
            return event
        finally:
            self._release_buffer(m_buf)

    def pack_to_codes(self, queue, src_dev_buf, dst_dev_buf, *, pixels, channels,
                      dtype=np.uint8, reverse=False, wait_for=None):
        """Quantize the normalized working buffer back to the A/B/C code layout."""
        self._ensure_device()
        tag = 'u8' if np.dtype(dtype) == np.uint8 else 'u16'
        return self._run_on(queue, self.k[f'k_pack_{tag}'], (int(pixels),),
                            src_dev_buf, dst_dev_buf, np.uint64(pixels), np.int32(channels),
                            np.int32(1 if reverse else 0), wait_for=wait_for)

    def pack_identity_to_codes(self, queue, src_dev_buf, dst_dev_buf, *, pixels, channels,
                               dtype=np.uint8, gain=None, reverse=False, wait_for=None):
        """Direct 1-tap exposure + optional BGR swap directly into ``dst_dev_buf``."""
        self._ensure_device()
        src_dtype = np.dtype(dtype)
        tag = 'u8' if src_dtype == np.uint8 else 'u16'
        gain_vec = _gain_vector(gain, reverse=bool(reverse and channels == 3))
        event = self._run_on(
            queue, self.k[f'k_opencl_pack_identity_{tag}'], (int(pixels),),
            src_dev_buf, dst_dev_buf, gain_vec, np.uint64(pixels), np.int32(channels),
            np.int32(1 if reverse else 0), wait_for=wait_for)
        self.frames_seen += 1
        return event

    def _area_downsample(self, queue, src_buf, dst_buf, height, width, channels,
                         scale=8, *, value_scale=1.0, reverse=False, wait_for=None):
        """Exact INTER_AREA 1/scale downsample as two coalesced device passes."""
        height, width, channels = int(height), int(width), int(channels)
        small_w = max(1, width // int(scale))
        small_h = max(1, height // int(scale))
        tmp = self._buffer(max(1, height * small_w * channels * 4), self.mf.READ_WRITE)
        try:
            event = self._run_on(queue, self.k['k_area_h'],
                                 (((small_w + 31) // 32) * 256, height, channels),
                                 src_buf, tmp,
                                 np.int32(height), np.int32(width), np.int32(channels),
                                 np.int32(small_w), np.int32(1 if reverse else 0),
                                 lsize=(256, 1, 1), wait_for=wait_for)
            return self._run_on(queue, self.k['k_area_v'],
                                (small_w, small_h, channels), tmp, dst_buf,
                                np.int32(height), np.int32(width), np.int32(channels),
                                np.int32(small_h), np.int32(small_w),
                                np.float32(value_scale), wait_for=[event])
        finally:
            self._release_buffer(tmp)

    def downsample_base_on_device(self, queue, frame_dev_buf, base_small_dev_buf,
                                  height, width, channels, scale=8, *, value_scale=1.0,
                                  reverse=False, wait_for=None):
        """Queue the 1/scale area downsample of the base frame, no readback."""
        self._ensure_device()
        return self._area_downsample(queue, frame_dev_buf, base_small_dev_buf,
                                     height, width, channels, scale,
                                     value_scale=value_scale, reverse=reverse, wait_for=wait_for)

    def ingest_and_capture_base(
        self, queue, src_dev_buf, dst_dev_buf, *,
        src_shape, dst_shape, src_dtype, matrix, gain=None,
        interpolation: str = 'lanczos', reverse_rgb: bool = False,
        border_replicate: bool = False, wait_for=None, base_small_dev_buf=None, base_scale: int = 8,
        base_value_scale: float = 255.0,
    ):
        """Ingest one raw frame and optionally capture its downsampled base in matching channel order.

        Keeps ``reverse_gain`` and base-downsample ``reverse`` coupled to one
        ``reverse_rgb`` flag so direct-RGB TIFFs cannot invert R/B channels.
        """
        rev = bool(reverse_rgb)
        self.note_frame_upload()
        event = self.ingest_to_device_buffer(
            queue, src_dev_buf, dst_dev_buf,
            src_shape=src_shape, dst_shape=dst_shape,
            src_dtype=src_dtype, matrix=matrix, gain=gain,
            interpolation=interpolation, reverse_gain=rev,
            border_replicate=border_replicate, wait_for=wait_for,
        )
        if base_small_dev_buf is not None:
            height, width = int(dst_shape[0]), int(dst_shape[1])
            channels = int(src_shape[2]) if len(src_shape) == 3 else 1
            self.downsample_base_on_device(
                queue, dst_dev_buf, base_small_dev_buf, height, width, channels,
                scale=base_scale, value_scale=base_value_scale, reverse=rev,
            )
        return event

    def apply_epilogue_on_device(self, queue, fused_dev_buf, base_small_dev_buf,
                                 out_dev_buf, *, height, width, channels,
                                 sigma=32.0, scale=8, sharpen_strength=0,
                                 out_dtype=np.uint8, wait_for=None):
        """Base-correct + sharpen + quantize ``fused_dev_buf`` in place on the device."""
        self._ensure_device()
        height, width, channels = int(height), int(width), int(channels)
        out_mode = (0 if np.dtype(out_dtype).kind == 'f'
                    else (1 if np.dtype(out_dtype) == np.uint8 else 2))
        small_w, small_h = max(1, width // int(scale)), max(1, height // int(scale))
        fused_small = scratch = kern_buf = sharpen_buf = None
        wait = wait_for
        try:
            has_delta = base_small_dev_buf is not None
            if has_delta:
                fused_small = self._buffer(small_w * small_h * channels * 4, self.mf.READ_WRITE)
                scratch = self._buffer(small_w * small_h * channels * 4, self.mf.READ_WRITE)
                sigma_small = float(sigma) / int(scale)
                radius = _gaussian_radius(sigma_small)
                kern = _gaussian_kernel(radius, sigma_small)
                kern_buf = self._buffer(kern.nbytes, self.mf.READ_ONLY | self.mf.COPY_HOST_PTR,
                                        hostbuf=kern)
                gsize_down = (small_w, small_h, channels)
                self._area_downsample(queue, fused_dev_buf, fused_small,
                                      height, width, channels, scale, wait_for=wait)
                for src in (fused_small, base_small_dev_buf):
                    self._run_on(queue, self.k['k_blur_h'], gsize_down, src, scratch, kern_buf,
                                 np.int32(radius), np.int32(small_h), np.int32(small_w),
                                 np.int32(channels))
                    self._run_on(queue, self.k['k_blur_v'], gsize_down, scratch, src, kern_buf,
                                 np.int32(radius), np.int32(small_h), np.int32(small_w),
                                 np.int32(channels))
                self._run_on(queue, self.k['k_delta'], (small_w * small_h * channels,),
                             base_small_dev_buf, fused_small,
                             np.int32(small_w * small_h * channels))
            amount = 0.0 if not sharpen_strength else float(sharpen_strength) / 200.0
            if not has_delta and amount == 0.0:
                total_samples = height * width * channels
                event = self._run_on(
                    queue, self.k[_FLAT_EPILOGUE_KERNELS[out_mode]], (total_samples,),
                    fused_dev_buf, out_dev_buf, np.uint64(total_samples), wait_for=wait)
                self.epilogue_applied = True
                return event
            sharpen_taps = np.zeros(2 * _HALO + 1, np.float32)
            if amount:
                radius_s = _gaussian_radius(1.0, eight_bit=False)
                sharpen_taps[_HALO - radius_s:_HALO + radius_s + 1] = _gaussian_kernel(radius_s, 1.0)
            sharpen_buf = self._buffer(sharpen_taps.nbytes,
                                       self.mf.READ_ONLY | self.mf.COPY_HOST_PTR,
                                       hostbuf=sharpen_taps)
            event = self._run_on(
                queue, self.k[_EPILOGUE_KERNELS[out_mode]],
                (int(math.ceil(width / _TILE)) * _TILE, int(math.ceil(height / _TILE)) * _TILE),
                fused_dev_buf, fused_small if has_delta else out_dev_buf, out_dev_buf,
                sharpen_buf,
                np.int32(height), np.int32(width), np.int32(channels),
                np.int32(small_h), np.int32(small_w),
                np.float32(small_w / width), np.float32(small_h / height),
                np.int32(1 if has_delta else 0), np.float32(amount),
                lsize=(_TILE, _TILE))
            self.epilogue_applied = True
            return event
        finally:
            for buf in (fused_small, scratch, kern_buf, sharpen_buf):
                self._release_buffer(buf)

    def note_frame_upload(self):
        """Record one raw-frame upload feeding :meth:`ingest_to_device_buffer`."""
        self.frame_uploads += 1

    def ingest_one(self, frame, matrix=None, gain=None, *, interpolation='linear',
                   clamp_max=255.0, should_cancel=None):
        """Upload one frame once, warp/expose it on the device and read it back.

        ``matrix`` maps destination pixels to source pixels, i.e. the inverse
        of the matrix handed to ``cv2.warpPerspective``.
        """
        self._ensure_device()
        frame = np.ascontiguousarray(frame)
        height, width = frame.shape[:2]
        channels = 1 if frame.ndim == 2 else int(frame.shape[2])
        if channels < 1 or channels > _MAX_CHANNELS:
            raise GpuError(f'Unsupported channel count {channels}')
        output = [None]

        def body(wrap_cb):
            _check_cancel(should_cancel)
            src_buf = self._buffer(max(1, frame.nbytes), self.mf.READ_ONLY | self.mf.COPY_HOST_PTR,
                                   hostbuf=frame)
            dst_buf = self._buffer(height * width * channels * 4, self.mf.READ_WRITE)
            matrix_arr = np.ascontiguousarray(np.asarray(
                _identity_matrix() if matrix is None else matrix, np.float32)).reshape(-1)
            m_buf = self._buffer(36, self.mf.READ_ONLY | self.mf.COPY_HOST_PTR, hostbuf=matrix_arr)
            out = np.empty((height, width, channels) if frame.ndim == 3 else (height, width), np.float32)
            try:
                self.cl.enqueue_copy(self.q, src_buf, frame)
                self._run(self.k[f'k_opencl_ingest_{_dtype_tag(frame.dtype)}'], (width, height),
                          src_buf, dst_buf, m_buf, _gain_vector(gain),
                          np.int32(height), np.int32(width), np.int32(channels),
                          np.int32(width), np.int32(height),
                          np.int32(0 if interpolation == 'linear' else 1), np.float32(clamp_max),
                          np.int32(0))
                self.frame_uploads += 1
                self.cl.enqueue_copy(self.q, out, dst_buf)
                self.q.finish()
                self.readbacks += 1
                output[0] = out
            finally:
                self._release_buffer(src_buf)
                self._release_buffer(dst_buf)
                self._release_buffer(m_buf)
            return None

        self._execute_locked(should_cancel, body, 'OpenCL GPU post')
        return output[0]

    def run(self, frames=(), *, matrices=None, gains=None, interpolation='linear',
            fused=None, base=None, sigma=32.0, scale=8, sharpen_strength=None,
            out_dtype=np.float32, clamp_max=255.0, should_cancel=None):
        """Ingest ``frames`` (once each), reduce their means and optionally run the epilogue.

        Returns ``(means, output)`` where ``means`` holds one float32 mean per
        ingested frame and ``output`` is the epilogue result (or ``None``).  The
        fused output is read back exactly once.
        """
        self._ensure_device()
        frames = [np.asarray(frame) for frame in frames]
        if frames:
            height, width = frames[0].shape[:2]
            channels = 1 if frames[0].ndim == 2 else int(frames[0].shape[2])
            if any(frame.shape != frames[0].shape for frame in frames):
                raise GpuError('ingest frames must share one shape')
        else:
            height = width = channels = 0
        if fused is not None:
            fused = np.asarray(fused)
            if frames and fused.shape[:2] != frames[0].shape[:2]:
                raise GpuError('fused output shape does not match the ingested frames')
            height, width = fused.shape[:2]
            channels = 1 if fused.ndim == 2 else int(fused.shape[2])
        if channels < 1 or channels > _MAX_CHANNELS:
            raise GpuError(f'Unsupported channel count {channels}')
        out_mode = 0 if out_dtype is None or np.dtype(out_dtype).kind == 'f' else (
            1 if np.dtype(out_dtype) == np.uint8 else 2)
        mean_out = np.zeros(len(frames), np.float32)
        output = [None]

        def body(wrap_cb):
            if frames:
                mats = matrices if matrices is not None else [_identity_matrix()] * len(frames)
                gs = gains if gains is not None else [None] * len(frames)
                src_bytes = max(1, frames[0].nbytes)
                work_elements = height * width * channels
                work_buf = self._buffer(max(1, work_elements * 4), self.mf.READ_WRITE)
                src_buf = self._buffer(src_bytes, self.mf.READ_ONLY)
                wg = 256
                groups = max(1, min(1024, (work_elements + wg - 1) // wg))
                partials = self._buffer(groups * 4, self.mf.READ_WRITE)
                try:
                    for index, frame in enumerate(frames):
                        _check_cancel(should_cancel)
                        frame = np.ascontiguousarray(frame)
                        self.cl.enqueue_copy(self.q, src_buf, frame)
                        matrix = np.ascontiguousarray(np.asarray(mats[index], np.float32)).reshape(-1)
                        m_buf = self._buffer(36, self.mf.READ_ONLY | self.mf.COPY_HOST_PTR, hostbuf=matrix)
                        gain = _gain_vector(gs[index])
                        self._run(self.k[f'k_opencl_ingest_{_dtype_tag(frame.dtype)}'], (width, height),
                                  src_buf, work_buf, m_buf, gain,
                                  np.int32(frame.shape[0]), np.int32(frame.shape[1]), np.int32(channels),
                                  np.int32(width), np.int32(height),
                                  np.int32(0 if interpolation == 'linear' else 1), np.float32(clamp_max),
                                  np.int32(0))
                        self.frame_uploads += 1
                        self._run(self.k['k_opencl_exposure_mean'], (wg * groups,), work_buf, partials,
                                  self.cl.LocalMemory(wg * 4), np.int32(work_elements), lsize=wg)
                        sums = np.empty(groups, np.float32)
                        self.cl.enqueue_copy(self.q, sums, partials)
                        self.q.finish()
                        mean_out[index] = math.fsum(float(v) for v in sums) / work_elements
                        self._release_buffer(m_buf)
                finally:
                    self._release_buffer(src_buf)
                    self._release_buffer(work_buf)
                    self._release_buffer(partials)
            if fused is not None:
                output[0] = self._epilogue(fused, base, sigma=sigma, scale=scale,
                                          sharpen_strength=sharpen_strength, out_mode=out_mode,
                                          should_cancel=should_cancel)
            return None

        self._execute_locked(should_cancel, body, 'OpenCL GPU post')
        return mean_out, output[0]

    def _epilogue(self, fused, base, *, sigma, scale, sharpen_strength, out_mode, should_cancel):
        fused = np.ascontiguousarray(fused.astype(np.float32, copy=False))
        height, width = fused.shape[:2]
        channels = 1 if fused.ndim == 2 else int(fused.shape[2])
        shape = (height, width, channels) if fused.ndim == 3 else (height, width)
        small_w, small_h = max(1, width // scale), max(1, height // scale)
        out_dtype = np.float32 if out_mode == 0 else (np.uint8 if out_mode == 1 else np.uint16)
        out_host = np.empty(shape, out_dtype)
        fused_buf = self._buffer(fused.nbytes, self.mf.READ_ONLY)
        out_buf = self._buffer(max(1, int(out_host.nbytes)),
                               self.mf.READ_WRITE if out_mode == 0 else self.mf.WRITE_ONLY)
        self.cl.enqueue_copy(self.q, fused_buf, fused)
        fused_small = base_small = scratch = kern_buf = sharpen_buf = None
        try:
            has_delta = base is not None
            if has_delta:
                fused_small = self._buffer(small_w * small_h * channels * 4, self.mf.READ_WRITE)
                base_small = self._buffer(small_w * small_h * channels * 4, self.mf.READ_WRITE)
                scratch = self._buffer(small_w * small_h * channels * 4, self.mf.READ_WRITE)
                sigma_small = float(sigma) / scale
                radius = _gaussian_radius(sigma_small)
                kern = _gaussian_kernel(radius, sigma_small)
                kern_buf = self._buffer(kern.nbytes, self.mf.READ_ONLY | self.mf.COPY_HOST_PTR, hostbuf=kern)
                gsize_down = (small_w, small_h, channels)
                self._area_downsample(self.q, fused_buf, fused_small,
                                      height, width, channels, scale)
                base_arr = np.asarray(base, np.float32)
                if base_arr.shape[:2] != (height, width):
                    raise GpuError('base image shape does not match the fused output')
                if base_arr.ndim == 2 and channels > 1:
                    base_arr = base_arr[..., None]
                if base_arr.ndim == 3 and channels == 1:
                    base_arr = base_arr[..., 0]
                if base_arr.shape[2:] != fused.shape[2:]:
                    raise GpuError('base image channels do not match the fused output')
                base_arr = np.ascontiguousarray(base_arr)
                base_buf = self._buffer(base_arr.nbytes, self.mf.READ_ONLY)
                self.cl.enqueue_copy(self.q, base_buf, base_arr)
                self.epilogue_uploads += 1
                self._area_downsample(self.q, base_buf, base_small,
                                      height, width, channels, scale)
                self._release_buffer(base_buf)
                for src in (fused_small, base_small):
                    self._run(self.k['k_blur_h'], gsize_down, src, scratch, kern_buf, np.int32(radius),
                              np.int32(small_h), np.int32(small_w), np.int32(channels))
                    self._run(self.k['k_blur_v'], gsize_down, scratch, src, kern_buf, np.int32(radius),
                              np.int32(small_h), np.int32(small_w), np.int32(channels))
                self._run(self.k['k_delta'], (small_w * small_h * channels,),
                          base_small, fused_small, np.int32(small_w * small_h * channels))
            amount = 0.0 if not sharpen_strength else float(sharpen_strength) / 200.0
            if not has_delta and amount == 0.0:
                total_samples = height * width * channels
                self._run(self.k[_FLAT_EPILOGUE_KERNELS[out_mode]], (total_samples,),
                          fused_buf, out_buf, np.uint64(total_samples))
            else:
                sharpen_taps = np.zeros(2 * _HALO + 1, np.float32)
                if amount:
                    radius_s = _gaussian_radius(1.0, eight_bit=False)
                    sharpen_taps[_HALO - radius_s:_HALO + radius_s + 1] = _gaussian_kernel(radius_s, 1.0)
                sharpen_buf = self._buffer(sharpen_taps.nbytes, self.mf.READ_ONLY | self.mf.COPY_HOST_PTR,
                                           hostbuf=sharpen_taps)
                self._run(self.k[_EPILOGUE_KERNELS[out_mode]],
                          (int(math.ceil(width / _TILE)) * _TILE, int(math.ceil(height / _TILE)) * _TILE),
                          fused_buf, fused_small if has_delta else out_buf, out_buf,
                          sharpen_buf,
                          np.int32(height), np.int32(width), np.int32(channels),
                          np.int32(small_h), np.int32(small_w),
                          np.float32(small_w / width), np.float32(small_h / height),
                          np.int32(1 if has_delta else 0), np.float32(amount),
                          lsize=(_TILE, _TILE))
            self.cl.enqueue_copy(self.q, out_host, out_buf)
            self.q.finish()
            self.readbacks += 1
            return out_host
        finally:
            for buf in (fused_buf, out_buf, fused_small, base_small, scratch, kern_buf, sharpen_buf):
                self._release_buffer(buf)


def base_correction(fused, base=None, *, sigma=32.0, scale=8, sharpen_strength=None,
                    out_dtype=np.float32, should_cancel=None, chain=None):
    """GPU ``base_correct`` (+ optional sharpen/quantize) with one readback."""
    chain = chain if chain is not None else GpuPostChain()
    return chain.run(fused=fused, base=base, sigma=sigma, scale=scale,
                     sharpen_strength=sharpen_strength, out_dtype=out_dtype,
                     should_cancel=should_cancel)[1]


def invalidate(context=None):
    _CACHE.invalidate(context)
