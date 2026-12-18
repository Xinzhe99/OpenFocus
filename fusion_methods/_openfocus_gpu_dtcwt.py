"""OpenCL GPU fusion for DTCWT (Dual-Tree Complex Wavelet Transform) fusion."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fusion_methods import _frame_prefetch
from fusion_methods._gpu_ingest_helper import (
    ingest_passthrough_active,
    ingest_raw_upload_bytes,
    ingest_workspace_bytes,
    prepare_raw_ingest_upload,
    run_device_ingest,
)
from fusion_methods._openfocus_gpu import _alloc_upload_ring, _rw_buf
from fusion_methods._openfocus_gpu_base import (
    _CL_PIXEL_LOAD_PRELUDE,
    _WORKSPACE_RESERVE_BYTES,
    GpuBase,
    GpuError,
    ModuleProgramCache,
    _SlotRing,
    _admit_workspace,
    _check_float_frame,
    _compute_ping_pong,
    _get_transfer_queue,
    _release_buffers,
    _source_staging_bytes_common,
    _upload_kind,
)
from fusion_methods.openfocus_ab import _check_cancel
from utils.image_utils import fuse_output_dtype

_DTCWT_K = _CL_PIXEL_LOAD_PRELUDE + r'''
#define INV_SQRT2 0.7071067811865476f
#define SQRT_HALF 0.7071067811865476f

__constant float c_h0o[5] = {-0.05f, 0.25f, 0.6f, 0.25f, -0.05f};
__constant float c_h1o[7] = {
    0.010714285714285713f, -0.05357142857142857f, -0.26071428571428573f,
    0.6071428571428571f, -0.26071428571428573f, -0.05357142857142857f, 0.010714285714285713f
};
__constant float c_g0o[7] = {
    -0.010714285714285713f, -0.05357142857142857f, 0.26071428571428573f,
    0.6071428571428571f, 0.26071428571428573f, -0.05357142857142857f, -0.010714285714285713f
};
__constant float c_g1o[5] = {-0.05f, -0.25f, 0.6f, -0.25f, -0.05f};
__constant float c_h0a[10] = {
    0.051130405283831656f, -0.013975370246888838f, -0.10983605166597087f,
    0.26383956105893763f, 0.7666284677930372f, 0.5636557101270515f,
    0.0008736226952170968f, -0.1002312195074762f, -0.0016896812725281543f, -0.006181881892116438f
};
__constant float c_h0b[10] = {
    -0.006181881892116438f, -0.0016896812725281543f, -0.1002312195074762f,
    0.0008736226952170968f, 0.5636557101270515f, 0.7666284677930372f,
    0.26383956105893763f, -0.10983605166597087f, -0.013975370246888838f, 0.051130405283831656f
};
__constant float c_h1a[10] = {
    -0.006181881892116438f, 0.0016896812725281543f, -0.1002312195074762f,
    -0.0008736226952170968f, 0.5636557101270515f, -0.7666284677930372f,
    0.26383956105893763f, 0.10983605166597087f, -0.013975370246888838f, -0.051130405283831656f
};
__constant float c_h1b[10] = {
    -0.051130405283831656f, -0.013975370246888838f, 0.10983605166597087f,
    0.26383956105893763f, -0.7666284677930372f, 0.5636557101270515f,
    -0.0008736226952170968f, -0.1002312195074762f, 0.0016896812725281543f, -0.006181881892116438f
};
__constant float c_gauss13[13] = {
    8.922106644604355e-05f, 0.0010281965369358659f, 0.007597402203828096f,
    0.03599434718489647f, 0.10934117436408997f, 0.21296752989292145f, 0.2659642696380615f,
    0.21296752989292145f, 0.10934117436408997f, 0.03599434718489647f,
    0.007597402203828096f, 0.0010281965369358659f, 8.922106644604355e-05f
};

static inline int reflect_pad4_idx(int i, int orig_n, int pad_n, int extra) {
    int j = reflect_idx(i, pad_n);
    return extra ? clamp(j - 1, 0, orig_n - 1) : j;
}

static inline void emit_orient_pair(float a, float b, float cc, float d,
                                    float2* out_pos, float2* out_neg) {
    a *= INV_SQRT2; b *= INV_SQRT2; cc *= INV_SQRT2; d *= INV_SQRT2;
    *out_pos = (float2)(a - d, b + cc);
    *out_neg = (float2)(a + d, b - cc);
}

#define DEFINE_EXTRACT_LUMA(NAME, SRC_T, CONV_FN) \
__kernel void NAME(__global const SRC_T* src, __global float* dst, \
                   const int orig_h, const int orig_w, const int r0, const int c0, const int C) { \
    int x = get_global_id(0), y = get_global_id(1); \
    if (x >= c0 || y >= r0) return; \
    size_t pos = (size_t)min(y, orig_h - 1) * (size_t)orig_w + (size_t)min(x, orig_w - 1); \
    float luma; \
    if (C == 1) { float v = CONV_FN(src[pos]); luma = 0.299f * v + 0.587f * v + 0.114f * v; } \
    else { \
        size_t base = pos * (size_t)C; \
        luma = 0.299f * CONV_FN(src[base + 2]) + 0.587f * CONV_FN(src[base + 1]) + 0.114f * CONV_FN(src[base]); \
    } \
    dst[(size_t)y * (size_t)c0 + (size_t)x] = luma; \
}

#define DEFINE_EXTRACT_CHAN(NAME, SRC_T, CONV_FN) \
__kernel void NAME(__global const SRC_T* src, __global float* dst, const int orig_h, const int orig_w, \
                   const int r0, const int c0, const int C, const int src_ch) { \
    int x = get_global_id(0), y = get_global_id(1); \
    if (x >= c0 || y >= r0) return; \
    size_t pos = (size_t)min(y, orig_h - 1) * (size_t)orig_w + (size_t)min(x, orig_w - 1); \
    dst[(size_t)y * (size_t)c0 + (size_t)x] = CONV_FN(src[pos * (size_t)C + (size_t)src_ch]); \
}

DEFINE_EXTRACT_LUMA(dtcwt_extract_luma_u8, uchar, CL_CONV_U8_01)
DEFINE_EXTRACT_LUMA(dtcwt_extract_luma_u16, ushort, CL_CONV_U16_01)
DEFINE_EXTRACT_LUMA(dtcwt_extract_luma_f32, float, CL_CONV_F32_01)
DEFINE_EXTRACT_CHAN(dtcwt_extract_chan_u8, uchar, CL_CONV_U8_01)
DEFINE_EXTRACT_CHAN(dtcwt_extract_chan_u16, ushort, CL_CONV_U16_01)
DEFINE_EXTRACT_CHAN(dtcwt_extract_chan_f32, float, CL_CONV_F32_01)

__kernel void dtcwt_colfilter_v_pair(__global const float* src, __global float* lo, __global float* hi,
                                     const int r, const int c) {
    int x = get_global_id(0), y = get_global_id(1);
    if (x >= c || y >= r) return;
    float s0, s1, s2, s3, s4, s5, s6;
    size_t cs = (size_t)c, bx = (size_t)x, pos = (size_t)y * cs + bx;
    if (y >= 3 && y < r - 3) {
        s0 = src[pos - 3 * cs]; s1 = src[pos - 2 * cs]; s2 = src[pos - cs]; s3 = src[pos];
        s4 = src[pos + cs]; s5 = src[pos + 2 * cs]; s6 = src[pos + 3 * cs];
    } else {
        s0 = src[(size_t)reflect_idx(y - 3, r) * cs + bx]; s1 = src[(size_t)reflect_idx(y - 2, r) * cs + bx];
        s2 = src[(size_t)reflect_idx(y - 1, r) * cs + bx]; s3 = src[pos];
        s4 = src[(size_t)reflect_idx(y + 1, r) * cs + bx]; s5 = src[(size_t)reflect_idx(y + 2, r) * cs + bx];
        s6 = src[(size_t)reflect_idx(y + 3, r) * cs + bx];
    }
    lo[pos] = s5 * c_h0o[0] + s4 * c_h0o[1] + s3 * c_h0o[2] + s2 * c_h0o[3] + s1 * c_h0o[4];
    hi[pos] = s6 * c_h1o[0] + s5 * c_h1o[1] + s4 * c_h1o[2] + s3 * c_h1o[3]
            + s2 * c_h1o[4] + s1 * c_h1o[5] + s0 * c_h1o[6];
}

__kernel void dtcwt_colfilter_h5(__global const float* src, __global float* dst,
                                   const int r, const int c, const int use_h0) {
    int x = get_global_id(0), y = get_global_id(1);
    if (x >= c || y >= r) return;
    __constant const float* h = use_h0 ? c_h0o : c_g1o;
    size_t row = (size_t)y * (size_t)c;
    if (x >= 2 && x < c - 2) {
        dst[row + x] = src[row + x + 2] * h[0] + src[row + x + 1] * h[1] + src[row + x] * h[2]
                     + src[row + x - 1] * h[3] + src[row + x - 2] * h[4];
    } else {
        dst[row + x] = src[row + reflect_idx(x + 2, c)] * h[0] + src[row + reflect_idx(x + 1, c)] * h[1]
                     + src[row + x] * h[2] + src[row + reflect_idx(x - 1, c)] * h[3]
                     + src[row + reflect_idx(x - 2, c)] * h[4];
    }
}

static inline float dot5_rev(float s4, float s3, float s2, float s1, float s0) {
    return s4 * c_h0o[0] + s3 * c_h0o[1] + s2 * c_h0o[2] + s1 * c_h0o[3] + s0 * c_h0o[4];
}

static inline float dot7_rev(float s6, float s5, float s4, float s3, float s2, float s1, float s0) {
    return s6 * c_h1o[0] + s5 * c_h1o[1] + s4 * c_h1o[2] + s3 * c_h1o[3]
         + s2 * c_h1o[4] + s1 * c_h1o[5] + s0 * c_h1o[6];
}

static inline float conv5_row(__global const float* row, int x, int c) {
    if (x >= 2 && x < c - 2) return dot5_rev(row[x + 2], row[x + 1], row[x], row[x - 1], row[x - 2]);
    return dot5_rev(row[reflect_idx(x + 2, c)], row[reflect_idx(x + 1, c)], row[x],
                    row[reflect_idx(x - 1, c)], row[reflect_idx(x - 2, c)]);
}

static inline float conv7_row(__global const float* row, int x, int c) {
    if (x >= 3 && x < c - 3)
        return dot7_rev(row[x + 3], row[x + 2], row[x + 1], row[x], row[x - 1], row[x - 2], row[x - 3]);
    return dot7_rev(row[reflect_idx(x + 3, c)], row[reflect_idx(x + 2, c)], row[reflect_idx(x + 1, c)],
                    row[x], row[reflect_idx(x - 1, c)], row[reflect_idx(x - 2, c)], row[reflect_idx(x - 3, c)]);
}

static inline void eval_level0_6orient(__global const float* lo, __global const float* hi,
                                       int qx, int qy, int c0, float2 out_z[6]) {
    size_t row0 = (size_t)(2 * qy) * (size_t)c0, row1 = row0 + (size_t)c0;
    int cx = 2 * qx;
    if (cx >= 3 && cx + 4 < c0) {
        __global const float *lt = lo + row0 + (cx - 3), *lb = lo + row1 + (cx - 3);
        __global const float *ht = hi + row0 + (cx - 3), *hb = hi + row1 + (cx - 3);
        float lt0=lt[0], lt1=lt[1], lt2=lt[2], lt3=lt[3], lt4=lt[4], lt5=lt[5], lt6=lt[6], lt7=lt[7];
        float lb0=lb[0], lb1=lb[1], lb2=lb[2], lb3=lb[3], lb4=lb[4], lb5=lb[5], lb6=lb[6], lb7=lb[7];
        float ht0=ht[0], ht1=ht[1], ht2=ht[2], ht3=ht[3], ht4=ht[4], ht5=ht[5], ht6=ht[6], ht7=ht[7];
        float hb0=hb[0], hb1=hb[1], hb2=hb[2], hb3=hb[3], hb4=hb[4], hb5=hb[5], hb6=hb[6], hb7=hb[7];
        emit_orient_pair(dot5_rev(ht5, ht4, ht3, ht2, ht1), dot5_rev(ht6, ht5, ht4, ht3, ht2),
                         dot5_rev(hb5, hb4, hb3, hb2, hb1), dot5_rev(hb6, hb5, hb4, hb3, hb2), &out_z[0], &out_z[5]);
        emit_orient_pair(dot7_rev(lt6, lt5, lt4, lt3, lt2, lt1, lt0), dot7_rev(lt7, lt6, lt5, lt4, lt3, lt2, lt1),
                         dot7_rev(lb6, lb5, lb4, lb3, lb2, lb1, lb0), dot7_rev(lb7, lb6, lb5, lb4, lb3, lb2, lb1),
                         &out_z[2], &out_z[3]);
        emit_orient_pair(dot7_rev(ht6, ht5, ht4, ht3, ht2, ht1, ht0), dot7_rev(ht7, ht6, ht5, ht4, ht3, ht2, ht1),
                         dot7_rev(hb6, hb5, hb4, hb3, hb2, hb1, hb0), dot7_rev(hb7, hb6, hb5, hb4, hb3, hb2, hb1),
                         &out_z[1], &out_z[4]);
    } else {
        __global const float *lt = lo + row0, *lb = lo + row1, *ht = hi + row0, *hb = hi + row1;
        emit_orient_pair(conv5_row(ht, cx, c0), conv5_row(ht, cx + 1, c0),
                         conv5_row(hb, cx, c0), conv5_row(hb, cx + 1, c0), &out_z[0], &out_z[5]);
        emit_orient_pair(conv7_row(lt, cx, c0), conv7_row(lt, cx + 1, c0),
                         conv7_row(lb, cx, c0), conv7_row(lb, cx + 1, c0), &out_z[2], &out_z[3]);
        emit_orient_pair(conv7_row(ht, cx, c0), conv7_row(ht, cx + 1, c0),
                         conv7_row(hb, cx, c0), conv7_row(hb, cx + 1, c0), &out_z[1], &out_z[4]);
    }
}

__kernel void dtcwt_coldfilt_v_pair(__global const float* src, __global float* lo, __global float* hi,
                                    const int in_h, const int in_w, const int pad_h, const int pr) {
    int x = get_global_id(0), j = get_global_id(1);
    if (x >= in_w || j >= (pad_h >> 2)) return;
    int base = 4 * j, fast = (base >= 8 + pr && base + 11 < in_h + pr);
    size_t cs = (size_t)in_w, bx = (size_t)x;
    float4 even = (float4)(0.0f), odd = (float4)(0.0f);
    for (int t = 0; t < 10; ++t) {
        int ie = base + 10 - 2 * t, io = ie + 1;
        float ve = fast ? src[(size_t)(ie - pr) * cs + bx] : src[(size_t)reflect_pad4_idx(ie, in_h, pad_h, pr) * cs + bx];
        float vo = fast ? src[(size_t)(io - pr) * cs + bx] : src[(size_t)reflect_pad4_idx(io, in_h, pad_h, pr) * cs + bx];
        float4 term = (float4)(ve * c_h0b[t], vo * c_h0a[t], vo * c_h1a[t], ve * c_h1b[t]);
        if (t & 1) odd += term; else even += term;
    }
    float4 v = even + odd;
    size_t row0 = (size_t)(2 * j) * cs + bx;
    lo[row0] = v.x; lo[row0 + cs] = v.y; hi[row0] = v.z; hi[row0 + cs] = v.w;
}

__kernel void dtcwt_coldfilt_h_lo(__global const float* src, __global float* dst,
                                  const int r, const int in_w, const int pad_w, const int pc) {
    int j = get_global_id(0), y = get_global_id(1);
    if (j >= (pad_w >> 2) || y >= r) return;
    __global const float* s_row = src + (size_t)y * (size_t)in_w;
    int base = 4 * j, fast = (base >= 8 + pc && base + 11 < in_w + pc);
    float2 even = (float2)(0.0f), odd = (float2)(0.0f);
    for (int t = 0; t < 10; t += 2) {
        int i = base + 10 - 2 * t;
        int i0 = fast ? (i - pc) : reflect_pad4_idx(i, in_w, pad_w, pc);
        int i1 = fast ? (i + 1 - pc) : reflect_pad4_idx(i + 1, in_w, pad_w, pc);
        int i2 = fast ? (i - 2 - pc) : reflect_pad4_idx(i - 2, in_w, pad_w, pc);
        int i3 = fast ? (i - 1 - pc) : reflect_pad4_idx(i - 1, in_w, pad_w, pc);
        even += (float2)(s_row[i0] * c_h0b[t], s_row[i1] * c_h0a[t]);
        odd  += (float2)(s_row[i2] * c_h0b[t + 1], s_row[i3] * c_h0a[t + 1]);
    }
    float2 v = even + odd;
    size_t dst_row = (size_t)y * (size_t)(pad_w >> 1);
    dst[dst_row + (size_t)(2 * j)] = v.x; dst[dst_row + (size_t)(2 * j + 1)] = v.y;
}

static inline float4 coldfilt_h_both_row(__global const float* s_row, int base, int in_w, int pad_w, int pc) {
    float4 even = (float4)(0.0f), odd = (float4)(0.0f);
    int fast = (base >= 8 + pc && base + 11 < in_w + pc);
    for (int t = 0; t < 10; t += 2) {
        int i = base + 10 - 2 * t;
        float e0 = s_row[fast ? (i - pc) : reflect_pad4_idx(i, in_w, pad_w, pc)];
        float o0 = s_row[fast ? (i + 1 - pc) : reflect_pad4_idx(i + 1, in_w, pad_w, pc)];
        float e1 = s_row[fast ? (i - 2 - pc) : reflect_pad4_idx(i - 2, in_w, pad_w, pc)];
        float o1 = s_row[fast ? (i - 1 - pc) : reflect_pad4_idx(i - 1, in_w, pad_w, pc)];
        even += (float4)(e0 * c_h0b[t], o0 * c_h0a[t], o0 * c_h1a[t], e0 * c_h1b[t]);
        odd  += (float4)(e1 * c_h0b[t + 1], o1 * c_h0a[t + 1], o1 * c_h1a[t + 1], e1 * c_h1b[t + 1]);
    }
    return even + odd;
}

static inline float2 coldfilt_h_hi_row(__global const float* s_row, int base, int in_w, int pad_w, int pc) {
    float2 even = (float2)(0.0f), odd = (float2)(0.0f);
    int fast = (base >= 8 + pc && base + 11 < in_w + pc);
    for (int t = 0; t < 10; t += 2) {
        int i = base + 10 - 2 * t;
        float o0 = s_row[fast ? (i + 1 - pc) : reflect_pad4_idx(i + 1, in_w, pad_w, pc)];
        float e0 = s_row[fast ? (i - pc) : reflect_pad4_idx(i, in_w, pad_w, pc)];
        float o1 = s_row[fast ? (i - 1 - pc) : reflect_pad4_idx(i - 1, in_w, pad_w, pc)];
        float e1 = s_row[fast ? (i - 2 - pc) : reflect_pad4_idx(i - 2, in_w, pad_w, pc)];
        even += (float2)(o0 * c_h1a[t], e0 * c_h1b[t]);
        odd  += (float2)(o1 * c_h1a[t + 1], e1 * c_h1b[t + 1]);
    }
    return even + odd;
}

static inline void eval_levelk_6orient(__global const float* lo2, __global const float* hi2,
                                       int qx, int qy, int in_w, int pad_w, int pc, float2 out_z[6]) {
    size_t row0 = (size_t)(2 * qy) * (size_t)in_w, row1 = row0 + (size_t)in_w;
    int base = 4 * qx;
    float4 ht = coldfilt_h_both_row(hi2 + row0, base, in_w, pad_w, pc);
    float4 hb = coldfilt_h_both_row(hi2 + row1, base, in_w, pad_w, pc);
    float2 lt = coldfilt_h_hi_row(lo2 + row0, base, in_w, pad_w, pc);
    float2 lb = coldfilt_h_hi_row(lo2 + row1, base, in_w, pad_w, pc);
    emit_orient_pair(ht.x, ht.y, hb.x, hb.y, &out_z[0], &out_z[5]);
    emit_orient_pair(lt.x, lt.y, lb.x, lb.y, &out_z[2], &out_z[3]);
    emit_orient_pair(ht.z, ht.w, hb.z, hb.w, &out_z[1], &out_z[4]);
}

#define DEFINE_LEVEL_H_MAG(NAME, PARAMS, EVAL_CALL) \
__kernel void NAME(PARAMS, __global float* mag, const int hp_h, const int hp_w) { \
    int qx = get_global_id(0), qy = get_global_id(1); \
    if (qx >= hp_w || qy >= hp_h) return; \
    float2 z[6]; EVAL_CALL; \
    float s = 0.0f; for (int o = 0; o < 6; ++o) s += hypot(z[o].x, z[o].y); \
    mag[(size_t)qy * (size_t)hp_w + (size_t)qx] = s; \
}

#define DEFINE_LEVEL_H_SELECT(NAME, PARAMS, EVAL_CALL) \
__kernel void NAME(PARAMS, __global const int* decision, __global float2* hp_dst, \
                   const int hp_h, const int hp_w, const int frame_idx) { \
    int qx = get_global_id(0), qy = get_global_id(1); \
    if (qx >= hp_w || qy >= hp_h) return; \
    size_t pos = (size_t)qy * (size_t)hp_w + (size_t)qx; \
    if (decision[pos] != frame_idx) return; \
    float2 z[6]; EVAL_CALL; \
    size_t plane = (size_t)hp_h * (size_t)hp_w; \
    for (int o = 0; o < 6; ++o) hp_dst[(size_t)o * plane + pos] = z[o]; \
}

#define L0_P __global const float* lo, __global const float* hi, const int c0
#define LK_P __global const float* lo2, __global const float* hi2, const int in_w, const int pad_w, const int pc
DEFINE_LEVEL_H_MAG(dtcwt_level0_h_mag, L0_P, eval_level0_6orient(lo, hi, qx, qy, c0, z))
DEFINE_LEVEL_H_MAG(dtcwt_levelk_h_mag, LK_P, eval_levelk_6orient(lo2, hi2, qx, qy, in_w, pad_w, pc, z))
DEFINE_LEVEL_H_SELECT(dtcwt_level0_h_select, L0_P, eval_level0_6orient(lo, hi, qx, qy, c0, z))
DEFINE_LEVEL_H_SELECT(dtcwt_levelk_h_select, LK_P, eval_levelk_6orient(lo2, hi2, qx, qy, in_w, pad_w, pc, z))

static inline float c2q_sample(__global const float2* hp, int y, int x, int h2, int w2, int c0, int c1) {
    size_t plane = (size_t)h2 * (size_t)w2, pos = (size_t)(y >> 1) * (size_t)w2 + (size_t)(x >> 1);
    float2 z0 = hp[(size_t)c0 * plane + pos], z1 = hp[(size_t)c1 * plane + pos];
    int oy = y & 1, ox = x & 1;
    return (oy == 0 ? (ox == 0 ? (z0.x + z1.x) : (z0.y + z1.y))
                    : (ox == 0 ? (z0.y - z1.y) : (z1.x - z0.x))) * SQRT_HALF;
}

#define DEFINE_V_ADD0(NAME, PARAMS, S7_EXPR, S5_EXPR) \
__kernel void NAME(PARAMS, __global float* dst, const int r, const int c, \
                   const int a0, const int a1, const int b0, const int b1) { \
    int x = get_global_id(0), y = get_global_id(1); \
    if (x >= c || y >= r) return; \
    int h2 = r >> 1, w2 = c >> 1; \
    float v7 = 0.0f, v5 = 0.0f; \
    for (int k = 0; k < 7; ++k) { int yy = (k == 3) ? y : reflect_idx(y + k - 3, r); v7 += (S7_EXPR) * c_g0o[k]; } \
    for (int k = 0; k < 5; ++k) { int yy = (k == 2) ? y : reflect_idx(y + k - 2, r); v5 += (S5_EXPR) * c_g1o[k]; } \
    dst[(size_t)y * (size_t)c + (size_t)x] = v7 + v5; \
}

#define V_ADD0_P_ZHP __global const float* src0, __global const float2* hp
#define V_ADD0_P_HPHP __global const float2* hp
DEFINE_V_ADD0(dtcwt_colfilter_v_add0_z_hp, V_ADD0_P_ZHP,
              src0[(size_t)yy * (size_t)c + (size_t)x], c2q_sample(hp, yy, x, h2, w2, b0, b1))
DEFINE_V_ADD0(dtcwt_colfilter_v_add0_hp_hp, V_ADD0_P_HPHP,
              c2q_sample(hp, yy, x, h2, w2, a0, a1), c2q_sample(hp, yy, x, h2, w2, b0, b1))

__kernel void dtcwt_colfilter_h_add0(__global const float* src7, __global const float* src5,
                                     __global float* dst, const int r, const int c) {
    int x = get_global_id(0), y = get_global_id(1);
    if (x >= c || y >= r) return;
    size_t row = (size_t)y * (size_t)c;
    float v7 = 0.0f, v5 = 0.0f;
    for (int k = 0; k < 7; ++k) v7 += src7[row + (size_t)((k == 3) ? x : reflect_idx(x + k - 3, c))] * c_g0o[k];
    for (int k = 0; k < 5; ++k) v5 += src5[row + (size_t)((k == 2) ? x : reflect_idx(x + k - 2, c))] * c_g1o[k];
    dst[row + (size_t)x] = v7 + v5;
}

static inline float4 qshift_synth4(const float a0[5], const float b0[5],
                                   const float a1[5], const float b1[5]) {
    float z0 = 0.0f, z1 = 0.0f, z2 = 0.0f, z3 = 0.0f, h0 = 0.0f, h1 = 0.0f, h2 = 0.0f, h3 = 0.0f;
    for (int k = 0; k < 5; ++k) {
        int e = 2 * k, o = 2 * k + 1;
        z0 += a0[k] * c_h0a[e]; z1 += b0[k] * c_h0b[e]; z2 += a0[k] * c_h0a[o]; z3 += b0[k] * c_h0b[o];
        h0 += a1[k] * c_h1a[e]; h1 += b1[k] * c_h1b[e]; h2 += a1[k] * c_h1a[o]; h3 += b1[k] * c_h1b[o];
    }
    return (float4)(z0 + h0, z1 + h1, z2 + h2, z3 + h3);
}

#define DEFINE_COLIFILT_V_ADD(NAME, PARAMS, S0_EXPR, S1_EXPR) \
__kernel void NAME(PARAMS, __global float* dst, const int r, const int c, \
                   const int a0_c, const int a1_c, const int b0_c, const int b1_c) { \
    int x = get_global_id(0), j = get_global_id(1); \
    if (x >= c || j >= (r >> 1)) return; \
    int h2 = r >> 1, w2 = c >> 1; \
    float a0[5], b0[5], a1[5], b1[5]; \
    for (int k = 0; k < 5; ++k) { \
        int ie = reflect_idx(2 * j + 4 - 2 * k, r), io = reflect_idx(2 * j + 5 - 2 * k, r); \
        a0[k] = S0_EXPR(ie); b0[k] = S0_EXPR(io); a1[k] = S1_EXPR(io); b1[k] = S1_EXPR(ie); \
    } \
    float4 out4 = qshift_synth4(a0, b0, a1, b1); \
    size_t y0 = (size_t)(4 * j), cs = (size_t)c, bx = (size_t)x; \
    dst[y0 * cs + bx] = out4.x; dst[(y0 + 1) * cs + bx] = out4.y; \
    dst[(y0 + 2) * cs + bx] = out4.z; dst[(y0 + 3) * cs + bx] = out4.w; \
}

#define S0_Z(yy) src0[(size_t)(yy) * (size_t)c + (size_t)x]
#define S0_HP(yy) c2q_sample(hp, (yy), x, h2, w2, a0_c, a1_c)
#define S1_HP(yy) c2q_sample(hp, (yy), x, h2, w2, b0_c, b1_c)
DEFINE_COLIFILT_V_ADD(dtcwt_colifilt_v_add_z_hp, V_ADD0_P_ZHP, S0_Z, S1_HP)
DEFINE_COLIFILT_V_ADD(dtcwt_colifilt_v_add_hp_hp, V_ADD0_P_HPHP, S0_HP, S1_HP)

__kernel void dtcwt_colifilt_h_add_trim(__global const float* src0, __global const float* src1,
                                        __global float* dst, const int r, const int c,
                                        const int exp_r, const int exp_c, const int off_y, const int off_x) {
    int j = get_global_id(0), y = get_global_id(1);
    if (j >= (c >> 1) || y >= r || y < off_y || y >= off_y + exp_r) return;
    size_t row = (size_t)y * (size_t)c;
    float a0[5], b0[5], a1[5], b1[5];
    for (int k = 0; k < 5; ++k) {
        int ie = reflect_idx(2 * j + 4 - 2 * k, c), io = reflect_idx(2 * j + 5 - 2 * k, c);
        a0[k] = src0[row + ie]; b0[k] = src0[row + io]; a1[k] = src1[row + io]; b1[k] = src1[row + ie];
    }
    float4 out4 = qshift_synth4(a0, b0, a1, b1);
    float vals[4] = {out4.x, out4.y, out4.z, out4.w};
    size_t dst_row = (size_t)(y - off_y) * (size_t)exp_c;
    for (int d = 0; d < 4; ++d) {
        int col = 4 * j + d;
        if (col >= off_x && col < off_x + exp_c) dst[dst_row + (size_t)(col - off_x)] = vals[d];
    }
}

__kernel void dtcwt_max3x3_argmax(__global const float* mag, __global float* best_act, __global int* best_idx,
                                  const int h, const int w, const int frame_idx, const int first_frame) {
    int x = get_global_id(0), y = get_global_id(1);
    if (x >= w || y >= h) return;
    int ym = reflect101_idx(y - 1, h), yp = reflect101_idx(y + 1, h);
    int xm = reflect101_idx(x - 1, w), xp = reflect101_idx(x + 1, w);
    size_t rm = (size_t)ym * w, r0 = (size_t)y * w, rp = (size_t)yp * w;
    float m = fmax(fmax(mag[rm + xm], mag[rm + x]), mag[rm + xp]);
    m = fmax(m, fmax(fmax(mag[r0 + xm], mag[r0 + x]), mag[r0 + xp]));
    m = fmax(m, fmax(fmax(mag[rp + xm], mag[rp + x]), mag[rp + xp]));
    size_t pos = r0 + x;
    if (first_frame || m > best_act[pos]) { best_act[pos] = m; best_idx[pos] = frame_idx; }
}

__kernel void dtcwt_consistent_argmax_3x3(__global const int* idx, __global int* out, const int h, const int w) {
    int x = get_global_id(0), y = get_global_id(1);
    if (x >= w || y >= h) return;
    int ym = max(0, y - 1), yp = min(h - 1, y + 1), xm = max(0, x - 1), xp = min(w - 1, x + 1);
    size_t rm = (size_t)ym * w, r0 = (size_t)y * w, rp = (size_t)yp * w;
    int vals[9] = {
        idx[rm + xm], idx[rm + x], idx[rm + xp], idx[r0 + xm], idx[r0 + x], idx[r0 + xp],
        idx[rp + xm], idx[rp + x], idx[rp + xp]
    };
    int all_eq = 1;
    for (int a = 1; a < 9; ++a) if (vals[a] != vals[0]) { all_eq = 0; break; }
    if (all_eq) { out[r0 + x] = vals[4]; return; }
    int best_c = 0, best_l = vals[0];
    for (int a = 0; a < 9; ++a) {
        int la = vals[a], cnt = 1;
        for (int b = a + 1; b < 9; ++b) if (vals[b] == la) cnt++;
        if (cnt > best_c || (cnt == best_c && la < best_l)) { best_c = cnt; best_l = la; }
    }
    out[r0 + x] = best_l;
}

__kernel void dtcwt_mark_active(__global const int* decision, volatile __global uint* active_flags,
                                const int n_pixels, const int lvl, const int n_levels) {
    int gid = get_global_id(0);
    if (gid >= n_pixels) return;
    int f = decision[gid];
    if (gid > 0 && decision[gid - 1] == f) return;
    atomic_or(&active_flags[(size_t)f * (size_t)n_levels + (size_t)lvl], 1u);
}

static inline void dtcwt_axis_coord(int dst_i, int src_n, int dst_n, int* i0, int* i1, float* d) {
    float f = ((float)dst_i + 0.5f) * ((float)src_n / (float)dst_n) - 0.5f;
    int a = (int)floor(f);
    float frac = f - (float)a;
    if (a < 0) { a = 0; frac = 0.0f; } else if (a >= src_n - 1) { a = src_n - 1; frac = 0.0f; }
    *i0 = a; *i1 = (a + 1 < src_n) ? (a + 1) : a; *d = frac;
}

__kernel void dtcwt_lp_mask_resize(__global const int* coarse_idx, __global float* dst,
                                   const int src_h, const int src_w, const int dst_h, const int dst_w,
                                   const int frame_idx) {
    int x = get_global_id(0), y = get_global_id(1);
    if (x >= dst_w || y >= dst_h) return;
    int y0, y1, x0, x1;
    float dy, dx;
    dtcwt_axis_coord(y, src_h, dst_h, &y0, &y1, &dy);
    dtcwt_axis_coord(x, src_w, dst_w, &x0, &x1, &dx);
    float v00 = (coarse_idx[(size_t)y0 * src_w + x0] == frame_idx) ? 1.0f : 0.0f;
    float v01 = (coarse_idx[(size_t)y0 * src_w + x1] == frame_idx) ? 1.0f : 0.0f;
    float v10 = (coarse_idx[(size_t)y1 * src_w + x0] == frame_idx) ? 1.0f : 0.0f;
    float v11 = (coarse_idx[(size_t)y1 * src_w + x1] == frame_idx) ? 1.0f : 0.0f;
    float top = v00 + dx * (v01 - v00), bot = v10 + dx * (v11 - v10);
    dst[(size_t)y * dst_w + x] = top + dy * (bot - top);
}

__kernel void dtcwt_gauss13_h(__global const float* src, __global float* dst, const int h, const int w) {
    int x = get_global_id(0), y = get_global_id(1);
    if (x >= w || y >= h) return;
    size_t row = (size_t)y * w;
    float acc = 0.0f;
    for (int k = -6; k <= 6; ++k) acc += src[row + reflect101_idx(x + k, w)] * c_gauss13[k + 6];
    dst[row + x] = acc;
}

__kernel void dtcwt_gauss13_v_to_w(__global const float* src, __global float* w_out,
                                   __global float* w_sum, const int h, const int w) {
    int x = get_global_id(0), y = get_global_id(1);
    if (x >= w || y >= h) return;
    float acc = 0.0f;
    for (int k = -6; k <= 6; ++k) acc += src[(size_t)reflect101_idx(y + k, h) * w + x] * c_gauss13[k + 6];
    size_t pos = (size_t)y * w + x;
    w_out[pos] = acc; w_sum[pos] += acc;
}

__kernel void dtcwt_accum_lp_1ch(__global const float* lp_src, __global const float* weight,
                                 __global float* lp_dst, const int n_pixels) {
    int pos = get_global_id(0); if (pos < n_pixels) lp_dst[pos] += weight[pos] * lp_src[pos];
}

__kernel void dtcwt_div_lp_weight(__global float* lp_dst, __global const float* w_sum, const int n_pixels) {
    int pos = get_global_id(0); if (pos < n_pixels) { float d = w_sum[pos]; lp_dst[pos] /= (d > 1e-6f ? d : 1e-6f); }
}

#define DEFINE_PACK_CHANNEL(NAME, DST_T) \
__kernel void NAME(__global const float* rec, __global DST_T* out, \
                   const int h, const int w, const int rec_w, const int out_ch) { \
    int x = get_global_id(0), y = get_global_id(1); \
    if (x >= w || y >= h) return; \
    out[((size_t)y * w + x) * 3 + out_ch] = (DST_T)clamp(rec[(size_t)y * rec_w + x] * 255.0f, 0.0f, 255.0f); \
}

#define DEFINE_PACK_GRAY(NAME, DST_T) \
__kernel void NAME(__global const float* rec, __global DST_T* out, const int h, const int w, const int rec_w) { \
    int x = get_global_id(0), y = get_global_id(1); \
    if (x >= w || y >= h) return; \
    DST_T q = (DST_T)clamp(rec[(size_t)y * rec_w + x] * 255.0f, 0.0f, 255.0f); \
    size_t ob = ((size_t)y * w + x) * 3; \
    out[ob] = q; out[ob + 1] = q; out[ob + 2] = q; \
}

DEFINE_PACK_CHANNEL(dtcwt_pack_channel_u8, uchar)
DEFINE_PACK_CHANNEL(dtcwt_pack_channel_f32, float)
DEFINE_PACK_GRAY(dtcwt_pack_gray_u8, uchar)
DEFINE_PACK_GRAY(dtcwt_pack_gray_f32, float)
'''

_KERNEL_NAMES = (
    'dtcwt_extract_luma_u8', 'dtcwt_extract_luma_u16', 'dtcwt_extract_luma_f32',
    'dtcwt_extract_chan_u8', 'dtcwt_extract_chan_u16', 'dtcwt_extract_chan_f32',
    'dtcwt_colfilter_v_pair', 'dtcwt_colfilter_h5', 'dtcwt_level0_h_mag', 'dtcwt_level0_h_select',
    'dtcwt_coldfilt_v_pair', 'dtcwt_coldfilt_h_lo', 'dtcwt_levelk_h_mag', 'dtcwt_levelk_h_select',
    'dtcwt_colfilter_v_add0_z_hp', 'dtcwt_colfilter_v_add0_hp_hp', 'dtcwt_colfilter_h_add0',
    'dtcwt_colifilt_v_add_z_hp', 'dtcwt_colifilt_v_add_hp_hp', 'dtcwt_colifilt_h_add_trim',
    'dtcwt_max3x3_argmax', 'dtcwt_consistent_argmax_3x3', 'dtcwt_mark_active',
    'dtcwt_lp_mask_resize', 'dtcwt_gauss13_h', 'dtcwt_gauss13_v_to_w',
    'dtcwt_accum_lp_1ch', 'dtcwt_div_lp_weight',
    'dtcwt_pack_channel_u8', 'dtcwt_pack_channel_f32', 'dtcwt_pack_gray_u8', 'dtcwt_pack_gray_f32',
)

_PROGRAM_CACHE = None
_CACHE = ModuleProgramCache(globals(), _KERNEL_NAMES, _DTCWT_K)
_get_or_build_program = _CACHE.get_or_build
_invalidate_program_cache = _CACHE.invalidate


@dataclass(frozen=True)
class _LevelSpec:
    in_h: int
    in_w: int
    pad_h: int
    pad_w: int
    pr: int
    pc: int
    lolo_h: int
    lolo_w: int
    hp_h: int
    hp_w: int
    exp_r: int
    exp_c: int


def _plan_levels(orig_h: int, orig_w: int, nlevels: int) -> list[_LevelSpec]:
    r0, c0 = orig_h + (orig_h & 1), orig_w + (orig_w & 1)
    specs = [_LevelSpec(r0, c0, r0, c0, 0, 0, r0, c0, r0 >> 1, c0 >> 1, r0, c0)]
    prev_h, prev_w = r0, c0
    for _ in range(1, nlevels):
        pr, pc = int(prev_h % 4 != 0), int(prev_w % 4 != 0)
        pad_h, pad_w = prev_h + 2 * pr, prev_w + 2 * pc
        lolo_h, lolo_w = pad_h >> 1, pad_w >> 1
        specs.append(_LevelSpec(prev_h, prev_w, pad_h, pad_w, pr, pc, lolo_h, lolo_w,
                                lolo_h >> 1, lolo_w >> 1, prev_h, prev_w))
        prev_h, prev_w = lolo_h, lolo_w
    return specs


def _estimate_vram_bytes(specs: list[_LevelSpec], count: int, src_bytes: int, out_bytes: int):
    """Return (scratch_base, per_ch_accum_bytes, need_1ch, need_3ch, largest_buf)."""
    s0 = specs[0]
    hp_level_bytes = [sp.hp_h * sp.hp_w * 6 * 8 for sp in specs]
    pyr_bytes, dec_bytes = sum(hp_level_bytes), sum(sp.hp_h * sp.hp_w * 4 for sp in specs)
    lp_n, quad_bytes = specs[-1].lolo_h * specs[-1].lolo_w, s0.in_h * s0.in_w * 4
    lolo_b_bytes = max(1, max(s0.hp_h * s0.hp_w, specs[1].lolo_h * specs[1].lolo_w if len(specs) > 1 else 0) * 4)
    active_bytes = count * len(specs) * np.dtype(np.uint32).itemsize
    pass1_bytes = src_bytes + 3 * quad_bytes + lolo_b_bytes + 2 * dec_bytes + active_bytes + _WORKSPACE_RESERVE_BYTES
    pass2_inv_fixed = (max(src_bytes + dec_bytes + 3 * lp_n * 4, out_bytes + lp_n * 4)
                       + 3 * quad_bytes + lolo_b_bytes + _WORKSPACE_RESERVE_BYTES)
    per_ch_accum_bytes = pyr_bytes + lp_n * 4
    return (pass2_inv_fixed, per_ch_accum_bytes,
            max(pass1_bytes, pass2_inv_fixed + per_ch_accum_bytes),
            max(pass1_bytes, pass2_inv_fixed + 3 * per_ch_accum_bytes),
            max(src_bytes, out_bytes, max(hp_level_bytes), quad_bytes, lolo_b_bytes, active_bytes))


def _source_staging_bytes(frame):
    # Shared non-resized staging model (decode peak, packed copy, and one
    # sample-width pass) so DTCWT cannot drift from the DCT/guided-filter
    # pipelines; GPU DTCWT only admits uint8/uint16/float32 frames.
    return _source_staging_bytes_common(frame, False, 0)


class GpuDtcwt(GpuBase):
    """OpenCL 1.2 device workspace and kernels for DTCWT focus fusion."""

    _invalidate_cache = staticmethod(_invalidate_program_cache)

    def __init__(self):
        self._init_device(_CACHE, 'OpenCL GPU DTCWT', discover_only=True)

    def _run(self, kernel, gsize, *args, lsize=None, wait_for=None, pad=True):
        return super()._run(kernel, gsize, *args, lsize=lsize, wait_for=wait_for, pad=pad)

    def fuse(self, images, nlevels, should_cancel=None, progress_callback=None, device_ingest=None):
        kw = {'device_ingest': device_ingest} if device_ingest is not None else {}
        return self._execute_locked(
            should_cancel,
            lambda wrap_cb: self._fuse_locked(images, nlevels, should_cancel, wrap_cb(progress_callback), **kw),
            'OpenCL GPU DTCWT',
        )

    def _forward_activity(self, plane_buf, specs: list[_LevelSpec], best_act: list, best_idx: list,
                          frame_idx: int, first_frame: int, scratch: dict):
        nlevels, s0 = len(specs), specs[0]
        r0, c0 = s0.in_h, s0.in_w
        lo, hi, lolo_b = scratch['lo'], scratch['hi'], scratch['lolo_b']
        self._run(self.k['dtcwt_colfilter_v_pair'], (c0, r0), plane_buf, lo, hi, np.int32(r0), np.int32(c0))
        self._run(self.k['dtcwt_level0_h_mag'], (s0.hp_w, s0.hp_h), lo, hi, np.int32(c0),
                  lolo_b, np.int32(s0.hp_h), np.int32(s0.hp_w))
        last_ev = self._run(self.k['dtcwt_max3x3_argmax'], (s0.hp_w, s0.hp_h), lolo_b, best_act[0], best_idx[0],
                            np.int32(s0.hp_h), np.int32(s0.hp_w), np.int32(frame_idx), np.int32(first_frame))
        if nlevels == 1:
            return last_ev
        self._run(self.k['dtcwt_colfilter_h5'], (c0, r0), lo, plane_buf, np.int32(r0), np.int32(c0), np.int32(1))
        cur_lolo, alt_lolo = plane_buf, lolo_b
        for lvl in range(1, nlevels):
            sk = specs[lvl]
            self._run(self.k['dtcwt_coldfilt_v_pair'], (sk.in_w, sk.pad_h >> 2), cur_lolo, lo, hi,
                      np.int32(sk.in_h), np.int32(sk.in_w), np.int32(sk.pad_h), np.int32(sk.pr))
            self._run(self.k['dtcwt_levelk_h_mag'], (sk.hp_w, sk.hp_h), lo, hi, np.int32(sk.in_w),
                      np.int32(sk.pad_w), np.int32(sk.pc), cur_lolo, np.int32(sk.hp_h), np.int32(sk.hp_w))
            last_ev = self._run(
                self.k['dtcwt_max3x3_argmax'], (sk.hp_w, sk.hp_h), cur_lolo, best_act[lvl], best_idx[lvl],
                np.int32(sk.hp_h), np.int32(sk.hp_w), np.int32(frame_idx), np.int32(first_frame),
            )
            if lvl + 1 < nlevels:
                self._run(self.k['dtcwt_coldfilt_h_lo'], (sk.pad_w >> 2, sk.lolo_h), lo, alt_lolo,
                          np.int32(sk.lolo_h), np.int32(sk.in_w), np.int32(sk.pad_w), np.int32(sk.pc))
                cur_lolo, alt_lolo = alt_lolo, cur_lolo
        return last_ev

    def _forward_select(self, plane_buf, specs: list[_LevelSpec], max_lvl: int, need_lp: bool,
                        active_row, decisions: list, fused_hp: list, frame_idx: int, scratch: dict):
        s0 = specs[0]
        r0, c0 = s0.in_h, s0.in_w
        lo, hi, lolo_b = scratch['lo'], scratch['hi'], scratch['lolo_b']
        self._run(self.k['dtcwt_colfilter_v_pair'], (c0, r0), plane_buf, lo, hi, np.int32(r0), np.int32(c0))
        last_ev = None
        if active_row[0]:
            last_ev = self._run(
                self.k['dtcwt_level0_h_select'], (s0.hp_w, s0.hp_h), lo, hi, np.int32(c0),
                decisions[0], fused_hp[0], np.int32(s0.hp_h), np.int32(s0.hp_w), np.int32(frame_idx),
            )
        if not ((max_lvl >= 1) or (need_lp and len(specs) == 1)):
            return None, last_ev
        last_ev = self._run(self.k['dtcwt_colfilter_h5'], (c0, r0), lo, plane_buf,
                            np.int32(r0), np.int32(c0), np.int32(1))
        cur_lolo, alt_lolo = plane_buf, lolo_b
        for lvl in range(1, max_lvl + 1):
            sk = specs[lvl]
            self._run(self.k['dtcwt_coldfilt_v_pair'], (sk.in_w, sk.pad_h >> 2), cur_lolo, lo, hi,
                      np.int32(sk.in_h), np.int32(sk.in_w), np.int32(sk.pad_h), np.int32(sk.pr))
            if active_row[lvl]:
                last_ev = self._run(
                    self.k['dtcwt_levelk_h_select'], (sk.hp_w, sk.hp_h), lo, hi, np.int32(sk.in_w),
                    np.int32(sk.pad_w), np.int32(sk.pc), decisions[lvl], fused_hp[lvl],
                    np.int32(sk.hp_h), np.int32(sk.hp_w), np.int32(frame_idx),
                )
            if (lvl < max_lvl) or need_lp:
                last_ev = self._run(self.k['dtcwt_coldfilt_h_lo'], (sk.pad_w >> 2, sk.lolo_h), lo, alt_lolo,
                                    np.int32(sk.lolo_h), np.int32(sk.in_w), np.int32(sk.pad_w), np.int32(sk.pc))
                cur_lolo, alt_lolo = alt_lolo, cur_lolo
        return (cur_lolo if need_lp else None), last_ev

    def _inverse_plane(self, fused_lp, fused_hp: list, specs: list[_LevelSpec], scratch: dict):
        z = fused_lp
        z_a, z_b, y1, y2 = scratch['plane'], scratch['lolo_b'], scratch['lo'], scratch['hi']
        o1 = (np.int32(0), np.int32(0), np.int32(0), np.int32(5))
        o2 = (np.int32(2), np.int32(3), np.int32(1), np.int32(4))
        for lvl in range(len(specs), 1, -1):
            sk, hp = specs[lvl - 1], fused_hp[lvl - 1]
            rq, cq = sk.hp_h << 1, sk.hp_w << 1
            r2, c2 = rq << 1, cq << 1
            self._run(self.k['dtcwt_colifilt_v_add_z_hp'], (cq, rq >> 1), z, hp, y1, np.int32(rq), np.int32(cq), *o1)
            self._run(self.k['dtcwt_colifilt_v_add_hp_hp'], (cq, rq >> 1), hp, y2, np.int32(rq), np.int32(cq), *o2)
            dst = z_a if (lvl == 2 or z is not z_a) else z_b
            self._run(self.k['dtcwt_colifilt_h_add_trim'], (cq >> 1, r2), y1, y2, dst,
                      np.int32(r2), np.int32(cq), np.int32(sk.exp_r), np.int32(sk.exp_c),
                      np.int32((r2 - sk.exp_r) >> 1), np.int32((c2 - sk.exp_c) >> 1))
            z = dst
        s0, hp0 = specs[0], fused_hp[0]
        rq, cq = s0.in_h, s0.in_w
        self._run(self.k['dtcwt_colfilter_v_add0_z_hp'], (cq, rq), z, hp0, y1, np.int32(rq), np.int32(cq), *o1)
        self._run(self.k['dtcwt_colfilter_v_add0_hp_hp'], (cq, rq), hp0, y2, np.int32(rq), np.int32(cq), *o2)
        self._run(self.k['dtcwt_colfilter_h_add0'], (cq, rq), y1, y2, z_a, np.int32(rq), np.int32(cq))
        return z_a

    def _fuse_locked(self, images, nlevels, should_cancel, progress_callback, device_ingest=None):
        from core import resource_policy
        from core.source_frames import (
            resolve_frame, without_source_cache_growth, without_storing_resolved_frames,
        )

        if not images or len(images) < 2:
            raise ValueError('At least two images are required for fusion.')
        nlevels = int(nlevels)
        if nlevels < 1:
            raise GpuError(f'Unsupported DTCWT level count for GPU: {nlevels}')
        orig_h, orig_w = int(images[0].shape[0]), int(images[0].shape[1])
        if orig_h < 4 or orig_w < 4:
            raise GpuError(f'Image too small for GPU DTCWT: {(orig_h, orig_w)}')

        specs = _plan_levels(orig_h, orig_w, nlevels)
        for idx, sp in enumerate(specs):
            if sp.hp_h < 1 or sp.hp_w < 1:
                raise GpuError(f'Empty subband at level {idx} for GPU DTCWT')
            if idx >= 1 and (sp.pad_h < 4 or sp.pad_w < 4):
                raise GpuError(f'Subband too small at level {idx} for GPU DTCWT')

        shape, count, s0, lp_spec = (orig_h, orig_w, 3), len(images), specs[0], specs[-1]
        r0, c0, lp_h, lp_w = s0.in_h, s0.in_w, lp_spec.lolo_h, lp_spec.lolo_w
        lp_n = lp_h * lp_w
        out_dtype = fuse_output_dtype(images)
        is_u8_out = out_dtype == np.uint8
        out_bytes = orig_h * orig_w * 3 * (1 if is_u8_out else 4)

        snapshot = resource_policy.probe_memory()
        host_budget = resource_policy.ram_ceiling(snapshot)
        source_peak = src_bytes = 0
        all_gray = True
        for frame in images:
            _check_cancel(should_cancel)
            if frame.shape[:2] != shape[:2] or frame.dtype not in (np.uint8, np.uint16, np.float32):
                raise GpuError('GPU DTCWT requires matching dimensions and uint8, uint16, or float32 samples')
            if not (frame.ndim == 2 or (frame.ndim == 3 and frame.shape[2] == 1)):
                all_gray = False
            source_peak = max(source_peak, _source_staging_bytes(frame))
            src_bytes = max(src_bytes, frame.nbytes)
        device_path = ingest_passthrough_active(device_ingest, images, None, orig_h, orig_w)
        if device_path:
            raw_src_bytes, raw_peak = ingest_raw_upload_bytes(images)
            src_bytes, source_peak = raw_src_bytes, raw_peak
            work_bytes, code_bytes, _ = ingest_workspace_bytes(
                orig_h, orig_w, max(1 if f.ndim == 2 or f.shape[2] == 1 else int(f.shape[2]) for f in images),
                is_u8=all(f.dtype == np.uint8 for f in images))
        else:
            work_bytes = code_bytes = 0
        active_bytes = count * nlevels * np.dtype(np.uint32).itemsize
        staging = max(source_peak, out_bytes * 2) + active_bytes + _WORKSPACE_RESERVE_BYTES
        if staging > host_budget:
            raise GpuError(f'DTCWT GPU staging exceeds the host memory budget '
                           f'({staging >> 20} MiB needed, {host_budget >> 20} MiB available)')

        hp_level_bytes = [sp.hp_h * sp.hp_w * 6 * 8 for sp in specs]
        quad_bytes = r0 * c0 * 4
        lolo_b_bytes = max(1, max(s0.hp_h * s0.hp_w, specs[1].lolo_h * specs[1].lolo_w if nlevels > 1 else 0) * 4)
        _, _, need_1ch, need_3ch, largest = _estimate_vram_bytes(
            specs, count, src_bytes + work_bytes + code_bytes, out_bytes)
        limit, _ = _admit_workspace(self.device, snapshot, host_budget, staging, need_1ch, largest, 'DTCWT GPU')
        ch_mode_3 = (not all_gray) and (need_3ch <= limit)
        total_steps = 2 * count + 1
        if progress_callback is not None:
            progress_callback(0, total_steps)
        _check_cancel(should_cancel)
        self.ctx, self.q, self.k = _get_or_build_program(self.cl, self.device)
        self.tq = _get_transfer_queue(self.cl, self.device, self.ctx)

        def prepare_upload(index, cancelled):
            _check_cancel(cancelled)
            if device_path:
                return prepare_raw_ingest_upload(images[index], orig_h, orig_w, 'DTCWT', cancelled)
            with without_source_cache_growth(), without_storing_resolved_frames():
                raw = resolve_frame(images[index], should_cancel=cancelled)
            _check_cancel(cancelled)
            _check_float_frame(raw)
            if raw.ndim == 2 or (raw.ndim == 3 and raw.shape[2] == 1):
                channels = 1
            elif raw.ndim == 3 and raw.shape[2] in (3, 4):
                channels = int(raw.shape[2])
            else:
                raise ValueError(f'Unsupported image shape: {raw.shape}')
            return np.ascontiguousarray(raw), channels, _upload_kind(raw.dtype)

        prefetch_budget, prefetch_slots, ping_pong = _compute_ping_pong(
            self.device, count, need_3ch if ch_mode_3 else need_1ch,
            src_bytes, limit, host_budget, staging, source_peak, max_slots=6,
        )

        src_bufs, scratch, best_act, best_idx, decisions = (), {}, [], [], []
        active_buf = w_tmp_h = w_buf = w_sum_buf = out_buf = fused_hps = fused_lps = None
        work_buf = code_buf = None
        uploader = pass1_iter = pass2_iter = None
        cancel_fn = lambda: _check_cancel(should_cancel)

        try:
            src_bufs, uploader = _alloc_upload_ring(self, src_bytes, ping_pong)
            scratch = {'plane': _rw_buf(self, quad_bytes), 'lo': _rw_buf(self, quad_bytes),
                       'hi': _rw_buf(self, quad_bytes), 'lolo_b': _rw_buf(self, lolo_b_bytes)}
            if device_path:
                work_buf = _rw_buf(self, work_bytes)
                code_buf = _rw_buf(self, code_bytes)
            best_act = [_rw_buf(self, sp.hp_h * sp.hp_w * 4) for sp in specs]
            best_idx = [_rw_buf(self, sp.hp_h * sp.hp_w * 4) for sp in specs]

            pass1_iter = _frame_prefetch._iter_prefetched_indices(range(count), prepare_upload,
                                                                  slots=prefetch_slots, item_bytes=src_bytes, should_cancel=should_cancel)
            ring1 = _SlotRing(self.cl, self.q, src_bufs, ping_pong, uploader, cancel_fn)
            for index, item in pass1_iter:
                h_src, ch, kind = item[:3]
                bgr_rev = item[3] if len(item) > 3 else 0
                slot, src_buf, wait_upload, upload = ring1.begin(index, h_src)
                if device_path:
                    src_buf, kind, bgr_rev = run_device_ingest(
                        device_ingest, self.q, src_buf, work_buf, code_buf,
                        h_src, index, orig_h, orig_w, ch, bgr_rev, wait_for=wait_upload)
                    wait_upload = None
                extract_ev = self._run(
                    self.k[f'dtcwt_extract_luma_{kind}'], (c0, r0), src_buf, scratch['plane'],
                    np.int32(orig_h), np.int32(orig_w), np.int32(r0), np.int32(c0), np.int32(ch),
                    wait_for=wait_upload,
                )
                self._forward_activity(scratch['plane'], specs, best_act, best_idx,
                                       index, 1 if index == 0 else 0, scratch)
                if not ring1.end(slot, extract_ev, (h_src, upload)):
                    del h_src, upload
                if progress_callback is not None:
                    progress_callback(index + 1, total_steps)
            pass1_iter.close()
            pass1_iter = None
            ring1.finish_pass()

            decisions, best_act = best_act, []
            active_buf = _rw_buf(self, active_bytes)
            self.cl.enqueue_fill_buffer(self.q, active_buf, np.uint32(0), 0, active_bytes)
            for lvl, sp in enumerate(specs):
                _check_cancel(should_cancel)
                self._run(self.k['dtcwt_consistent_argmax_3x3'], (sp.hp_w, sp.hp_h),
                          best_idx[lvl], decisions[lvl], np.int32(sp.hp_h), np.int32(sp.hp_w))
                self._run(self.k['dtcwt_mark_active'], (sp.hp_h * sp.hp_w,), decisions[lvl], active_buf,
                          np.int32(sp.hp_h * sp.hp_w), np.int32(lvl), np.int32(nlevels))
            _release_buffers(best_idx)
            best_idx = []
            active_flags = np.empty((count, nlevels), dtype=np.uint32)
            self.cl.enqueue_copy(self.q, active_flags, active_buf, is_blocking=True)
            _release_buffers(active_buf)
            active_buf = None
            _check_cancel(should_cancel)

            coarse_active = [bool(active_flags[i, nlevels - 1]) for i in range(count)]
            max_needed = [max((lvl for lvl in range(nlevels) if active_flags[i, lvl]), default=-1)
                          for i in range(count)]
            active_indices = [i for i in range(count) if max_needed[i] >= 0 or coarse_active[i]]

            lp_buf_bytes = lp_n * 4
            w_tmp_h, w_buf, w_sum_buf = (_rw_buf(self, lp_buf_bytes) for _ in range(3))
            zero_f32 = np.float32(0.0)
            p2_slots = _frame_prefetch.prefetch_window(prefetch_budget, staging, source_peak, len(active_indices), max_slots=6)
            streaming_3ch = not all_gray and not ch_mode_3
            n_accum = 3 if ch_mode_3 else 1
            batches = ((0,), (1,), (2,)) if streaming_3ch else (((0,) if all_gray else (0, 1, 2)),)
            fused_hps = [[_rw_buf(self, b) for b in hp_level_bytes] for _ in range(n_accum)]
            fused_lps = [_rw_buf(self, lp_buf_bytes) for _ in range(n_accum)]
            if streaming_3ch:
                out_buf = self.cl.Buffer(self.ctx, self.mf.WRITE_ONLY, max(1, out_bytes))
            pack_chan = 'dtcwt_pack_channel_u8' if is_u8_out else 'dtcwt_pack_channel_f32'
            pack_gray = 'dtcwt_pack_gray_u8' if is_u8_out else 'dtcwt_pack_gray_f32'

            for pass_idx, chan_group in enumerate(batches):
                for c_buf in range(n_accum):
                    self.cl.enqueue_fill_buffer(self.q, fused_lps[c_buf], zero_f32, 0, lp_buf_bytes)
                    for lvl, b in enumerate(hp_level_bytes):
                        self.cl.enqueue_fill_buffer(self.q, fused_hps[c_buf][lvl], zero_f32, 0, b)
                self.cl.enqueue_fill_buffer(self.q, w_sum_buf, zero_f32, 0, lp_buf_bytes)

                pass2_iter = _frame_prefetch._iter_prefetched_indices(active_indices, prepare_upload,
                                                                      slots=p2_slots, item_bytes=src_bytes, should_cancel=should_cancel)
                ring2 = _SlotRing(self.cl, self.q, src_bufs, ping_pong, uploader, cancel_fn)
                next_progress = 0

                def _emit_pass2_progress(upto, p_idx=pass_idx):
                    nonlocal next_progress
                    if progress_callback is not None:
                        while next_progress < upto:
                            done = (count + min(count, ((p_idx * count + next_progress + 1) * count) // (3 * count))
                                    if streaming_3ch else count + next_progress + 1)
                            progress_callback(done, total_steps)
                            next_progress += 1

                for step_pos, item in enumerate(pass2_iter):
                    index = item[0]
                    h_src, ch, kind = item[1][:3]
                    bgr_rev = item[1][3] if len(item[1]) > 3 else 0
                    slot, src_buf, wait_upload, upload = ring2.begin(step_pos, h_src)
                    if device_path:
                        src_buf, kind, bgr_rev = run_device_ingest(
                            device_ingest, self.q, src_buf, work_buf, code_buf,
                            h_src, index, orig_h, orig_w, ch, bgr_rev, wait_for=wait_upload)
                        wait_upload = None
                    need_lp_i = coarse_active[index]
                    if need_lp_i:
                        self._run(self.k['dtcwt_lp_mask_resize'], (lp_w, lp_h), decisions[-1], scratch['plane'],
                                  np.int32(lp_spec.hp_h), np.int32(lp_spec.hp_w),
                                  np.int32(lp_h), np.int32(lp_w), np.int32(index))
                        self._run(self.k['dtcwt_gauss13_h'], (lp_w, lp_h), scratch['plane'], w_tmp_h,
                                  np.int32(lp_h), np.int32(lp_w))
                        self._run(self.k['dtcwt_gauss13_v_to_w'], (lp_w, lp_h), w_tmp_h, w_buf, w_sum_buf,
                                  np.int32(lp_h), np.int32(lp_w))
                        run_max_lvl = nlevels - 1
                    else:
                        run_max_lvl = max_needed[index]

                    last_extract_ev = None
                    for local_idx, c in enumerate(chan_group):
                        src_ch = 0 if (all_gray or ch == 1) else (2 - c)
                        last_extract_ev = self._run(
                            self.k[f'dtcwt_extract_chan_{kind}'], (c0, r0), src_buf, scratch['plane'],
                            np.int32(orig_h), np.int32(orig_w), np.int32(r0), np.int32(c0),
                            np.int32(ch), np.int32(src_ch), wait_for=wait_upload if local_idx == 0 else None,
                        )
                        lp_cur, _ = self._forward_select(
                            scratch['plane'], specs, run_max_lvl, need_lp_i,
                            active_flags[index], decisions, fused_hps[local_idx], index, scratch,
                        )
                        if need_lp_i and lp_cur is not None:
                            self._run(self.k['dtcwt_accum_lp_1ch'], (lp_n,),
                                      lp_cur, w_buf, fused_lps[local_idx], np.int32(lp_n))
                    if not ring2.end(slot, last_extract_ev, (h_src, upload)):
                        del h_src, upload
                    _emit_pass2_progress(index + 1)

                pass2_iter.close()
                pass2_iter = None
                ring2.finish_pass()
                _emit_pass2_progress(count)
                if pass_idx == len(batches) - 1:
                    _release_buffers(src_bufs, decisions, w_tmp_h, w_buf)
                    src_bufs, decisions, w_tmp_h, w_buf = (), [], None, None
                    if out_buf is None:
                        out_buf = self.cl.Buffer(self.ctx, self.mf.WRITE_ONLY, max(1, out_bytes))

                for local_idx, c in enumerate(chan_group):
                    _check_cancel(should_cancel)
                    self._run(self.k['dtcwt_div_lp_weight'], (lp_n,),
                              fused_lps[local_idx], w_sum_buf, np.int32(lp_n))
                    rec = self._inverse_plane(fused_lps[local_idx], fused_hps[local_idx], specs, scratch)
                    if all_gray:
                        self._run(self.k[pack_gray], (orig_w, orig_h), rec, out_buf,
                                  np.int32(orig_h), np.int32(orig_w), np.int32(s0.in_w))
                    else:
                        self._run(self.k[pack_chan], (orig_w, orig_h), rec, out_buf,
                                  np.int32(orig_h), np.int32(orig_w), np.int32(s0.in_w), np.int32(2 - c))
                    self.q.finish()
                    if not streaming_3ch:
                        _release_buffers(fused_lps[local_idx], fused_hps[local_idx])
                        fused_lps[local_idx] = fused_hps[local_idx] = None

            _release_buffers(fused_lps, fused_hps, w_sum_buf, scratch)
            fused_lps = fused_hps = w_sum_buf = None
            scratch = {}
            if uploader is not None:
                uploader.close()
                uploader = None
            _check_cancel(should_cancel)
            out = np.empty(shape, dtype=out_dtype)
            self.cl.enqueue_copy(self.q, out, out_buf, is_blocking=True)
            if progress_callback is not None:
                progress_callback(total_steps, total_steps)
            _check_cancel(should_cancel)
            return out
        finally:
            for obj in (uploader, pass1_iter, pass2_iter):
                if obj is not None:
                    obj.close()
            _release_buffers(src_bufs, scratch, best_act, best_idx, decisions, active_buf,
                             w_tmp_h, w_buf, w_sum_buf, out_buf, fused_hps, fused_lps,
                             work_buf, code_buf)
