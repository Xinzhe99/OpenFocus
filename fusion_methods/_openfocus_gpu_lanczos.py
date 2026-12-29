"""Device-to-device Lanczos4 inverse warp and exposure into interleaved float32."""
from __future__ import annotations

from dataclasses import dataclass
from string import Template
from threading import Lock

import cv2
import numpy as np

from core._lanczos_warp import weight_table
from fusion_methods._openfocus_gpu_base import (
    GpuError, _build_cached_program, _device_cache_key, _enqueue_kernel,
)
from utils.logging_setup import get_logger

_log = get_logger(__name__)
# OpenCV builds that contract multiply-add, such as its ARM wheels, round sampling
# phases and float tap sums once instead of twice. FUSED_HOST repeats that, with
# the first product fused onto the rounded second one, so taps 0 and 1 stay a pair.
_ARITHMETIC = '''
#define PAIR_int(p0, w0, p1, w1) ((p0) * (w0) + (p1) * (w1))
#define MAC_int(sum, p, w) ((sum) + (p) * (w))
#ifdef FUSED_HOST
#define PHASE(p, q, r) fma((p), (double)dx, fma((p), (double)x0, (q) * y) + (r))
#define PAIR_float(p0, w0, p1, w1) fma((p0), (w0), (p1) * (w1))
#define MAC_float(sum, p, w) fma((p), (w), (sum))
#else
#define PHASE(p, q, r) ((((p) * x0 + (q) * y) + (r)) + (p) * dx)
#define PAIR_float(p0, w0, p1, w1) ((p0) * (w0) + (p1) * (w1))
#define MAC_float(sum, p, w) ((sum) + (p) * (w))
#endif
'''
_FUSED_OPTIONS = ['-DFUSED_HOST=1']
_BODY = Template('''
__kernel void k_opencl_ingest_lanczos4_$tag(
        __global const $pixel *src, __global float *dst,
        double a, double b, double c, double d, double e, double f,
        double g, double h, double i, __global const $coeff *weights,
        float g0, float g1, float g2, float g3, int src_h, int src_w, int channels,
        int dst_h, int dst_w, float hi, int border_replicate) {
    int x = get_global_id(0), y = get_global_id(1);
    if (x >= dst_w || y >= dst_h) return;
    // Match OpenCV's block-row origin so half-phase ties need no host repair.
    int dx = dst_h >= 16 ? (x & 63) : x % (1024 / dst_h);
    int x0 = x - dx;
    double scale = 32.0 / PHASE(g, h, i);
    double fx = PHASE(a, b, c) * scale;
    double fy = PHASE(d, e, f) * scale;
    int qx = convert_int_rte(fx), qy = convert_int_rte(fy);
    int sx = (qx >> 5) - 3, sy = (qy >> 5) - 3;
    __global const $coeff *coeffs = weights + (((qy & 31) * 32 + (qx & 31)) * 64);
    int inside = sx >= 0 && sx + 7 < src_w && sy >= 0 && sy + 7 < src_h;
    if (inside && channels == 3) {
        $acc s0 = $zero, s1 = $zero, s2 = $zero;
        __global const $pixel *row = src + ((size_t)sy * src_w + sx) * 3;
        size_t row_step = (size_t)src_w * 3;
        for (int j = 0; j < 8; ++j, row += row_step) {
            __global const $coeff *w = coeffs + j * 8;
            $coeff w0 = w[0], w1 = w[1];
            $acc r0 = PAIR_$acc(($acc)row[0], w0, ($acc)row[3], w1);
            $acc r1 = PAIR_$acc(($acc)row[1], w0, ($acc)row[4], w1);
            $acc r2 = PAIR_$acc(($acc)row[2], w0, ($acc)row[5], w1);
            for (int k = 2; k < 8; ++k) {
                $coeff wk = w[k];
                __global const $pixel *p = row + k * 3;
                r0 = MAC_$acc(r0, ($acc)p[0], wk);
                r1 = MAC_$acc(r1, ($acc)p[1], wk);
                r2 = MAC_$acc(r2, ($acc)p[2], wk);
            }
            s0 += r0; s1 += r1; s2 += r2;
        }
        size_t dst_off = ((size_t)y * dst_w + x) * 3;
        dst[dst_off + 0] = clamp((float)($rounded0) * g0, 0.0f, hi);
        dst[dst_off + 1] = clamp((float)($rounded1) * g1, 0.0f, hi);
        dst[dst_off + 2] = clamp((float)($rounded2) * g2, 0.0f, hi);
        return;
    }
    for (int ch = 0; ch < channels; ++ch) {
        $acc sum = $zero;
        // OpenCV groups interior taps by row but adds border taps individually.
        if (inside) {
            __global const $pixel *row = src + ((size_t)sy * src_w + sx) * channels + ch;
            for (int j = 0; j < 8; ++j, row += (size_t)src_w * channels) {
                __global const $coeff *w = coeffs + j * 8;
                $acc r = PAIR_$acc(($acc)row[0], w[0], ($acc)row[channels], w[1]);
                for (int k = 2; k < 8; ++k) r = MAC_$acc(r, ($acc)row[k * channels], w[k]);
                sum += r;
            }
        } else {
            for (int j = 0; j < 8; ++j) {
                int yy = sy + j;
                if (border_replicate) { yy = clamp(yy, 0, src_h - 1); }
                else if (yy < 0 || yy >= src_h) continue;
                __global const $pixel *row = src + (size_t)yy * src_w * channels + ch;
                for (int k = 0; k < 8; ++k) {
                    int xx = sx + k;
                    if (border_replicate) { xx = clamp(xx, 0, src_w - 1); }
                    else if (xx < 0 || xx >= src_w) continue;
                    sum = MAC_$acc(sum, ($acc)row[xx * channels], coeffs[j * 8 + k]);
                }
            }
        }
        float value = (float)($rounded);
        float gain = ch == 0 ? g0 : ch == 1 ? g1 : ch == 2 ? g2 : g3;
        dst[((size_t)y * dst_w + x) * channels + ch] = clamp(value * gain, 0.0f, hi);
    }
}
''')
_GRAY_BODY = Template('''
__kernel void k_opencl_ingest_lanczos4_gray_$tag(
        __global const $pixel *src, __global ushort *dst,
        double a, double b, double c, double d, double e, double f,
        double g, double h, double i, __global const $coeff *weights,
        float g0, float g1, float g2, int src_h, int src_w, int channels,
        int dst_h, int dst_w, int scale, int border_replicate) {
    int x = get_global_id(0), y = get_global_id(1);
    if (x >= dst_w || y >= dst_h) return;
    int dx = dst_h >= 16 ? (x & 63) : x % (1024 / dst_h);
    int x0 = x - dx;
    double dscale = 32.0 / PHASE(g, h, i);
    double fx = PHASE(a, b, c) * dscale;
    double fy = PHASE(d, e, f) * dscale;
    int qx = convert_int_rte(fx), qy = convert_int_rte(fy);
    int sx = (qx >> 5) - 3, sy = (qy >> 5) - 3;
    __global const $coeff *coeffs = weights + (((qy & 31) * 32 + (qx & 31)) * 64);
    int inside = sx >= 0 && sx + 7 < src_w && sy >= 0 && sy + 7 < src_h;
    size_t dst_p = (size_t)y * dst_w + x;
    if (channels == 3) {
        $acc s0 = $zero, s1 = $zero, s2 = $zero;
        if (inside) {
            __global const $pixel *row = src + ((size_t)sy * src_w + sx) * 3;
            size_t row_step = (size_t)src_w * 3;
            for (int j = 0; j < 8; ++j, row += row_step) {
                __global const $coeff *w = coeffs + j * 8;
                $coeff w0 = w[0], w1 = w[1];
                $acc r0 = PAIR_$acc(($acc)row[0], w0, ($acc)row[3], w1);
                $acc r1 = PAIR_$acc(($acc)row[1], w0, ($acc)row[4], w1);
                $acc r2 = PAIR_$acc(($acc)row[2], w0, ($acc)row[5], w1);
                for (int k = 2; k < 8; ++k) {
                    $coeff wk = w[k];
                    __global const $pixel *p = row + k * 3;
                    r0 = MAC_$acc(r0, ($acc)p[0], wk);
                    r1 = MAC_$acc(r1, ($acc)p[1], wk);
                    r2 = MAC_$acc(r2, ($acc)p[2], wk);
                }
                s0 += r0; s1 += r1; s2 += r2;
            }
        } else {
            for (int j = 0; j < 8; ++j) {
                int yy = sy + j;
                if (border_replicate) { yy = clamp(yy, 0, src_h - 1); }
                else if (yy < 0 || yy >= src_h) continue;
                __global const $pixel *row = src + (size_t)yy * src_w * 3;
                for (int k = 0; k < 8; ++k) {
                    int xx = sx + k;
                    if (border_replicate) { xx = clamp(xx, 0, src_w - 1); }
                    else if (xx < 0 || xx >= src_w) continue;
                    $coeff wk = coeffs[j * 8 + k];
                    __global const $pixel *p = row + (size_t)xx * 3;
                    s0 = MAC_$acc(s0, ($acc)p[0], wk);
                    s1 = MAC_$acc(s1, ($acc)p[1], wk);
                    s2 = MAC_$acc(s2, ($acc)p[2], wk);
                }
            }
        }
        float n0 = clamp((float)($rounded0) * g0, 0.0f, 1.0f);
        float n1 = clamp((float)($rounded1) * g1, 0.0f, 1.0f);
        float n2 = clamp((float)($rounded2) * g2, 0.0f, 1.0f);
        ulong p0 = (ulong)($pixel)clamp(rint(n0 * $maxv), 0.0f, $maxv);
        ulong p1 = (ulong)($pixel)clamp(rint(n1 * $maxv), 0.0f, $maxv);
        ulong p2 = (ulong)($pixel)clamp(rint(n2 * $maxv), 0.0f, $maxv);
        dst[dst_p] = (ushort)(((p0 + p1 + p2) * (ulong)scale * 85ul) >> 8);
        return;
    }
    int use_ch = channels >= 3 ? 3 : channels;
    ulong total = 0;
    for (int ch = 0; ch < use_ch; ++ch) {
        $acc sum = $zero;
        if (inside) {
            __global const $pixel *row = src + ((size_t)sy * src_w + sx) * channels + ch;
            for (int j = 0; j < 8; ++j, row += (size_t)src_w * channels) {
                __global const $coeff *w = coeffs + j * 8;
                $acc r = PAIR_$acc(($acc)row[0], w[0], ($acc)row[channels], w[1]);
                for (int k = 2; k < 8; ++k) r = MAC_$acc(r, ($acc)row[k * channels], w[k]);
                sum += r;
            }
        } else {
            for (int j = 0; j < 8; ++j) {
                int yy = sy + j;
                if (border_replicate) { yy = clamp(yy, 0, src_h - 1); }
                else if (yy < 0 || yy >= src_h) continue;
                __global const $pixel *row = src + (size_t)yy * src_w * channels + ch;
                for (int k = 0; k < 8; ++k) {
                    int xx = sx + k;
                    if (border_replicate) { xx = clamp(xx, 0, src_w - 1); }
                    else if (xx < 0 || xx >= src_w) continue;
                    sum = MAC_$acc(sum, ($acc)row[xx * channels], coeffs[j * 8 + k]);
                }
            }
        }
        float gain = ch == 0 ? g0 : ch == 1 ? g1 : g2;
        float norm = clamp((float)($rounded) * gain, 0.0f, 1.0f);
        total += (ulong)($pixel)clamp(rint(norm * $maxv), 0.0f, $maxv);
    }
    if (channels == 1) dst[dst_p] = (ushort)(total * (ulong)scale);
    else if (channels >= 3) dst[dst_p] = (ushort)((total * (ulong)scale * 85ul) >> 8);
    else dst[dst_p] = (ushort)((total / 3ul) * (ulong)scale);
}
''')
_IDENTITY_GRAY_BODY = Template('''
__kernel void k_opencl_ingest_identity_gray_$tag(
        __global const $pixel *src, __global ushort *dst,
        float g0, float g1, float g2, int channels, ulong n_pixels, int scale) {
    size_t p = get_global_id(0);
    if (p >= (size_t)n_pixels) return;
    if (channels == 3) {
        size_t base = p * 3;
        float n0 = clamp((float)src[base + 0] * g0, 0.0f, 1.0f);
        float n1 = clamp((float)src[base + 1] * g1, 0.0f, 1.0f);
        float n2 = clamp((float)src[base + 2] * g2, 0.0f, 1.0f);
        ulong p0 = (ulong)($pixel)clamp(rint(n0 * $maxv), 0.0f, $maxv);
        ulong p1 = (ulong)($pixel)clamp(rint(n1 * $maxv), 0.0f, $maxv);
        ulong p2 = (ulong)($pixel)clamp(rint(n2 * $maxv), 0.0f, $maxv);
        dst[p] = (ushort)(((p0 + p1 + p2) * (ulong)scale * 85ul) >> 8);
        return;
    }
    int use_ch = channels >= 3 ? 3 : channels;
    ulong total = 0;
    size_t base = p * (size_t)channels;
    for (int ch = 0; ch < use_ch; ++ch) {
        float gain = ch == 0 ? g0 : ch == 1 ? g1 : g2;
        float norm = clamp((float)src[base + ch] * gain, 0.0f, 1.0f);
        total += (ulong)($pixel)clamp(rint(norm * $maxv), 0.0f, $maxv);
    }
    if (channels == 1) dst[p] = (ushort)(total * (ulong)scale);
    else if (channels >= 3) dst[p] = (ushort)((total * (ulong)scale * 85ul) >> 8);
    else dst[p] = (ushort)((total / 3ul) * (ulong)scale);
}
''')
_IDENTITY_MERGE_BODY = Template('''
__kernel void k_opencl_merge_identity_${tag}_${dtag}(
        __global ushort *acc, __global const $pixel *src, __global const $depth_t *depth,
        float g0, float g1, float g2, int channels, int dst_w, int step, int index,
        int scale, int reverse, int dst_y_off, int band_h, int src_y_off) {
    int x = get_global_id(0), yl = get_global_id(1);
    if (x >= dst_w || yl >= band_h) return;
    int y = yl + dst_y_off;
    size_t pixel = (size_t)y * (size_t)dst_w + (size_t)x;
    int weight = 1024;
    if (index != 0) {
        long dcode = (long)depth[pixel];
        if ($check_bounds && (dcode < 0 || dcode > 131070)) return;
        long delta = dcode - (long)step * index;
        if (delta >= 0) { if (delta > step) return; }
        else {
            if (delta <= -step) return;
            weight = 1024 - (int)(((-delta) << 10) / step);
            if (weight <= 0) return;
        }
    }
    size_t src_px = (size_t)(y - src_y_off) * (size_t)dst_w + (size_t)x;
    if (channels == 3) {
        size_t sb = src_px * 3;
        float n0 = clamp((float)src[sb + 0] * g0, 0.0f, 1.0f);
        float n1 = clamp((float)src[sb + 1] * g1, 0.0f, 1.0f);
        float n2 = clamp((float)src[sb + 2] * g2, 0.0f, 1.0f);
        int v0 = (int)($pixel)clamp(rint((reverse ? n2 : n0) * $maxv), 0.0f, $maxv) * scale;
        int v1 = (int)($pixel)clamp(rint(n1 * $maxv), 0.0f, $maxv) * scale;
        int v2 = (int)($pixel)clamp(rint((reverse ? n0 : n2) * $maxv), 0.0f, $maxv) * scale;
        size_t base = pixel * 3;
        if (weight == 1024) {
            acc[base + 0] = (ushort)v0;
            acc[base + 1] = (ushort)v1;
            acc[base + 2] = (ushort)v2;
        } else {
            int invw = 1024 - weight;
            acc[base + 0] = (ushort)(((int)acc[base + 0] * invw + v0 * weight) >> 10);
            acc[base + 1] = (ushort)(((int)acc[base + 1] * invw + v1 * weight) >> 10);
            acc[base + 2] = (ushort)(((int)acc[base + 2] * invw + v2 * weight) >> 10);
        }
        return;
    }
    for (int ch = 0; ch < channels; ++ch) {
        float gain = ch == 0 ? g0 : ch == 1 ? g1 : ch == 2 ? g2 : (1.0f / $maxv);
        float norm = clamp((float)src[src_px * (size_t)channels + ch] * gain, 0.0f, 1.0f);
        int value = (int)($pixel)clamp(rint(norm * $maxv), 0.0f, $maxv) * scale;
        size_t k = pixel * (size_t)channels + ch;
        acc[k] = (weight == 1024) ? (ushort)value
                                  : (ushort)(((int)acc[k] * (1024 - weight) + value * weight) >> 10);
    }
}
''')
_MERGE_BODY = Template('''
__kernel void k_opencl_merge_lanczos4_${tag}_${dtag}(
        __global ushort *acc, __global const $pixel *src, __global const $depth_t *depth,
        double a, double b, double c, double d, double e, double f,
        double g, double h, double i, __global const $coeff *weights,
        float g0, float g1, float g2, int src_full_h, int src_w, int channels,
        int dst_full_h, int dst_w, int step, int index, int scale, int reverse,
        int dst_y_off, int band_h, int src_y_off, int src_band_h, int border_replicate) {
    int x = get_global_id(0), yl = get_global_id(1);
    if (x >= dst_w || yl >= band_h) return;
    int y = yl + dst_y_off;
    size_t pixel = (size_t)y * dst_w + x;
    int weight = 1024;
    if (index != 0) {
        long dcode = (long)depth[pixel];
        if ($check_bounds && (dcode < 0 || dcode > 131070)) return;
        long delta = dcode - (long)step * index;
        if (delta >= 0) { if (delta > step) return; }
        else {
            if (delta <= -step) return;
            weight = 1024 - (int)(((-delta) << 10) / step);
            if (weight <= 0) return;
        }
    }
    int dx = dst_full_h >= 16 ? (x & 63) : x % (1024 / dst_full_h);
    int x0 = x - dx;
    double dscale = 32.0 / PHASE(g, h, i);
    double fx = PHASE(a, b, c) * dscale;
    double fy = PHASE(d, e, f) * dscale;
    int qx = convert_int_rte(fx), qy = convert_int_rte(fy);
    int sx = (qx >> 5) - 3, sy = (qy >> 5) - 3;
    __global const $coeff *coeffs = weights + (((qy & 31) * 32 + (qx & 31)) * 64);
    int src_y_end = src_y_off + src_band_h;
    int inside = sx >= 0 && sx + 7 < src_w && sy >= src_y_off && sy + 7 < src_y_end && sy >= 0 && sy + 7 < src_full_h;
    if (channels == 3) {
        $acc s0 = $zero, s1 = $zero, s2 = $zero;
        if (inside) {
            __global const $pixel *row = src + ((size_t)(sy - src_y_off) * src_w + sx) * 3;
            size_t row_step = (size_t)src_w * 3;
            for (int j = 0; j < 8; ++j, row += row_step) {
                __global const $coeff *w = coeffs + j * 8;
                $coeff w0 = w[0], w1 = w[1];
                $acc r0 = PAIR_$acc(($acc)row[0], w0, ($acc)row[3], w1);
                $acc r1 = PAIR_$acc(($acc)row[1], w0, ($acc)row[4], w1);
                $acc r2 = PAIR_$acc(($acc)row[2], w0, ($acc)row[5], w1);
                for (int k = 2; k < 8; ++k) {
                    $coeff wk = w[k];
                    __global const $pixel *p = row + k * 3;
                    r0 = MAC_$acc(r0, ($acc)p[0], wk);
                    r1 = MAC_$acc(r1, ($acc)p[1], wk);
                    r2 = MAC_$acc(r2, ($acc)p[2], wk);
                }
                s0 += r0; s1 += r1; s2 += r2;
            }
        } else {
            for (int j = 0; j < 8; ++j) {
                int yy = sy + j;
                if (border_replicate) {
                    yy = clamp(yy, 0, src_full_h - 1);
                    if (yy < src_y_off || yy >= src_y_end) continue;
                } else if (yy < 0 || yy >= src_full_h || yy < src_y_off || yy >= src_y_end) continue;
                __global const $pixel *row = src + (size_t)(yy - src_y_off) * src_w * 3;
                for (int k = 0; k < 8; ++k) {
                    int xx = sx + k;
                    if (border_replicate) { xx = clamp(xx, 0, src_w - 1); }
                    else if (xx < 0 || xx >= src_w) continue;
                    $coeff wk = coeffs[j * 8 + k];
                    __global const $pixel *p = row + (size_t)xx * 3;
                    s0 = MAC_$acc(s0, ($acc)p[0], wk);
                    s1 = MAC_$acc(s1, ($acc)p[1], wk);
                    s2 = MAC_$acc(s2, ($acc)p[2], wk);
                }
            }
        }
        float n0 = clamp((float)($rounded0) * g0, 0.0f, 1.0f);
        float n1 = clamp((float)($rounded1) * g1, 0.0f, 1.0f);
        float n2 = clamp((float)($rounded2) * g2, 0.0f, 1.0f);
        int v0 = (int)($pixel)clamp(rint((reverse ? n2 : n0) * $maxv), 0.0f, $maxv) * scale;
        int v1 = (int)($pixel)clamp(rint(n1 * $maxv), 0.0f, $maxv) * scale;
        int v2 = (int)($pixel)clamp(rint((reverse ? n0 : n2) * $maxv), 0.0f, $maxv) * scale;
        size_t base = pixel * 3;
        if (weight == 1024) {
            acc[base + 0] = (ushort)v0;
            acc[base + 1] = (ushort)v1;
            acc[base + 2] = (ushort)v2;
        } else {
            int invw = 1024 - weight;
            acc[base + 0] = (ushort)(((int)acc[base + 0] * invw + v0 * weight) >> 10);
            acc[base + 1] = (ushort)(((int)acc[base + 1] * invw + v1 * weight) >> 10);
            acc[base + 2] = (ushort)(((int)acc[base + 2] * invw + v2 * weight) >> 10);
        }
        return;
    }
    for (int ch = 0; ch < channels; ++ch) {
        $acc sum = $zero;
        if (inside) {
            __global const $pixel *row = src + ((size_t)(sy - src_y_off) * src_w + sx) * channels + ch;
            for (int j = 0; j < 8; ++j, row += (size_t)src_w * channels) {
                __global const $coeff *w = coeffs + j * 8;
                $acc r = PAIR_$acc(($acc)row[0], w[0], ($acc)row[channels], w[1]);
                for (int k = 2; k < 8; ++k) r = MAC_$acc(r, ($acc)row[k * channels], w[k]);
                sum += r;
            }
        } else {
            for (int j = 0; j < 8; ++j) {
                int yy = sy + j;
                if (border_replicate) {
                    yy = clamp(yy, 0, src_full_h - 1);
                    if (yy < src_y_off || yy >= src_y_end) continue;
                } else if (yy < 0 || yy >= src_full_h || yy < src_y_off || yy >= src_y_end) continue;
                __global const $pixel *row = src + (size_t)(yy - src_y_off) * src_w * channels + ch;
                for (int k = 0; k < 8; ++k) {
                    int xx = sx + k;
                    if (border_replicate) { xx = clamp(xx, 0, src_w - 1); }
                    else if (xx < 0 || xx >= src_w) continue;
                    sum = MAC_$acc(sum, ($acc)row[xx * channels], coeffs[j * 8 + k]);
                }
            }
        }
        float gain = ch == 0 ? g0 : ch == 1 ? g1 : ch == 2 ? g2 : (1.0f / $maxv);
        float norm = clamp((float)($rounded) * gain, 0.0f, 1.0f);
        int value = (int)($pixel)clamp(rint(norm * $maxv), 0.0f, $maxv) * scale;
        size_t k = pixel * channels + ch;
        acc[k] = (weight == 1024) ? (ushort)value
                                  : (ushort)(((int)acc[k] * (1024 - weight) + value * weight) >> 10);
    }
}
''')
_U8_SUB = dict(tag='u8', pixel='uchar', coeff='short', acc='int', zero='1 << 14', maxv='255.0f',
               rounded='clamp(sum >> 15, 0, 255)', rounded0='clamp(s0 >> 15, 0, 255)',
               rounded1='clamp(s1 >> 15, 0, 255)', rounded2='clamp(s2 >> 15, 0, 255)')
_U16_SUB = dict(tag='u16', pixel='ushort', coeff='float', acc='float', zero='0.0f', maxv='65535.0f',
                rounded='convert_ushort_rte(clamp(sum, 0.0f, 65535.0f))',
                rounded0='convert_ushort_rte(clamp(s0, 0.0f, 65535.0f))',
                rounded1='convert_ushort_rte(clamp(s1, 0.0f, 65535.0f))',
                rounded2='convert_ushort_rte(clamp(s2, 0.0f, 65535.0f))')
_SOURCE = (
    '#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n#pragma OPENCL FP_CONTRACT OFF\n' + _ARITHMETIC
    + _BODY.substitute(**_U8_SUB) + _BODY.substitute(**_U16_SUB)
    + _GRAY_BODY.substitute(**_U8_SUB) + _GRAY_BODY.substitute(**_U16_SUB)
    + _IDENTITY_GRAY_BODY.substitute(**_U8_SUB) + _IDENTITY_GRAY_BODY.substitute(**_U16_SUB)
    + _IDENTITY_MERGE_BODY.substitute(**_U8_SUB, dtag='u16', depth_t='ushort', check_bounds='0')
    + _IDENTITY_MERGE_BODY.substitute(**_U8_SUB, dtag='i64', depth_t='long', check_bounds='1')
    + _IDENTITY_MERGE_BODY.substitute(**_U16_SUB, dtag='u16', depth_t='ushort', check_bounds='0')
    + _IDENTITY_MERGE_BODY.substitute(**_U16_SUB, dtag='i64', depth_t='long', check_bounds='1')
    + _MERGE_BODY.substitute(**_U8_SUB, dtag='u16', depth_t='ushort', check_bounds='0')
    + _MERGE_BODY.substitute(**_U8_SUB, dtag='i64', depth_t='long', check_bounds='1')
    + _MERGE_BODY.substitute(**_U16_SUB, dtag='u16', depth_t='ushort', check_bounds='0')
    + _MERGE_BODY.substitute(**_U16_SUB, dtag='i64', depth_t='long', check_bounds='1'))


def supports_exact_lanczos(device) -> bool:
    try:
        import pyopencl as cl
        return bool(device is not None and device.endian_little and 'cl_khr_fp64' in device.extensions.split()
                    and device.double_fp_config & cl.device_fp_config.ROUND_TO_NEAREST)
    except Exception:
        _log.debug('OpenCL Lanczos4 capability query failed', exc_info=True)
        return False


class _MismatchError(GpuError):
    """The device ran the check, but its pixels differ from OpenCV's."""


@dataclass
class _Resources:
    context: object
    weights: tuple
    program: object = None
    verified: bool = False
    mismatch: str = ''
    kernels: tuple = ()
    gray_kernels: tuple = ()
    identity_gray_kernels: tuple = ()
    merge_kernels: tuple = ()
    identity_merge_kernels: tuple = ()


_lock = Lock()
_cache = {}


def _resources(cl, context, device):
    key = id(context), _device_cache_key(device)
    if key not in _cache:
        flags = cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR
        # weight_table takes the source pixel dtype, yielding int16 Q15 or float32.
        weights = tuple(cl.Buffer(context, flags, hostbuf=weight_table(dtype))
                        for dtype in (np.uint8, np.uint16))
        if len(_cache) == 2:
            del _cache[next(iter(_cache))]
        _cache[key] = _Resources(context, weights)
    return _cache[key]


def lanczos_weight_buffers(cl, context, device) -> tuple:
    """Return the context's read-only (Q15, float32) phase tables."""
    with _lock:
        return _resources(cl, context, device).weights


def _set_program(cl, entry, program):
    def pairs(name, suffix=''):
        return tuple(cl.Kernel(program, f'k_opencl_{name}_{tag}{suffix}') for tag in ('u8', 'u16'))

    # Swap all kernels at once, so one entry never mixes two builds.
    (entry.kernels, entry.gray_kernels, entry.identity_gray_kernels, entry.merge_kernels,
     entry.identity_merge_kernels, entry.program) = (
        pairs('ingest_lanczos4'), pairs('ingest_lanczos4_gray'), pairs('ingest_identity_gray'),
        tuple(zip(pairs('merge_lanczos4', '_u16'), pairs('merge_lanczos4', '_i64'))),
        tuple(zip(pairs('merge_identity', '_u16'), pairs('merge_identity', '_i64'))), program)


def _has_fast_fma(cl, device) -> bool:
    try:
        fma = cl.device_fp_config.FMA
        return bool(device.single_fp_config & fma and device.double_fp_config & fma)
    except Exception:
        _log.debug('OpenCL fma capability query failed', exc_info=True)
        return False


def _matching_program(cl, device, context, entry):
    """Return the build that reproduces the installed OpenCV, or raise GpuError."""
    queue = cl.CommandQueue(context, device=device)
    program = entry.program or _build_cached_program(cl, device, context, _SOURCE)
    try:
        _self_check(cl, queue, program, *entry.weights)
        return program
    except _MismatchError as exc:
        if not _has_fast_fma(cl, device):
            raise
        mismatch = exc
    try:
        program = _build_cached_program(cl, device, context, _SOURCE, options=_FUSED_OPTIONS)
        _self_check(cl, queue, program, *entry.weights)
    except _MismatchError:
        raise
    except Exception as exc:
        _log.debug('OpenCL Lanczos4 build with fma failed', exc_info=True)
        raise GpuError(str(mismatch)) from exc
    return program


def _program(cl, device, context, verify):
    entry = _resources(cl, context, device)
    if entry.mismatch and verify:
        raise GpuError(entry.mismatch)
    if entry.program is None and not supports_exact_lanczos(device):
        raise GpuError('OpenCL Lanczos4 requires fp64 and round-to-nearest')
    if verify and not entry.verified:
        try:
            program = _matching_program(cl, device, context, entry)
        except _MismatchError as exc:  # a transient device error may be retried
            entry.mismatch = str(exc)
            raise
        if program is not entry.program:
            _set_program(cl, entry, program)
        entry.verified = True
    elif entry.program is None:
        _set_program(cl, entry, _build_cached_program(cl, device, context, _SOURCE))
    return entry


def lanczos_program(cl, device, context, *, verify: bool = True):
    """Build once per device/context and verify before the first checked use."""
    with _lock:
        return _program(cl, device, context, verify).program


def _enqueue(kernel, queue, src, dst, matrix, weights, gain, src_shape, dst_shape, hi,
             border_replicate=False, wait_for=None):
    height, width = dst_shape
    return _enqueue_kernel(kernel, queue, (width, height), None, src, dst, *matrix.flat, weights,
                           *gain[:4], *map(np.int32, src_shape), np.int32(height), np.int32(width),
                           np.float32(hi), np.int32(1 if border_replicate else 0),
                           wait_for=wait_for, pad=True)


def run_lanczos_ingest(chain, queue, src_dev_buf, dst_dev_buf, *, src_shape, dst_shape, src_dtype,
                       matrix=None, gain=None, hi=None, border_replicate: bool = False, wait_for=None):
    """Enqueue a dst-to-src warp. Pass gain / peak and hi=1 for normalized ingest.

    By default the output stays in source units. Channel four always has unity gain.
    """
    from fusion_methods._openfocus_gpu_post import _gain_vector

    dtype = np.dtype(src_dtype)
    if dtype not in (np.uint8, np.uint16) or not 1 <= src_shape[2] <= 4:
        raise GpuError(f'Unsupported Lanczos4 source {src_shape} {dtype}')
    inverse = np.eye(3) if matrix is None else np.asarray(matrix, np.float64)
    if inverse.size != 9:
        raise GpuError('Lanczos4 ingest matrix must be a 3x3 homography')
    index = dtype.itemsize - 1
    gain = _gain_vector(gain)
    if hi is None:
        hi = np.iinfo(dtype).max
    # Setting kernel arguments and enqueueing must be atomic for shared kernels.
    with _lock:
        entry = _program(chain.cl, chain.device, chain.ctx, True)
        return _enqueue(entry.kernels[index], queue if queue is not None else chain.q,
                        src_dev_buf, dst_dev_buf, inverse, entry.weights[index], gain,
                        src_shape, dst_shape, hi, border_replicate, wait_for)


def run_lanczos_depth_gray(chain, queue, src_dev_buf, gray_dev_buf, *, src_shape, dst_shape,
                           src_dtype, matrix, gain=None, scale: int = 1, reverse: bool = False,
                           border_replicate: bool = False, wait_for=None):
    """Fused Lanczos4 warp + exposure gain + pack + OpenFocus B gray16 in one kernel."""
    from fusion_methods._openfocus_gpu_post import _gain_vector, _is_identity_matrix

    dtype = np.dtype(src_dtype)
    if dtype not in (np.uint8, np.uint16) or not 1 <= src_shape[2] <= 4:
        return None
    inverse = np.asarray(matrix, np.float64)
    if inverse.size != 9:
        return None
    t_idx = dtype.itemsize - 1
    peak = float(np.iinfo(dtype).max)
    gain_vec = _gain_vector(gain, reverse=bool(reverse and src_shape[2] == 3)) / np.float32(peak)
    height, width = int(dst_shape[0]), int(dst_shape[1])
    use_identity = (int(src_shape[0]) == height and int(src_shape[1]) == width and _is_identity_matrix(inverse))
    with _lock:
        entry = _program(chain.cl, chain.device, chain.ctx, True)
        if use_identity:
            n_pixels = height * width
            event = _enqueue_kernel(
                entry.identity_gray_kernels[t_idx], queue if queue is not None else chain.q,
                (n_pixels,), None, src_dev_buf, gray_buf_arg := gray_dev_buf, *gain_vec[:3],
                np.int32(src_shape[2]), np.uint64(n_pixels), np.int32(scale),
                wait_for=wait_for, pad=True,
            )
            del gray_buf_arg
        else:
            event = _enqueue_kernel(
                entry.gray_kernels[t_idx], queue if queue is not None else chain.q,
                (width, height), None, src_dev_buf, gray_dev_buf, *inverse.flat,
                entry.weights[t_idx], *gain_vec[:3], *map(np.int32, src_shape),
                np.int32(height), np.int32(width), np.int32(scale),
                np.int32(1 if border_replicate else 0), wait_for=wait_for, pad=True,
            )
    return event


def try_lanczos_merge(ingest, queue, acc_buf, src_buf, depth_buf, *, u16_depth,
                      src_shape, dst_shape, src_dtype, index, step, scale, reverse, wait_for=None,
                      dst_y_off: int = 0, band_h=None, src_y_off: int = 0, src_full_h=None):
    """Run depth-gated fused Lanczos4 merge when eligible, else return None."""
    if index < 0 or ingest.interpolation != 'lanczos':
        return None
    matrix = ingest.matrix(index)
    dtype = np.dtype(src_dtype)
    if matrix is None or dtype not in (np.uint8, np.uint16) or not 1 <= src_shape[2] <= 4:
        return None
    from fusion_methods._openfocus_gpu_post import _gain_vector, _is_identity_matrix

    chain = ingest.chain
    inverse = np.asarray(matrix, np.float64)
    if inverse.size != 9:
        raise GpuError('Lanczos4 merge matrix must be a 3x3 homography')
    t_idx, d_idx = dtype.itemsize - 1, 0 if u16_depth else 1
    peak = float(np.iinfo(dtype).max)
    gain_vec = _gain_vector(ingest.gain(index), reverse=bool(reverse and src_shape[2] == 3)) / np.float32(peak)
    height, width = int(dst_shape[0]), int(dst_shape[1])
    bh = height if band_h is None else int(band_h)
    src_band_h = int(src_shape[0])
    sfh = src_band_h if src_full_h is None else int(src_full_h)
    use_identity = (
        sfh == height and int(src_shape[1]) == width
        and src_y_off <= dst_y_off and dst_y_off + bh <= src_y_off + src_band_h
        and _is_identity_matrix(inverse)
    )
    with _lock:
        entry = _program(chain.cl, chain.device, chain.ctx, True)
        if use_identity:
            event = _enqueue_kernel(
                entry.identity_merge_kernels[t_idx][d_idx], queue if queue is not None else chain.q,
                (width, bh), None, acc_buf, src_buf, depth_buf, *gain_vec[:3],
                np.int32(src_shape[2]), np.int32(width), np.int32(step), np.int32(index),
                np.int32(scale), np.int32(1 if reverse else 0),
                np.int32(dst_y_off), np.int32(bh), np.int32(src_y_off), wait_for=wait_for, pad=True,
            )
        else:
            event = _enqueue_kernel(
                entry.merge_kernels[t_idx][d_idx], queue if queue is not None else chain.q,
                (width, bh), None, acc_buf, src_buf, depth_buf, *inverse.flat,
                entry.weights[t_idx], *gain_vec[:3], np.int32(sfh), np.int32(src_shape[1]),
                np.int32(src_shape[2]), np.int32(height), np.int32(width), np.int32(step),
                np.int32(index), np.int32(scale), np.int32(1 if reverse else 0),
                np.int32(dst_y_off), np.int32(bh), np.int32(src_y_off), np.int32(src_band_h),
                np.int32(1 if getattr(ingest, 'border_replicate', False) else 0),
                wait_for=wait_for, pad=True,
            )
    chain.note_frame_upload()
    chain.frames_seen += 1
    return event


def merge_device_ingest_frame(merge_gpu, src_buf, image, index, step, scale, bgr_rev, is_u8, wait_upload,
                              *, band=None):
    """Run fused Lanczos4 merge or fall back to ingest + pack for OpenFocus B."""
    height, width = merge_gpu._merge_shape[:2]
    channels = 1 if image.ndim == 2 else image.shape[2]
    ingest, epilogue = merge_gpu.device_ingest, merge_gpu.device_epilogue
    is_base = (merge_gpu._device_base is not None and epilogue is not None
               and epilogue.base_frame_index == index)
    if not is_base:
        band_kw = {}
        if band is not None:
            dst_y0, dst_y1, src_y0, src_full_h = band
            band_kw = dict(dst_y_off=dst_y0, band_h=dst_y1 - dst_y0,
                           src_y_off=src_y0, src_full_h=src_full_h)
        event = try_lanczos_merge(
            ingest, merge_gpu.queue, merge_gpu._merge_acc, src_buf, merge_gpu._merge_depth,
            u16_depth=merge_gpu._merge_u16_depth, src_shape=(image.shape[0], image.shape[1], channels),
            dst_shape=(height, width), src_dtype=image.dtype, index=index, step=step,
            scale=scale, reverse=bgr_rev, wait_for=wait_upload, **band_kw)
        if event is not None:
            return event
    chain = ingest.chain
    pixels = height * width
    if merge_gpu._device_work is None:
        merge_gpu._device_work = chain._buffer(pixels * channels * 4, chain.mf.READ_WRITE)
    if merge_gpu._device_codes is None:
        merge_gpu._device_codes = chain._buffer(pixels * channels * 2, chain.mf.READ_WRITE)
    chain.ingest_and_capture_base(
        merge_gpu.queue, src_buf, merge_gpu._device_work,
        src_shape=(image.shape[0], image.shape[1], channels), dst_shape=(height, width),
        src_dtype=image.dtype, matrix=ingest.matrix(index),
        gain=ingest.gain(index), interpolation=ingest.interpolation,
        reverse_rgb=bool(bgr_rev),
        border_replicate=bool(getattr(ingest, 'border_replicate', False)),
        wait_for=wait_upload,
        base_small_dev_buf=merge_gpu._device_base if is_base else None,
        base_scale=epilogue.base_scale if epilogue is not None else 8,
    )
    chain.pack_to_codes(merge_gpu.queue, merge_gpu._device_work, merge_gpu._device_codes,
                        pixels=height * width, channels=channels,
                        dtype=np.uint8 if is_u8 else np.uint16, reverse=bgr_rev)
    return None


def _rounding_edges(matrix, height, width):
    from core._perspective_gpu import _warp_geometry

    geometry = _warp_geometry(matrix, 0, 0, width, height, inverse_map=True)
    if geometry is None:
        raise GpuError('Invalid Lanczos4 self-check geometry')
    inverse, tolerance = geometry
    a, b, c, d, e, f, g, h, i = inverse.flat
    y, x = np.ogrid[:height, :width]
    scale = 32.0 / ((h * y + i) + g * x)
    fx, fy = ((b * y + c) + a * x) * scale, ((e * y + f) + d * x) * scale
    return ((np.abs(fx - np.floor(fx) - 0.5) <= tolerance) |
            (np.abs(fy - np.floor(fy) - 0.5) <= tolerance))


def _self_check(cl, queue, program, weights_u8, weights_u16):
    from core._perspective_gpu import _CHECK_MATRICES

    rng = np.random.default_rng(4916)
    # Include half-phase ties beyond the first block in the perspective probes.
    height, width, channels = shape = (208, 96, 3)
    actual = np.empty(shape, np.float32)
    dst = cl.Buffer(queue.context, cl.mem_flags.WRITE_ONLY, actual.nbytes)
    gain = np.ones(4, np.float32)
    for dtype, tag, weights in ((np.uint8, 'u8', weights_u8), (np.uint16, 'u16', weights_u16)):
        kernel = cl.Kernel(program, f'k_opencl_ingest_lanczos4_{tag}')
        hi = np.iinfo(dtype).max
        image = rng.integers(0, hi + 1, shape, dtype)
        src = cl.Buffer(queue.context, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=image)
        for matrix in _CHECK_MATRICES:
            for border_rep, cv_border in ((False, cv2.BORDER_CONSTANT), (True, cv2.BORDER_REPLICATE)):
                _enqueue(kernel, queue, src, dst, matrix, weights, gain, shape, shape[:2], hi, border_rep)
                cl.enqueue_copy(queue, actual, dst, is_blocking=True)
                expected = cv2.warpPerspective(image, matrix, (width, height),
                                               flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP,
                                               borderMode=cv_border)
                diff = np.abs(actual - expected)
                if not np.all(diff <= 1) or np.any(diff[~_rounding_edges(matrix, height, width)]):
                    raise _MismatchError(f'OpenCL Lanczos4 {tag} self-check differed from OpenCV (max {diff.max()})')
