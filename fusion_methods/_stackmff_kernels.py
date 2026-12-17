"""CPU kernels for StackMFF RGB TIFF packing, luma, resizing, and color reconstruction.

Packing, luma, and StackMFF-V2 reconstruction kernels dispatch to the C++
``core._openfocus_native`` misc kernels when built, then to Numba, and
otherwise raise ``StackMFFKernelUnavailable`` so every call site keeps its
pure-NumPy reference. The remaining weighted/resize kernels stay Numba-only
and degrade to the same exception when numba is absent. The module imports
cleanly without numba.
"""

import numpy as np

from core import _native
from core.algorithm_adapters import DEPTH_KERNEL_STARTUP_BYTES
from core.resource_policy import probe_memory, require_memory
from fusion_methods.neural_common import (
    StackMFFKernelUnavailable, disable_stackmff_kernels, load_stackmff_kernels,
)

try:
    from fusion_methods._depth_kernel import njit
    from numba.core.compiler_lock import global_compiler_lock
    _HAS_NUMBA = True
except ImportError:
    _HAS_NUMBA = False

_SCALE_U16 = np.float32(255.0 / 65535.0)


def _optional_kernel(function):
    if not _HAS_NUMBA:
        def unavailable(*args, **kwargs):
            raise StackMFFKernelUnavailable()
        unavailable.__name__ = function.__name__
        return unavailable
    dispatcher = njit(nogil=True)(function)
    compile_signature = dispatcher.compile

    def compile_with_admission(signature):
        with global_compiler_lock:
            if signature in dispatcher.overloads:
                return compile_signature(signature)
            if load_stackmff_kernels() is None:
                raise StackMFFKernelUnavailable()
            try:
                require_memory(DEPTH_KERNEL_STARTUP_BYTES, probe_memory())
                return compile_signature(signature)
            except MemoryError as exc:
                disable_stackmff_kernels()
                raise StackMFFKernelUnavailable() from exc

    dispatcher.compile = compile_with_admission
    return dispatcher


if _HAS_NUMBA:

    @njit(nogil=True, inline='always')
    def _write_bgr_f32(dst, dy, dx, b, g, r, has_gain, g32, clamp_max):
        if has_gain:
            zero, top = np.float32(0.0), np.float32(clamp_max)
            b = min(top, max(zero, np.float32(b * g32))) if b == b else b
            g = min(top, max(zero, np.float32(g * g32))) if g == g else g
            r = min(top, max(zero, np.float32(r * g32))) if r == r else r
        dst[dy, dx, 0], dst[dy, dx, 1], dst[dy, dx, 2] = b, g, r

    @njit(nogil=True, inline='always')
    def _read_bgr_f32(src, y, x, c0, c1, c2, is_f32, is_u16):
        if is_f32:
            return src[y, x, c0], src[y, x, c1], src[y, x, c2]
        if is_u16:
            s = _SCALE_U16
            return np.float32(src[y, x, c0]) * s, np.float32(src[y, x, c1]) * s, np.float32(src[y, x, c2]) * s
        return np.float32(src[y, x, c0]), np.float32(src[y, x, c1]), np.float32(src[y, x, c2])

    @njit(nogil=True, inline='always')
    def _bt601_u8_luma(r, g, b):
        return np.float32((int(r) * 9798 + int(g) * 19235 + int(b) * 3735 + 16384) >> 15) / np.float32(255.0)


def _make_pack_rgb_to_bgr(name, *, is_u16=False, to_f32=True, indexed=False):
    def _window(src_rgb, y0, x0, h, w, dst_bgr, gain):
        g32, has_gain = np.float32(gain), gain != 1.0
        for dy in range(h):
            sy = y0 + dy
            for dx in range(w):
                b, g, r = _read_bgr_f32(src_rgb, sy, x0 + dx, 2, 1, 0, False, is_u16)
                _write_bgr_f32(dst_bgr, dy, dx, b, g, r, has_gain, g32, np.float32(255.0))

    def _window_u8(src_rgb, y0, x0, h, w, dst_bgr):
        for dy in range(h):
            sy = y0 + dy
            for dx in range(w):
                sx = x0 + dx
                dst_bgr[dy, dx, 0], dst_bgr[dy, dx, 1], dst_bgr[dy, dx, 2] = (
                    src_rgb[sy, sx, 2], src_rgb[sy, sx, 1], src_rgb[sy, sx, 0])

    def _indexed(src_rgb, rows, cols, dst_bgr, gain):
        g32, has_gain = np.float32(gain), gain != 1.0
        for dy in range(rows.shape[0]):
            sy = rows[dy]
            for dx in range(cols.shape[0]):
                b, g, r = _read_bgr_f32(src_rgb, sy, cols[dx], 2, 1, 0, False, is_u16)
                _write_bgr_f32(dst_bgr, dy, dx, b, g, r, has_gain, g32, np.float32(255.0))

    def _indexed_u8(src_rgb, rows, cols, dst_bgr):
        for dy in range(rows.shape[0]):
            sy = rows[dy]
            for dx in range(cols.shape[0]):
                sx = cols[dx]
                dst_bgr[dy, dx, 0], dst_bgr[dy, dx, 1], dst_bgr[dy, dx, 2] = (
                    src_rgb[sy, sx, 2], src_rgb[sy, sx, 1], src_rgb[sy, sx, 0])

    fn = (_indexed if indexed else _window) if to_f32 else (_indexed_u8 if indexed else _window_u8)
    fn.__name__ = name
    njit_fn = _optional_kernel(fn)
    native_name = 'of_smf_pack_rgb_indexed' if indexed else 'of_smf_pack_rgb_window'
    if indexed:
        def dispatcher(src_rgb, rows, cols, dst_bgr, *gain):
            native = _native.misc_kernel(native_name)
            if native is not None:
                native(src_rgb, rows, cols, dst_bgr, gain[0] if gain else 1.0, is_u16, to_f32)
                return
            njit_fn(src_rgb, rows, cols, dst_bgr, *gain)
    else:
        def dispatcher(src_rgb, y0, x0, h, w, dst_bgr, *gain):
            native = _native.misc_kernel(native_name)
            if native is not None:
                native(src_rgb, y0, x0, h, w, dst_bgr, gain[0] if gain else 1.0, is_u16, to_f32)
                return
            njit_fn(src_rgb, y0, x0, h, w, dst_bgr, *gain)
    dispatcher.__name__ = name
    # ``py_func`` keeps the pre-native introspection contract: tests rebuild a
    # cold dispatcher from the underlying Python function.
    dispatcher.py_func = fn
    return dispatcher


pack_rgb_u16_to_bgr_f32 = _make_pack_rgb_to_bgr('pack_rgb_u16_to_bgr_f32', is_u16=True)
pack_rgb_u16_to_bgr_f32_indexed = _make_pack_rgb_to_bgr('pack_rgb_u16_to_bgr_f32_indexed', is_u16=True, indexed=True)
pack_rgb_u8_to_bgr_f32 = _make_pack_rgb_to_bgr('pack_rgb_u8_to_bgr_f32')
pack_rgb_u8_to_bgr_f32_indexed = _make_pack_rgb_to_bgr('pack_rgb_u8_to_bgr_f32_indexed', indexed=True)
pack_rgb_u8_to_bgr_u8 = _make_pack_rgb_to_bgr('pack_rgb_u8_to_bgr_u8', to_f32=False)
pack_rgb_u8_to_bgr_u8_indexed = _make_pack_rgb_to_bgr('pack_rgb_u8_to_bgr_u8_indexed', to_f32=False, indexed=True)


def _make_rgb_u8_to_luma(name, *, indexed=False):
    if indexed:
        def _impl(src_rgb, rows, cols, dst_luma):
            for dy in range(rows.shape[0]):
                sy = rows[dy]
                for dx in range(cols.shape[0]):
                    sx = cols[dx]
                    dst_luma[dy, dx] = _bt601_u8_luma(src_rgb[sy, sx, 0], src_rgb[sy, sx, 1], src_rgb[sy, sx, 2])
    else:
        def _impl(src_rgb, y0, x0, h, w, dst_luma):
            for dy in range(h):
                sy = y0 + dy
                for dx in range(w):
                    sx = x0 + dx
                    dst_luma[dy, dx] = _bt601_u8_luma(src_rgb[sy, sx, 0], src_rgb[sy, sx, 1], src_rgb[sy, sx, 2])
    _impl.__name__ = name
    njit_fn = _optional_kernel(_impl)
    native_name = 'of_smf_rgb_u8_to_luma_indexed' if indexed else 'of_smf_rgb_u8_to_luma_window'
    if indexed:
        def dispatcher(src_rgb, rows, cols, dst_luma):
            native = _native.misc_kernel(native_name)
            if native is not None:
                native(src_rgb, rows, cols, dst_luma)
                return
            njit_fn(src_rgb, rows, cols, dst_luma)
    else:
        def dispatcher(src_rgb, y0, x0, h, w, dst_luma):
            native = _native.misc_kernel(native_name)
            if native is not None:
                native(src_rgb, y0, x0, h, w, dst_luma)
                return
            njit_fn(src_rgb, y0, x0, h, w, dst_luma)
    dispatcher.__name__ = name
    dispatcher.py_func = _impl
    return dispatcher


rgb_u8_to_luma = _make_rgb_u8_to_luma('rgb_u8_to_luma')
rgb_u8_to_luma_indexed = _make_rgb_u8_to_luma('rgb_u8_to_luma_indexed', indexed=True)


def precompute_antialias_taps(old, scale):
    """Precompute separable triangle filter indices and normalized weights."""
    new = int(old * scale)
    if new < 1:
        raise ValueError('Input is too small for the inference scale')
    radius = max(1.0, 1.0 / scale)
    first_arr, cnt_arr = np.empty(new, dtype=np.int32), np.empty(new, dtype=np.int32)
    weights_arr = np.zeros((new, int(np.ceil(2.0 * radius)) + 3), dtype=np.float32)
    for i in range(new):
        center = (i + 0.5) / scale - 0.5
        first, last = max(0, int(np.floor(center - radius)) + 1), min(old, int(np.ceil(center + radius)))
        cnt = last - first
        first_arr[i], cnt_arr[i] = first, cnt
        w = np.maximum(0.0, 1.0 - np.abs(np.arange(first, last) - center) / radius).astype(np.float32)
        weights_arr[i, :cnt] = w / w.sum()
    return first_arr, cnt_arr, weights_arr


@_optional_kernel
def resize_antialias_range(planes, b, n_start, n_stop, vy_first, vy_cnt, vy_w,
                           hx_first, hx_cnt, hx_w, out, row_start, row_stop, row):
    """Resize a band of output rows for each layer using one vertical scratch row."""
    width, nw, zero = planes.shape[-1], hx_first.shape[0], np.float32(0.0)
    for n in range(n_start, n_stop):
        plane, dst = planes[b, n], out[b, n]
        for y in range(row_start, row_stop):
            f, c = vy_first[y], vy_cnt[y]
            if c == 3:
                w0, w1, w2 = vy_w[y, 0], vy_w[y, 1], vy_w[y, 2]
                for x in range(width):
                    row[x] = np.float32(np.float32(np.float32(plane[f, x] * w0) + np.float32(plane[f + 1, x] * w1))
                                        + np.float32(plane[f + 2, x] * w2))
            elif c == 2:
                w0, w1 = vy_w[y, 0], vy_w[y, 1]
                for x in range(width):
                    row[x] = np.float32(np.float32(plane[f, x] * w0) + np.float32(plane[f + 1, x] * w1))
            else:
                for x in range(width):
                    acc = zero
                    for k in range(c):
                        acc = np.float32(acc + np.float32(plane[f + k, x] * vy_w[y, k]))
                    row[x] = acc
            for j in range(nw):
                f, c = hx_first[j], hx_cnt[j]
                if c == 3:
                    dst[y, j] = np.float32(np.float32(np.float32(row[f] * hx_w[j, 0]) + np.float32(row[f + 1] * hx_w[j, 1]))
                                           + np.float32(row[f + 2] * hx_w[j, 2]))
                elif c == 2:
                    dst[y, j] = np.float32(np.float32(row[f] * hx_w[j, 0]) + np.float32(row[f + 1] * hx_w[j, 1]))
                else:
                    acc = zero
                    for k in range(c):
                        acc = np.float32(acc + np.float32(row[f + k] * hx_w[j, k]))
                    dst[y, j] = acc


def _make_v1_nearest_rows(name, *, is_rgb=False, is_u16=False, is_f32=False):
    c0, c1, c2 = (2, 1, 0) if is_rgb else (0, 1, 2)

    def _impl(src, target, best, cb, cr, is_first, y_start, y_stop):
        w = target.shape[1]
        cR, cG, cB = np.float32(0.299), np.float32(0.587), np.float32(0.114)
        for y in range(y_start, y_stop):
            for x in range(w):
                b, g, r = _read_bgr_f32(src, y, x, c0, c1, c2, is_f32, is_u16)
                luma = np.float32(np.float32(np.float32(r * cR) + np.float32(g * cG)) + np.float32(b * cB))
                diff = abs(np.float32(luma - target[y, x]))
                prev = best[y, x]
                if is_first or (diff < prev) or (np.isnan(diff) and not np.isnan(prev)):
                    best[y, x], cb[y, x], cr[y, x] = diff, np.float32(b - luma), np.float32(r - luma)

    _impl.__name__ = name
    return _optional_kernel(_impl)


v1_update_nearest_f32_rows = _make_v1_nearest_rows('v1_update_nearest_f32_rows', is_f32=True)
v1_update_nearest_u16_rows = _make_v1_nearest_rows('v1_update_nearest_u16_rows', is_u16=True)
v1_update_nearest_u8_rows = _make_v1_nearest_rows('v1_update_nearest_u8_rows')
v1_update_nearest_rgb_u16_rows = _make_v1_nearest_rows('v1_update_nearest_rgb_u16_rows', is_rgb=True, is_u16=True)
v1_update_nearest_rgb_u8_rows = _make_v1_nearest_rows('v1_update_nearest_rgb_u8_rows', is_rgb=True)


def v1_update_nearest_f32(src_bgr, target, best, cb, cr, is_first):
    v1_update_nearest_f32_rows(src_bgr, target, best, cb, cr, is_first, 0, target.shape[0])


def v1_update_nearest_u16(src_bgr, target, best, cb, cr, is_first):
    v1_update_nearest_u16_rows(src_bgr, target, best, cb, cr, is_first, 0, target.shape[0])


def v1_update_nearest_u8(src_bgr, target, best, cb, cr, is_first):
    v1_update_nearest_u8_rows(src_bgr, target, best, cb, cr, is_first, 0, target.shape[0])


@_optional_kernel
def v1_weighted_luma_rows(probs, planes, out_luma, y_start, y_stop):
    n_layers, w = probs.shape[1], out_luma.shape[1]
    zero, one, top = np.float32(0.0), np.float32(1.0), np.float32(255.0)
    for y in range(y_start, y_stop):
        if n_layers > 0:
            for x in range(w):
                out_luma[y, x] = np.float32(probs[0, 0, y, x] * planes[0, 0, y, x])
            for n in range(1, n_layers):
                for x in range(w):
                    out_luma[y, x] = np.float32(out_luma[y, x] + np.float32(probs[0, n, y, x] * planes[0, n, y, x]))
            for x in range(w):
                val = out_luma[y, x]
                if val == val:
                    val = min(one, max(zero, val))
                out_luma[y, x] = np.float32(val * top)
        else:
            for x in range(w):
                out_luma[y, x] = zero


@_optional_kernel
def v1_ycbcr_to_bgr_rows(luma, cb, cr, out_bgr, y_start, y_stop):
    w = luma.shape[1]
    c_cb_scale, c_cr_scale, c_128 = np.float32(0.564), np.float32(0.713), np.float32(128.0)
    c_b, c_g_cr, c_g_cb, c_r = np.float32(1.773), np.float32(0.714), np.float32(0.344), np.float32(1.403)
    zero, top = np.float32(0.0), np.float32(255.0)
    for y in range(y_start, y_stop):
        for x in range(w):
            yv = luma[y, x]
            cbv = np.float32(np.float32(np.float32(cb[y, x] * c_cb_scale) + c_128) - c_128)
            crv = np.float32(np.float32(np.float32(cr[y, x] * c_cr_scale) + c_128) - c_128)
            bv = np.float32(yv + np.float32(c_b * cbv))
            gv = np.float32(np.float32(yv - np.float32(c_g_cr * crv)) - np.float32(c_g_cb * cbv))
            rv = np.float32(yv + np.float32(c_r * crv))
            out_bgr[y, x, 0] = min(top, max(zero, bv)) if bv == bv else bv
            out_bgr[y, x, 1] = min(top, max(zero, gv)) if gv == gv else gv
            out_bgr[y, x, 2] = min(top, max(zero, rv)) if rv == rv else rv


@_optional_kernel
def normalize_probs_rows(probs, y_start, y_stop):
    batches, n_layers, _, w = probs.shape
    row_sum = np.empty(w, dtype=np.float32)
    for b in range(batches):
        for y in range(y_start, y_stop):
            for x in range(w):
                row_sum[x] = probs[b, 0, y, x]
            for n in range(1, n_layers):
                for x in range(w):
                    row_sum[x] = np.float32(row_sum[x] + probs[b, n, y, x])
            for n in range(n_layers):
                for x in range(w):
                    probs[b, n, y, x] = np.float32(probs[b, n, y, x] / row_sum[x])


def _make_u8_to_luma_rows(name, *, is_rgb=False):
    c0, c1, c2 = (0, 1, 2) if is_rgb else (2, 1, 0)

    def _impl(src, dst_luma, y_start, y_stop):
        w = src.shape[1]
        for y in range(y_start, y_stop):
            for x in range(w):
                dst_luma[y, x] = _bt601_u8_luma(src[y, x, c0], src[y, x, c1], src[y, x, c2])

    _impl.__name__ = name
    njit_fn = _optional_kernel(_impl)

    def dispatcher(src, dst_luma, y_start, y_stop):
        native = _native.misc_kernel('of_smf_u8_to_luma_rows')
        if native is not None:
            native(src, dst_luma, y_start, y_stop, is_rgb)
            return
        njit_fn(src, dst_luma, y_start, y_stop)
    dispatcher.__name__ = name
    dispatcher.py_func = _impl
    return dispatcher


bgr_u8_to_luma_rows = _make_u8_to_luma_rows('bgr_u8_to_luma_rows')
rgb_u8_to_luma_rows = _make_u8_to_luma_rows('rgb_u8_to_luma_rows', is_rgb=True)


def _make_pack_rows_f32(name, *, is_rgb=False, is_u16=False):
    c0, c1, c2 = (2, 1, 0) if is_rgb else (0, 1, 2)

    def _impl(src, y_start, y_stop, dst_bgr):
        w = src.shape[1]
        for y in range(y_start, y_stop):
            dy = y - y_start
            for x in range(w):
                dst_bgr[dy, x, 0], dst_bgr[dy, x, 1], dst_bgr[dy, x, 2] = _read_bgr_f32(
                    src, y, x, c0, c1, c2, False, is_u16,
                )

    _impl.__name__ = name
    njit_fn = _optional_kernel(_impl)

    def dispatcher(src, y_start, y_stop, dst_bgr):
        native = _native.misc_kernel('of_smf_pack_rows_f32')
        if native is not None:
            native(src, y_start, y_stop, dst_bgr, is_rgb, is_u16)
            return
        njit_fn(src, y_start, y_stop, dst_bgr)
    dispatcher.__name__ = name
    dispatcher.py_func = _impl
    return dispatcher


pack_bgr_u16_to_bgr_f32_rows = _make_pack_rows_f32('pack_bgr_u16_to_bgr_f32_rows', is_u16=True)
pack_bgr_u8_to_bgr_f32_rows = _make_pack_rows_f32('pack_bgr_u8_to_bgr_f32_rows')
pack_rgb_u16_to_bgr_f32_rows = _make_pack_rows_f32('pack_rgb_u16_to_bgr_f32_rows', is_rgb=True, is_u16=True)
pack_rgb_u8_to_bgr_f32_rows = _make_pack_rows_f32('pack_rgb_u8_to_bgr_f32_rows', is_rgb=True)


def _v2_weighted_sum_layers_impl(probs_flat, p_start, p_stop, out_flat):
    n_layers, block = probs_flat.shape[0], 1024
    for b0 in range(p_start, p_stop, block):
        b1 = min(p_stop, b0 + block)
        if n_layers == 0:
            for i in range(b0, b1):
                out_flat[i] = np.float32(0.0)
            continue
        w0 = np.float32(1.0)
        for i in range(b0, b1):
            out_flat[i] = np.float32(probs_flat[0, i] * w0)
        for n in range(1, n_layers):
            wn = np.float32(n + 1)
            for i in range(b0, b1):
                out_flat[i] = np.float32(out_flat[i] + np.float32(probs_flat[n, i] * wn))


_v2_weighted_sum_layers_njit = _optional_kernel(_v2_weighted_sum_layers_impl)


def v2_weighted_sum_layers(probs_flat, p_start, p_stop, out_flat):
    native = _native.misc_kernel('of_v2_weighted_sum_layers')
    if native is not None:
        native(probs_flat, p_start, p_stop, out_flat)
        return
    _v2_weighted_sum_layers_njit(probs_flat, p_start, p_stop, out_flat)


v2_weighted_sum_layers.__name__ = 'v2_weighted_sum_layers'
# ``py_func`` keeps the pre-native introspection contract.
v2_weighted_sum_layers.py_func = _v2_weighted_sum_layers_impl


def _make_v2_scatter(name, *, is_rgb=False, is_u16=False, is_f32=False, out_f32=True):
    c0, c1, c2 = (2, 1, 0) if is_rgb else (0, 1, 2)

    def _f32(src, idx_strip, layer, out_strip, gain, clamp_max):
        h, w = idx_strip.shape
        g32, has_gain = np.float32(gain), gain != 1.0
        for y in range(h):
            for x in range(w):
                if idx_strip[y, x] == layer:
                    b, g, r = _read_bgr_f32(src, y, x, c0, c1, c2, is_f32, is_u16)
                    _write_bgr_f32(out_strip, y, x, b, g, r, has_gain, g32, clamp_max)

    def _u8(src, idx_strip, layer, out_strip):
        h, w = idx_strip.shape
        for y in range(h):
            for x in range(w):
                if idx_strip[y, x] == layer:
                    out_strip[y, x, 0], out_strip[y, x, 1], out_strip[y, x, 2] = (
                        src[y, x, c0], src[y, x, c1], src[y, x, c2])

    fn = _f32 if out_f32 else _u8
    fn.__name__ = name
    njit_fn = _optional_kernel(fn)
    if out_f32:
        def dispatcher(src, idx_strip, layer, out_strip, gain, clamp_max):
            native = _native.misc_kernel('of_v2_scatter_strip')
            if native is not None:
                native(src, idx_strip, layer, out_strip, is_rgb, gain, clamp_max)
                return
            njit_fn(src, idx_strip, layer, out_strip, gain, clamp_max)
    else:
        def dispatcher(src, idx_strip, layer, out_strip):
            native = _native.misc_kernel('of_v2_scatter_strip')
            if native is not None:
                native(src, idx_strip, layer, out_strip, is_rgb, 1.0, 255.0)
                return
            njit_fn(src, idx_strip, layer, out_strip)
    dispatcher.__name__ = name
    # ``py_func`` keeps the pre-native introspection contract.
    dispatcher.py_func = fn
    return dispatcher


v2_scatter_strip_rgb_u16_to_f32 = _make_v2_scatter('v2_scatter_strip_rgb_u16_to_f32', is_rgb=True, is_u16=True)
v2_scatter_strip_rgb_u8_to_f32 = _make_v2_scatter('v2_scatter_strip_rgb_u8_to_f32', is_rgb=True)
v2_scatter_strip_rgb_u8 = _make_v2_scatter('v2_scatter_strip_rgb_u8', is_rgb=True, out_f32=False)
v2_scatter_strip_bgr_u16_to_f32 = _make_v2_scatter('v2_scatter_strip_bgr_u16_to_f32', is_u16=True)
v2_scatter_strip_bgr_u8_to_f32 = _make_v2_scatter('v2_scatter_strip_bgr_u8_to_f32')
v2_scatter_strip_bgr_u8 = _make_v2_scatter('v2_scatter_strip_bgr_u8', out_f32=False)
v2_scatter_strip_bgr_f32 = _make_v2_scatter('v2_scatter_strip_bgr_f32', is_f32=True)


@_optional_kernel
def v3_argmax_rows(probs, selected, counts, y_start, y_stop):
    n_layers, w = probs.shape[0], probs.shape[2]
    best_val = np.empty(w, dtype=np.float32)
    for y in range(y_start, y_stop):
        for x in range(w):
            best_val[x], selected[y, x] = probs[0, y, x], 0
        for n in range(1, n_layers):
            for x in range(w):
                bv = best_val[x]
                if bv == bv:
                    v = probs[n, y, x]
                    if not (v <= bv):
                        best_val[x], selected[y, x] = v, n
        for x in range(w):
            counts[selected[y, x]] += 1


def _make_v3_soft(name, *, is_rgb=False, is_u16=False, is_f32=False):
    scale = _SCALE_U16
    c0, c1, c2 = (2, 1, 0) if is_rgb else (0, 1, 2)

    def _impl(src, prob, out, expected, index_f, has_expected):
        h, w, ch = out.shape
        idx32 = np.float32(index_f)
        for y in range(h):
            for x in range(w):
                p = prob[y, x]
                if is_rgb or ch == 3:
                    s0, s1, s2 = _read_bgr_f32(src, y, x, c0, c1, c2, is_f32, is_u16)
                    out[y, x, 0] = np.float32(out[y, x, 0] + np.float32(p * s0))
                    out[y, x, 1] = np.float32(out[y, x, 1] + np.float32(p * s1))
                    out[y, x, 2] = np.float32(out[y, x, 2] + np.float32(p * s2))
                else:
                    for c in range(ch):
                        s = src[y, x, c] if is_f32 else (np.float32(src[y, x, c]) * scale if is_u16 else np.float32(src[y, x, c]))
                        out[y, x, c] = np.float32(out[y, x, c] + np.float32(p * s))
                if has_expected:
                    expected[y, x] = np.float32(expected[y, x] + np.float32(p * idx32))

    _impl.__name__ = name
    return _optional_kernel(_impl)


v3_accumulate_soft_f32 = _make_v3_soft('v3_accumulate_soft_f32', is_f32=True)
v3_accumulate_soft_u16 = _make_v3_soft('v3_accumulate_soft_u16', is_u16=True)
v3_accumulate_soft_u8 = _make_v3_soft('v3_accumulate_soft_u8')
v3_accumulate_soft_rgb_u16 = _make_v3_soft('v3_accumulate_soft_rgb_u16', is_rgb=True, is_u16=True)
v3_accumulate_soft_rgb_u8 = _make_v3_soft('v3_accumulate_soft_rgb_u8', is_rgb=True)


def _make_v3_hard(name, *, is_rgb=False, is_u16=False, is_f32=False):
    scale = _SCALE_U16
    c0, c1, c2 = (2, 1, 0) if is_rgb else (0, 1, 2)

    def _impl(src, selected, layer, out):
        h, w, ch = out.shape
        for y in range(h):
            for x in range(w):
                if selected[y, x] == layer:
                    if is_rgb or ch == 3:
                        out[y, x, 0], out[y, x, 1], out[y, x, 2] = _read_bgr_f32(
                            src, y, x, c0, c1, c2, is_f32, is_u16,
                        )
                    else:
                        for c in range(ch):
                            out[y, x, c] = (
                                src[y, x, c] if is_f32
                                else (np.float32(src[y, x, c]) * scale if is_u16 else np.float32(src[y, x, c]))
                            )

    _impl.__name__ = name
    return _optional_kernel(_impl)


v3_scatter_hard_f32 = _make_v3_hard('v3_scatter_hard_f32', is_f32=True)
v3_scatter_hard_u16 = _make_v3_hard('v3_scatter_hard_u16', is_u16=True)
v3_scatter_hard_u8 = _make_v3_hard('v3_scatter_hard_u8')
v3_scatter_hard_rgb_u16 = _make_v3_hard('v3_scatter_hard_rgb_u16', is_rgb=True, is_u16=True)
v3_scatter_hard_rgb_u8 = _make_v3_hard('v3_scatter_hard_rgb_u8', is_rgb=True)