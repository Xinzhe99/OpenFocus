"""CPU kernels for StackMFF RGB TIFF packing, luma, and color reconstruction.

Packing, luma, and StackMFF-V2 reconstruction kernels dispatch to the C++17
``core._openfocus_native`` misc kernels when built, with pure-NumPy fallbacks
for every operation and zero Numba/JIT dependency.
"""
import numpy as np

from core import _native
from fusion_methods.neural_common import StackMFFKernelUnavailable

_HAS_NUMBA = False
_SCALE_U16 = np.float32(255.0 / 65535.0)


def _optional_kernel(function):
    def unavailable(*args, **kwargs):
        raise StackMFFKernelUnavailable()
    unavailable.__name__ = function.__name__
    unavailable.py_func = function
    return unavailable


def _src_to_bgr_f32(band, *, is_rgb=False, is_u16=False, is_f32=False):
    if is_rgb:
        band = band[..., 2::-1]
    if is_f32:
        return band.astype(np.float32, copy=False)
    if is_u16:
        return band.astype(np.float32) * _SCALE_U16
    return band.astype(np.float32)


def _apply_gain_clamp(arr, gain, clamp_max):
    if gain == 1.0:
        return arr
    scaled = arr * np.float32(gain)
    zero, top = np.float32(0.0), np.float32(clamp_max)
    return np.where(np.isnan(scaled), scaled, np.clip(scaled, zero, top))


def _make_pack_rgb_to_bgr(name, *, is_u16=False, to_f32=True, indexed=False):
    native_name = 'of_smf_pack_rgb_indexed' if indexed else 'of_smf_pack_rgb_window'
    if indexed:
        def _fallback(src_rgb, rows, cols, dst_bgr, *gain):
            raise StackMFFKernelUnavailable()

        def dispatcher(src_rgb, rows, cols, dst_bgr, *gain):
            native = _native.misc_kernel(native_name)
            if native is not None:
                native(src_rgb, rows, cols, dst_bgr, gain[0] if gain else 1.0, is_u16, to_f32)
                return
            _fallback(src_rgb, rows, cols, dst_bgr, *gain)
    else:
        def _fallback(src_rgb, y0, x0, h, w, dst_bgr, *gain):
            raise StackMFFKernelUnavailable()

        def dispatcher(src_rgb, y0, x0, h, w, dst_bgr, *gain):
            native = _native.misc_kernel(native_name)
            if native is not None:
                native(src_rgb, y0, x0, h, w, dst_bgr, gain[0] if gain else 1.0, is_u16, to_f32)
                return
            _fallback(src_rgb, y0, x0, h, w, dst_bgr, *gain)
    dispatcher.__name__ = name
    dispatcher.py_func = _fallback
    return dispatcher


pack_rgb_u16_to_bgr_f32 = _make_pack_rgb_to_bgr('pack_rgb_u16_to_bgr_f32', is_u16=True)
pack_rgb_u8_to_bgr_f32 = _make_pack_rgb_to_bgr('pack_rgb_u8_to_bgr_f32')
pack_rgb_u8_to_bgr_u8 = _make_pack_rgb_to_bgr('pack_rgb_u8_to_bgr_u8', to_f32=False)
pack_rgb_u16_to_bgr_f32_indexed = _make_pack_rgb_to_bgr('pack_rgb_u16_to_bgr_f32_indexed', is_u16=True, indexed=True)
pack_rgb_u8_to_bgr_f32_indexed = _make_pack_rgb_to_bgr('pack_rgb_u8_to_bgr_f32_indexed', indexed=True)
pack_rgb_u8_to_bgr_u8_indexed = _make_pack_rgb_to_bgr('pack_rgb_u8_to_bgr_u8_indexed', to_f32=False, indexed=True)


def _make_rgb_u8_to_luma(name, *, indexed=False):
    native_name = 'of_smf_rgb_u8_to_luma_indexed' if indexed else 'of_smf_rgb_u8_to_luma_window'
    if indexed:
        def _fallback(src_rgb, rows, cols, dst_luma):
            raise StackMFFKernelUnavailable()

        def dispatcher(src_rgb, rows, cols, dst_luma):
            native = _native.misc_kernel(native_name)
            if native is not None:
                native(src_rgb, rows, cols, dst_luma)
                return
            _fallback(src_rgb, rows, cols, dst_luma)
    else:
        def _fallback(src_rgb, y0, x0, h, w, dst_luma):
            raise StackMFFKernelUnavailable()

        def dispatcher(src_rgb, y0, x0, h, w, dst_luma):
            native = _native.misc_kernel(native_name)
            if native is not None:
                native(src_rgb, y0, x0, h, w, dst_luma)
                return
            _fallback(src_rgb, y0, x0, h, w, dst_luma)
    dispatcher.__name__ = name
    dispatcher.py_func = _fallback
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
    """Unavailable without JIT; callers fall back to OpenCV/NumPy resize."""
    raise StackMFFKernelUnavailable()


def _make_v1_nearest_rows(name, *, is_rgb=False, is_u16=False, is_f32=False):
    def _impl(src, target, best, cb, cr, is_first, y_start, y_stop):
        bgr = _src_to_bgr_f32(src[y_start:y_stop], is_rgb=is_rgb, is_u16=is_u16, is_f32=is_f32)
        b, g, r = bgr[:, :, 0], bgr[:, :, 1], bgr[:, :, 2]
        luma = (r * np.float32(0.299) + g * np.float32(0.587)) + b * np.float32(0.114)
        diff = np.abs(luma - target[y_start:y_stop])
        prev = best[y_start:y_stop]
        if is_first:
            best[y_start:y_stop] = diff
            cb[y_start:y_stop] = b - luma
            cr[y_start:y_stop] = r - luma
        else:
            take = (diff < prev) | (np.isnan(diff) & ~np.isnan(prev))
            best[y_start:y_stop] = np.where(take, diff, prev)
            cb[y_start:y_stop] = np.where(take, b - luma, cb[y_start:y_stop])
            cr[y_start:y_stop] = np.where(take, r - luma, cr[y_start:y_stop])
    _impl.__name__ = name
    return _impl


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


def v1_weighted_luma_rows(probs, planes, out_luma, y_start, y_stop):
    n_layers = probs.shape[1]
    if n_layers <= 0:
        out_luma[y_start:y_stop] = np.float32(0.0)
        return
    acc = (probs[0, 0, y_start:y_stop, :] * planes[0, 0, y_start:y_stop, :]).astype(np.float32, copy=True)
    for n in range(1, n_layers):
        acc += probs[0, n, y_start:y_stop, :] * planes[0, n, y_start:y_stop, :]
    clamped = np.where(np.isnan(acc), acc, np.clip(acc, np.float32(0.0), np.float32(1.0)))
    out_luma[y_start:y_stop] = clamped * np.float32(255.0)


def v1_ycbcr_to_bgr_rows(luma, cb, cr, out_bgr, y_start, y_stop):
    yv = luma[y_start:y_stop]
    c128 = np.float32(128.0)
    cbv = (cb[y_start:y_stop] * np.float32(0.564) + c128) - c128
    crv = (cr[y_start:y_stop] * np.float32(0.713) + c128) - c128
    bv = yv + np.float32(1.773) * cbv
    gv = (yv - np.float32(0.714) * crv) - np.float32(0.344) * cbv
    rv = yv + np.float32(1.403) * crv
    zero, top = np.float32(0.0), np.float32(255.0)
    out_bgr[y_start:y_stop, :, 0] = np.where(np.isnan(bv), bv, np.clip(bv, zero, top))
    out_bgr[y_start:y_stop, :, 1] = np.where(np.isnan(gv), gv, np.clip(gv, zero, top))
    out_bgr[y_start:y_stop, :, 2] = np.where(np.isnan(rv), rv, np.clip(rv, zero, top))


def normalize_probs_rows(probs, y_start, y_stop):
    sl = probs[:, :, y_start:y_stop, :]
    row_sum = sl[:, 0, :, :].copy()
    for n in range(1, sl.shape[1]):
        row_sum += sl[:, n, :, :]
    sl /= row_sum[:, None, :, :]


def _make_u8_to_luma_rows(name, *, is_rgb=False):
    def _fallback(src, dst_luma, y_start, y_stop):
        raise StackMFFKernelUnavailable()

    def dispatcher(src, dst_luma, y_start, y_stop):
        native = _native.misc_kernel('of_smf_u8_to_luma_rows')
        if native is not None:
            native(src, dst_luma, y_start, y_stop, is_rgb)
            return
        _fallback(src, dst_luma, y_start, y_stop)
    dispatcher.__name__ = name
    dispatcher.py_func = _fallback
    return dispatcher


bgr_u8_to_luma_rows = _make_u8_to_luma_rows('bgr_u8_to_luma_rows')
rgb_u8_to_luma_rows = _make_u8_to_luma_rows('rgb_u8_to_luma_rows', is_rgb=True)


def _make_pack_rows_f32(name, *, is_rgb=False, is_u16=False):
    def _fallback(src, y_start, y_stop, dst_bgr):
        raise StackMFFKernelUnavailable()

    def dispatcher(src, y_start, y_stop, dst_bgr):
        native = _native.misc_kernel('of_smf_pack_rows_f32')
        if native is not None:
            native(src, y_start, y_stop, dst_bgr, is_rgb, is_u16)
            return
        _fallback(src, y_start, y_stop, dst_bgr)
    dispatcher.__name__ = name
    dispatcher.py_func = _fallback
    return dispatcher


pack_bgr_u16_to_bgr_f32_rows = _make_pack_rows_f32('pack_bgr_u16_to_bgr_f32_rows', is_u16=True)
pack_rgb_u16_to_bgr_f32_rows = _make_pack_rows_f32('pack_rgb_u16_to_bgr_f32_rows', is_rgb=True, is_u16=True)
pack_bgr_u8_to_bgr_f32_rows = _make_pack_rows_f32('pack_bgr_u8_to_bgr_f32_rows')
pack_rgb_u8_to_bgr_f32_rows = _make_pack_rows_f32('pack_rgb_u8_to_bgr_f32_rows', is_rgb=True)


def _v2_weighted_sum_layers_fallback(probs_flat, p_start, p_stop, out_flat):
    raise StackMFFKernelUnavailable()


def v2_weighted_sum_layers(probs_flat, p_start, p_stop, out_flat):
    native = _native.misc_kernel('of_v2_weighted_sum_layers')
    if native is not None:
        native(probs_flat, p_start, p_stop, out_flat)
        return
    _v2_weighted_sum_layers_fallback(probs_flat, p_start, p_stop, out_flat)


v2_weighted_sum_layers.__name__ = 'v2_weighted_sum_layers'
v2_weighted_sum_layers.py_func = _v2_weighted_sum_layers_fallback


def _make_v2_scatter(name, *, is_rgb=False, is_u16=False, is_f32=False, out_f32=True):
    if out_f32:
        def _fallback(src, idx_strip, layer, out_strip, gain, clamp_max):
            raise StackMFFKernelUnavailable()

        def dispatcher(src, idx_strip, layer, out_strip, gain, clamp_max):
            native = _native.misc_kernel('of_v2_scatter_strip')
            if native is not None:
                native(src, idx_strip, layer, out_strip, is_rgb, gain, clamp_max)
                return
            _fallback(src, idx_strip, layer, out_strip, gain, clamp_max)
    else:
        def _fallback(src, idx_strip, layer, out_strip):
            raise StackMFFKernelUnavailable()

        def dispatcher(src, idx_strip, layer, out_strip):
            native = _native.misc_kernel('of_v2_scatter_strip')
            if native is not None:
                native(src, idx_strip, layer, out_strip, is_rgb, 1.0, 255.0)
                return
            _fallback(src, idx_strip, layer, out_strip)
    dispatcher.__name__ = name
    dispatcher.py_func = _fallback
    return dispatcher


v2_scatter_strip_rgb_u16_to_f32 = _make_v2_scatter('v2_scatter_strip_rgb_u16_to_f32', is_rgb=True, is_u16=True)
v2_scatter_strip_rgb_u8_to_f32 = _make_v2_scatter('v2_scatter_strip_rgb_u8_to_f32', is_rgb=True)
v2_scatter_strip_rgb_u8 = _make_v2_scatter('v2_scatter_strip_rgb_u8', is_rgb=True, out_f32=False)
v2_scatter_strip_bgr_u16_to_f32 = _make_v2_scatter('v2_scatter_strip_bgr_u16_to_f32', is_u16=True)
v2_scatter_strip_bgr_u8_to_f32 = _make_v2_scatter('v2_scatter_strip_bgr_u8_to_f32')
v2_scatter_strip_bgr_u8 = _make_v2_scatter('v2_scatter_strip_bgr_u8', out_f32=False)
v2_scatter_strip_bgr_f32 = _make_v2_scatter('v2_scatter_strip_bgr_f32', is_f32=True)


def v3_argmax_rows(probs, selected, counts, y_start, y_stop):
    n_layers = probs.shape[0]
    best_val = probs[0, y_start:y_stop].copy()
    sel = np.zeros(best_val.shape, dtype=selected.dtype)
    for n in range(1, n_layers):
        v = probs[n, y_start:y_stop]
        take = (~np.isnan(best_val)) & ~(v <= best_val)
        best_val[take] = v[take]
        sel[take] = n
    selected[y_start:y_stop] = sel
    counts += np.bincount(sel.ravel(), minlength=counts.shape[0]).astype(counts.dtype, copy=False)


def _make_v3_soft(name, *, is_rgb=False, is_u16=False, is_f32=False):
    def _impl(src, prob, out, expected, index_f, has_expected):
        vals = _src_to_bgr_f32(src, is_rgb=is_rgb, is_u16=is_u16, is_f32=is_f32)
        out += prob[:, :, None] * vals
        if has_expected:
            expected += prob * np.float32(index_f)
    _impl.__name__ = name
    return _impl


v3_accumulate_soft_f32 = _make_v3_soft('v3_accumulate_soft_f32', is_f32=True)
v3_accumulate_soft_u16 = _make_v3_soft('v3_accumulate_soft_u16', is_u16=True)
v3_accumulate_soft_u8 = _make_v3_soft('v3_accumulate_soft_u8')
v3_accumulate_soft_rgb_u16 = _make_v3_soft('v3_accumulate_soft_rgb_u16', is_rgb=True, is_u16=True)
v3_accumulate_soft_rgb_u8 = _make_v3_soft('v3_accumulate_soft_rgb_u8', is_rgb=True)


def _make_v3_hard(name, *, is_rgb=False, is_u16=False, is_f32=False):
    def _impl(src, selected, layer, out):
        mask = selected == layer
        if not mask.any():
            return
        vals = _src_to_bgr_f32(src, is_rgb=is_rgb, is_u16=is_u16, is_f32=is_f32)
        out[mask] = vals[mask]
    _impl.__name__ = name
    return _impl


v3_scatter_hard_f32 = _make_v3_hard('v3_scatter_hard_f32', is_f32=True)
v3_scatter_hard_u16 = _make_v3_hard('v3_scatter_hard_u16', is_u16=True)
v3_scatter_hard_u8 = _make_v3_hard('v3_scatter_hard_u8')
v3_scatter_hard_rgb_u16 = _make_v3_hard('v3_scatter_hard_rgb_u16', is_rgb=True, is_u16=True)
v3_scatter_hard_rgb_u8 = _make_v3_hard('v3_scatter_hard_rgb_u8', is_rgb=True)
