"""Streaming weighted-pyramid fusion used by OpenFocus C."""
import numpy as np

from core.frame_storage import create_transient_frame as create_frame
from fusion_methods._openfocus_execution import run_bands

_EVEN = np.array([0.019027505, 0.318410337, 0.559359729, 0.103202470, 0], dtype=np.float32)
_ODD = _EVEN[::-1].copy()
_DOWN = np.array([0.125, 0.375, 0.375, 0.125], dtype=np.float32)
_PYRAMID_BAND = 64
_L0_NOISE_FLOOR = 0

_ZERO, _ONE = np.float32(0), np.float32(1)
_D0, _D1 = np.float32(0.125), np.float32(0.375)
_E0, _E1, _E2, _E3 = np.float32(0.019027505), np.float32(0.318410337), np.float32(0.559359729), np.float32(0.103202470)
_THREE, _ONE_HALF = np.float32(3), np.float32(1.5)
_W_SCALE, _F65535, _INV257 = np.float32(21845), np.float32(65535), np.float32(1.0 / 257.0)
_INV65535, _SOFT_EPS = np.float32(1.0 / 65535.0), np.float32(1e-4)
_QUARTER = np.float32(0.25)


def _normalize_rows(source, output, factor, start, stop):
    _, width, channels = output.shape
    for y in range(start, stop):
        for x in range(width):
            for c in range(channels):
                output[y, x, c] = np.float32(source[y, x, c]) * factor


def _normalize_flat_rows(source, output, factor, row_size, start, stop):
    for i in range(start * row_size, stop * row_size):
        output[i] = np.float32(source[i]) * factor


def _down_h_clamped(source, output, row, y, x, width, channels, factor):
    b = 2 * x - 1
    sx0, sx1 = min(width - 1, max(0, b)), min(width - 1, max(0, b + 1))
    sx2, sx3 = min(width - 1, max(0, b + 2)), min(width - 1, max(0, b + 3))
    for c in range(channels):
        s0 = np.float32(source[y, sx0, c]) * factor
        s1 = np.float32(source[y, sx1, c]) * factor
        s2 = np.float32(source[y, sx2, c]) * factor
        s3 = np.float32(source[y, sx3, c]) * factor
        v = np.float32(_ZERO + np.float32(s0 * _D0))
        v = np.float32(v + np.float32(s1 * _D1))
        v = np.float32(v + np.float32(s2 * _D1))
        output[row, x, c] = np.float32(v + np.float32(s3 * _D0))


def _down_horizontal_impl(source, output, factor, origin):
    _, width, channels = source.shape
    out_w = output.shape[1]
    ix_stop = min(out_w, (width - 1) // 2) if width >= 3 else 0
    for row in range(output.shape[0]):
        y = row + origin
        if channels == 3 and ix_stop > 1:
            _down_h_clamped(source, output, row, y, 0, width, 3, factor)
            sx2, sx3 = min(width - 1, 1), min(width - 1, 2)
            p0_0, p0_1, p0_2 = (np.float32(source[y, sx2, 0]) * factor,
                                np.float32(source[y, sx2, 1]) * factor,
                                np.float32(source[y, sx2, 2]) * factor)
            p1_0, p1_1, p1_2 = (np.float32(source[y, sx3, 0]) * factor,
                                np.float32(source[y, sx3, 1]) * factor,
                                np.float32(source[y, sx3, 2]) * factor)
            for x in range(1, ix_stop):
                sx = 2 * x - 1
                q2_0, q2_1, q2_2 = (np.float32(source[y, sx + 2, 0]) * factor,
                                    np.float32(source[y, sx + 2, 1]) * factor,
                                    np.float32(source[y, sx + 2, 2]) * factor)
                q3_0, q3_1, q3_2 = (np.float32(source[y, sx + 3, 0]) * factor,
                                    np.float32(source[y, sx + 3, 1]) * factor,
                                    np.float32(source[y, sx + 3, 2]) * factor)
                v0 = np.float32(np.float32(_ZERO + np.float32(p0_0 * _D0)) + np.float32(p1_0 * _D1))
                v1 = np.float32(np.float32(_ZERO + np.float32(p0_1 * _D0)) + np.float32(p1_1 * _D1))
                v2 = np.float32(np.float32(_ZERO + np.float32(p0_2 * _D0)) + np.float32(p1_2 * _D1))
                output[row, x, 0] = np.float32(np.float32(v0 + np.float32(q2_0 * _D1)) + np.float32(q3_0 * _D0))
                output[row, x, 1] = np.float32(np.float32(v1 + np.float32(q2_1 * _D1)) + np.float32(q3_1 * _D0))
                output[row, x, 2] = np.float32(np.float32(v2 + np.float32(q2_2 * _D1)) + np.float32(q3_2 * _D0))
                p0_0, p0_1, p0_2, p1_0, p1_1, p1_2 = q2_0, q2_1, q2_2, q3_0, q3_1, q3_2
            for x in range(ix_stop, out_w):
                _down_h_clamped(source, output, row, y, x, width, 3, factor)
        else:
            for x in range(out_w):
                _down_h_clamped(source, output, row, y, x, width, channels, factor)


def _down_horizontal(source, output, origin):
    _down_horizontal_impl(source, output, _ONE, origin)


def _down_vertical(source, output, height, origin, start, stop):
    _, width, channels = source.shape
    for y in range(start, stop):
        r0 = min(height - 1, max(0, 2 * y - 1)) - origin
        r1 = min(height - 1, max(0, 2 * y)) - origin
        r2 = min(height - 1, max(0, 2 * y + 1)) - origin
        r3 = min(height - 1, max(0, 2 * y + 2)) - origin
        for x in range(width):
            for c in range(channels):
                v = np.float32(_ZERO + np.float32(source[r0, x, c] * _D0))
                v = np.float32(v + np.float32(source[r1, x, c] * _D1))
                v = np.float32(v + np.float32(source[r2, x, c] * _D1))
                output[y, x, c] = np.float32(v + np.float32(source[r3, x, c] * _D0))


def _down_vertical_flat(source, output, height, origin, start, stop):
    elems = source.shape[1]
    for y in range(start, stop):
        r0 = min(height - 1, max(0, 2 * y - 1)) - origin
        r1 = min(height - 1, max(0, 2 * y)) - origin
        r2 = min(height - 1, max(0, 2 * y + 1)) - origin
        r3 = min(height - 1, max(0, 2 * y + 2)) - origin
        for i in range(elems):
            v = np.float32(_ZERO + np.float32(source[r0, i] * _D0))
            v = np.float32(v + np.float32(source[r1, i] * _D1))
            v = np.float32(v + np.float32(source[r2, i] * _D1))
            output[y, i] = np.float32(v + np.float32(source[r3, i] * _D0))


def _up_h_border(source, output, row, y, x0, x1, width, channels):
    for x in range(x0, x1):
        weights = _ODD if x % 2 else _EVEN
        left = x // 2 - 2
        first, last = max(0, -left), min(5, width - left)
        total = np.float32(0)
        for k in range(first, last):
            total = np.float32(total + weights[k])
        for c in range(channels):
            value = np.float32(0)
            for k in range(first, last):
                value = np.float32(value + np.float32(source[y, left + k, c] * weights[k]))
            output[row, x, c] = np.float32(value / total)


def _up_horizontal(source, output, origin):
    _, width, channels = source.shape
    out_w = output.shape[1]
    ix_start = min(out_w, 4)
    raw_stop = min(out_w, 2 * (width - 2)) if width >= 3 else ix_start
    pair_stop = ix_start + (max(0, raw_stop - ix_start) & ~1)
    for row in range(output.shape[0]):
        y = row + origin
        _up_h_border(source, output, row, y, 0, ix_start, width, channels)
        if channels == 3 and pair_stop > ix_start:
            for x in range(ix_start, pair_stop, 2):
                left = x // 2 - 2
                for c in range(3):
                    s0, s1, s2 = source[y, left, c], source[y, left + 1, c], source[y, left + 2, c]
                    s3, s4 = source[y, left + 3, c], source[y, left + 4, c]
                    ve = np.float32(np.float32(_ZERO + np.float32(s0 * _E0)) + np.float32(s1 * _E1))
                    ve = np.float32(ve + np.float32(s2 * _E2))
                    output[row, x, c] = np.float32(np.float32(ve + np.float32(s3 * _E3)) + np.float32(s4 * _ZERO))
                    vo = np.float32(np.float32(_ZERO + np.float32(s0 * _ZERO)) + np.float32(s1 * _E3))
                    vo = np.float32(vo + np.float32(s2 * _E2))
                    output[row, x + 1, c] = np.float32(np.float32(vo + np.float32(s3 * _E1)) + np.float32(s4 * _E0))
        else:
            for x in range(ix_start, pair_stop, 2):
                left = x // 2 - 2
                for c in range(channels):
                    s0, s1 = source[y, left, c], source[y, left + 1, c]
                    s2, s3, s4 = source[y, left + 2, c], source[y, left + 3, c], source[y, left + 4, c]
                    ve = np.float32(np.float32(_ZERO + np.float32(s0 * _E0)) + np.float32(s1 * _E1))
                    ve = np.float32(ve + np.float32(s2 * _E2))
                    output[row, x, c] = np.float32(np.float32(ve + np.float32(s3 * _E3)) + np.float32(s4 * _ZERO))
                    vo = np.float32(np.float32(_ZERO + np.float32(s0 * _ZERO)) + np.float32(s1 * _E3))
                    vo = np.float32(vo + np.float32(s2 * _E2))
                    output[row, x + 1, c] = np.float32(np.float32(vo + np.float32(s3 * _E1)) + np.float32(s4 * _E0))
        _up_h_border(source, output, row, y, pair_stop, out_w, width, channels)


def _lo5_3d(horizontal, r0, r1, r2, r3, r4, x, c, w0, w1, w2, w3, w4):
    lo = np.float32(np.float32(_ZERO + np.float32(horizontal[r0, x, c] * w0))
                    + np.float32(horizontal[r1, x, c] * w1))
    lo = np.float32(lo + np.float32(horizontal[r2, x, c] * w2))
    return np.float32(np.float32(lo + np.float32(horizontal[r3, x, c] * w3))
                      + np.float32(horizontal[r4, x, c] * w4))


def _row_tap_params(y, coarse_height, origin):
    top, odd = y // 2 - 2, y & 1
    return (top, odd, max(0, -top), min(5, coarse_height - top), top - origin,
            _ZERO if odd else _E0, _E3 if odd else _E1, _E2,
            _E1 if odd else _E3, _E0 if odd else _ZERO)


def _lo_weighted_col(horizontal, top, origin, x, c, first, last, weights, total):
    lower = np.float32(0)
    for k in range(first, last):
        lower = np.float32(lower + np.float32(horizontal[top + k - origin, x, c] * weights[k]))
    return np.float32(lower / total)


def _synthesis_rows(horizontal, target, weight, coarse_height, origin, start, stop):
    height, width, channels = target.shape
    for y in range(start, stop):
        top, odd, first, last, _, _, _, _, _, _ = _row_tap_params(y, coarse_height, origin)
        weights = _ODD if odd else _EVEN
        total = np.float32(0)
        for k in range(first, last):
            total = np.float32(total + weights[k])
        for x in range(width):
            strength = np.float32(0)
            for c in range(channels):
                lower = _lo_weighted_col(horizontal, top, origin, x, c, first, last, weights, total)
                if weight is None:
                    target[y, x, c] = np.float32(target[y, x, c] + lower)
                else:
                    value = np.float32(target[y, x, c] - lower)
                    target[y, x, c] = value
                    if c < 3:
                        strength = np.float32(strength + abs(value))
            if weight is not None:
                if channels == 1:
                    strength = np.float32(strength * _THREE)
                elif channels == 2:
                    strength = np.float32(strength * _ONE_HALF)
                if (height > 2 and (y == 0 or y == height - 1)) or (width > 2 and (x == 0 or x == width - 1)):
                    weight[y, x] = 0
                else:
                    weight[y, x] = min(65535, int(np.float32(strength * _W_SCALE)))


def _reconstruct_rows_flat(horizontal, target, coarse_height, origin, start, stop):
    elems = target.shape[1]
    for y in range(start, stop):
        top, odd, first, last, r0, w0, w1, w2, w3, w4 = _row_tap_params(y, coarse_height, origin)
        weights = _ODD if odd else _EVEN
        if first == 0 and last == 5:
            r1, r2, r3, r4 = r0 + 1, r0 + 2, r0 + 3, r0 + 4
            for i in range(elems):
                lo = np.float32(np.float32(_ZERO + np.float32(horizontal[r0, i] * w0))
                                + np.float32(horizontal[r1, i] * w1))
                lo = np.float32(lo + np.float32(horizontal[r2, i] * w2))
                lo = np.float32(np.float32(lo + np.float32(horizontal[r3, i] * w3))
                                + np.float32(horizontal[r4, i] * w4))
                target[y, i] = np.float32(target[y, i] + lo)
        else:
            total = np.float32(0)
            for k in range(first, last):
                total = np.float32(total + weights[k])
            for i in range(elems):
                lower = np.float32(0)
                for k in range(first, last):
                    lower = np.float32(lower + np.float32(horizontal[top + k - origin, i] * weights[k]))
                lo = np.float32(lower / total)
                target[y, i] = np.float32(target[y, i] + lo)


def _detail_weight_impl(horizontal, src, target, weight, coarse_height, factor, origin, start, stop):
    height, width, channels = src.shape
    is_raw = target is None
    for y in range(start, stop):
        top, odd, first, last, r0, w0, w1, w2, w3, w4 = _row_tap_params(y, coarse_height, origin)
        weights = _ODD if odd else _EVEN
        is_y_border = height > 2 and (y == 0 or y == height - 1)
        if is_raw and is_y_border:
            for x in range(width):
                weight[y, x] = 0
        elif first == 0 and last == 5 and channels == 3 and width > 2 and not is_y_border:
            if odd:
                rr, wa, wb, wc, wd = r0 + 1, w1, w2, w3, w4
            else:
                rr, wa, wb, wc, wd = r0, w0, w1, w2, w3
            if target is not None:
                for c in range(3):
                    lo = _lo5_3d(horizontal, r0, r0 + 1, r0 + 2, r0 + 3, r0 + 4, 0, c, w0, w1, w2, w3, w4)
                    target[y, 0, c] = np.float32(src[y, 0, c] - lo)
            weight[y, 0] = 0
            for x in range(1, width - 1):
                strength = _ZERO
                for c in range(3):
                    lo = np.float32(np.float32(_ZERO + np.float32(horizontal[rr, x, c] * wa))
                                    + np.float32(horizontal[rr + 1, x, c] * wb))
                    lo = np.float32(lo + np.float32(horizontal[rr + 2, x, c] * wc))
                    lo = np.float32(lo + np.float32(horizontal[rr + 3, x, c] * wd))
                    sv = np.float32(src[y, x, c]) * factor if is_raw else src[y, x, c]
                    v = np.float32(sv - lo)
                    if target is not None:
                        target[y, x, c] = v
                    strength = np.float32(strength + abs(v))
                weight[y, x] = min(65535, int(np.float32(strength * _W_SCALE)))
            xm = width - 1
            if target is not None:
                for c in range(3):
                    lo = _lo5_3d(horizontal, r0, r0 + 1, r0 + 2, r0 + 3, r0 + 4, xm, c, w0, w1, w2, w3, w4)
                    target[y, xm, c] = np.float32(src[y, xm, c] - lo)
            weight[y, xm] = 0
        else:
            total = np.float32(0)
            for k in range(first, last):
                total = np.float32(total + weights[k])
            interior = first == 0 and last == 5 and width > 2
            rr, wa, wb, wc, wd = top - origin, w0, w1, w2, w3
            if interior and odd:
                rr, wa, wb, wc, wd = top - origin + 1, w1, w2, w3, w4
            for x in range(width):
                x_border = width > 2 and (x == 0 or x == width - 1)
                if is_raw and x_border:
                    weight[y, x] = 0
                    continue
                strength = np.float32(0)
                for c in range(channels):
                    if interior and not x_border:
                        lower = np.float32(np.float32(_ZERO + np.float32(horizontal[rr, x, c] * wa))
                                           + np.float32(horizontal[rr + 1, x, c] * wb))
                        lower = np.float32(lower + np.float32(horizontal[rr + 2, x, c] * wc))
                        lower = np.float32(np.float32(lower + np.float32(horizontal[rr + 3, x, c] * wd)) / total)
                    else:
                        lower = _lo_weighted_col(horizontal, top, origin, x, c, first, last, weights, total)
                    sv = np.float32(src[y, x, c]) * factor if is_raw else src[y, x, c]
                    value = np.float32(sv - lower)
                    if target is not None:
                        target[y, x, c] = value
                    if c < 3:
                        strength = np.float32(strength + abs(value))
                if channels == 1:
                    strength = np.float32(strength * _THREE)
                elif channels == 2:
                    strength = np.float32(strength * _ONE_HALF)
                weight[y, x] = 0 if (is_y_border or x_border) else min(65535, int(np.float32(strength * _W_SCALE)))


def _detail_weight_rows(horizontal, target, weight, coarse_height, origin, start, stop):
    _detail_weight_impl(horizontal, target, target, weight, coarse_height, _ONE, origin, start, stop)


def _merge_rows(detail, weight, accumulator, best, first, start, stop, winner=None, index=0, noise_floor=0):
    width, channels, has_win = weight.shape[1], detail.shape[2], winner is not None
    use_soft = noise_floor > 0 and not first and index > 0
    inv = np.float32(_ONE / np.float32(index + 1)) if use_soft else _ZERO
    for y in range(start, stop):
        for x in range(width):
            w = weight[y, x]
            prev = best[y, x]
            soft = (use_soft and prev <= noise_floor and w <= noise_floor
                    and int(w) * 3 >= int(prev) * 2 and int(prev) * 3 >= int(w) * 2)
            if not first and not soft and w <= prev:
                continue
            if first or not soft or w > prev:
                best[y, x] = w
                if has_win:
                    winner[y, x] = index
            if soft:
                for c in range(channels):
                    cur = accumulator[y, x, c]
                    accumulator[y, x, c] = np.float32(cur + np.float32(np.float32(detail[y, x, c] - cur) * inv))
            else:
                for c in range(channels):
                    accumulator[y, x, c] = detail[y, x, c]


def _merge_soft_rows(detail, weight, accumulator, wsum, first, start, stop):
    width, channels = weight.shape[1], detail.shape[2]
    for y in range(start, stop):
        for x in range(width):
            wn = np.float32(np.float32(weight[y, x]) * _INV65535 + _SOFT_EPS)
            wn2 = np.float32(wn * wn)
            w = np.float32(wn2 * wn2)
            if first:
                wsum[y, x] = w
                for c in range(channels):
                    accumulator[y, x, c] = detail[y, x, c]
            else:
                total = np.float32(wsum[y, x] + w)
                wsum[y, x] = total
                alpha = np.float32(w / total)
                for c in range(channels):
                    cur = accumulator[y, x, c]
                    accumulator[y, x, c] = np.float32(cur + np.float32(np.float32(detail[y, x, c] - cur) * alpha))


def _output_rows(source, output, is_u8, start, stop):
    for y in range(start, stop):
        for x in range(source.shape[1]):
            for c in range(source.shape[2]):
                code = np.float32(min(_ONE, max(_ZERO, source[y, x, c])) * _F65535)
                output[y, x, c] = (int(code) >> 8) if is_u8 else (np.float32(np.rint(code)) * _INV257)


def _output_rows_flat(source, output, is_u8, row_size, start, stop):
    for i in range(start * row_size, stop * row_size):
        code = np.float32(min(_ONE, max(_ZERO, source[i])) * _F65535)
        output[i] = (int(code) >> 8) if is_u8 else (np.float32(np.rint(code)) * _INV257)


def _as_ndarray(arr):
    return None if arr is None else (arr if type(arr) is np.ndarray else arr.view(np.ndarray))


def _rows(length, function, cancel, width=None):
    run_bands(length, 128, lambda s, e: (cancel(), function(s, e)), width=width)


def _run_pyr_bands(total_rows, scratch_rows, width, channels, fn, cancel, *, pass_width=False):
    scratch_shape = scratch_rows, width, channels
    run_bands(total_rows, _PYRAMID_BAND, lambda s, e, sc: (cancel(), fn(s, e, sc)),
              scratch_bytes=int(np.prod(scratch_shape)) * 4,
              workspace=lambda: np.empty(scratch_shape, np.float32),
              width=width if pass_width else None)


def _normalize(source, output, factor, cancel):
    height, width, channels = source.shape
    if source.flags.c_contiguous:
        pixels, normalized = source.reshape(-1), output.reshape(-1)
        _rows(height, lambda a, b: _normalize_flat_rows(pixels, normalized, factor, width * channels, a, b), cancel)
    else:
        _rows(height, lambda a, b: _normalize_rows(source, output, factor, a, b), cancel)


def _down_band_loop(source, output, height, out_height, out_width, channels, h_fn, cancel, *, pass_width):
    rows = min(height, 2 * min(out_height, _PYRAMID_BAND) + 2)
    out_flat = output.reshape(out_height, out_width * channels) if output.flags.c_contiguous else None

    def band(start, stop, scratch):
        origin, end = max(0, 2 * start - 1), min(height, 2 * stop + 1)
        horizontal = scratch[:end - origin]
        h_fn(source, horizontal, origin)
        if out_flat is not None:
            _down_vertical_flat(horizontal.reshape(end - origin, out_width * channels),
                                out_flat, height, origin, start, stop)
        else:
            _down_vertical(horizontal, output, height, origin, start, stop)

    _run_pyr_bands(out_height, rows, out_width, channels, band, cancel, pass_width=pass_width)


def _down(source, output, cancel):
    from core._native import load_native

    height, _, channels = source.shape
    out_height, out_width, _ = output.shape
    native = load_native() if (_down_horizontal is _DEFAULT_DOWN_HORIZONTAL
                               and _down_vertical is _DEFAULT_DOWN_VERTICAL) else None
    if native is not None and hasattr(native, 'of_pyr_down_f32'):
        rows = min(height, 2 * min(out_height, _PYRAMID_BAND) + 2)
        src_nd, out_nd = _as_ndarray(source), _as_ndarray(output)
        _run_pyr_bands(out_height, rows, out_width, channels,
                       lambda s, e, sc: native.of_pyr_down_f32(src_nd, out_nd, _as_ndarray(sc), int(s), int(e)),
                       cancel, pass_width=True)
        return
    _down_band_loop(source, output, height, out_height, out_width, channels, _down_horizontal, cancel, pass_width=True)


def _synthesize(coarse, target, weight, cancel):
    from core._native import load_native

    coarse_height = coarse.shape[0]
    height, width, channels = target.shape
    rows = min(coarse_height, (_PYRAMID_BAND + 1) // 2 + 4)
    native = load_native() if (_up_horizontal is _DEFAULT_UP_HORIZONTAL
                               and _reconstruct_rows_flat is _DEFAULT_RECONSTRUCT_ROWS_FLAT
                               and _detail_weight_rows is _DEFAULT_DETAIL_WEIGHT_ROWS
                               and _synthesis_rows is _DEFAULT_SYNTHESIS_ROWS) else None
    if (native is not None and hasattr(native, 'of_pyr_detail_weight_f32')
            and (weight is None or (weight.dtype == np.uint16 and weight.strides[1] == 2))):
        coarse_nd, target_nd, weight_nd = _as_ndarray(coarse), _as_ndarray(target), _as_ndarray(weight)

        def synth_native(start, stop, scratch):
            if weight_nd is not None:
                native.of_pyr_detail_weight_f32(coarse_nd, target_nd, weight_nd,
                                                _as_ndarray(scratch), int(start), int(stop))
            else:
                native.of_pyr_reconstruct_f32(coarse_nd, target_nd,
                                              _as_ndarray(scratch), int(start), int(stop))

        _run_pyr_bands(height, rows, width, channels, synth_native, cancel, pass_width=True)
        return

    target_flat = target.reshape(height, width * channels) if (weight is None and target.flags.c_contiguous) else None

    def synthesize(start, stop, scratch):
        origin, end = max(0, start // 2 - 2), min(coarse_height, (stop - 1) // 2 + 3)
        horizontal = scratch[:end - origin]
        _up_horizontal(coarse, horizontal, origin)
        if target_flat is not None:
            _reconstruct_rows_flat(horizontal.reshape(end - origin, width * channels),
                                   target_flat, coarse_height, origin, start, stop)
        elif weight is not None:
            _detail_weight_rows(horizontal, target, weight, coarse_height, origin, start, stop)
        else:
            _synthesis_rows(horizontal, target, weight, coarse_height, origin, start, stop)

    _run_pyr_bands(height, rows, width, channels, synthesize, cancel, pass_width=True)


_DEFAULT_NORMALIZE = _normalize
_DEFAULT_DOWN = _down
_DEFAULT_DOWN_HORIZONTAL = _down_horizontal
_DEFAULT_DOWN_VERTICAL = _down_vertical
_DEFAULT_SYNTHESIZE = _synthesize
_DEFAULT_UP_HORIZONTAL = _up_horizontal
_DEFAULT_RECONSTRUCT_ROWS_FLAT = _reconstruct_rows_flat
_DEFAULT_DETAIL_WEIGHT_ROWS = _detail_weight_rows
_DEFAULT_SYNTHESIS_ROWS = _synthesis_rows
_DEFAULT_MERGE_ROWS = _merge_rows
_DEFAULT_OUTPUT_ROWS = _output_rows
_DEFAULT_OUTPUT_ROWS_FLAT = _output_rows_flat


def _down_horizontal_raw(source, output, factor, origin):
    _down_horizontal_impl(source, output, factor, origin)


def _detail_weight_rows_raw(horizontal, source, weight, coarse_height, factor, origin, start, stop):
    _detail_weight_impl(horizontal, source, None, weight, coarse_height, factor, origin, start, stop)


def _merge_rows_raw(horizontal, source, weight, accumulator, best, winner,
                    coarse_height, factor, first, index, origin, start, stop, noise_floor=0):
    _, width, channels = source.shape
    use_soft = noise_floor > 0 and not first and index > 0
    inv = np.float32(_ONE / np.float32(index + 1)) if use_soft else _ZERO
    for y in range(start, stop):
        top, odd, k_first, k_last, r0, w0, w1, w2, w3, w4 = _row_tap_params(y, coarse_height, origin)
        weights = _ODD if odd else _EVEN
        fast5 = k_first == 0 and k_last == 5
        if fast5:
            r1, r2, r3, r4 = r0 + 1, r0 + 2, r0 + 3, r0 + 4
        else:
            total = np.float32(0)
            for k in range(k_first, k_last):
                total = np.float32(total + weights[k])
        for x in range(width):
            w = weight[y, x]
            prev = best[y, x]
            soft = (use_soft and prev <= noise_floor and w <= noise_floor
                    and int(w) * 3 >= int(prev) * 2 and int(prev) * 3 >= int(w) * 2)
            if not first and not soft and w <= prev:
                continue
            if first or not soft or w > prev:
                best[y, x] = w
                if winner is not None:
                    winner[y, x] = index
            if fast5 and channels == 3:
                for c in range(3):
                    lo = _lo5_3d(horizontal, r0, r1, r2, r3, r4, x, c, w0, w1, w2, w3, w4)
                    d = np.float32(np.float32(source[y, x, c]) * factor - lo)
                    if soft:
                        cur = accumulator[y, x, c]
                        accumulator[y, x, c] = np.float32(cur + np.float32(np.float32(d - cur) * inv))
                    else:
                        accumulator[y, x, c] = d
            else:
                for c in range(channels):
                    lower = np.float32(0)
                    for k in range(k_first, k_last):
                        lower = np.float32(lower + np.float32(horizontal[top + k - origin, x, c] * weights[k]))
                    if not fast5:
                        lower = np.float32(lower / total)
                    d = np.float32(np.float32(source[y, x, c]) * factor - lower)
                    if soft:
                        cur = accumulator[y, x, c]
                        accumulator[y, x, c] = np.float32(cur + np.float32(np.float32(d - cur) * inv))
                    else:
                        accumulator[y, x, c] = d


def _down_from_raw(native, source, output, factor, cancel):
    height, _, channels = source.shape
    out_height, out_width, _ = output.shape
    src_nd, out_nd = _as_ndarray(source), _as_ndarray(output)
    if native is not None:
        rows = min(height, 2 * min(out_height, _PYRAMID_BAND) + 2)
        factor_f = float(factor)
        _run_pyr_bands(
            out_height, rows, out_width, channels,
            lambda s, e, sc: native.of_pyr_down_from_raw(src_nd, out_nd, _as_ndarray(sc), factor_f, int(s), int(e)),
            cancel)
        return
    factor32 = np.float32(factor)
    _down_band_loop(src_nd, out_nd, height, out_height, out_width, channels,
                    lambda src, hz, org: _down_horizontal_raw(src, hz, factor32, org), cancel, pass_width=False)


def _raw_up_bands(coarse_nd, height, width, channels, native_fn, nb_fn, cancel):
    coarse_height = coarse_nd.shape[0]
    rows = min(coarse_height, (_PYRAMID_BAND + 1) // 2 + 4)
    if native_fn is not None:
        _run_pyr_bands(height, rows, width, channels, native_fn, cancel)
        return

    def band_nb(start, stop, scratch):
        origin, end = max(0, start // 2 - 2), min(coarse_height, (stop - 1) // 2 + 3)
        horizontal = scratch[:end - origin]
        _up_horizontal(coarse_nd, horizontal, origin)
        nb_fn(horizontal, origin, start, stop)

    _run_pyr_bands(height, rows, width, channels, band_nb, cancel)


def _level0_weights_from_raw(native, coarse, source, weight, factor, cancel):
    coarse_height, (height, width, channels) = coarse.shape[0], source.shape
    coarse_nd, src_nd, weight_nd = _as_ndarray(coarse), _as_ndarray(source), _as_ndarray(weight)
    factor_f, factor32 = float(factor), np.float32(factor)
    _raw_up_bands(
        coarse_nd, height, width, channels,
        (lambda s, e, sc: native.of_pyr_level0_weights_from_raw(
            coarse_nd, src_nd, weight_nd, _as_ndarray(sc), factor_f, int(s), int(e)))
        if native is not None else None,
        lambda h_buf, org, s, e: _detail_weight_rows_raw(
            h_buf, src_nd, weight_nd, coarse_height, factor32, org, s, e),
        cancel)


def _level0_merge_from_raw(native, coarse, source, weight, accumulator, best,
                           winner, factor, first, index, cancel, noise_floor=0):
    coarse_height, (height, width, channels) = coarse.shape[0], source.shape
    coarse_nd, src_nd, weight_nd = _as_ndarray(coarse), _as_ndarray(source), _as_ndarray(weight)
    acc_nd, best_nd, win_nd = _as_ndarray(accumulator), _as_ndarray(best), _as_ndarray(winner)
    first_b, idx_u, factor_f, factor32 = bool(first), int(index), float(factor), np.float32(factor)
    nf = int(noise_floor)
    has_nf = bool(native is not None and getattr(native, 'OF_PYR_HAS_NOISE_FLOOR', False))
    native_ok = native is not None and (nf == 0 or has_nf)
    _raw_up_bands(
        coarse_nd, height, width, channels,
        ((lambda s, e, sc: native.of_pyr_level0_merge_from_raw(
            coarse_nd, src_nd, weight_nd, acc_nd, best_nd, win_nd,
            _as_ndarray(sc), factor_f, first_b, idx_u, int(s), int(e), nf))
         if has_nf else
         (lambda s, e, sc: native.of_pyr_level0_merge_from_raw(
             coarse_nd, src_nd, weight_nd, acc_nd, best_nd, win_nd,
             _as_ndarray(sc), factor_f, first_b, idx_u, int(s), int(e))))
        if native_ok else None,
        lambda h_buf, org, s, e: _merge_rows_raw(
            h_buf, src_nd, weight_nd, acc_nd, best_nd, win_nd, coarse_height, factor32, first_b, idx_u, org, s, e, nf),
        cancel)


def _merge_level(native, detail, weights, accumulator, best, winner, first, index, cancel, noise_floor=0):
    height, width = weights.shape[:2]
    nf = int(noise_floor)
    has_nf = bool(native is not None and getattr(native, 'OF_PYR_HAS_NOISE_FLOOR', False))
    if native is not None and weights.strides[1] == 2 and best.strides[1] == 2 and (nf == 0 or has_nf):
        d_nd, w_nd = _as_ndarray(detail), _as_ndarray(weights)
        a_nd, b_nd, win_nd = _as_ndarray(accumulator), _as_ndarray(best), _as_ndarray(winner)
        first_b, idx_u = bool(first), int(index)
        if has_nf:
            _rows(height, lambda a, b: native.of_pyr_merge_f32(
                d_nd, w_nd, a_nd, b_nd, win_nd, first_b, idx_u, int(a), int(b), nf), cancel, width)
        else:
            _rows(height, lambda a, b: native.of_pyr_merge_f32(
                d_nd, w_nd, a_nd, b_nd, win_nd, first_b, idx_u, int(a), int(b)), cancel, width)
    else:
        _rows(height, lambda a, b: _merge_rows(
            detail, weights, accumulator, best, first, a, b, winner, index, nf), cancel, width)


def _compute_level_iir(detail_levels, parameter, weight_fn):
    out = []
    for (hl, wl), _ in detail_levels:
        if parameter > 0:
            radius = np.float32(np.float32(max(hl, wl)) * parameter / np.float32(100))
            if radius != 0:
                q = int(weight_fn(radius))
                out.append((q, (4096 - q) >> 1, int(radius)))
                continue
        out.append((0, 0, 0))
    return out


def _compute_prefetch_slots(frames, shape, img_resize, source_codes_fn,
                            accumulators, maxima, coarsest, rolling, workspace, winner, stream_raw_l0):
    source_codes_default = (getattr(source_codes_fn, '__module__', None) == 'fusion_methods.openfocus_bc'
                            and getattr(source_codes_fn, '__qualname__', None) == '_source_codes')
    if (img_resize is None and source_codes_default
            and all(type(frame) is np.ndarray and frame.dtype in (np.uint8, np.uint16) for frame in frames)):
        return 0
    from math import prod
    from core import resource_policy
    from core.multi_focus_fusion import memory_budget_bytes
    from core.source_frames import frame_resolution_bytes
    from fusion_methods import _frame_prefetch

    if _frame_prefetch._row_parallel_warp(frames):
        return 0
    host_budget = min(memory_budget_bytes(), resource_policy.ram_ceiling(resource_policy.probe_memory()))
    samples = prod(shape)
    per_slot = max(
        frame_resolution_bytes(frame, metadata_only=True)
        + (2 * frame.nbytes if img_resize is None and frame.dtype in (np.uint8, np.uint16)
           else 8 * (frame.size + samples))
        for frame in frames)
    unique_rolling = [rolling[1]] if stream_raw_l0 else (rolling or ())
    planes = [*accumulators, *maxima, coarsest, *unique_rolling, workspace, winner]
    fixed_host = per_slot + sum(plane.nbytes for plane in planes if plane is not None)
    return _frame_prefetch.prefetch_window(host_budget, fixed_host, per_slot, len(frames), max_slots=2)


def _pool_weight_2x2(prev_weight, dst_weight):
    """Exact 2x2 box average pooling of focus weights (uint16 or float32 -> float32)."""
    try:
        from core._native import load_native
        native = load_native()
        fn = getattr(native, 'of_pyr_pool_weight_2x2', None) if native is not None else None
        if (fn is not None and prev_weight.ndim == 2 and dst_weight.ndim == 2
                and dst_weight.dtype == np.float32 and dst_weight.flags.c_contiguous
                and prev_weight.dtype in (np.uint16, np.float32)
                and prev_weight.strides[1] == prev_weight.itemsize):
            fn(prev_weight, dst_weight, 1)
            return dst_weight
    except (ImportError, OSError, RuntimeError, AttributeError, TypeError, ValueError):
        pass
    ph, pw = prev_weight.shape[:2]
    ch, cw = dst_weight.shape[:2]
    w_f = np.asarray(prev_weight, dtype=np.float32)
    py, px = max(0, 2 * ch - ph), max(0, 2 * cw - pw)
    if py or px:
        w_f = np.pad(w_f, ((0, py), (0, px)), mode='edge')
    top = w_f[0:2 * ch:2, 0:2 * cw:2] + w_f[0:2 * ch:2, 1:2 * cw:2]
    bot = w_f[1:2 * ch:2, 0:2 * cw:2] + w_f[1:2 * ch:2, 1:2 * cw:2]
    dst_weight[...] = _QUARTER * (top + bot)
    return dst_weight


def _merge_guided_level(detail, weights, accumulator, best, first, cancel):
    cancel()
    if first:
        best[...] = weights
        accumulator[...] = detail
        return
    mask = weights > best
    if np.any(mask):
        best[mask] = weights[mask]
        accumulator[mask] = detail[mask]


def _select_coarsest(coarse, last_weight, coarsest, coarsest_w, first):
    """Fine-focus-guided winner-take-all selection for the coarsest pyramid plane.

    Pools the adjacent level's fine-guided focus weights 2x2 and selects the
    frame with the highest fine-scale sharpness in each coarsest cell, keeping
    the coarsest base consistent with fine detail levels without bokeh lift or
    edge halos.
    """
    try:
        from core._native import load_native
        native = load_native()
        fn = getattr(native, 'of_pyr_select_coarsest', None) if native is not None else None
        if (fn is not None and coarse.ndim == 3 and coarsest.ndim == 3
                and coarse.shape == coarsest.shape
                and coarse.dtype == np.float32 and coarsest.dtype == np.float32
                and coarsest_w.ndim == 2 and coarsest_w.dtype == np.float32
                and last_weight.ndim == 2 and last_weight.dtype in (np.uint16, np.float32)):
            fn(coarse, last_weight, coarsest, coarsest_w, bool(first), 1)
            return
    except (ImportError, OSError, RuntimeError, AttributeError, TypeError, ValueError):
        pass
    ch, cw = coarsest.shape[:2]
    w_c = _pool_weight_2x2(last_weight, np.empty((ch, cw), dtype=np.float32))
    if first:
        coarsest_w[...] = w_c
        coarsest[...] = coarse
        return
    mask = w_c > coarsest_w
    if np.any(mask):
        coarsest_w[mask] = w_c[mask]
        coarsest[mask] = coarse[mask]


_DEFAULT_SELECT_COARSEST = _select_coarsest
_DEFAULT_POOL_WEIGHT_2X2 = _pool_weight_2x2


def fuse_pyramid(frames, shape, img_resize, smoothing, should_cancel, progress_callback=None,
                 focus_callback=None, *, live_preview=None):
    """Fuse ordered sources in mapped, cancellable pyramid passes."""
    import sys
    from core._native import load_native
    from core.source_frames import without_source_cache_growth, without_storing_resolved_frames
    from fusion_methods._openfocus_execution import _current
    from fusion_methods.openfocus_ab import _check_cancel
    from fusion_methods import openfocus_bc as _bc_mod
    from fusion_methods import openfocus_depth as _depth_mod

    _pyramid_levels, _source_codes, _filter = _bc_mod._pyramid_levels, _bc_mod._source_codes, _depth_mod._filter
    cancel = lambda: _check_cancel(should_cancel)  # noqa: E731
    is_u8 = all(frame.dtype == np.uint8 for frame in frames)
    is_gray = len(shape) == 2
    channels = 1 if is_gray else shape[2]
    levels = _pyramid_levels(*shape[:2])
    detail_levels = list(zip(levels, levels[1:]))
    parameter = np.float32(max(0.0, (float(smoothing) - 1.0) / 5.0))

    native = load_native()
    hooks_default = (
        _normalize is _DEFAULT_NORMALIZE and _down is _DEFAULT_DOWN
        and _down_horizontal is _DEFAULT_DOWN_HORIZONTAL and _down_vertical is _DEFAULT_DOWN_VERTICAL
        and _synthesize is _DEFAULT_SYNTHESIZE and _up_horizontal is _DEFAULT_UP_HORIZONTAL
        and _detail_weight_rows is _DEFAULT_DETAIL_WEIGHT_ROWS and _merge_rows is _DEFAULT_MERGE_ROWS)
    dk_mod = sys.modules.get('fusion_methods._depth_kernel')
    depth_hooks_default = (
        getattr(_filter, '__module__', None) == 'fusion_methods.openfocus_depth'
        and getattr(_filter, '__qualname__', None) == '_filter'
        and (dk_mod is None or dk_mod.axis_block is getattr(dk_mod, '_DEFAULT_AXIS_BLOCK', dk_mod.axis_block)))
    output_hooks_default = _output_rows is _DEFAULT_OUTPUT_ROWS and _output_rows_flat is _DEFAULT_OUTPUT_ROWS_FLAT
    use_native_pyr = native is not None and hasattr(native, 'of_pyr_down_from_raw') and hooks_default
    use_fused_native = (
        use_native_pyr and hasattr(native, 'of_pyr_process_level0_raw')
        and bool(getattr(native, 'OF_PYR_HAS_GUIDED', False)) and depth_hooks_default
        and channels <= 4 and (channels != 3 or native.simd_info() != 'Scalar'))
    use_raw_pyr = use_native_pyr or (native is None and hooks_default)
    stream_raw_l0 = bool(detail_levels and use_raw_pyr and img_resize is None
                         and all(frame.dtype in (np.uint8, np.uint16) for frame in frames))

    job = _current.get()
    n_threads = job.workers if (job is not None and job.row_mode) else 1

    if (hooks_default and output_hooks_default
            and native is not None and hasattr(native, 'OpenFocusCGammaSession')
            and channels in (1, 3, 4)):
        from fusion_methods import _frame_prefetch
        height, width = int(shape[0]), int(shape[1])
        total = len(frames) + 1
        if progress_callback is not None:
            progress_callback(0, total)
        cancel()
        keep_winner = focus_callback is not None or live_preview is not None
        is_8bit_stack = all(frame.dtype == np.uint8 for frame in frames)
        session = native.OpenFocusCGammaSession(
            height, width, channels, float(smoothing), keep_winner, max(1, int(n_threads)),
            bool(is_8bit_stack),
        )
        winner = create_frame((height, width), np.uint16) if keep_winner else None
        prepared_iter = None
        try:
            def _prepare_gamma(_index, frame, cancelled):
                _check_cancel(cancelled)
                with without_source_cache_growth(), without_storing_resolved_frames():
                    pixels, scale = _source_codes(frame, img_resize, cancelled)
                if tuple(pixels.shape) != tuple(shape):
                    raise ValueError('OpenFocus C requires frames with matching shapes')
                return np.ascontiguousarray(pixels)

            prepared_iter = _frame_prefetch._iter_prefetched(
                frames, _prepare_gamma, enabled=len(frames) >= 2 and n_threads >= 2,
                should_cancel=should_cancel, max_in_flight=2,
            )
            for index, pixels in prepared_iter:
                cancel()
                session.process_frame(_as_ndarray(pixels), int(index), max(1, int(n_threads)))
                del pixels
                if live_preview is not None and winner is not None:
                    if live_preview.ready():
                        session.copy_winner(_as_ndarray(winner))
                        live_preview.show_positions(winner, index, len(frames), max(1, len(frames) - 1))
                if progress_callback is not None:
                    progress_callback(index + 1, total)
            cancel()
            output = create_frame(shape, np.uint8 if is_u8 else np.float32)
            session.finalize(_as_ndarray(output), bool(is_u8), max(1, int(n_threads)))
            if focus_callback is not None and winner is not None:
                session.copy_winner(_as_ndarray(winner))
        finally:
            if prepared_iter is not None:
                prepared_iter.close()
            session.release()
        if progress_callback is not None:
            progress_callback(total, total)
        cancel()
        if focus_callback is not None and winner is not None:
            focus_callback(winner, max(1, len(frames) - 1))
        return output

    scratch_pool = None
    level_iir = []
    if use_fused_native:
        level_iir = _compute_level_iir(detail_levels[:1], parameter, _depth_mod._weight)
        if (stream_raw_l0 and detail_levels and output_hooks_default
                and live_preview is None
                and _select_coarsest is _DEFAULT_SELECT_COARSEST
                and _pool_weight_2x2 is _DEFAULT_POOL_WEIGHT_2X2
                and hasattr(native, 'of_fuse_openfocus_c_tiff_ring')):
            from fusion_methods._cpp_tiff_ring import extract_tiff_ring_plan, run_tiff_ring
            ring_plan = extract_tiff_ring_plan(frames, shape)
            if ring_plan is not None:
                cancel()
                total = len(frames) + 1
                if progress_callback is not None:
                    progress_callback(0, total)
                output = create_frame((ring_plan.out_h, ring_plan.out_w, 3),
                                      np.uint8 if is_u8 else np.float32)
                winner_ring = (create_frame((ring_plan.out_h, ring_plan.out_w), np.uint16)
                               if focus_callback is not None else None)
                q0, t0, fc0 = level_iir[0]
                if run_tiff_ring(
                    native, 'of_fuse_openfocus_c_tiff_ring', ring_plan, output, n_threads,
                    float(smoothing * 0.6),
                    progress_callback=progress_callback, progress_total=total,
                    should_cancel=should_cancel,
                    extra_kwargs={'winner': _as_ndarray(winner_ring), 'q0': q0, 't0': t0, 'fc0': fc0},
                ):
                    cancel()
                    if progress_callback is not None:
                        progress_callback(total, total)
                    if focus_callback is not None:
                        focus_callback(winner_ring, len(frames) - 1)
                    return output
                del output, winner_ring
        scratch_floats = max(16, int(native.of_pyr_worker_scratch_floats(shape[0], shape[1], channels)))
        scratch_pool = np.empty((max(1, n_threads), scratch_floats), dtype=np.float32)

    coarsest = create_frame((*levels[-1], channels), np.float32)
    coarsest_w = create_frame(levels[-1], np.float32) if detail_levels else None
    workspace = weights0_plane = weights1_plane = None
    guided_w = ()
    if detail_levels:
        multi_frame = len(frames) > 1
        if stream_raw_l0:
            rolling1 = create_frame((levels[1][0] * levels[1][1] * channels,), np.float32)
            r0_floats = levels[2][0] * levels[2][1] * channels if len(levels) >= 3 else 0
            need_w0 = (not use_fused_native) or multi_frame
            need_w1 = len(detail_levels) >= 2 and (not use_fused_native)
            ws_floats = max((shape[0] * shape[1] + 1) // 2 if need_w0 else 0,
                            r0_floats + ((levels[1][0] * levels[1][1] + 1) // 2 if need_w1 else 0))
            if ws_floats > 0:
                workspace = create_frame((ws_floats,), np.float32)
            rolling = [workspace[:r0_floats] if r0_floats > 0 else None, rolling1]
            if need_w0:
                weights0_plane = workspace.view(np.uint16)[:shape[0] * shape[1]].reshape(shape[0], shape[1])
            if need_w1:
                weights1_plane = workspace[r0_floats:].view(np.uint16)
            full = None
        else:
            rolling = [create_frame((h * w * channels,), np.float32) for h, w in levels[:2]]
            full = rolling[0].reshape((*shape[:2], channels))
            if (not use_fused_native) or multi_frame:
                workspace = create_frame((shape[0] * shape[1],), np.uint16)
                weights0_plane = workspace.reshape(shape[0], shape[1])
                weights1_plane = workspace
        if len(detail_levels) >= 2:
            guided_w = tuple(create_frame((h * w,), np.float32) for h, w in levels[1:min(3, len(detail_levels))])
        maxima = [create_frame((h, w), np.uint16 if lv == 0 else np.float32)
                  for lv, (h, w) in enumerate(levels[:-1])]
        winner = create_frame(shape[:2], np.uint16) if focus_callback is not None else None
        accumulators = [create_frame((hl, wl, channels), np.float32) for hl, wl in levels[:-1]]
    else:
        rolling, full, maxima, accumulators = None, coarsest, [], []
        winner = create_frame(shape[:2], np.uint16) if focus_callback is not None else None

    total = len(frames) + 1
    if progress_callback is not None:
        progress_callback(0, total)

    from fusion_methods import _frame_prefetch
    slots = _compute_prefetch_slots(frames, shape, img_resize, _source_codes, accumulators,
                                    [*maxima, *guided_w],
                                    coarsest, rolling, workspace, winner, stream_raw_l0)

    def prepare_pyramid_source(_index, frame, cancelled):
        _check_cancel(cancelled)
        with without_source_cache_growth(), without_storing_resolved_frames():
            return _source_codes(frame, img_resize, cancelled)

    prepared_iter = _frame_prefetch._iter_prefetched(frames, prepare_pyramid_source, enabled=slots > 0,
                                                     should_cancel=should_cancel, max_in_flight=max(1, slots))
    fine = None
    win_nd = _as_ndarray(winner)
    raw_native = native if use_native_pyr else None
    frame_raw_native = None
    frame_raw_rolling0 = frame_raw_rolling1 = None
    frame_raw_accumulators = frame_raw_best = frame_raw_guided = None
    frame_raw_weight0 = frame_raw_coarsest = frame_raw_coarsest_w = None
    if (use_fused_native and stream_raw_l0 and detail_levels
            and hasattr(native, 'of_pyr_process_frame_raw')
            and _select_coarsest is _DEFAULT_SELECT_COARSEST
            and _pool_weight_2x2 is _DEFAULT_POOL_WEIGHT_2X2):
        frame_raw_native = native
        frame_raw_rolling0 = None if rolling[0] is None else _as_ndarray(rolling[0])
        frame_raw_rolling1 = _as_ndarray(rolling[1])
        frame_raw_accumulators = [_as_ndarray(a) for a in accumulators]
        frame_raw_best = [_as_ndarray(a) for a in maxima]
        frame_raw_guided = [_as_ndarray(g) for g in guided_w]
        frame_raw_weight0 = None if weights0_plane is None else _as_ndarray(weights0_plane)
        frame_raw_coarsest = _as_ndarray(coarsest)
        frame_raw_coarsest_w = _as_ndarray(coarsest_w)
    try:
        for index, (pixels, scale) in prepared_iter:
            cancel()
            if pixels.shape != shape:
                raise ValueError('OpenFocus C requires frames with matching shapes')
            is_first = index == 0
            w_prev = None
            if detail_levels or is_first:
                source = pixels[:, :, None] if is_gray else pixels
                factor = np.float32(scale / (65280.0 if is_u8 else 65535.0))
                factor_f = float(factor)
                if (not detail_levels) or (not (stream_raw_l0 and source.dtype in (np.uint8, np.uint16))):
                    if detail_levels and full is None:
                        full = create_frame((*shape[:2], channels), np.float32)
                    target_buf = coarsest if not detail_levels else full
                    if use_fused_native:
                        native.of_pyr_normalize_parallel(_as_ndarray(source), _as_ndarray(target_buf), factor_f, n_threads)
                    else:
                        _normalize(source, target_buf, factor, cancel)
                    del source, pixels
                    fine, start_level = (None, 0) if not detail_levels else (target_buf, 0)
                    del target_buf
                else:
                    use_frame_raw = (frame_raw_native is not None
                                     and source.dtype in (np.uint8, np.uint16))
                    if use_frame_raw:
                        q0, t0, fc0 = level_iir[0]
                        frame_raw_native.of_pyr_process_frame_raw(
                            _as_ndarray(source), frame_raw_rolling0, frame_raw_rolling1,
                            frame_raw_accumulators, frame_raw_best, frame_raw_guided,
                            frame_raw_weight0 if not is_first else None,
                            frame_raw_coarsest, frame_raw_coarsest_w, win_nd,
                            scratch_pool, factor_f, is_first, index, q0, t0, fc0,
                            n_threads, _L0_NOISE_FLOOR)
                        cancel()
                        del source, pixels
                        fine, start_level = None, len(detail_levels)
                    else:
                        (height0, width0), (ch0, cw0) = detail_levels[0]
                        coarse0 = rolling[1][:ch0 * cw0 * channels].reshape(ch0, cw0, channels)
                        if use_fused_native:
                            q0, t0, fc0 = level_iir[0]
                            w0_nd = _as_ndarray(weights0_plane) if not is_first else None
                            native.of_pyr_process_level0_raw(
                                _as_ndarray(source), _as_ndarray(coarse0), _as_ndarray(accumulators[0]),
                                _as_ndarray(maxima[0]), w0_nd, win_nd, scratch_pool, factor_f,
                                is_first, index, q0, t0, fc0, n_threads, _L0_NOISE_FLOOR)
                            w_prev = maxima[0] if is_first else weights0_plane
                        else:
                            _down_from_raw(raw_native, source, coarse0, factor, cancel)
                            weights0 = weights0_plane
                            _level0_weights_from_raw(raw_native, coarse0, source, weights0, factor, cancel)
                            if parameter > 0:
                                _filter(weights0, np.float32(np.float32(max(height0, width0)) * parameter / np.float32(100)),
                                        cancel, overwrite=True)
                            _level0_merge_from_raw(raw_native, coarse0, source, weights0, accumulators[0],
                                                   maxima[0], winner, factor, is_first, index, cancel,
                                                   noise_floor=_L0_NOISE_FLOOR)
                            w_prev = weights0
                        if len(detail_levels) == 1:
                            _select_coarsest(coarse0, w_prev, coarsest, coarsest_w, is_first)
                        del source, pixels
                        fine, start_level = coarse0, 1
                        del coarse0
            else:
                del pixels
                start_level = len(detail_levels)

            last_detail_level = len(detail_levels) - 1
            for level in range(start_level, len(detail_levels)):
                cancel()
                (height, width), (ch, cw) = detail_levels[level]
                coarse = rolling[(level + 1) % 2][:ch * cw * channels].reshape(ch, cw, channels)
                if level == 0:
                    if use_fused_native:
                        q0, t0, fc0 = level_iir[0]
                        w0_nd = _as_ndarray(weights0_plane) if not is_first else None
                        native.of_pyr_process_level_f32(
                            _as_ndarray(fine), _as_ndarray(coarse), _as_ndarray(accumulators[0]),
                            _as_ndarray(maxima[0]), w0_nd, win_nd,
                            scratch_pool, is_first, index, q0, t0, fc0, n_threads, _L0_NOISE_FLOOR)
                        w_prev = maxima[0] if is_first else weights0_plane
                    else:
                        _down(fine, coarse, cancel)
                        weights0 = weights0_plane
                        _synthesize(coarse, fine, weights0, cancel)
                        if parameter > 0:
                            _filter(weights0, np.float32(np.float32(max(height, width)) * parameter / np.float32(100)),
                                    cancel, overwrite=True)
                        _merge_level(raw_native, fine, weights0, accumulators[0], maxima[0],
                                     winner, is_first, index, cancel, noise_floor=_L0_NOISE_FLOOR)
                        w_prev = weights0
                else:
                    cur_w = guided_w[(level - 1) % len(guided_w)][:height * width].reshape(height, width)
                    if use_fused_native:
                        native.of_pyr_process_guided_level_f32(
                            _as_ndarray(fine), _as_ndarray(coarse), _as_ndarray(w_prev), _as_ndarray(cur_w),
                            _as_ndarray(accumulators[level]), _as_ndarray(maxima[level]),
                            scratch_pool, is_first, n_threads)
                    else:
                        _pool_weight_2x2(w_prev, cur_w)
                        _down(fine, coarse, cancel)
                        dummy_w = weights1_plane[:height * width].reshape(height, width)
                        _synthesize(coarse, fine, dummy_w, cancel)
                        _merge_guided_level(fine, cur_w, accumulators[level], maxima[level], is_first, cancel)
                    w_prev = cur_w
                if level == last_detail_level:
                    _select_coarsest(coarse, w_prev, coarsest, coarsest_w, is_first)
                fine = coarse
                del coarse
            fine = w_prev = None
            if live_preview is not None:
                (live_preview.update_best(maxima[0], index, len(frames)) if detail_levels
                 else live_preview.show_positions(np.zeros((1, 1), np.uint8), index, len(frames), 1))
            if progress_callback is not None:
                progress_callback(index + 1, total)
    finally:
        prepared_iter.close()

    del maxima, guided_w, full, fine, weights0_plane, weights1_plane, workspace, rolling, coarsest_w
    if not detail_levels and winner is not None:
        winner.fill(0)
    output_shape = (shape[0], shape[1], channels)
    result = coarsest
    del coarsest
    if use_fused_native and output_hooks_default:
        if not detail_levels:
            cancel()
            output = create_frame(output_shape, np.uint8) if is_u8 else result
            native.of_pyr_output_parallel_f32(_as_ndarray(result), _as_ndarray(output), bool(is_u8), n_threads)
            del result, scratch_pool
        else:
            while len(accumulators) > 1:
                cancel()
                detail = accumulators.pop()
                native.of_pyr_reconstruct_level_f32(_as_ndarray(result), _as_ndarray(detail), scratch_pool, n_threads)
                result = detail
                del detail
            cancel()
            detail0 = accumulators.pop()
            output = create_frame(output_shape, np.uint8) if is_u8 else detail0
            native.of_pyr_reconstruct_and_output(_as_ndarray(result), _as_ndarray(detail0), _as_ndarray(output),
                                                 bool(is_u8), scratch_pool, n_threads)
            del result, detail0, scratch_pool
    else:
        del scratch_pool
        while accumulators:
            cancel()
            detail = accumulators.pop()
            _synthesize(result, detail, None, cancel)
            result = detail
            del detail
        output = create_frame(output_shape, np.uint8 if is_u8 else np.float32) if (is_u8 or not output_hooks_default) else result
        if native is not None and hasattr(native, 'of_pyr_output_f32') and output_hooks_default:
            res_nd, out_nd = _as_ndarray(result), _as_ndarray(output)
            _rows(shape[0], lambda a, b: native.of_pyr_output_f32(res_nd, out_nd, bool(is_u8), int(a), int(b)), cancel)
        elif result.flags.c_contiguous and output.flags.c_contiguous:
            res_flat, out_flat = result.reshape(-1), output.reshape(-1)
            _rows(shape[0], lambda a, b: _output_rows_flat(res_flat, out_flat, is_u8, shape[1] * channels, a, b), cancel)
        else:
            _rows(shape[0], lambda a, b: _output_rows(result, output, is_u8, a, b), cancel)
        del result

    if progress_callback is not None:
        progress_callback(total, total)
    cancel()
    if focus_callback is not None:
        focus_callback(winner, len(frames) - 1)
    return output[:, :, 0] if is_gray else output
