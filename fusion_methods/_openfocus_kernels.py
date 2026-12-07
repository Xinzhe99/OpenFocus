"""Exact integer rows for OpenFocus source preparation and weighted merges.

The caller owns allocation and checks cancellation between bounded row calls.
Use the existing admitted compiler import; frozen installs need no disk cache.
"""

import threading

import numpy as np

_NUMBA_LOCK = threading.Lock()
_NUMBA_READY = False
_LAZY_NUMBA_TARGETS = []


class _LazyNjit:
    """Defer _depth_kernel/numba import until a fallback kernel executes."""

    __slots__ = ("_fn", "_kwargs")

    def __init__(self, fn, kwargs):
        self._fn = fn
        self._kwargs = kwargs

    @property
    def signatures(self):
        compiled = globals().get(self._fn.__name__)
        return () if compiled is self else compiled.signatures

    def __call__(self, *args, **kwargs):
        _ensure_numba()
        return globals()[self._fn.__name__](*args, **kwargs)


def _ensure_numba():
    global _NUMBA_READY
    if _NUMBA_READY:
        return
    with _NUMBA_LOCK:
        if _NUMBA_READY:
            return
        from fusion_methods._depth_kernel import njit as _depth_njit
        mod_globals = globals()
        for name, kw, fn in _LAZY_NUMBA_TARGETS:
            mod_globals[name] = _depth_njit(**kw)(fn)
        _NUMBA_READY = True


def njit(*args, **kwargs):
    """Register a Numba kernel without importing numba at module load time."""
    if args and callable(args[0]) and len(args) == 1 and not kwargs:
        fn = args[0]
        _LAZY_NUMBA_TARGETS.append((fn.__name__, {}, fn))
        return _LazyNjit(fn, {})

    def _decorator(fn):
        _LAZY_NUMBA_TARGETS.append((fn.__name__, kwargs, fn))
        return _LazyNjit(fn, kwargs)

    return _decorator


A_MAX_RESPONSE = 65535 * 16
A_BLEND_LIMIT = 65536
A_SATURATED, A_SHARP, A_BACKGROUND = range(3)
_BURT_MAX_HALF_WIDTH = 65536
_BURT_CACHE_MIN_PIXELS = 512 * 512


@njit(nogil=True)
def _nb_gray_rows(image, output, start, stop, scale, depth_color=False):
    if start >= stop or image.size == 0:
        return
    width = image.shape[1]
    is_u8_u16 = isinstance(image.flat[0], (np.uint8, np.uint16))
    if image.ndim == 2:
        for y in range(start, stop):
            row, out = image[y], output[y]
            for x in range(width):
                out[x] = np.int64(row[x]) * scale
        return
    channels = image.shape[2]
    if channels >= 3:
        fast_u32 = is_u8_u16 and 0 <= scale <= 256
        s32 = np.uint32(scale * 85) if fast_u32 else np.uint32(0)
        for y in range(start, stop):
            row, out = image[y], output[y]
            for x in range(width):
                if is_u8_u16:
                    total = np.uint32(row[x, 0]) + np.uint32(row[x, 1]) + np.uint32(row[x, 2])
                    if depth_color:
                        out[x] = ((total * s32) >> np.uint32(8)) if fast_u32 else ((np.int64(total) * scale * 85) >> 8)
                    else:
                        out[x] = np.int64(total // np.uint32(3)) * scale
                else:
                    total64 = np.int64(row[x, 0]) + np.int64(row[x, 1]) + np.int64(row[x, 2])
                    out[x] = ((total64 * scale * 85) >> 8) if depth_color else ((total64 // 3) * scale)
    elif channels == 1:
        for y in range(start, stop):
            row, out = image[y], output[y]
            for x in range(width):
                out[x] = np.int64(row[x, 0]) * scale
    else:
        for y in range(start, stop):
            row, out = image[y], output[y]
            for x in range(width):
                out[x] = ((np.int64(row[x, 0]) + np.int64(row[x, 1])) // 3) * scale


@njit(nogil=True)
def _nb_table_rows(image, table, output, start, stop):
    """Map every sample through its channel's column of an integer table."""
    if start >= stop or image.size == 0:
        return
    width = image.shape[1]
    if image.ndim == 2:
        t0 = table[:, 0]
        for y in range(start, stop):
            row, out = image[y], output[y]
            for x in range(width):
                out[x] = t0[row[x]]
    else:
        channels = image.shape[2]
        for y in range(start, stop):
            row, out = image[y], output[y]
            for x in range(width):
                for ch in range(channels):
                    out[x, ch] = table[row[x, ch], ch]


@njit(nogil=True)
def _nb_down2_rows(image, output, start, stop, scale=1):
    if start >= stop or image.size == 0 or output.size == 0:
        return
    height, width = image.shape[:2]
    out_w = output.shape[1]
    use_u32 = scale == 1 and isinstance(image.flat[0], (np.uint8, np.uint16))
    for y in range(start, stop):
        top = 2 * y
        bottom = top + 1 if top + 1 < height else height - 1
        r0, r1, out = image[top], image[bottom], output[y]
        if image.ndim == 2:
            for x in range(out_w):
                left = 2 * x
                right = left + 1 if left + 1 < width else width - 1
                if use_u32:
                    out[x] = (np.uint32(r0[left]) + np.uint32(r0[right])
                              + np.uint32(r1[left]) + np.uint32(r1[right])) >> np.uint32(2)
                else:
                    tot = np.int64(r0[left]) + np.int64(r0[right]) + np.int64(r1[left]) + np.int64(r1[right])
                    out[x] = (tot >> 2) if scale == 1 else ((tot * scale) >> 2)
        else:
            channels = image.shape[2]
            for x in range(out_w):
                left = 2 * x
                right = left + 1 if left + 1 < width else width - 1
                for ch in range(channels):
                    tot = (np.int64(r0[left, ch]) + np.int64(r0[right, ch])
                           + np.int64(r1[left, ch]) + np.int64(r1[right, ch]))
                    out[x, ch] = (tot * scale) >> 2


@njit(nogil=True)
def _burt_laplacian_row(gray, reduced, output, y):
    """Absolute Burt difference in Q4; quarter-phase weights are exact."""
    height, width = reduced.shape
    fine_width = gray.shape[1]
    if fine_width == 0:
        return
    low_y = y // 2 - (1 if y % 2 == 0 else 0)
    y0, y1 = max(0, low_y), min(low_y + 1, height - 1)
    wy0 = 1 if y % 2 == 0 else 3
    wy1 = 4 - wy0
    g_row, r0, r1 = gray[y], reduced[y0], reduced[y1]
    left = np.int64(r0[0]) * wy0 + np.int64(r1[0]) * wy1
    output[0] = abs(np.int64(g_row[0]) * 16 - left * 4)
    for x in range(1, width):
        right = np.int64(r0[x]) * wy0 + np.int64(r1[x]) * wy1
        odd = 2 * x - 1
        output[odd] = abs(np.int64(g_row[odd]) * 16 - (3 * left + right))
        output[odd + 1] = abs(np.int64(g_row[odd + 1]) * 16 - (left + 3 * right))
        left = right
    if fine_width % 2 == 0:
        output[fine_width - 1] = abs(np.int64(g_row[fine_width - 1]) * 16 - left * 4)


@njit(nogil=True)
def _nb_burt_laplacian_rows(gray, reduced, output, start, stop):
    for y in range(start, stop):
        _burt_laplacian_row(gray, reduced, output[y], y)


@njit(nogil=True)
def _burt_accumulate_row(laplacians, offset, height, width, response, level, y):
    """Add one rounded, half-pixel bilinear expansion in Q4."""
    fine_width = response.size
    if fine_width == 0:
        return
    shift, factor = level + 1, 1 << level
    den = 1 << shift
    py = 2 * y + 1 - factor
    y0 = py >> shift
    fy = py - (y0 << shift)
    row_a = offset + max(0, min(y0, height - 1)) * width
    row_b = offset + max(0, min(y0 + 1, height - 1)) * width
    left = np.int64(laplacians[row_a]) * (den - fy) + np.int64(laplacians[row_b]) * fy
    if level == 1:
        response[0] += (left + 2) >> 2
        for x in range(1, width):
            right = np.int64(laplacians[row_a + x]) * (den - fy) + np.int64(laplacians[row_b + x]) * fy
            odd = 2 * x - 1
            response[odd] += (3 * left + right + 8) >> 4
            response[odd + 1] += (left + 3 * right + 8) >> 4
            left = right
        if fine_width % 2 == 0:
            response[fine_width - 1] += (left + 2) >> 2
        return
    end = min(factor >> 1, fine_width)
    value = (left + factor) >> shift
    for x in range(end):
        response[x] += value
    rounding = 1 << (2 * shift - 1)
    for column in range(1, width):
        right = np.int64(laplacians[row_a + column]) * (den - fy) + np.int64(laplacians[row_b + column]) * fy
        delta = right - left
        initial = (left << shift) + delta + rounding
        span = min(factor, fine_width - end)
        for dx in range(span):
            response[end + dx] += (initial + 2 * delta * dx) >> (2 * shift)
        end += span
        left = right
    value = (left + factor) >> shift
    for x in range(end, fine_width):
        response[x] += value


@njit(nogil=True)
def _double_single_row_u32(raw_row, w, level, out, tmp0, tmp1, n_out):
    """Exact midpoint doubling of one coarse row into a half-grid padded buffer."""
    src, dst = tmp0, tmp1
    for x in range(w):
        src[x] = np.uint32(raw_row[x])
    cur_len, max_pairs, cap = w, n_out // 2 + 1, n_out + 2
    for _ in range(level - 1):
        limit = min(cur_len - 1, max_pairs)
        for x in range(limit):
            a, b = src[x], src[x + 1]
            dst[2 * x], dst[2 * x + 1] = np.uint32(a + a), np.uint32(a + b)
        last_idx = 2 * limit
        if last_idx < cap:
            a = src[limit]
            dst[last_idx] = np.uint32(a + a)
            cur_len = last_idx + 1
        else:
            cur_len = cap
        src, dst = dst, src
    pad = 1 << (level - 2)
    v_first, v_last = src[0], src[cur_len - 1]
    left_end, copy_end = min(pad, n_out), min(pad + cur_len, n_out)
    for j in range(left_end):
        out[j] = v_first
    for j in range(left_end, copy_end):
        out[j] = src[j - pad]
    for j in range(copy_end, n_out):
        out[j] = v_last


@njit(nogil=True)
def _update_level_pair_u32(laps, off, width, level, ya, yb, cur_ya, cur_yb,
                           da, db, tmp0, tmp1, n_out):
    if ya == cur_ya and yb == cur_yb:
        return cur_ya, cur_yb
    if ya == cur_yb:
        for j in range(n_out):
            da[j] = db[j]
    elif ya != cur_ya:
        _double_single_row_u32(laps[off + ya * width:off + ya * width + width],
                               width, level, da, tmp0, tmp1, n_out)
    if yb == ya:
        for j in range(n_out):
            db[j] = da[j]
    elif yb != cur_yb:
        _double_single_row_u32(laps[off + yb * width:off + yb * width + width],
                               width, level, db, tmp0, tmp1, n_out)
    return ya, yb


@njit(nogil=True)
def _update_lv_u32(laps, off, h, w, lv, y, cya, cyb, da, db, tmp0, tmp1, n_out):
    shift = lv + 1
    py = 2 * y - ((1 << lv) - 1)
    cy0 = py >> shift
    fy = np.uint32(py - (cy0 << shift))
    wy = np.uint32(1 << shift) - fy
    ya = 0 if cy0 < 0 else (h - 1 if cy0 >= h else cy0)
    yb = 0 if cy0 + 1 < 0 else (h - 1 if cy0 + 1 >= h else cy0 + 1)
    cya, cyb = _update_level_pair_u32(laps, off, w, lv, ya, yb, cya, cyb, da, db, tmp0, tmp1, n_out)
    return cya, cyb, wy, fy


@njit(nogil=True)
def _burt_response_row_generic(gray, half_gray, laplacians, levels, response, y):
    _burt_laplacian_row(gray, half_gray, response, y)
    height, width = half_gray.shape
    offset = 0
    for level in range(1, levels):
        _burt_accumulate_row(laplacians, offset, height, width, response, level, y)
        offset += height * width
        height, width = (height + 1) // 2, (width + 1) // 2


@njit(nogil=True)
def _combine_sample_s(g_val, a0_3x, a0_1x, a1_3x, a1_1x,
                      p2_3x, p2_1x, p3_3x, p3_1x, p4_3x, p4_1x, p5_3x, p5_1x):
    d = np.int32(np.int32(np.uint32(g_val) << np.uint32(4)) - np.int32(a0_1x + np.uint32(a0_3x * np.uint32(3))))
    s = np.int32(-d) if d < np.int32(0) else d
    s = np.int32(s + np.int32(np.uint32(a1_1x + np.uint32(a1_3x * np.uint32(3)) + np.uint32(8)) >> np.uint32(4)))
    s = np.int32(s + np.int32(np.uint32(np.uint32(p2_3x * np.uint32(3)) + p2_1x + np.uint32(32)) >> np.uint32(6)))
    s = np.int32(s + np.int32(np.uint32(np.uint32(p3_3x * np.uint32(3)) + p3_1x + np.uint32(128)) >> np.uint32(8)))
    s = np.int32(s + np.int32(np.uint32(np.uint32(p4_3x * np.uint32(3)) + p4_1x + np.uint32(512)) >> np.uint32(10)))
    return np.int32(s + np.int32(np.uint32(np.uint32(p5_3x * np.uint32(3)) + p5_1x + np.uint32(2048)) >> np.uint32(12)))


@njit(nogil=True)
def _burt_combine_l0_l5_u32(gray, half_gray, laps, response, y,
                            m0, m1, m2, m3, m4, m5,
                            da2, db2, da3, db3, da4, db4, da5, db5,
                            tmp0, tmp1, n_out, full_pairs, odd_width,
                            h0, w0, off1, h2, w2, off2, h3, w3, off3,
                            h4, w4, off4, h5, w5, off5,
                            cya2, cyb2, cya3, cyb3, cya4, cyb4, cya5, cyb5):
    low_y = y // 2 - (1 if (y & 1) == 0 else 0)
    y0, y1 = max(0, low_y), min(low_y + 1, h0 - 1)
    wy0 = np.uint32(1 if (y & 1) == 0 else 3)
    wy1 = np.uint32(4) - wy0
    r0, r1 = half_gray[y0], half_gray[y1]
    for x in range(w0):
        m0[x + 1] = np.uint32(np.uint32(r0[x]) * wy0 + np.uint32(r1[x]) * wy1)
    m0[0], m0[w0 + 1] = m0[1], m0[w0]

    py = 2 * y - 1
    cy0 = py >> 2
    fy1 = np.uint32(py - (cy0 << 2))
    wy_1 = np.uint32(4) - fy1
    ya = 0 if cy0 < 0 else (h0 - 1 if cy0 >= h0 else cy0)
    yb = 0 if cy0 + 1 < 0 else (h0 - 1 if cy0 + 1 >= h0 else cy0 + 1)
    ra, rb = laps[off1 + ya * w0:off1 + ya * w0 + w0], laps[off1 + yb * w0:off1 + yb * w0 + w0]
    for x in range(w0):
        m1[x + 1] = np.uint32(np.uint32(ra[x]) * wy_1 + np.uint32(rb[x]) * fy1)
    m1[0], m1[w0 + 1] = m1[1], m1[w0]

    cya2, cyb2, wy2, fy2 = _update_lv_u32(laps, off2, h2, w2, 2, y, cya2, cyb2, da2, db2, tmp0, tmp1, n_out)
    cya3, cyb3, wy3, fy3 = _update_lv_u32(laps, off3, h3, w3, 3, y, cya3, cyb3, da3, db3, tmp0, tmp1, n_out)
    cya4, cyb4, wy4, fy4 = _update_lv_u32(laps, off4, h4, w4, 4, y, cya4, cyb4, da4, db4, tmp0, tmp1, n_out)
    cya5, cyb5, wy5, fy5 = _update_lv_u32(laps, off5, h5, w5, 5, y, cya5, cyb5, da5, db5, tmp0, tmp1, n_out)
    for j in range(n_out):
        m2[j] = np.uint32(np.uint32(da2[j] * wy2) + np.uint32(db2[j] * fy2))
        m3[j] = np.uint32(np.uint32(da3[j] * wy3) + np.uint32(db3[j] * fy3))
        m4[j] = np.uint32(np.uint32(da4[j] * wy4) + np.uint32(db4[j] * fy4))
        m5[j] = np.uint32(np.uint32(da5[j] * wy5) + np.uint32(db5[j] * fy5))

    g_row = gray[y]
    for j in range(full_pairs):
        ev = 2 * j
        a0_l, a0_c, a0_r = m0[j], m0[j + 1], m0[j + 2]
        a1_l, a1_c, a1_r = m1[j], m1[j + 1], m1[j + 2]
        l2, r2, l3, r3 = m2[j], m2[j + 1], m3[j], m3[j + 1]
        l4, r4, l5, r5 = m4[j], m4[j + 1], m5[j], m5[j + 1]
        response[ev] = _combine_sample_s(g_row[ev], a0_c, a0_l, a1_c, a1_l, l2, r2, l3, r3, l4, r4, l5, r5)
        response[ev + 1] = _combine_sample_s(g_row[ev + 1], a0_c, a0_r, a1_c, a1_r, r2, l2, r3, l3, r4, l4, r5, l5)
    if odd_width:
        j = full_pairs
        ev = 2 * j
        response[ev] = _combine_sample_s(
            g_row[ev], m0[j + 1], m0[j], m1[j + 1], m1[j],
            m2[j], m2[j + 1], m3[j], m3[j + 1], m4[j], m4[j + 1], m5[j], m5[j + 1])
    return cya2, cyb2, cya3, cyb3, cya4, cyb4, cya5, cyb5


@njit(nogil=True)
def _select_row_generic(image, response, best, output, background, statistics,
                        y, local_y, width, channels, scale, first, has_bg, state):
    weight_column, stat_column = channels, channels + 1
    for x in range(width):
        previous = 0 if first else np.int64(best[y, x])
        if previous == A_MAX_RESPONSE:
            continue
        score = min(np.int64(response[x]), A_MAX_RESPONSE)
        take = first or score > previous
        collect = has_bg and previous < A_BLEND_LIMIT and score < A_BLEND_LIMIT
        if collect:
            state = A_BACKGROUND
        elif state == A_SATURATED and score != A_MAX_RESPONSE:
            state = A_SHARP
        if not (collect or take):
            continue
        factor, weight = np.float32(1.0), np.float32(0.0)
        if collect:
            current_code = score >> 4
            if first:
                statistics[local_y, x, stat_column] = current_code
                weight = np.float32(1.0 if score else 0.0)
                background[local_y, x, weight_column] = weight
            else:
                packed = np.int64(statistics[local_y, x, stat_column])
                minimum, second = packed & 4095, packed >> 12
                if score == 0:
                    if minimum:
                        statistics[local_y, x, stat_column] = second << 12
                    continue
                if take:
                    second = previous >> 4
                    ratio = np.float32(previous) / np.float32(score)
                    factor = ratio * ratio
                    factor *= factor
                    weight = np.float32(1.0)
                    background[local_y, x, weight_column] = background[local_y, x, weight_column] * factor + weight
                else:
                    second = max(second, current_code)
                    ratio = np.float32(score) / np.float32(previous)
                    weight = ratio * ratio
                    weight *= weight
                    background[local_y, x, weight_column] += weight
                statistics[local_y, x, stat_column] = (second << 12) | min(minimum, current_code)
        for channel in range(channels):
            if image.ndim == 2:
                value = np.int64(image[y, x]) * scale
            else:
                value = np.int64(image[y, x, channel]) * scale
            if collect:
                weighted = np.float32(value) * weight
                if not first:
                    weighted = background[local_y, x, channel] * factor + weighted
                background[local_y, x, channel] = weighted
            if take:
                if image.ndim == 2:
                    output[y, x] = value
                else:
                    output[y, x, channel] = value
        if take:
            best[y, x] = score
    return state


@njit(nogil=True)
def _select_band_u32(image, gray, half_gray, laps, levels, response,
                     best, output, start, stop, scale, first, background):
    state = A_SATURATED
    width = response.size
    h0, w0 = half_gray.shape
    n_out = (width + 1) // 2 + 1
    m0, m1 = np.empty(w0 + 2, np.uint32), np.empty(w0 + 2, np.uint32)
    m2, m3 = np.empty(n_out, np.uint32), np.empty(n_out, np.uint32)
    m4, m5 = np.empty(n_out, np.uint32), np.empty(n_out, np.uint32)
    da2, db2 = np.empty(n_out, np.uint32), np.empty(n_out, np.uint32)
    da3, db3 = np.empty(n_out, np.uint32), np.empty(n_out, np.uint32)
    da4, db4 = np.empty(n_out, np.uint32), np.empty(n_out, np.uint32)
    da5, db5 = np.empty(n_out, np.uint32), np.empty(n_out, np.uint32)
    tmp0, tmp1 = np.empty(n_out + 4, np.uint32), np.empty(n_out + 4, np.uint32)

    off1 = 0
    h2, w2 = (h0 + 1) // 2, (w0 + 1) // 2
    off2 = off1 + h0 * w0
    h3, w3 = (h2 + 1) // 2, (w2 + 1) // 2
    off3 = off2 + h2 * w2
    h4, w4 = (h3 + 1) // 2, (w3 + 1) // 2
    off4 = off3 + h3 * w3
    h5, w5 = (h4 + 1) // 2, (w4 + 1) // 2
    off5 = off4 + h4 * w4
    h6, w6 = (h5 + 1) // 2, (w5 + 1) // 2
    off6 = off5 + h5 * w5
    cya2 = cyb2 = cya3 = cyb3 = cya4 = cyb4 = cya5 = cyb5 = -1
    full_pairs, odd_width = width // 2, (width & 1) == 1
    has_bg = background.shape[0] > 0
    channels = 1 if image.ndim == 2 else image.shape[-1]
    statistics = background.view(np.uint32)

    for y in range(start, stop):
        cya2, cyb2, cya3, cyb3, cya4, cyb4, cya5, cyb5 = _burt_combine_l0_l5_u32(
            gray, half_gray, laps, response, y, m0, m1, m2, m3, m4, m5,
            da2, db2, da3, db3, da4, db4, da5, db5, tmp0, tmp1, n_out, full_pairs, odd_width,
            h0, w0, off1, h2, w2, off2, h3, w3, off3, h4, w4, off4, h5, w5, off5,
            cya2, cyb2, cya3, cyb3, cya4, cyb4, cya5, cyb5)
        if levels > 6:
            hh, ww, off = h6, w6, off6
            for lv in range(6, levels):
                _burt_accumulate_row(laps, off, hh, ww, response, lv, y)
                off += hh * ww
                hh, ww = (hh + 1) // 2, (ww + 1) // 2
        state = _select_row_generic(image, response, best, output, background, statistics,
                                    y, y - start, width, channels, scale, first, has_bg, state)
    return state


@njit(nogil=True)
def _select_rows_scalar(image, gray, half_gray, laplacians, levels, response, best, output,
                        start, stop, scale, first, background):
    """Finish one response row at a time without caching expanded rows."""
    width = response.size
    state = A_SATURATED
    channels = 1 if image.ndim == 2 else image.shape[-1]
    has_bg = background.shape[0] > 0
    statistics = background.view(np.uint32)
    for y in range(start, stop):
        _burt_response_row_generic(gray, half_gray, laplacians, levels, response, y)
        state = _select_row_generic(image, response, best, output, background, statistics,
                                    y, y - start, width, channels, scale, first, has_bg, state)
    return state


def burt_cache_bytes(gray, levels):
    """Size the expanded-row cache for the native selector."""
    half_width = (gray.shape[1] + 1) // 2 + 1
    if (gray.dtype != np.uint16 or levels < 6 or half_width > _BURT_MAX_HALF_WIDTH
            or gray.size < _BURT_CACHE_MIN_PIXELS):
        return 0
    return 4 * (16 * half_width + 10)


def _as_ndarray(arr):
    return arr if type(arr) is np.ndarray else arr.view(np.ndarray)


def _native_ok_arr(arr):
    return isinstance(arr, np.ndarray) and arr.dtype in (np.uint8, np.uint16, np.int32, np.uint32, np.float32)


def _native_fn(name):
    from core._native import load_native
    native = load_native()
    return None if native is None else getattr(native, name, None)


def gray_rows(image, output, start, stop, scale, depth_color=False):
    fn = _native_fn('of_gray_rows')
    if fn is not None and _native_ok_arr(image) and _native_ok_arr(output):
        fn(_as_ndarray(image), _as_ndarray(output), int(start), int(stop), int(scale), bool(depth_color))
        return
    _nb_gray_rows(image, output, start, stop, scale, depth_color)


def table_rows(image, table, output, start, stop):
    """Map every sample through its channel's column of an integer table."""
    fn = _native_fn('of_table_rows')
    if (fn is not None and image.dtype in (np.uint8, np.uint16)
            and table.dtype in (np.uint8, np.uint16, np.int32)
            and output.dtype == table.dtype and image.ndim in (2, 3)):
        fn(_as_ndarray(image), _as_ndarray(table), _as_ndarray(output), int(start), int(stop))
        return
    _nb_table_rows(image, table, output, start, stop)


def down2_rows(image, output, start, stop, scale=1):
    fn = _native_fn('of_down2_rows')
    if fn is not None and _native_ok_arr(image) and _native_ok_arr(output):
        fn(_as_ndarray(image), _as_ndarray(output), int(start), int(stop), int(scale))
        return
    _nb_down2_rows(image, output, start, stop, scale)


def burt_laplacian_rows(gray, reduced, output, start, stop):
    fn = _native_fn('of_burt_laplacian_rows')
    if (fn is not None and gray.dtype in (np.uint16, np.int32)
            and reduced.dtype in (np.uint16, np.int32) and output.dtype in (np.uint16, np.int32)):
        fn(_as_ndarray(gray), _as_ndarray(reduced), _as_ndarray(output), int(start), int(stop))
        return
    _nb_burt_laplacian_rows(gray, reduced, output, start, stop)


def select_rows(image, gray, half_gray, laplacians, levels, response, best, output,
                start, stop, scale, first, background):
    """Choose the native kernel before compiling a signature."""
    if start >= stop or response.size == 0 or gray.size == 0:
        return A_SATURATED
    fn = _native_fn('of_select_rows_a')
    if (fn is not None and image.dtype in (np.uint8, np.uint16)
            and gray.dtype in (np.uint16, np.int32) and half_gray.dtype == np.int32
            and (laplacians.size == 0 or laplacians.dtype == np.int32)
            and best.dtype == np.int32 and output.dtype == np.uint16
            and background.dtype == np.float32
            and gray.strides[-1] == gray.itemsize and half_gray.strides[-1] == half_gray.itemsize):
        return int(fn(_as_ndarray(image), _as_ndarray(gray), _as_ndarray(half_gray),
                      _as_ndarray(laplacians), int(levels), _as_ndarray(best),
                      _as_ndarray(output), int(start), int(stop), int(scale),
                      bool(first), _as_ndarray(background)))
    if burt_cache_bytes(gray, levels):
        return _select_band_u32(image, gray, half_gray, laplacians, levels, response,
                                best, output, start, stop, scale, first, background)
    return _select_rows_scalar(image, gray, half_gray, laplacians, levels, response,
                               best, output, start, stop, scale, first, background)


@njit(nogil=True)
def _nb_blend_low_response_rows(output, best, background, start, stop):
    width, channels = best.shape[1], output.shape[2]
    statistics = background.view(np.uint32)
    for y in range(start, stop):
        local_y = y - start
        b_row, o_row = best[y], output[y]
        bg_row, st_row = background[local_y], statistics[local_y]
        for x in range(width):
            score = np.int64(b_row[x])
            if score >= A_BLEND_LIMIT:
                continue
            packed = np.int64(st_row[x, channels + 1])
            if (score >> 4) == (packed & 4095):
                continue
            second = (packed >> 12) << 4
            gap = max(0, score - second)
            if gap * 2 >= score:
                continue
            confidence = min(score, 5 * score - 10 * gap)
            strength = (np.float32(min(32768, A_BLEND_LIMIT - score)) / np.float32(32768)
                        * np.float32(confidence) / np.float32(score))
            denominator = bg_row[x, channels]
            if denominator <= 0:
                continue
            inv_strength = np.float32(1.0) - strength
            for ch in range(channels):
                average = bg_row[x, ch] / denominator
                value = np.float32(o_row[x, ch]) * inv_strength + average * strength
                o_row[x, ch] = min(65535, max(0, int(value + np.float32(0.5))))


@njit(nogil=True)
def _merge_weight(d_val, base, step, reverse):
    delta = np.int64(d_val) - base
    if reverse:
        delta = -delta
    if delta >= 0:
        return 1024 if delta <= step else -1
    if delta <= -step:
        return -1
    weight = 1024 - ((-delta << 10) // step)
    return weight if weight > 0 else -1


@njit(nogil=True)
def _nb_merge_rows(accumulator, image, depth, index, step, start, stop, scale, first, reverse):
    width = depth.shape[1]
    if first:
        if image.ndim == 2:
            for y in range(start, stop):
                a_row, i_row = accumulator[y], image[y]
                for x in range(width):
                    a_row[x] = np.int64(i_row[x]) * scale
        else:
            channels = image.shape[2]
            for y in range(start, stop):
                a_row, i_row = accumulator[y], image[y]
                for x in range(width):
                    for ch in range(channels):
                        a_row[x, ch] = np.int64(i_row[x, ch]) * scale
        return
    if start >= stop or depth.size == 0:
        return
    base = np.int64(step) * np.int64(index)
    if image.ndim == 2:
        for y in range(start, stop):
            d_row, a_row, i_row = depth[y], accumulator[y], image[y]
            for x in range(width):
                weight = _merge_weight(d_row[x], base, step, reverse)
                if weight < 0:
                    continue
                value = np.int64(i_row[x]) * scale
                a_row[x] = value if weight == 1024 else ((np.int64(a_row[x]) * (1024 - weight) + value * weight) >> 10)
        return
    if (accumulator.ndim == 3 and (not reverse) and 2 <= step <= 65535
            and image.shape[2] == 3 and 1 <= scale <= 256
            and isinstance(image.flat[0], (np.uint8, np.uint16))):
        recip48 = np.uint64(((1 << 48) + step - 1) // step)
        base32, step32, neg_step, s32 = np.int32(base), np.int32(step), -np.int32(step), np.int32(scale)
        for y in range(start, stop):
            d_row, a_row, i_row = depth[y], accumulator[y], image[y]
            for x in range(width):
                delta = np.int32(d_row[x]) - base32
                if delta >= 0:
                    if delta <= step32:
                        for c in range(3):
                            a_row[x, c] = i_row[x, c] if scale == 1 else np.int32(i_row[x, c]) * s32
                elif delta > neg_step:
                    w = np.int32(1024) - np.int32((np.uint64((-delta) << 10) * recip48) >> np.uint64(48))
                    if w > 0:
                        iw = np.int32(1024) - w
                        for c in range(3):
                            vc = np.int32(i_row[x, c]) if scale == 1 else np.int32(i_row[x, c]) * s32
                            a_row[x, c] = (np.int32(a_row[x, c]) * iw + vc * w) >> np.int32(10)
        return
    channels = image.shape[2]
    for y in range(start, stop):
        d_row, a_row, i_row = depth[y], accumulator[y], image[y]
        for x in range(width):
            weight = _merge_weight(d_row[x], base, step, reverse)
            if weight < 0:
                continue
            inv_w = 1024 - weight
            for ch in range(channels):
                value = np.int64(i_row[x, ch]) * scale
                a_row[x, ch] = value if weight == 1024 else ((np.int64(a_row[x, ch]) * inv_w + value * weight) >> 10)


@njit(nogil=True)
def _nb_active_source_rows(depth, step, active, start, stop):
    """Mark every source that a depth code in these rows gives merge weight."""
    if start >= stop or depth.size == 0:
        return
    last, width = active.shape[0] - 1, depth.shape[1]
    use_recip = 1 <= step <= 65535 and isinstance(depth.flat[0], np.uint16)
    recip48 = np.uint64(((1 << 48) + step - 1) // step) if use_recip else np.uint64(0)
    step64 = np.uint64(step)
    for y in range(start, stop):
        d_row = depth[y]
        for x in range(width):
            if use_recip:
                code = np.uint64(d_row[x])
                raw_lower = np.int64((code * recip48) >> np.uint64(48))
                lower = raw_lower if raw_lower <= last else last
                active[lower] = True
                if code != np.uint64(raw_lower) * step64:
                    active[min(lower + 1, last)] = True
            else:
                code_i = np.int64(d_row[x])
                lower = min(max(code_i // step, 0), last)
                active[lower] = True
                if code_i % step != 0:
                    active[min(lower + 1, last)] = True


@njit(nogil=True)
def _nb_output_u16_to_f32_rows(code, output, start, stop, factor):
    """Convert uint16 code bands into float32 output without extra band copies."""
    width, f32 = code.shape[1], np.float32(factor)
    if code.ndim == 2:
        for y in range(start, stop):
            c_row, o_row = code[y], output[y]
            for x in range(width):
                o_row[x] = np.float32(c_row[x]) * f32
    else:
        channels = code.shape[2]
        for y in range(start, stop):
            c_row, o_row = code[y], output[y]
            for x in range(width):
                for ch in range(channels):
                    o_row[x, ch] = np.float32(c_row[x, ch]) * f32


@njit(nogil=True)
def _nb_output_u16_to_u8_rows(code, output, start, stop, e37=False):
    """Quantize uint16 code bands into uint8 output with optional E-37 offset."""
    width, channels = code.shape[1], code.shape[2]
    e37_ch = (3 if channels == 4 else channels) if e37 else 0
    for y in range(start, stop):
        c_row, o_row = code[y], output[y]
        for x in range(width):
            for ch in range(channels):
                v = c_row[x, ch] >> np.uint16(8)
                o_row[x, ch] = (v - 1 if v > 0 else 0) if ch < e37_ch else v


def blend_low_response_rows(output, best, background, start, stop):
    fn = _native_fn('of_blend_low_response_rows')
    if fn is not None and output.dtype == np.uint16 and best.dtype == np.int32 and background.dtype == np.float32:
        fn(_as_ndarray(output), _as_ndarray(best), _as_ndarray(background), int(start), int(stop))
        return
    _nb_blend_low_response_rows(output[:, :, None] if output.ndim == 2 else output, best, background, start, stop)


def merge_rows(accumulator, image, depth, index, step, start, stop, scale, first, reverse):
    fn = _native_fn('of_merge_rows')
    if (fn is not None and accumulator.dtype == np.uint16 and image.dtype in (np.uint8, np.uint16)
            and depth.dtype == np.uint16 and depth.strides[1] == 2):
        fn(_as_ndarray(accumulator), _as_ndarray(image), _as_ndarray(depth),
           int(index), int(step), int(start), int(stop), int(scale), bool(first), bool(reverse))
        return
    _ensure_numba()
    _nb_merge_rows(accumulator, image, depth, index, step, start, stop, scale, first, reverse)


def active_source_rows(depth, step, active, start, stop):
    fn = _native_fn('of_active_source_rows')
    if (fn is not None and depth.dtype == np.uint16 and depth.strides[1] == 2
            and active.dtype == np.bool_ and active.flags.c_contiguous):
        fn(_as_ndarray(depth), int(step), _as_ndarray(active.view(np.uint8)), int(start), int(stop))
        return
    _nb_active_source_rows(depth, step, active, start, stop)


def output_u16_to_f32_rows(code, output, start, stop, factor):
    fn = _native_fn('of_output_u16_to_f32_rows')
    if (fn is not None and code.dtype == np.uint16 and output.dtype == np.float32
            and (code.ndim != 2 or (code.strides[1] == 2 and output.strides[1] == 4))):
        fn(_as_ndarray(code), _as_ndarray(output), int(start), int(stop), float(factor))
        return
    _nb_output_u16_to_f32_rows(code, output, start, stop, factor)


def output_u16_to_u8_rows(code, output, start, stop, e37=False):
    fn = _native_fn('of_output_u16_to_u8_rows')
    if (fn is not None and code.dtype == np.uint16 and output.dtype == np.uint8
            and (code.ndim != 2 or (code.strides[1] == 2 and output.strides[1] == 1))):
        fn(_as_ndarray(code), _as_ndarray(output), int(start), int(stop), bool(e37))
        return
    _nb_output_u16_to_u8_rows(
        code[:, :, None] if code.ndim == 2 else code,
        output[:, :, None] if output.ndim == 2 else output, start, stop, e37)


_DEFAULT_GRAY_ROWS = gray_rows
_DEFAULT_DOWN2_ROWS = down2_rows
_DEFAULT_BURT_LAPLACIAN_ROWS = burt_laplacian_rows
_DEFAULT_SELECT_ROWS = select_rows
_DEFAULT_BLEND_LOW_RESPONSE_ROWS = blend_low_response_rows
_DEFAULT_MERGE_ROWS = merge_rows
_DEFAULT_ACTIVE_SOURCE_ROWS = active_source_rows
_DEFAULT_OUTPUT_U16_TO_F32_ROWS = output_u16_to_f32_rows
_DEFAULT_OUTPUT_U16_TO_U8_ROWS = output_u16_to_u8_rows


def get_nb_merge_rows():
    """Return the compiled Numba dispatcher for _nb_merge_rows."""
    _ensure_numba()
    return _nb_merge_rows
