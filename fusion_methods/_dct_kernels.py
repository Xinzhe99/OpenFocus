"""Compiled CPU kernels for DCT block-variance multi-focus fusion.

Every public kernel dispatches to the C++ ``core._openfocus_native`` misc
kernels when the native extension is built, to Numba ``@njit`` kernels when
numba is importable, and otherwise to a bit-exact pure-NumPy fallback, so the
module imports cleanly without numba installed.
"""
import numpy as np

from core import _native

try:
    from fusion_methods._depth_kernel import njit
    from numba.extending import overload
    _HAS_NUMBA = True
except ImportError:
    _HAS_NUMBA = False


if _HAS_NUMBA:

    def _gray_pixel_u8(row, x):
        return np.uint32(row[x])


    def _bgr_pixel_u8(row, x):
        return (np.uint32(row[x, 0]) * np.uint32(3735) + np.uint32(row[x, 1]) * np.uint32(19235)
                + np.uint32(row[x, 2]) * np.uint32(9798) + np.uint32(16384)) >> np.uint32(15)


    def _sample_u8(row, x):
        return _gray_pixel_u8(row, x) if row.ndim == 1 else _bgr_pixel_u8(row, x)


    @overload(_sample_u8, inline='always')
    def _sample_u8_for_rank(row, x):
        return _gray_pixel_u8 if row.ndim == 1 else _bgr_pixel_u8

    @njit(nogil=True)
    def _block_var_u8_core(src, orig_h, orig_w, block_size, out_var, by_start, by_stop, sx, sx2, zero):
        map_w, full_by, full_bx = out_var.shape[1], orig_h // block_size, orig_w // block_size
        inv, max_y, max_x = np.float32(1.0) / np.float32(block_size * block_size), orig_h - 1, orig_w - 1
        for by in range(by_start, by_stop):
            for bx in range(map_w):
                sx[bx] = sx2[bx] = zero
            y0, interior_y = by * block_size, by < full_by
            for dy in range(block_size):
                row = src[y0 + dy if interior_y else (y0 + dy if y0 + dy < orig_h else max_y)]
                for bx in range(full_bx):
                    x0, rsx, rsx2 = bx * block_size, zero, zero
                    for dx in range(block_size):
                        xx = x0 + dx
                        v = zero + _sample_u8(row, xx)
                        rsx, rsx2 = rsx + v, rsx2 + v * v
                    sx[bx], sx2[bx] = sx[bx] + rsx, sx2[bx] + rsx2
                for bx in range(full_bx, map_w):
                    x0, rsx, rsx2 = bx * block_size, zero, zero
                    for dx in range(block_size):
                        sxx = (x0 + dx) if (x0 + dx) < orig_w else max_x
                        v = zero + _sample_u8(row, sxx)
                        rsx, rsx2 = rsx + v, rsx2 + v * v
                    sx[bx], sx2[bx] = sx[bx] + rsx, sx2[bx] + rsx2
            out_row = out_var[by]
            for bx in range(map_w):
                mean = np.float32(sx[bx]) * inv
                out_row[bx] = np.float32(sx2[bx]) * inv - mean * mean

    @njit(nogil=True)
    def _block_variance_u8_band(src, orig_h, orig_w, block_size, out_var, by_start, by_stop):
        map_w = out_var.shape[1]
        if block_size <= 16:
            _block_var_u8_core(src, orig_h, orig_w, block_size, out_var, by_start, by_stop,
                               np.empty(map_w, dtype=np.uint32), np.empty(map_w, dtype=np.uint32), np.uint32(0))
        else:
            _block_var_u8_core(src, orig_h, orig_w, block_size, out_var, by_start, by_stop,
                               np.empty(map_w, dtype=np.float64), np.empty(map_w, dtype=np.float64), 0.0)

    @njit(nogil=True)
    def _njit_block_variance_u8_band(gray, orig_h, orig_w, block_size, out_var, by_start, by_stop):
        _block_variance_u8_band(gray, orig_h, orig_w, block_size, out_var, by_start, by_stop)

    @njit(nogil=True)
    def _njit_block_variance_u8(gray, orig_h, orig_w, block_size, out_var):
        _block_variance_u8_band(gray, orig_h, orig_w, block_size, out_var, 0, out_var.shape[0])

    @njit(nogil=True)
    def _njit_block_variance_bgr_u8_band(src, orig_h, orig_w, block_size, out_var, by_start, by_stop):
        _block_variance_u8_band(src, orig_h, orig_w, block_size, out_var, by_start, by_stop)

    @njit(nogil=True)
    def _njit_block_variance_bgr_u8(src, orig_h, orig_w, block_size, out_var):
        _block_variance_u8_band(src, orig_h, orig_w, block_size, out_var, 0, out_var.shape[0])

    @njit(nogil=True)
    def _njit_block_variance_f32(gray, orig_h, orig_w, block_size, out_var):
        map_h, map_w = out_var.shape
        full_by, full_bx = orig_h // block_size, orig_w // block_size
        inv_side, max_y, max_x = np.float32(1.0) / np.float32(block_size), orig_h - 1, orig_w - 1
        col_s, col_s2 = np.empty(map_w, dtype=np.float32), np.empty(map_w, dtype=np.float32)
        for by in range(map_h):
            for bx in range(map_w):
                col_s[bx] = col_s2[bx] = np.float32(0.0)
            y0, interior_y = by * block_size, by < full_by
            for dy in range(block_size):
                row = gray[y0 + dy if interior_y else (y0 + dy if y0 + dy < orig_h else max_y)]
                for bx in range(full_bx):
                    x0, rs, rs2 = bx * block_size, np.float32(0.0), np.float32(0.0)
                    for dx in range(block_size):
                        v = np.float32(row[x0 + dx])
                        rs, rs2 = rs + v, rs2 + v * v
                    col_s[bx], col_s2[bx] = col_s[bx] + rs * inv_side, col_s2[bx] + rs2 * inv_side
                for bx in range(full_bx, map_w):
                    x0, rs, rs2 = bx * block_size, np.float32(0.0), np.float32(0.0)
                    for dx in range(block_size):
                        v = np.float32(row[(x0 + dx) if (x0 + dx) < orig_w else max_x])
                        rs, rs2 = rs + v, rs2 + v * v
                    col_s[bx], col_s2[bx] = col_s[bx] + rs * inv_side, col_s2[bx] + rs2 * inv_side
            out_row = out_var[by]
            for bx in range(map_w):
                mean = col_s[bx] * inv_side
                out_row[bx] = col_s2[bx] * inv_side - mean * mean

    @njit(nogil=True)
    def _njit_argmax_update_blocks(var_map, max_var, best_idx, frame_idx):
        h, w = var_map.shape
        for y in range(h):
            v_row, m_row, b_row = var_map[y], max_var[y], best_idx[y]
            for x in range(w):
                v = v_row[x]
                if v > m_row[x]:
                    m_row[x], b_row[x] = v, frame_idx

    @njit(nogil=True)
    def _quickselect_i32(buf, n, k):
        lo, hi = 0, n - 1
        while lo < hi:
            pivot, i, j = buf[(lo + hi) >> 1], lo, hi
            while i <= j:
                while buf[i] < pivot:
                    i += 1
                while buf[j] > pivot:
                    j -= 1
                if i <= j:
                    buf[i], buf[j] = buf[j], buf[i]
                    i, j = i + 1, j - 1
            if k <= j:
                hi = j
            elif k >= i:
                lo = i
            else:
                return buf[k]
        return buf[k]

    @njit(nogil=True)
    def _clamp(i, n):
        return 0 if i < 0 else (n - 1 if i >= n else i)

    @njit(nogil=True)
    def _njit_median_filter_i32_band(src, dst, ksize, y_start, y_stop):
        h, w = src.shape
        if ksize <= 1:
            for y in range(y_start, y_stop):
                for x in range(w):
                    dst[y, x] = src[y, x]
            return
        r, win_n, mid = ksize >> 1, ksize * ksize, (ksize * ksize) >> 1
        buf = np.empty(win_n, dtype=np.int32)
        y_lo, x_lo = (r if h > 2 * r else h), (r if w > 2 * r else w)
        y_hi, x_hi = max(y_lo, h - r), max(x_lo, w - r)
        for y in range(y_start, y_stop):
            out_row, interior_y = dst[y], y_lo <= y < y_hi
            for x in range(w):
                center, interior, pos, uniform = src[y, x], interior_y and (x_lo <= x < x_hi), 0, True
                for dy in range(-r, r + 1):
                    s_row = src[y + dy if interior else _clamp(y + dy, h)]
                    for dx in range(-r, r + 1):
                        v = s_row[x + dx if interior else _clamp(x + dx, w)]
                        if v != center:
                            uniform = False
                        buf[pos] = v
                        pos += 1
                out_row[x] = center if uniform else _quickselect_i32(buf, win_n, mid)

    @njit(nogil=True)
    def _njit_median_filter_i32(src, dst, ksize):
        _njit_median_filter_i32_band(src, dst, ksize, 0, src.shape[0])

    @njit(nogil=True)
    def _njit_copy_selected_blocks(src, final_idx, dst, orig_h, orig_w, block_size, frame_idx, is_u16):
        map_h, map_w = final_idx.shape
        scale = np.float32(255.0 / 65535.0)
        for by in range(map_h):
            idx_row = final_idx[by]
            first_bx = last_bx = -1
            for bx in range(map_w):
                if idx_row[bx] == frame_idx:
                    if first_bx < 0:
                        first_bx = bx
                    last_bx = bx
            if first_bx < 0:
                continue
            for y in range(by * block_size, min(orig_h, (by + 1) * block_size)):
                s_row, d_row, bx = src[y], dst[y], first_bx
                while bx <= last_bx:
                    if idx_row[bx] != frame_idx:
                        bx += 1
                        continue
                    run_start = bx
                    bx += 1
                    while bx <= last_bx and idx_row[bx] == frame_idx:
                        bx += 1
                    x0, x1 = run_start * block_size, min(orig_w, bx * block_size)
                    if is_u16:
                        for x in range(x0, x1):
                            for c in range(3):
                                d_row[x, c] = np.float32(s_row[x, c]) * scale
                    else:
                        for x in range(x0, x1):
                            for c in range(3):
                                d_row[x, c] = s_row[x, c]


def _np_block_variance_u8_band(src, orig_h, orig_w, block_size, out_var, by_start, by_stop, bgr):
    """Pure-NumPy fallback; u8 block sums are exact in uint32/float64, so the
    results do not depend on accumulation order."""
    map_w = out_var.shape[1]
    full_by, full_bx = orig_h // block_size, orig_w // block_size
    inv = np.float32(1.0) / np.float32(block_size * block_size)
    if bgr:
        pixels = ((src[:orig_h, :, 0].astype(np.uint32) * np.uint32(3735)
                   + src[:orig_h, :, 1].astype(np.uint32) * np.uint32(19235)
                   + src[:orig_h, :, 2].astype(np.uint32) * np.uint32(9798)
                   + np.uint32(16384)) >> np.uint32(15))[:, :orig_w]
    else:
        pixels = src[:orig_h, :orig_w].astype(np.uint32)
    acc_dtype = np.uint32 if block_size <= 16 else np.float64
    offsets = np.arange(map_w) * block_size
    tail_cols = np.minimum(offsets[full_bx:, None] + np.arange(block_size)[None, :], orig_w - 1)
    dx_range = np.arange(block_size)
    for by in range(by_start, by_stop):
        y0 = by * block_size
        ys = y0 + dx_range
        if by >= full_by:
            ys = np.minimum(ys, orig_h - 1)
        rows = pixels[ys]
        sx = np.zeros(map_w, dtype=acc_dtype)
        sx2 = np.zeros(map_w, dtype=acc_dtype)
        if full_bx:
            full = rows[:, :full_bx * block_size].reshape(block_size, full_bx, block_size)
            sx[:full_bx] += full.sum(axis=(0, 2), dtype=acc_dtype)
            sx2[:full_bx] += (full * full).sum(axis=(0, 2), dtype=acc_dtype)
        if map_w > full_bx:
            seg = rows[:, tail_cols]
            sx[full_bx:] += seg.sum(axis=(0, 2), dtype=acc_dtype)
            sx2[full_bx:] += (seg * seg).sum(axis=(0, 2), dtype=acc_dtype)
        mean = sx.astype(np.float32) * inv
        out_var[by] = sx2.astype(np.float32) * inv - mean * mean


def _np_block_variance_f32(gray, orig_h, orig_w, block_size, out_var):
    """Pure-NumPy fallback; vectorized across blocks while keeping the float32
    dx/dy accumulation order of the Numba kernel bit for bit."""
    map_h, map_w = out_var.shape
    full_by, full_bx = orig_h // block_size, orig_w // block_size
    inv_side = np.float32(1.0) / np.float32(block_size)
    max_x = orig_w - 1
    grid = gray[:orig_h]
    full_starts = np.arange(full_bx) * block_size
    tail_starts = np.arange(full_bx, map_w) * block_size
    dx_range = np.arange(block_size)
    for by in range(map_h):
        col_s = np.zeros(map_w, dtype=np.float32)
        col_s2 = np.zeros(map_w, dtype=np.float32)
        y0, interior_y = by * block_size, by < full_by
        for dy in range(block_size):
            row = grid[y0 + dy if interior_y else min(y0 + dy, orig_h - 1)]
            if full_bx:
                rs = np.zeros(full_bx, dtype=np.float32)
                rs2 = np.zeros(full_bx, dtype=np.float32)
                for dx in range(block_size):
                    v = row[full_starts + dx]
                    rs += v
                    rs2 += v * v
                col_s[:full_bx] += rs * inv_side
                col_s2[:full_bx] += rs2 * inv_side
            if map_w > full_bx:
                rst = np.zeros(map_w - full_bx, dtype=np.float32)
                rst2 = np.zeros(map_w - full_bx, dtype=np.float32)
                for dx in range(block_size):
                    v = row[np.minimum(tail_starts + dx, max_x)]
                    rst += v
                    rst2 += v * v
                col_s[full_bx:] += rst * inv_side
                col_s2[full_bx:] += rst2 * inv_side
        mean = col_s * inv_side
        out_var[by] = col_s2 * inv_side - mean * mean


def _np_argmax_update_blocks(var_map, max_var, best_idx, frame_idx):
    mask = var_map > max_var
    max_var[mask] = var_map[mask]
    best_idx[mask] = frame_idx


def _np_median_filter_i32_band(src, dst, ksize, y_start, y_stop):
    """Pure-NumPy fallback; the mid order statistic of each edge-replicated
    window equals the Numba quickselect result."""
    h, w = src.shape
    if ksize <= 1:
        dst[y_start:y_stop] = src[y_start:y_stop]
        return
    r, win_n, mid = ksize >> 1, ksize * ksize, (ksize * ksize) >> 1
    padded = np.pad(src, ((r, r), (r, r)), mode='edge')
    step = max(1, (1 << 23) // max(1, w * win_n * 4))
    for y0 in range(y_start, y_stop, step):
        y1 = min(y_stop, y0 + step)
        windows = np.lib.stride_tricks.sliding_window_view(padded[y0:y1 + 2 * r], (ksize, ksize))
        part = np.partition(windows.reshape(y1 - y0, w, win_n), mid, axis=-1)
        dst[y0:y1] = part[:, :, mid]


def _np_copy_selected_blocks(src, final_idx, dst, orig_h, orig_w, block_size, frame_idx, is_u16):
    map_h, map_w = final_idx.shape
    scale = np.float32(255.0 / 65535.0)
    for by in range(map_h):
        sel = final_idx[by] == frame_idx
        if not sel.any():
            continue
        first_bx = int(sel.argmax())
        last_bx = map_w - 1 - int(sel[::-1].argmax())
        runs, bx = [], first_bx
        while bx <= last_bx:
            if sel[bx]:
                start_bx = bx
                while bx + 1 <= last_bx and sel[bx + 1]:
                    bx += 1
                runs.append((start_bx * block_size, min(orig_w, (bx + 1) * block_size)))
            bx += 1
        for y in range(by * block_size, min(orig_h, (by + 1) * block_size)):
            for x0, x1 in runs:
                if is_u16:
                    dst[y, x0:x1] = src[y, x0:x1].astype(np.float32) * scale
                else:
                    dst[y, x0:x1] = src[y, x0:x1]


def block_variance_u8_band(gray, orig_h, orig_w, block_size, out_var, by_start, by_stop):
    native = _native.misc_kernel("of_block_variance_u8_band")
    if native is not None:
        native(gray, orig_h, orig_w, block_size, out_var, by_start, by_stop, False)
        return
    if _HAS_NUMBA:
        _njit_block_variance_u8_band(gray, orig_h, orig_w, block_size, out_var, by_start, by_stop)
        return
    _np_block_variance_u8_band(gray, orig_h, orig_w, block_size, out_var, by_start, by_stop, False)


def block_variance_u8(gray, orig_h, orig_w, block_size, out_var):
    native = _native.misc_kernel("of_block_variance_u8_band")
    if native is not None:
        native(gray, orig_h, orig_w, block_size, out_var, 0, out_var.shape[0], False)
        return
    if _HAS_NUMBA:
        _njit_block_variance_u8(gray, orig_h, orig_w, block_size, out_var)
        return
    _np_block_variance_u8_band(gray, orig_h, orig_w, block_size, out_var, 0, out_var.shape[0], False)


def block_variance_bgr_u8_band(src, orig_h, orig_w, block_size, out_var, by_start, by_stop):
    native = _native.misc_kernel("of_block_variance_u8_band")
    if native is not None:
        native(src, orig_h, orig_w, block_size, out_var, by_start, by_stop, True)
        return
    if _HAS_NUMBA:
        _njit_block_variance_bgr_u8_band(src, orig_h, orig_w, block_size, out_var, by_start, by_stop)
        return
    _np_block_variance_u8_band(src, orig_h, orig_w, block_size, out_var, by_start, by_stop, True)


def block_variance_bgr_u8(src, orig_h, orig_w, block_size, out_var):
    native = _native.misc_kernel("of_block_variance_u8_band")
    if native is not None:
        native(src, orig_h, orig_w, block_size, out_var, 0, out_var.shape[0], True)
        return
    if _HAS_NUMBA:
        _njit_block_variance_bgr_u8(src, orig_h, orig_w, block_size, out_var)
        return
    _np_block_variance_u8_band(src, orig_h, orig_w, block_size, out_var, 0, out_var.shape[0], True)


def block_variance_f32(gray, orig_h, orig_w, block_size, out_var):
    native = _native.misc_kernel("of_block_variance_f32")
    if native is not None:
        native(gray, orig_h, orig_w, block_size, out_var)
        return
    if _HAS_NUMBA:
        _njit_block_variance_f32(gray, orig_h, orig_w, block_size, out_var)
        return
    _np_block_variance_f32(gray, orig_h, orig_w, block_size, out_var)


def argmax_update_blocks(var_map, max_var, best_idx, frame_idx):
    native = _native.misc_kernel("of_dct_argmax_update_blocks")
    if native is not None:
        native(var_map, max_var, best_idx, frame_idx)
        return
    if _HAS_NUMBA:
        _njit_argmax_update_blocks(var_map, max_var, best_idx, frame_idx)
        return
    _np_argmax_update_blocks(var_map, max_var, best_idx, frame_idx)


def median_filter_i32_band(src, dst, ksize, y_start, y_stop):
    native = _native.misc_kernel("of_dct_median_filter_i32_band")
    if native is not None:
        native(src, dst, ksize, y_start, y_stop)
        return
    if _HAS_NUMBA:
        _njit_median_filter_i32_band(src, dst, ksize, y_start, y_stop)
        return
    _np_median_filter_i32_band(src, dst, ksize, y_start, y_stop)


def median_filter_i32(src, dst, ksize):
    native = _native.misc_kernel("of_dct_median_filter_i32_band")
    if native is not None:
        native(src, dst, ksize, 0, src.shape[0])
        return
    if _HAS_NUMBA:
        _njit_median_filter_i32(src, dst, ksize)
        return
    _np_median_filter_i32_band(src, dst, ksize, 0, src.shape[0])


def copy_selected_blocks(src, final_idx, dst, orig_h, orig_w, block_size, frame_idx, is_u16):
    native = _native.misc_kernel("of_dct_copy_selected_blocks")
    if native is not None:
        native(src, final_idx, dst, orig_h, orig_w, block_size, frame_idx, is_u16)
        return
    if _HAS_NUMBA:
        _njit_copy_selected_blocks(src, final_idx, dst, orig_h, orig_w, block_size, frame_idx, is_u16)
        return
    _np_copy_selected_blocks(src, final_idx, dst, orig_h, orig_w, block_size, frame_idx, is_u16)