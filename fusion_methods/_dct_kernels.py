"""Compiled Numba CPU kernels for DCT block-variance multi-focus fusion."""
import numpy as np
from fusion_methods._depth_kernel import njit
from numba.extending import overload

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
def block_variance_u8_band(gray, orig_h, orig_w, block_size, out_var, by_start, by_stop):
    _block_variance_u8_band(gray, orig_h, orig_w, block_size, out_var, by_start, by_stop)

@njit(nogil=True)
def block_variance_u8(gray, orig_h, orig_w, block_size, out_var):
    block_variance_u8_band(gray, orig_h, orig_w, block_size, out_var, 0, out_var.shape[0])

@njit(nogil=True)
def block_variance_bgr_u8_band(src, orig_h, orig_w, block_size, out_var, by_start, by_stop):
    _block_variance_u8_band(src, orig_h, orig_w, block_size, out_var, by_start, by_stop)

@njit(nogil=True)
def block_variance_bgr_u8(src, orig_h, orig_w, block_size, out_var):
    block_variance_bgr_u8_band(src, orig_h, orig_w, block_size, out_var, 0, out_var.shape[0])

@njit(nogil=True)
def block_variance_f32(gray, orig_h, orig_w, block_size, out_var):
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
def argmax_update_blocks(var_map, max_var, best_idx, frame_idx):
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
def median_filter_i32_band(src, dst, ksize, y_start, y_stop):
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
def median_filter_i32(src, dst, ksize):
    median_filter_i32_band(src, dst, ksize, 0, src.shape[0])

@njit(nogil=True)
def copy_selected_blocks(src, final_idx, dst, orig_h, orig_w, block_size, frame_idx, is_u16):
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
