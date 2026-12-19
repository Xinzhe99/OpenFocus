"""CPU kernels for DCT block-variance multi-focus fusion.

Every public kernel dispatches to the C++17 ``core._openfocus_native`` misc
kernels when built and otherwise falls back to a bit-exact pure-NumPy path.
"""
import numpy as np

from core import _native

_HAS_NUMBA = False


def _np_block_variance_u8_band(src, orig_h, orig_w, block_size, out_var, by_start, by_stop, is_bgr):
    map_w, full_by, full_bx = out_var.shape[1], orig_h // block_size, orig_w // block_size
    inv = np.float32(1.0) / np.float32(block_size * block_size)
    max_y, max_x = orig_h - 1, orig_w - 1
    acc_dtype = np.uint32 if block_size <= 16 else np.float64
    tail_cols = np.minimum(
        np.arange(full_bx, map_w)[:, None] * block_size + np.arange(block_size)[None, :],
        max_x,
    )
    for by in range(by_start, by_stop):
        y0 = by * block_size
        ys = np.arange(y0, y0 + block_size) if by < full_by else np.minimum(np.arange(y0, y0 + block_size), max_y)
        rows = src[ys, :orig_w]
        if is_bgr:
            rows = (
                rows[:, :, 0].astype(np.uint32) * np.uint32(3735)
                + rows[:, :, 1].astype(np.uint32) * np.uint32(19235)
                + rows[:, :, 2].astype(np.uint32) * np.uint32(9798)
                + np.uint32(16384)
            ) >> np.uint32(15)
        rows = rows.astype(acc_dtype, copy=False)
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
    map_h, map_w = out_var.shape
    full_by, full_bx = orig_h // block_size, orig_w // block_size
    inv_side = np.float32(1.0) / np.float32(block_size)
    max_x = orig_w - 1
    grid = gray[:orig_h]
    full_starts = np.arange(full_bx) * block_size
    tail_starts = np.arange(full_bx, map_w) * block_size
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
    if ksize <= 1:
        dst[y_start:y_stop] = src[y_start:y_stop]
        return
    r, win_n, mid = ksize >> 1, ksize * ksize, (ksize * ksize) >> 1
    w = src.shape[1]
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
    _np_block_variance_u8_band(gray, orig_h, orig_w, block_size, out_var, by_start, by_stop, False)


def block_variance_u8(gray, orig_h, orig_w, block_size, out_var):
    native = _native.misc_kernel("of_block_variance_u8_band")
    if native is not None:
        native(gray, orig_h, orig_w, block_size, out_var, 0, out_var.shape[0], False)
        return
    _np_block_variance_u8_band(gray, orig_h, orig_w, block_size, out_var, 0, out_var.shape[0], False)


def block_variance_bgr_u8_band(src, orig_h, orig_w, block_size, out_var, by_start, by_stop):
    native = _native.misc_kernel("of_block_variance_u8_band")
    if native is not None:
        native(src, orig_h, orig_w, block_size, out_var, by_start, by_stop, True)
        return
    _np_block_variance_u8_band(src, orig_h, orig_w, block_size, out_var, by_start, by_stop, True)


def block_variance_bgr_u8(src, orig_h, orig_w, block_size, out_var):
    native = _native.misc_kernel("of_block_variance_u8_band")
    if native is not None:
        native(src, orig_h, orig_w, block_size, out_var, 0, out_var.shape[0], True)
        return
    _np_block_variance_u8_band(src, orig_h, orig_w, block_size, out_var, 0, out_var.shape[0], True)


def block_variance_f32(gray, orig_h, orig_w, block_size, out_var):
    native = _native.misc_kernel("of_block_variance_f32")
    if native is not None:
        native(gray, orig_h, orig_w, block_size, out_var)
        return
    _np_block_variance_f32(gray, orig_h, orig_w, block_size, out_var)


def argmax_update_blocks(var_map, max_var, best_idx, frame_idx):
    native = _native.misc_kernel("of_dct_argmax_update_blocks")
    if native is not None:
        native(var_map, max_var, best_idx, frame_idx)
        return
    _np_argmax_update_blocks(var_map, max_var, best_idx, frame_idx)


def median_filter_i32_band(src, dst, ksize, y_start, y_stop):
    native = _native.misc_kernel("of_dct_median_filter_i32_band")
    if native is not None:
        native(src, dst, ksize, y_start, y_stop)
        return
    _np_median_filter_i32_band(src, dst, ksize, y_start, y_stop)


def median_filter_i32(src, dst, ksize):
    native = _native.misc_kernel("of_dct_median_filter_i32_band")
    if native is not None:
        native(src, dst, ksize, 0, src.shape[0])
        return
    _np_median_filter_i32_band(src, dst, ksize, 0, src.shape[0])


def copy_selected_blocks(src, final_idx, dst, orig_h, orig_w, block_size, frame_idx, is_u16):
    native = _native.misc_kernel("of_dct_copy_selected_blocks")
    if native is not None:
        native(src, final_idx, dst, orig_h, orig_w, block_size, frame_idx, is_u16)
        return
    _np_copy_selected_blocks(src, final_idx, dst, orig_h, orig_w, block_size, frame_idx, is_u16)
