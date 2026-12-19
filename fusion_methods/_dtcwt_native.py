"""Module-level CPU DTCWT kernels: C++17 native tier first, Numba tier second."""
from functools import lru_cache
from threading import Lock

import numpy as np

from core._native import load_native
from fusion_methods._dtcwt_kernels import _magnitude_scratch, make_reflect_table

try:
    from fusion_methods import _depth_kernel
    _HAS_NUMBA = bool(getattr(_depth_kernel, "NUMBA_AVAILABLE", False))
    njit = _depth_kernel.njit
except ImportError:
    # Frozen builds may exclude the optional compiler runtime; the C++17
    # kernels then carry every band, and get_engine() keeps the legacy
    # float64 path when neither compiled tier is available.
    _depth_kernel, _HAS_NUMBA = None, False

    def njit(*args, **kwargs):
        if len(args) == 1 and not kwargs and callable(args[0]):
            return args[0]
        return lambda function: function


_NATIVE = load_native()

# The complete C++17 kernel set cpp/dtcwt_kernels.cpp binds. Either the whole
# set loads and every entry point below aliases to native, or the Numba tier
# stays untouched: Numba resolves a kernel's globals at first call, so a
# mixed tier inside one call chain would fail to compile.
_DTCWT_NATIVE_KERNELS = (
    "of_dtcwt_extract_u8_rows",
    "of_dtcwt_extract_num_rows",
    "of_dtcwt_colfilter_v5_rows_span",
    "of_dtcwt_colfilter_v7_rows_span",
    "of_dtcwt_colfilter_v5_v7_strip",
    "of_dtcwt_colfilter_h5_rows",
    "of_dtcwt_colfilter_h_q2c_strip_local",
    "of_dtcwt_coldfilt_v_rows_span",
    "of_dtcwt_coldfilt_v_rows",
    "of_dtcwt_coldfilt_h_rows",
    "of_dtcwt_coldfilt_h_q2c_strip",
    "of_dtcwt_sum6_strip",
    "of_dtcwt_level0_select_sparse_rows",
    "of_dtcwt_levelk_select_sparse_rows",
    "of_dtcwt_max3x3_update_rows",
    "of_dtcwt_max3x3_update",
    "of_dtcwt_scan_count_decisions",
    "of_dtcwt_scatter_hp",
    "of_dtcwt_acc_weighted_lp",
    "of_dtcwt_c2q_pair_rows",
    "of_dtcwt_colifilt_v_add",
    "of_dtcwt_colifilt_h_add_trim",
    "of_dtcwt_colfilter_v_add0_rows",
    "of_dtcwt_colfilter_h_add0_rows",
)


def _load_native_kernels():
    if _NATIVE is None:
        return None
    kernels = {}
    for name in _DTCWT_NATIVE_KERNELS:
        fn = getattr(_NATIVE, name, None)
        if fn is None:
            return None
        kernels[name] = fn
    return kernels


_NATIVE_KERNELS = _load_native_kernels()

_SQRT_HALF_32 = np.float32(np.sqrt(0.5))
_W_R, _W_G, _W_B, _INV_255, _U16_SCALE = np.float32(0.299), np.float32(0.587), np.float32(0.114), np.float32(255.0), np.float32(255.0 / 65535.0)
_LUT_U8 = (np.arange(256, dtype=np.float32) / _INV_255).astype(np.float32)
_LUT_R, _LUT_G, _LUT_B = (_W_R * _LUT_U8).astype(np.float32), (_W_G * _LUT_U8).astype(np.float32), (_W_B * _LUT_U8).astype(np.float32)
_LUT_GRAY = ((_LUT_R + _LUT_G) + _LUT_B).astype(np.float32)

@njit(nogil=True, fastmath=False)
def _ref_idx(i, n):
    if n <= 1:
        return 0
    while i < 0 or i >= n:
        if i < 0:
            i = -i - 1
        if i >= n:
            i = 2 * n - 1 - i
    return i

@njit(nogil=True, fastmath=False)
def _extract_u8_rows(src, dst, h, w, is_luma, ch, lut_u8, lut_r, lut_g, lut_b, lut_gray, y_start, y_stop):
    c0, width, is_1c = dst.shape[1], min(w, dst.shape[1]), src.shape[2] == 1
    for y in range(y_start, y_stop):
        s_row, d_row = src[y if y < h else h - 1], dst[y]
        if is_1c:
            lut = lut_gray if is_luma else lut_u8
            for x in range(width):
                d_row[x] = lut[s_row[x, 0]]
        elif is_luma:
            for x in range(width):
                d_row[x] = np.float32(lut_r[s_row[x, 2]] + lut_g[s_row[x, 1]]) + lut_b[s_row[x, 0]]
        else:
            for x in range(width):
                d_row[x] = lut_u8[s_row[x, ch]]
        for x in range(width, c0):
            d_row[x] = d_row[width - 1]

@njit(nogil=True, fastmath=False)
def _read_num_px(val, is_u16):
    raw = np.float32(val)
    return (np.float32(raw * _U16_SCALE) if is_u16 else raw) / _INV_255, (not is_u16) and (raw - raw != np.float32(0.0))

@njit(nogil=True, fastmath=False)
def _extract_num_rows(src, dst, h, w, is_u16, is_luma, ch):
    r0, c0 = dst.shape
    is_1c, nonfinite = src.shape[2] == 1, False
    for y in range(r0):
        sy = y if y < h else h - 1
        for x in range(c0):
            sx = x if x < w else w - 1
            if is_1c:
                v, b0 = _read_num_px(src[sy, sx, 0], is_u16)
                nonfinite = nonfinite or b0
                dst[y, x] = (np.float32(np.float32(_W_R * v) + np.float32(_W_G * v)) + np.float32(_W_B * v)) if is_luma else v
            elif is_luma:
                b, bb = _read_num_px(src[sy, sx, 0], is_u16)
                g, bg = _read_num_px(src[sy, sx, 1], is_u16)
                r, br = _read_num_px(src[sy, sx, 2], is_u16)
                nonfinite = nonfinite or bb or bg or br
                dst[y, x] = np.float32(np.float32(_W_R * r) + np.float32(_W_G * g)) + np.float32(_W_B * b)
            else:
                v, b0 = _read_num_px(src[sy, sx, ch], is_u16)
                nonfinite = nonfinite or b0
                dst[y, x] = v
    return nonfinite

@njit(nogil=True, fastmath=False)
def _dot5_vals(v0, v1, v2, v3, v4, w0, w1, w2, w3, w4):
    z = np.float32(0.0)
    return ((((z + v0 * w0) + v1 * w1) + v2 * w2) + v3 * w3) + v4 * w4

@njit(nogil=True, fastmath=False)
def _dot7_vals(v0, v1, v2, v3, v4, v5, v6, w0, w1, w2, w3, w4, w5, w6):
    z = np.float32(0.0)
    return ((((((z + v0 * w0) + v1 * w1) + v2 * w2) + v3 * w3) + v4 * w4) + v5 * w5) + v6 * w6

@njit(nogil=True, fastmath=False)
def _ref7_rows(src, y, r):
    if 3 <= y < r - 3:
        return src[y + 3], src[y + 2], src[y + 1], src[y], src[y - 1], src[y - 2], src[y - 3]
    return (src[_ref_idx(y + 3, r)], src[_ref_idx(y + 2, r)], src[_ref_idx(y + 1, r)], src[y],
            src[_ref_idx(y - 1, r)], src[_ref_idx(y - 2, r)], src[_ref_idx(y - 3, r)])

@njit(nogil=True, fastmath=False)
def _colfilter_v5_rows_span(src, dst, h5, r, y_start, y_stop, x_lo, x_hi, dst_y0):
    w0, w1, w2, w3, w4 = h5[0], h5[1], h5[2], h5[3], h5[4]
    for y in range(y_start, y_stop):
        ip2, ip1, im1, im2 = (y + 2, y + 1, y - 1, y - 2) if 2 <= y < r - 2 else (
            _ref_idx(y + 2, r), _ref_idx(y + 1, r), _ref_idx(y - 1, r), _ref_idx(y - 2, r))
        rp2, rp1, r0, rm1, rm2, out = src[ip2], src[ip1], src[y], src[im1], src[im2], dst[y - dst_y0]
        for x in range(x_lo, x_hi):
            out[x] = _dot5_vals(rp2[x], rp1[x], r0[x], rm1[x], rm2[x], w0, w1, w2, w3, w4)

@njit(nogil=True, fastmath=False)
def _colfilter_v5_v7_strip(src, lo_dst, hi_dst, h5, h7, r, c, y_start, y_stop):
    a0, a1, a2, a3, a4 = h5[0], h5[1], h5[2], h5[3], h5[4]
    w0, w1, w2, w3, w4, w5, w6 = h7[0], h7[1], h7[2], h7[3], h7[4], h7[5], h7[6]
    for y in range(y_start, y_stop):
        rp3, rp2, rp1, r0, rm1, rm2, rm3 = _ref7_rows(src, y, r)
        lo_row, hi_row = lo_dst[y - y_start], hi_dst[y - y_start]
        for x in range(c):
            s6, s5, s4, s3, s2, s1, s0 = rp3[x], rp2[x], rp1[x], r0[x], rm1[x], rm2[x], rm3[x]
            lo_row[x] = _dot5_vals(s5, s4, s3, s2, s1, a0, a1, a2, a3, a4)
            hi_row[x] = _dot7_vals(s6, s5, s4, s3, s2, s1, s0, w0, w1, w2, w3, w4, w5, w6)

@njit(nogil=True, fastmath=False)
def _colfilter_v7_rows_span(src, dst, h7, r, y_start, y_stop, x_lo, x_hi):
    w0, w1, w2, w3, w4, w5, w6 = h7[0], h7[1], h7[2], h7[3], h7[4], h7[5], h7[6]
    for y in range(y_start, y_stop):
        rp3, rp2, rp1, r0, rm1, rm2, rm3 = _ref7_rows(src, y, r)
        out = dst[y - y_start]
        for x in range(x_lo, x_hi):
            out[x] = _dot7_vals(rp3[x], rp2[x], rp1[x], r0[x], rm1[x], rm2[x], rm3[x], w0, w1, w2, w3, w4, w5, w6)

@njit(nogil=True, fastmath=False)
def _conv5_x(row, x, c, h5):
    if 2 <= x < c - 2:
        return _dot5_vals(row[x + 2], row[x + 1], row[x], row[x - 1], row[x - 2], h5[0], h5[1], h5[2], h5[3], h5[4])
    return _dot5_vals(row[_ref_idx(x + 2, c)], row[_ref_idx(x + 1, c)], row[x],
                      row[_ref_idx(x - 1, c)], row[_ref_idx(x - 2, c)], h5[0], h5[1], h5[2], h5[3], h5[4])

@njit(nogil=True, fastmath=False)
def _conv7_x(row, x, c, h7):
    if 3 <= x < c - 3:
        return _dot7_vals(row[x + 3], row[x + 2], row[x + 1], row[x], row[x - 1], row[x - 2], row[x - 3],
                          h7[0], h7[1], h7[2], h7[3], h7[4], h7[5], h7[6])
    return _dot7_vals(row[_ref_idx(x + 3, c)], row[_ref_idx(x + 2, c)], row[_ref_idx(x + 1, c)], row[x],
                      row[_ref_idx(x - 1, c)], row[_ref_idx(x - 2, c)], row[_ref_idx(x - 3, c)],
                      h7[0], h7[1], h7[2], h7[3], h7[4], h7[5], h7[6])

@njit(nogil=True, fastmath=False)
def _colfilter_h5_rows(src, dst, h5, c, src_y0, dst_y0, n_rows):
    for ry in range(n_rows):
        row, out = src[src_y0 + ry], dst[dst_y0 + ry]
        for x in range(c):
            out[x] = _conv5_x(row, x, c, h5)

@njit(nogil=True, fastmath=False)
def _store_q2c(dst_hp, y, qx, a, b, cc, d, c0, c1):
    s = _SQRT_HALF_32
    a_s, b_s, c_s, d_s = np.float32(a * s), np.float32(b * s), np.float32(cc * s), np.float32(d * s)
    dst_hp[y, qx, c0] = np.complex64(np.float32(a_s - d_s) + 1j * np.float32(b_s + c_s))
    dst_hp[y, qx, c1] = np.complex64(np.float32(a_s + d_s) + 1j * np.float32(b_s - c_s))

@njit(nogil=True, fastmath=False)
def _store_q2c_pair0(hi_top, hi_bot, lo_top, lo_bot, out_hp, out_y, out_x, cx, c, h0, h1):
    _store_q2c(out_hp, out_y, out_x, _conv5_x(hi_top, cx, c, h0), _conv5_x(hi_top, cx + 1, c, h0),
               _conv5_x(hi_bot, cx, c, h0), _conv5_x(hi_bot, cx + 1, c, h0), 0, 5)
    _store_q2c(out_hp, out_y, out_x, _conv7_x(lo_top, cx, c, h1), _conv7_x(lo_top, cx + 1, c, h1),
               _conv7_x(lo_bot, cx, c, h1), _conv7_x(lo_bot, cx + 1, c, h1), 2, 3)
    _store_q2c(out_hp, out_y, out_x, _conv7_x(hi_top, cx, c, h1), _conv7_x(hi_top, cx + 1, c, h1),
               _conv7_x(hi_bot, cx, c, h1), _conv7_x(hi_bot, cx + 1, c, h1), 1, 4)

@njit(nogil=True, fastmath=False)
def _colfilter_h_q2c_strip_local(lo_strip, hi_strip, hp_strip, h0, h1, n_pairs, c):
    hp_w = c >> 1
    for yp in range(n_pairs):
        lo_top, lo_bot, hi_top, hi_bot = lo_strip[2 * yp], lo_strip[2 * yp + 1], hi_strip[2 * yp], hi_strip[2 * yp + 1]
        for qx in range(hp_w):
            _store_q2c_pair0(hi_top, hi_bot, lo_top, lo_bot, hp_strip, yp, qx, 2 * qx, c, h0, h1)

@njit(nogil=True, fastmath=False)
def _find_active_span(dec_row, hp_w, frame_idx):
    first_qx = last_qx = -1
    for qx in range(hp_w):
        if dec_row[qx] == frame_idx:
            if first_qx < 0:
                first_qx = qx
            last_qx = qx
    return first_qx, last_qx

@njit(nogil=True, fastmath=False)
def _level0_select_sparse_rows(src_x, lo_full, has_lo_full, decisions, frame_idx, out_hp, is_packed,
                               h0, h1, r, c, lo_2row, hi_2row, qy_start, qy_stop):
    hp_w, pos = decisions.shape[1], 0
    for qy in range(qy_start, qy_stop):
        dec_row = decisions[qy]
        first_qx, last_qx = _find_active_span(dec_row, hp_w, frame_idx)
        if first_qx < 0:
            continue
        if c < 8:
            x_lo, x_hi = 0, c
        else:
            x_lo = 0 if first_qx < 2 else max(0, 2 * first_qx - 3)
            x_hi = c if last_qx >= hp_w - 2 else min(c, 2 * last_qx + 5)
            if first_qx < 2 and x_hi < 4:
                x_hi = 4
            if last_qx >= hp_w - 2 and x_lo > c - 4:
                x_lo = c - 4
        y0 = 2 * qy
        _colfilter_v7_rows_span(src_x, hi_2row, h1, r, y0, y0 + 2, x_lo, x_hi)
        hi_top, hi_bot = hi_2row[0], hi_2row[1]
        if has_lo_full:
            lo_top, lo_bot = lo_full[y0], lo_full[y0 + 1]
        else:
            _colfilter_v5_rows_span(src_x, lo_2row, h0, r, y0, y0 + 2, x_lo, x_hi, y0)
            lo_top, lo_bot = lo_2row[0], lo_2row[1]
        for qx in range(first_qx, last_qx + 1):
            if dec_row[qx] == frame_idx:
                _store_q2c_pair0(hi_top, hi_bot, lo_top, lo_bot, out_hp, pos if is_packed else qy,
                                 0 if is_packed else qx, 2 * qx, c, h0, h1)
                if is_packed:
                    pos += 1

@njit(nogil=True, fastmath=False)
def _dot5_idx(row, i0, i1, i2, i3, i4, w0, w1, w2, w3, w4):
    return _dot5_vals(row[i0], row[i1], row[i2], row[i3], row[i4], w0, w1, w2, w3, w4)

@njit(nogil=True, fastmath=False)
def _dot10_row(row, xe_c, p, h, odd_off):
    e = _dot5_idx(row, xe_c[p + 10 + odd_off], xe_c[p + 6 + odd_off], xe_c[p + 2 + odd_off],
                  xe_c[p - 2 + odd_off], xe_c[p - 6 + odd_off], h[0], h[2], h[4], h[6], h[8])
    o = _dot5_idx(row, xe_c[p + 8 + odd_off], xe_c[p + 4 + odd_off], xe_c[p + odd_off],
                  xe_c[p - 4 + odd_off], xe_c[p - 8 + odd_off], h[1], h[3], h[5], h[7], h[9])
    return e + o

@njit(nogil=True, fastmath=False)
def _coldfilt_v_rows_span(src, dst, ha, hb, pos_sign, xe_r, j_start, j_stop, x_lo, x_hi):
    ha0, ha2, ha4, ha6, ha8, ha1, ha3, ha5, ha7, ha9 = ha[0], ha[2], ha[4], ha[6], ha[8], ha[1], ha[3], ha[5], ha[7], ha[9]
    hb0, hb2, hb4, hb6, hb8, hb1, hb3, hb5, hb7, hb9 = hb[0], hb[2], hb[4], hb[6], hb[8], hb[1], hb[3], hb[5], hb[7], hb[9]
    off1, off2 = (0, 1) if pos_sign else (1, 0)
    for j in range(j_start, j_stop):
        p = 10 + 4 * j
        se0, se1, se2, se3, se4 = src[xe_r[p + 10]], src[xe_r[p + 8]], src[xe_r[p + 6]], src[xe_r[p + 4]], src[xe_r[p + 2]]
        se5, se6, se7, se8, se9 = src[xe_r[p]], src[xe_r[p - 2]], src[xe_r[p - 4]], src[xe_r[p - 6]], src[xe_r[p - 8]]
        so0, so1, so2, so3, so4 = src[xe_r[p + 11]], src[xe_r[p + 9]], src[xe_r[p + 7]], src[xe_r[p + 5]], src[xe_r[p + 3]]
        so5, so6, so7, so8, so9 = src[xe_r[p + 1]], src[xe_r[p - 1]], src[xe_r[p - 3]], src[xe_r[p - 5]], src[xe_r[p - 7]]
        out1, out2 = dst[2 * (j - j_start) + off1], dst[2 * (j - j_start) + off2]
        for x in range(x_lo, x_hi):
            out1[x] = (_dot5_vals(se0[x], se2[x], se4[x], se6[x], se8[x], ha0, ha2, ha4, ha6, ha8)
                       + _dot5_vals(se1[x], se3[x], se5[x], se7[x], se9[x], ha1, ha3, ha5, ha7, ha9))
            out2[x] = (_dot5_vals(so0[x], so2[x], so4[x], so6[x], so8[x], hb0, hb2, hb4, hb6, hb8)
                       + _dot5_vals(so1[x], so3[x], so5[x], so7[x], so9[x], hb1, hb3, hb5, hb7, hb9))

@njit(nogil=True, fastmath=False)
def _coldfilt_v_rows(src, dst, ha, hb, pos_sign, xe_r, j_start, j_stop, c):
    _coldfilt_v_rows_span(src, dst, ha, hb, pos_sign, xe_r, j_start, j_stop, 0, c)

@njit(nogil=True, fastmath=False)
def _coldfilt_h_eval(row, ha, hb, pos_sign, xe_c, j):
    p = 10 + 4 * j
    v1, v2 = _dot10_row(row, xe_c, p, ha, 0), _dot10_row(row, xe_c, p, hb, 1)
    return (v1, v2) if pos_sign else (v2, v1)

@njit(nogil=True, fastmath=False)
def _coldfilt_h_rows(src, dst, ha, hb, pos_sign, xe_c, y_start, y_stop, groups_c):
    off1, off2 = (0, 1) if pos_sign else (1, 0)
    for y in range(y_start, y_stop):
        row, out = src[y], dst[y]
        for j in range(groups_c):
            p = 10 + 4 * j
            out[2 * j + off1], out[2 * j + off2] = _dot10_row(row, xe_c, p, ha, 0), _dot10_row(row, xe_c, p, hb, 1)

@njit(nogil=True, fastmath=False)
def _store_q2c_lvk(out_hp, out_y, out_x, hi_top, hi_bot, lo_top, lo_bot, fa0b, fa0a, fa1b, fa1a, xe_c, qx):
    for p_top, p_bot, f0, f1, pos_s, c0, c1 in (
        (hi_top, hi_bot, fa0b, fa0a, True, 0, 5), (lo_top, lo_bot, fa1b, fa1a, False, 2, 3), (hi_top, hi_bot, fa1b, fa1a, False, 1, 4),
    ):
        a, b = _coldfilt_h_eval(p_top, f0, f1, pos_s, xe_c, qx)
        cc, d = _coldfilt_h_eval(p_bot, f0, f1, pos_s, xe_c, qx)
        _store_q2c(out_hp, out_y, out_x, a, b, cc, d, c0, c1)

@njit(nogil=True, fastmath=False)
def _coldfilt_h_q2c_strip(lo, hi_strip, hp_strip, fa0b, fa0a, fa1b, fa1a, xe_c, y_pair_start, n_pairs, hp_w):
    for yp in range(n_pairs):
        lo_top, lo_bot = lo[2 * (y_pair_start + yp)], lo[2 * (y_pair_start + yp) + 1]
        hi_top, hi_bot = hi_strip[2 * yp], hi_strip[2 * yp + 1]
        for qx in range(hp_w):
            _store_q2c_lvk(hp_strip, yp, qx, hi_top, hi_bot, lo_top, lo_bot, fa0b, fa0a, fa1b, fa1a, xe_c, qx)

@njit(nogil=True, fastmath=False)
def _levelk_select_sparse_rows(lolo, lo_full, has_lo_full, decisions, frame_idx, out_hp, is_packed,
                               fa0b, fa0a, fa1b, fa1a, xe_r, xe_c, c_raw, lo_2row, hi_2row, qy_start, qy_stop):
    hp_w, pos = decisions.shape[1], 0
    for qy in range(qy_start, qy_stop):
        dec_row = decisions[qy]
        first_qx, last_qx = _find_active_span(dec_row, hp_w, frame_idx)
        if first_qx < 0:
            continue
        if first_qx >= 3 and last_qx < hp_w - 3:
            p_lo, p_hi, x_lo, x_hi = 10 + 4 * first_qx, 10 + 4 * last_qx, c_raw, 0
            for off in range(-8, 12):
                v, v2 = xe_c[p_lo + off], xe_c[p_hi + off]
                x_lo, x_hi = min(x_lo, min(v, v2)), max(x_hi, max(v, v2) + 1)
        else:
            x_lo, x_hi = 0, c_raw
        _coldfilt_v_rows_span(lolo, hi_2row, fa1b, fa1a, False, xe_r, qy, qy + 1, x_lo, x_hi)
        hi_top, hi_bot = hi_2row[0], hi_2row[1]
        if has_lo_full:
            lo_top, lo_bot = lo_full[2 * qy], lo_full[2 * qy + 1]
        else:
            _coldfilt_v_rows_span(lolo, lo_2row, fa0b, fa0a, True, xe_r, qy, qy + 1, x_lo, x_hi)
            lo_top, lo_bot = lo_2row[0], lo_2row[1]
        for qx in range(first_qx, last_qx + 1):
            if dec_row[qx] == frame_idx:
                _store_q2c_lvk(out_hp, pos if is_packed else qy, 0 if is_packed else qx,
                               hi_top, hi_bot, lo_top, lo_bot, fa0b, fa0a, fa1b, fa1a, xe_c, qx)
                if is_packed:
                    pos += 1

@njit(nogil=True, fastmath=False)
def _sum6_strip(abs_strip, mag, y_start):
    n_rows, w, _ = abs_strip.shape
    for ry in range(n_rows):
        m_row, a_row = mag[y_start + ry], abs_strip[ry]
        for x in range(w):
            acc = np.float32(a_row[x, 0] + a_row[x, 1])
            acc = np.float32(acc + a_row[x, 2])
            acc = np.float32(acc + a_row[x, 3])
            acc = np.float32(acc + a_row[x, 4])
            m_row[x] = np.float32(acc + a_row[x, 5])

def _write_activity_strip(hp_strip, scratch, mag, y_start):
    absolute = scratch[:hp_strip.size].reshape(hp_strip.shape)
    np.abs(hp_strip, out=absolute)
    _sum6_strip(absolute, mag, y_start)

@njit(nogil=True, fastmath=False)
def _max3x3_update_rows(mag, best_act, best_idx, frame_idx, is_first, y_start, y_stop):
    h, w = mag.shape
    for y in range(y_start, y_stop):
        rm, r_cur, rp = mag[0 if y == 0 else y - 1], mag[y], mag[h - 1 if y == h - 1 else y + 1]
        b_row, i_row = best_act[y], best_idx[y]
        for x in range(w):
            xm, xp = (0 if x == 0 else x - 1), (w - 1 if x == w - 1 else x + 1)
            m = max(max(rm[xm], max(rm[x], rm[xp])),
                    max(max(r_cur[xm], max(r_cur[x], r_cur[xp])), max(rp[xm], max(rp[x], rp[xp]))))
            if is_first:
                b_row[x], i_row[x] = m, 0
            elif m > b_row[x]:
                b_row[x], i_row[x] = m, frame_idx

@njit(nogil=True, fastmath=False)
def _max3x3_update(mag, best_act, best_idx, frame_idx, is_first):
    _max3x3_update_rows(mag, best_act, best_idx, frame_idx, is_first, 0, mag.shape[0])

@njit(nogil=True, fastmath=False)
def _scan_count_decisions(decisions, counts_row):
    h, w = decisions.shape
    n = counts_row.shape[0]
    for y in range(h):
        row = decisions[y]
        for x in range(w):
            idx = row[x]
            if 0 <= idx < n:
                counts_row[idx] += 1

@njit(nogil=True, fastmath=False)
def _scatter_hp(decisions, frame_idx, packed, fused_hp):
    hp_h, hp_w = decisions.shape
    pos = 0
    for qy in range(hp_h):
        row = decisions[qy]
        for qx in range(hp_w):
            if row[qx] == frame_idx:
                for o in range(6):
                    fused_hp[qy, qx, o] = packed[pos, 0, o]
                pos += 1

@njit(nogil=True, fastmath=False)
def _acc_weighted_lp(lp, weight, src):
    h, w = lp.shape
    for y in range(h):
        l_row, w_row, s_row = lp[y], weight[y], src[y]
        for x in range(w):
            l_row[x] = l_row[x] + w_row[x] * s_row[x]

@njit(nogil=True, fastmath=False)
def _c2q_pair_rows(hp, quad, c0, c1, scale, y_start, y_stop):
    w2 = hp.shape[1]
    for y in range(y_start, y_stop):
        q0, q1, hp_row = quad[2 * y], quad[2 * y + 1], hp[y]
        for x in range(w2):
            z0, z1 = hp_row[x, c0], hp_row[x, c1]
            w0r, w0i, w1r, w1i = z0.real * scale, z0.imag * scale, z1.real * scale, z1.imag * scale
            qx0 = 2 * x
            q0[qx0], q0[qx0 + 1] = np.float32(w0r + w1r), np.float32(w0i + w1i)
            q1[qx0], q1[qx0 + 1] = np.float32(w0i - w1i), np.float32(-(w0r - w1r))

@njit(nogil=True, fastmath=False)
def _any_nonzero_2d(arr, r, c):
    z = np.float32(0.0)
    for y in range(r):
        row = arr[y]
        for x in range(c):
            if row[x] != z:
                return True
    return False

@njit(nogil=True, fastmath=False)
def _colifilt_taps(xe, j):
    return (xe[2 * j + 9], xe[2 * j + 7], xe[2 * j + 5], xe[2 * j + 3], xe[2 * j + 1],
            xe[2 * j + 10], xe[2 * j + 8], xe[2 * j + 6], xe[2 * j + 4], xe[2 * j + 2])

@njit(nogil=True, fastmath=False)
def _colifilt_tap4_1d(row, a0, a1, a2, a3, a4, b0, b1, b2, b3, b4, fb, fa):
    return (_dot5_idx(row, a0, a1, a2, a3, a4, fb[0], fb[2], fb[4], fb[6], fb[8]),
            _dot5_idx(row, b0, b1, b2, b3, b4, fa[0], fa[2], fa[4], fa[6], fa[8]),
            _dot5_idx(row, a0, a1, a2, a3, a4, fb[1], fb[3], fb[5], fb[7], fb[9]),
            _dot5_idx(row, b0, b1, b2, b3, b4, fa[1], fa[3], fa[5], fa[7], fa[9]))

@njit(nogil=True, fastmath=False)
def _colifilt_tap4_v(src, a0, a1, a2, a3, a4, b0, b1, b2, b3, b4, x, fb, fa):
    s0, s1, s2, s3, s4 = src[a0, x], src[a1, x], src[a2, x], src[a3, x], src[a4, x]
    t0, t1, t2, t3, t4 = src[b0, x], src[b1, x], src[b2, x], src[b3, x], src[b4, x]
    return (_dot5_vals(s0, s1, s2, s3, s4, fb[0], fb[2], fb[4], fb[6], fb[8]),
            _dot5_vals(t0, t1, t2, t3, t4, fa[0], fa[2], fa[4], fa[6], fa[8]),
            _dot5_vals(s0, s1, s2, s3, s4, fb[1], fb[3], fb[5], fb[7], fb[9]),
            _dot5_vals(t0, t1, t2, t3, t4, fa[1], fa[3], fa[5], fa[7], fa[9]))

@njit(nogil=True, fastmath=False)
def _colifilt_v_add(src0, src1, dst, f0b, f0a, f1b, f1a, xe_r, r, c):
    z0, z1 = not _any_nonzero_2d(src0, r, c), not _any_nonzero_2d(src1, r, c)
    if z0 and z1:
        dst[:2 * r, :c] = np.float32(0.0)
        return
    groups, zero32 = r >> 1, np.float32(0.0)
    for j in range(groups):
        a0, a1, a2, a3, a4, b0, b1, b2, b3, b4 = _colifilt_taps(xe_r, j)
        y0 = 4 * j
        for x in range(c):
            vy0, vy1, vy2, vy3 = (zero32, zero32, zero32, zero32) if z0 else _colifilt_tap4_v(src0, a0, a1, a2, a3, a4, b0, b1, b2, b3, b4, x, f0b, f0a)
            hy0, hy1, hy2, hy3 = (zero32, zero32, zero32, zero32) if z1 else _colifilt_tap4_v(src1, b0, b1, b2, b3, b4, a0, a1, a2, a3, a4, x, f1b, f1a)
            dst[y0, x], dst[y0 + 1, x], dst[y0 + 2, x], dst[y0 + 3, x] = vy0 + hy0, vy1 + hy1, vy2 + hy2, vy3 + hy3

@njit(nogil=True, fastmath=False)
def _colifilt_h_add_trim(src0, src1, dst, f0b, f0a, f1b, f1a, xe_c, r, c, off_y, off_x, exp_r, exp_c):
    z0, z1 = not _any_nonzero_2d(src0, r, c), not _any_nonzero_2d(src1, r, c)
    if z0 and z1:
        dst[:exp_r, :exp_c] = np.float32(0.0)
        return
    groups, zero32 = c >> 1, np.float32(0.0)
    for y in range(off_y, off_y + exp_r):
        r0, r1, out = src0[y], src1[y], dst[y - off_y]
        for j in range(groups):
            a0, a1, a2, a3, a4, b0, b1, b2, b3, b4 = _colifilt_taps(xe_c, j)
            vx0, vx1, vx2, vx3 = (zero32, zero32, zero32, zero32) if z0 else _colifilt_tap4_1d(r0, a0, a1, a2, a3, a4, b0, b1, b2, b3, b4, f0b, f0a)
            hx0, hx1, hx2, hx3 = (zero32, zero32, zero32, zero32) if z1 else _colifilt_tap4_1d(r1, b0, b1, b2, b3, b4, a0, a1, a2, a3, a4, f1b, f1a)
            x0 = 4 * j
            for k in range(4):
                xk = x0 + k
                if off_x <= xk < off_x + exp_c:
                    out[xk - off_x] = (vx0 + hx0) if k == 0 else ((vx1 + hx1) if k == 1 else ((vx2 + hx2) if k == 2 else (vx3 + hx3)))

@njit(nogil=True, fastmath=False)
def _colfilter_v_add0_rows(src7, src5, dst, g0, g1, r, c, y_start, y_stop):
    k0, k1, k2, k3, k4, k5, k6 = g0[0], g0[1], g0[2], g0[3], g0[4], g0[5], g0[6]
    m0, m1, m2, m3, m4 = g1[0], g1[1], g1[2], g1[3], g1[4]
    for y in range(y_start, y_stop):
        s7p3, s7p2, s7p1, s70, s7m1, s7m2, s7m3 = _ref7_rows(src7, y, r)
        s5p2, s5p1, s50, s5m1, s5m2 = (
            (src5[y + 2], src5[y + 1], src5[y], src5[y - 1], src5[y - 2]) if (r >= 6 and 3 <= y < r - 3)
            else (src5[_ref_idx(y + 2, r)], src5[_ref_idx(y + 1, r)], src5[y], src5[_ref_idx(y - 1, r)], src5[_ref_idx(y - 2, r)])
        )
        out = dst[y]
        for x in range(c):
            out[x] = (_dot7_vals(s7p3[x], s7p2[x], s7p1[x], s70[x], s7m1[x], s7m2[x], s7m3[x], k0, k1, k2, k3, k4, k5, k6)
                      + _dot5_vals(s5p2[x], s5p1[x], s50[x], s5m1[x], s5m2[x], m0, m1, m2, m3, m4))

@njit(nogil=True, fastmath=False)
def _colfilter_h_add0_rows(src7, src5, dst, g0, g1, c, y_start, y_stop):
    for y in range(y_start, y_stop):
        r7, r5, out = src7[y], src5[y], dst[y]
        for x in range(c):
            out[x] = _conv7_x(r7, x, c, g0) + _conv5_x(r5, x, c, g1)

def _prefer_native(name: str, fallback):
    """Return the C++17 kernel for ``name`` when the complete native set loaded."""
    return fallback if _NATIVE_KERNELS is None else _NATIVE_KERNELS[name]


_extract_u8_rows = _prefer_native("of_dtcwt_extract_u8_rows", _extract_u8_rows)
_extract_num_rows = _prefer_native("of_dtcwt_extract_num_rows", _extract_num_rows)
_colfilter_v5_rows_span = _prefer_native("of_dtcwt_colfilter_v5_rows_span", _colfilter_v5_rows_span)
_colfilter_v7_rows_span = _prefer_native("of_dtcwt_colfilter_v7_rows_span", _colfilter_v7_rows_span)
_colfilter_v5_v7_strip = _prefer_native("of_dtcwt_colfilter_v5_v7_strip", _colfilter_v5_v7_strip)
_colfilter_h5_rows = _prefer_native("of_dtcwt_colfilter_h5_rows", _colfilter_h5_rows)
_colfilter_h_q2c_strip_local = _prefer_native("of_dtcwt_colfilter_h_q2c_strip_local",
                                              _colfilter_h_q2c_strip_local)
_coldfilt_v_rows_span = _prefer_native("of_dtcwt_coldfilt_v_rows_span", _coldfilt_v_rows_span)
_coldfilt_v_rows = _prefer_native("of_dtcwt_coldfilt_v_rows", _coldfilt_v_rows)
_coldfilt_h_rows = _prefer_native("of_dtcwt_coldfilt_h_rows", _coldfilt_h_rows)
_coldfilt_h_q2c_strip = _prefer_native("of_dtcwt_coldfilt_h_q2c_strip", _coldfilt_h_q2c_strip)
_sum6_strip = _prefer_native("of_dtcwt_sum6_strip", _sum6_strip)
_level0_select_sparse_rows = _prefer_native("of_dtcwt_level0_select_sparse_rows",
                                            _level0_select_sparse_rows)
_levelk_select_sparse_rows = _prefer_native("of_dtcwt_levelk_select_sparse_rows",
                                            _levelk_select_sparse_rows)
_max3x3_update_rows = _prefer_native("of_dtcwt_max3x3_update_rows", _max3x3_update_rows)
_max3x3_update = _prefer_native("of_dtcwt_max3x3_update", _max3x3_update)
_scan_count_decisions = _prefer_native("of_dtcwt_scan_count_decisions", _scan_count_decisions)
_scatter_hp = _prefer_native("of_dtcwt_scatter_hp", _scatter_hp)
_acc_weighted_lp = _prefer_native("of_dtcwt_acc_weighted_lp", _acc_weighted_lp)
_c2q_pair_rows = _prefer_native("of_dtcwt_c2q_pair_rows", _c2q_pair_rows)
_colifilt_v_add = _prefer_native("of_dtcwt_colifilt_v_add", _colifilt_v_add)
_colifilt_h_add_trim = _prefer_native("of_dtcwt_colifilt_h_add_trim", _colifilt_h_add_trim)
_colfilter_v_add0_rows = _prefer_native("of_dtcwt_colfilter_v_add0_rows", _colfilter_v_add0_rows)
_colfilter_h_add0_rows = _prefer_native("of_dtcwt_colfilter_h_add0_rows", _colfilter_h_add0_rows)


def _dispatch(pool, n_workers: int, total: int, min_parallel: int, fn):
    if total <= 0:
        return
    if pool is None or n_workers <= 1 or total < min_parallel or total < 2:
        fn(0, 0, total)
        return
    chunk = (total + min(n_workers, total) - 1) // min(n_workers, total)
    for f in [pool.submit(fn, b, s, min(total, s + chunk)) for b, s in enumerate(range(0, total, chunk))]:
        f.result()

class _LevelPlan:
    __slots__ = ("in_r", "in_c", "pad4", "pad_r", "pad_c", "lolo_r", "lolo_c",
                 "hp_h", "hp_w", "xe_r_fwd", "xe_c_fwd", "xe_r_inv", "xe_c_inv")

    def __init__(self, in_r, in_c, pad4, pad_r, pad_c, lolo_r, lolo_c, xe_r_fwd, xe_c_fwd, xe_r_inv, xe_c_inv):
        self.in_r, self.in_c, self.pad4, self.pad_r, self.pad_c = in_r, in_c, pad4, pad_r, pad_c
        self.lolo_r, self.lolo_c, self.hp_h, self.hp_w = lolo_r, lolo_c, lolo_r >> 1, lolo_c >> 1
        self.xe_r_fwd, self.xe_c_fwd, self.xe_r_inv, self.xe_c_inv = xe_r_fwd, xe_c_fwd, xe_r_inv, xe_c_inv

class _NativeWorkspace:
    def __init__(self, engine, orig_h: int, orig_w: int, nlevels: int, strip_pairs: int = 32, for_pass2: bool = False):
        self.plans = engine.build_level_plans(orig_h, orig_w, nlevels)
        sp0 = self.plans[0]
        r0, c0 = sp0.in_r, sp0.in_c
        self.buf_a, self.buf_b = np.empty((r0, c0), dtype=np.float32), np.empty((r0, c0), dtype=np.float32)
        if for_pass2:
            self.strip_pairs = 0
            self.lo_strip = self.hi_strip = self.hp_strip = self.abs_strip = None
            self.lo_2row, self.hi_2row = np.empty((2, c0), dtype=np.float32), np.empty((2, c0), dtype=np.float32)
        else:
            self.strip_pairs = max(1, min(strip_pairs, max(1, sp0.hp_h)))
            self.lo_strip, self.hi_strip = np.empty((2 * self.strip_pairs, c0), dtype=np.float32), np.empty((2 * self.strip_pairs, c0), dtype=np.float32)
            self.hp_strip = np.empty((self.strip_pairs, sp0.hp_w, 6), dtype=np.complex64)
            self.abs_strip = _magnitude_scratch(self.hp_strip.size, np.float32)
            self.lo_2row = self.hi_2row = None

    def ensure_pass2(self):
        if self.lo_2row is None:
            c0 = self.plans[0].in_c
            self.lo_2row, self.hi_2row = np.empty((2, c0), dtype=np.float32), np.empty((2, c0), dtype=np.float32)

class _NativeDtcwtEngine:
    max3x3_update, scan_count_decisions = staticmethod(_max3x3_update), staticmethod(_scan_count_decisions)
    scatter_hp, acc_weighted_lp = staticmethod(_scatter_hp), staticmethod(_acc_weighted_lp)

    def __init__(self, h0o, g0o, h1o, g1o, h0a, h0b, g0a, g0b, h1a, h1b, g1a, g1b):
        self.h0o, self.g0o, self.h1o, self.g1o = h0o, g0o, h1o, g1o
        self.h0a, self.h0b, self.g0a, self.g0b, self.h1a, self.h1b, self.g1a, self.g1b = h0a, h0b, g0a, g0b, h1a, h1b, g1a, g1b
        scale = np.sqrt(0.5)
        self._inverse_scale = np.result_type(np.empty(0, dtype=np.complex64), scale).type(scale).real
        self._warmup_lock, self._warmed_keys = Lock(), set()

    def build_level_plans(self, orig_h: int, orig_w: int, nlevels: int):
        r0, c0 = orig_h + (orig_h & 1), orig_w + (orig_w & 1)
        plans, prev_r, prev_c = [_LevelPlan(r0, c0, False, r0, c0, r0, c0, None, None, None, None)], r0, c0
        for _ in range(1, nlevels):
            pad_r, pad_c = prev_r + (2 if prev_r % 4 != 0 else 0), prev_c + (2 if prev_c % 4 != 0 else 0)
            lolo_r, lolo_c = pad_r >> 1, pad_c >> 1
            plans.append(_LevelPlan(
                prev_r, prev_c, True, pad_r, pad_c, lolo_r, lolo_c,
                make_reflect_table(prev_r, 10, pad4=True), make_reflect_table(prev_c, 10, pad4=True),
                make_reflect_table(lolo_r, 5, pad4=False), make_reflect_table(lolo_c, 5, pad4=False),
            ))
            prev_r, prev_c = lolo_r, lolo_c
        return plans

    def _extract_plane(self, image: np.ndarray, dst: np.ndarray, is_luma: bool, channel: int, pool=None, row_workers: int = 1) -> bool:
        h, w = image.shape[:2]
        if image.ndim == 2:
            src, src_ch = image[:, :, None], 0
        elif image.ndim == 3 and image.shape[2] == 1:
            src, src_ch = image, 0
        elif image.ndim == 3 and image.shape[2] in (3, 4):
            src, src_ch = image, 2 - channel
        else:
            raise ValueError(f"Unsupported image shape: {image.shape}")
        if src.dtype == np.uint8:
            _dispatch(pool, row_workers, dst.shape[0], 64, lambda _b, y0, y1: _extract_u8_rows(
                src, dst, h, w, is_luma, src_ch, _LUT_U8, _LUT_R, _LUT_G, _LUT_B, _LUT_GRAY, y0, y1))
            return False
        if src.dtype == np.uint16:
            return bool(_extract_num_rows(src, dst, h, w, True, is_luma, src_ch))
        return bool(_extract_num_rows(np.asarray(src, dtype=np.float32), dst, h, w, False, is_luma, src_ch))

    def extract_luma(self, image: np.ndarray, dst: np.ndarray) -> bool:
        return self._extract_plane(image, dst, True, 0)

    def extract_channel(self, image: np.ndarray, channel: int, dst: np.ndarray) -> bool:
        return self._extract_plane(image, dst, False, channel)

    def extract_luma_parallel(self, image: np.ndarray, dst: np.ndarray, pool, row_workers: int) -> bool:
        return self._extract_plane(image, dst, True, 0, pool, row_workers)

    def extract_channel_parallel(self, image: np.ndarray, channel: int, dst: np.ndarray, pool, row_workers: int) -> bool:
        return self._extract_plane(image, dst, False, channel, pool, row_workers)

    def forward_activity_into(self, ws: _NativeWorkspace, nlevels: int):
        return self.forward_activity_parallel(ws, nlevels, None, 1, None)

    def _descend_lo(self, lolo, buf, sp, pool, row_workers):
        lo = buf[:sp.lolo_r, :sp.in_c]
        _dispatch(pool, row_workers, sp.lolo_r >> 1, 64, lambda _b, j0, j1: _coldfilt_v_rows(
            lolo, lo[2 * j0:2 * j1], self.h0b, self.h0a, True, sp.xe_r_fwd, j0, j1, sp.in_c))
        return lo

    def _descend_lolo(self, lo, buf, sp, pool, row_workers):
        next_lolo = buf[:sp.lolo_r, :sp.lolo_c]
        _dispatch(pool, row_workers, sp.lolo_r, 64, lambda _b, y0, y1: _coldfilt_h_rows(
            lo, next_lolo, self.h0b, self.h0a, True, sp.xe_c_fwd, y0, y1, sp.lolo_c >> 1))
        return next_lolo

    def forward_activity_parallel(self, ws: _NativeWorkspace, nlevels: int, pool, row_workers: int, p1_scratches):
        scratches = p1_scratches if (pool is not None and row_workers > 1 and p1_scratches) else [(ws.lo_strip, ws.hi_strip, ws.hp_strip, ws.abs_strip)]
        use_pool = pool if len(scratches) == row_workers and row_workers > 1 and p1_scratches else None
        plans, sp0 = ws.plans, ws.plans[0]
        r, c, hp0_h, hp0_w, strip_pairs = sp0.in_r, sp0.in_c, sp0.hp_h, sp0.hp_w, scratches[0][2].shape[0]
        mag0, src0, lolo_out = np.empty((hp0_h, hp0_w), dtype=np.float32), ws.buf_a[:r, :c], (ws.buf_b[:r, :c] if nlevels > 1 else None)

        def _lv0_band(b, yp_start, yp_stop):
            lo_buf, hi_buf, hp_buf, abs_buf = scratches[b]
            for yp in range(yp_start, yp_stop, strip_pairs):
                n_pairs = min(strip_pairs, yp_stop - yp)
                lo_s, hi_s, hp_s = lo_buf[:2 * n_pairs, :c], hi_buf[:2 * n_pairs, :c], hp_buf[:n_pairs, :hp0_w]
                _colfilter_v5_v7_strip(src0, lo_s, hi_s, self.h0o, self.h1o, r, c, 2 * yp, 2 * (yp + n_pairs))
                _colfilter_h_q2c_strip_local(lo_s, hi_s, hp_s, self.h0o, self.h1o, n_pairs, c)
                _write_activity_strip(hp_s, abs_buf, mag0, yp)
                if lolo_out is not None:
                    _colfilter_h5_rows(lo_s, lolo_out, self.h0o, c, 0, 2 * yp, 2 * n_pairs)

        _dispatch(use_pool, row_workers, hp0_h, 64, _lv0_band)
        mags = [mag0]
        if nlevels == 1:
            return mags
        lolo = lolo_out
        for lvl in range(1, nlevels):
            sp = plans[lvl]
            lo, mag_lvl = self._descend_lo(lolo, ws.buf_a, sp, use_pool, row_workers), np.empty((sp.hp_h, sp.hp_w), dtype=np.float32)

            def _lvk_band(b, yp_start, yp_stop, _lolo=lolo, _lo=lo, _sp=sp, _mag=mag_lvl):
                _, hi_buf, hp_buf, abs_buf = scratches[b]
                for yp in range(yp_start, yp_stop, strip_pairs):
                    n_pairs = min(strip_pairs, yp_stop - yp)
                    hi_s, hp_s = hi_buf[:2 * n_pairs, :_sp.in_c], hp_buf[:n_pairs, :_sp.hp_w]
                    _coldfilt_v_rows(_lolo, hi_s, self.h1b, self.h1a, False, _sp.xe_r_fwd, yp, yp + n_pairs, _sp.in_c)
                    _coldfilt_h_q2c_strip(_lo, hi_s, hp_s, self.h0b, self.h0a, self.h1b, self.h1a, _sp.xe_c_fwd, yp, n_pairs, _sp.hp_w)
                    _write_activity_strip(hp_s, abs_buf, _mag, yp)

            _dispatch(use_pool, row_workers, sp.hp_h, 64, _lvk_band)
            mags.append(mag_lvl)
            if lvl + 1 < nlevels:
                lolo = self._descend_lolo(lo, ws.buf_b, sp, use_pool, row_workers)
        return mags

    def forward_select_into(self, ws: _NativeWorkspace, nlevels: int, max_level: int, need_lp: bool,
                            active_row, decisions, frame_idx: int, targets: list, is_packed: bool = False):
        return self._forward_select(ws, nlevels, max_level, need_lp, active_row, decisions, frame_idx, targets, is_packed=is_packed)

    def forward_select_parallel(self, ws: _NativeWorkspace, nlevels: int, max_level: int, need_lp: bool, active_row,
                                decisions, frame_idx: int, targets: list, pool, row_workers: int, p2_scratches):
        return self._forward_select(ws, nlevels, max_level, need_lp, active_row, decisions, frame_idx,
                                    targets, is_packed=False, pool=pool, row_workers=row_workers, p2_scratches=p2_scratches)

    def _forward_select(self, ws: _NativeWorkspace, nlevels: int, max_level: int, need_lp: bool, active_row,
                        decisions, frame_idx: int, targets: list, is_packed: bool = False, pool=None,
                        row_workers: int = 1, p2_scratches=None):
        if pool is not None and row_workers > 1 and bool(p2_scratches):
            scratches, use_pool = p2_scratches, pool
        else:
            ws.ensure_pass2()
            scratches, use_pool = [(ws.lo_2row, ws.hi_2row)], None
        plans, sp0 = ws.plans, ws.plans[0]
        r, c, descend_0 = sp0.in_r, sp0.in_c, need_lp or max_level > 1
        src0, lo0 = ws.buf_a[:r, :c], ws.buf_b[:r, :c]
        if descend_0:
            _dispatch(use_pool, row_workers, r, 64, lambda _b, y0, y1: _colfilter_v5_rows_span(src0, lo0, self.h0o, r, y0, y1, 0, c, 0))
        if active_row[0]:
            dec0, tgt0 = decisions[0], targets[0]
            _dispatch(use_pool, row_workers, dec0.shape[0], 64, lambda b, q0, q1: _level0_select_sparse_rows(
                src0, lo0, bool(descend_0), dec0, frame_idx, tgt0, is_packed, self.h0o, self.h1o,
                r, c, scratches[b][0][:2, :c], scratches[b][1][:2, :c], q0, q1))
        if not descend_0:
            return None
        lolo = ws.buf_a[:r, :c]
        _dispatch(use_pool, row_workers, r, 64, lambda _b, y0, y1: _colfilter_h5_rows(lo0, lolo, self.h0o, c, y0, y0, y1 - y0))
        for lvl in range(1, nlevels):
            descend_k = need_lp or (lvl + 1 < max_level)
            if not active_row[lvl] and not descend_k:
                break
            sp = plans[lvl]
            lo = self._descend_lo(lolo, ws.buf_b, sp, use_pool, row_workers) if descend_k else ws.buf_b[:sp.lolo_r, :sp.in_c]
            if active_row[lvl]:
                dec_k, tgt_k = decisions[lvl], targets[lvl]
                _dispatch(use_pool, row_workers, dec_k.shape[0], 64,
                          lambda b, q0, q1, _lolo=lolo, _lo=lo, _dk=bool(descend_k), _dec=dec_k, _tgt=tgt_k, _sp=sp:
                          _levelk_select_sparse_rows(
                              _lolo, _lo, _dk, _dec, frame_idx, _tgt, is_packed, self.h0b, self.h0a, self.h1b, self.h1a,
                              _sp.xe_r_fwd, _sp.xe_c_fwd, _sp.in_c, scratches[b][0][:2, :_sp.in_c], scratches[b][1][:2, :_sp.in_c], q0, q1))
            if not descend_k:
                return None
            lolo = self._descend_lolo(lo, ws.buf_a, sp, use_pool, row_workers)
        return lolo.copy() if need_lp else None

    def max3x3_update_parallel(self, mag, best_act, best_idx, frame_idx: int, is_first: bool, pool, row_workers: int):
        _dispatch(pool, row_workers, mag.shape[0], 128, lambda _b, y0, y1: _max3x3_update_rows(mag, best_act, best_idx, frame_idx, is_first, y0, y1))

    def inverse(self, lp: np.ndarray, fused_high, plans) -> np.ndarray:
        return self.inverse_parallel(lp, fused_high, plans, None, 1)

    def inverse_parallel(self, lp: np.ndarray, fused_high, plans, pool=None, row_workers: int = 1) -> np.ndarray:
        nlevels = len(fused_high)
        if nlevels == 0:
            return lp.astype(np.float32, copy=False)
        sp0 = plans[0]
        buf_r = max(sp0.in_r, max((2 * p.lolo_r for p in plans[1:]), default=0))
        buf_c = max(sp0.in_c, max((2 * p.lolo_c for p in plans[1:]), default=0))
        z, y1, y2 = np.empty((buf_r, buf_c), dtype=np.float32), np.empty((buf_r, buf_c), dtype=np.float32), np.empty((buf_r, buf_c), dtype=np.float32)
        z[:lp.shape[0], :lp.shape[1]] = lp
        scale = self._inverse_scale

        for lvl in range(nlevels - 1, 0, -1):
            sp, hp, prev_hp = plans[lvl], fused_high[lvl], fused_high[lvl - 1]
            in_r, in_c, out_r = sp.lolo_r, sp.lolo_c, 2 * sp.lolo_r
            exp_r, exp_c = 2 * prev_hp.shape[0], 2 * prev_hp.shape[1]
            quad = y2[:in_r, :in_c]
            _c2q_pair_rows(hp, quad, 0, 5, scale, 0, hp.shape[0])
            _colifilt_v_add(z[:in_r, :in_c], quad, y1[:out_r, :in_c], self.g0b, self.g0a, self.g1b, self.g1a, sp.xe_r_inv, in_r, in_c)
            q_hl, q_hh = np.empty((in_r, in_c), dtype=np.float32), z[:in_r, :in_c]
            _c2q_pair_rows(hp, q_hl, 2, 3, scale, 0, hp.shape[0])
            _c2q_pair_rows(hp, q_hh, 1, 4, scale, 0, hp.shape[0])
            _colifilt_v_add(q_hl, q_hh, y2[:out_r, :in_c], self.g0b, self.g0a, self.g1b, self.g1a, sp.xe_r_inv, in_r, in_c)
            del q_hl
            _colifilt_h_add_trim(y1[:out_r, :in_c], y2[:out_r, :in_c], z[:exp_r, :exp_c], self.g0b, self.g0a,
                                 self.g1b, self.g1a, sp.xe_c_inv, out_r, in_c, int(out_r != exp_r), int((2 * in_c) != exp_c), exp_r, exp_c)

        r, c, hp0 = sp0.in_r, sp0.in_c, fused_high[0]
        hp0_h, z0, y1_0, y2_0 = hp0.shape[0], z[:r, :c], y1[:r, :c], y2[:r, :c]
        use_pool = pool if (pool is not None and row_workers > 1 and r >= 128) else None
        _dispatch(use_pool, row_workers, hp0_h, 1, lambda _b, a, b: _c2q_pair_rows(hp0, y2_0, 0, 5, scale, a, b))
        _dispatch(use_pool, row_workers, r, 1, lambda _b, a, b: _colfilter_v_add0_rows(z0, y2_0, y1_0, self.g0o, self.g1o, r, c, a, b))
        q_hl = np.empty((r, c), dtype=np.float32)
        _dispatch(use_pool, row_workers, hp0_h, 1, lambda _b, a, b, q_hl=q_hl: (
            _c2q_pair_rows(hp0, q_hl, 2, 3, scale, a, b), _c2q_pair_rows(hp0, z0, 1, 4, scale, a, b)))
        _dispatch(use_pool, row_workers, r, 1, lambda _b, a, b, q_hl=q_hl: _colfilter_v_add0_rows(q_hl, z0, y2_0, self.g0o, self.g1o, r, c, a, b))
        del q_hl
        _dispatch(use_pool, row_workers, r, 1, lambda _b, a, b: _colfilter_h_add0_rows(y1_0, y2_0, z0, self.g0o, self.g1o, c, a, b))
        del y1, y2
        return z0

    def make_workspace(self, orig_h: int, orig_w: int, nlevels: int, strip_pairs: int = 32, for_pass2: bool = False):
        return _NativeWorkspace(self, orig_h, orig_w, nlevels, strip_pairs=strip_pairs, for_pass2=for_pass2)

    def make_pass1_scratches(self, orig_h: int, orig_w: int, nlevels: int, n_workers: int, strip_pairs: int = 16):
        sp0 = self.build_level_plans(orig_h, orig_w, nlevels)[0]
        sp, c0, hp0_w = max(1, min(strip_pairs, max(1, sp0.hp_h))), sp0.in_c, sp0.hp_w
        return [(np.empty((2 * sp, c0), dtype=np.float32), np.empty((2 * sp, c0), dtype=np.float32),
                 np.empty((sp, hp0_w, 6), dtype=np.complex64), np.empty(sp * hp0_w * 6, dtype=np.float32))
                for _ in range(max(1, n_workers))]

    def make_pass2_scratches(self, orig_h: int, orig_w: int, nlevels: int, n_workers: int):
        c0 = self.build_level_plans(orig_h, orig_w, nlevels)[0].in_c
        return [(np.empty((2, c0), dtype=np.float32), np.empty((2, c0), dtype=np.float32)) for _ in range(max(1, n_workers))]

    def warmup(self, dtype, ndim: int, is_bgra: bool = False):
        key = (np.dtype(dtype).name, 2 if ndim == 2 else (4 if is_bgra else 3))
        with self._warmup_lock:
            if key in self._warmed_keys:
                return
            ws1, ws2 = self.make_workspace(10, 10, 2, strip_pairs=4), self.make_workspace(10, 10, 2, strip_pairs=4, for_pass2=True)
            dummy = np.zeros((10, 10) if key[1] == 2 else (10, 10, key[1]), dtype=np.dtype(key[0]))
            self.extract_luma(dummy, ws1.buf_a)
            mags = self.forward_activity_into(ws1, 2)
            best_act, best_idx = np.zeros_like(mags[0]), np.zeros(mags[0].shape, dtype=np.int32)
            _max3x3_update(mags[0], best_act, best_idx, 0, True)
            _max3x3_update(mags[0], best_act, best_idx, 1, False)
            dec = [np.zeros((sp.hp_h, sp.hp_w), dtype=np.int32) for sp in ws2.plans]
            _scan_count_decisions(dec[0], np.zeros(2, dtype=np.int32))
            active_all = np.array([dec[0].size, dec[1].size], dtype=np.int32)
            self.extract_channel(dummy, 0, ws2.buf_a)
            fused_hi = [np.zeros((sp.hp_h, sp.hp_w, 6), dtype=np.complex64) for sp in ws2.plans]
            lp = self.forward_select_into(ws2, 2, 2, True, active_all, dec, 0, fused_hi, is_packed=False)
            self.forward_select_into(ws2, 2, 1, False, active_all, dec, 0, fused_hi, is_packed=False)
            packed = [np.empty((sp.hp_h * sp.hp_w, 1, 6), dtype=np.complex64) for sp in ws2.plans]
            self.forward_select_into(ws2, 2, 2, True, active_all, dec, 0, packed, is_packed=True)
            _scatter_hp(dec[0], 0, packed[0], fused_hi[0])
            w_lp = np.ones_like(lp)
            _acc_weighted_lp(w_lp, w_lp, lp)
            self.inverse(lp, fused_hi, ws2.plans)
            self._warmed_keys.add(key)

@lru_cache(maxsize=1)
def get_engine() -> _NativeDtcwtEngine | None:
    if _NATIVE_KERNELS is None and not _HAS_NUMBA:
        # Without the C++ kernels or the compiler runtime every kernel would
        # run as plain Python, far slower than the legacy float64 transform;
        # fusion falls back to dtcwt.Transform2d instead.
        return None
    from fusion_methods import _dtcwt_transform as _coeffs
    h0o, g0o, h1o, g1o = (np.ascontiguousarray(np.asarray(c, dtype=np.float32).ravel()) for c in _coeffs.biort("near_sym_a"))
    h0a, h0b, g0a, g0b, h1a, h1b, g1a, g1b = (np.ascontiguousarray(np.asarray(c, dtype=np.float32).ravel()) for c in _coeffs.qshift("qshift_a"))
    return _NativeDtcwtEngine(h0o, g0o, h1o, g1o, h0a, h0b, g0a, g0b, h1a, h1b, g1a, g1b)
