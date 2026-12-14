"""Compiled CPU kernels for GFG-FGF (Gradient-domain Guided Filter Fusion).

Every public kernel dispatches to the C++ ``core._openfocus_native`` GFG
kernels (``of_gfg_*`` exports) when the native extension is built, to Numba
``@njit`` kernels when numba is importable, and otherwise to a bit-exact
pure-NumPy fallback, so the module imports cleanly without numba installed.
"""
import numpy as np

from core import _native
from core.resource_policy import ResourceLimitError

try:
    from fusion_methods._depth_kernel import NUMBA_AVAILABLE as _NUMBA_OK
    from fusion_methods._depth_kernel import njit
except (ImportError, ResourceLimitError):
    # No compiler runtime, or its startup memory admission was refused: the
    # kernels stay plain functions and the NumPy tier carries every call.
    _NUMBA_OK = False

    def njit(*args, **kwargs):
        """Identity decorator keeping kernel bodies defined without numba."""
        if len(args) == 1 and not kwargs and callable(args[0]):
            return args[0]
        return lambda function: function

_HAS_NUMBA = bool(_NUMBA_OK)


# --------------------------------------------------------------------------
# Numba tier: exact kernels, unchanged from the original GFG-FGF port.
# --------------------------------------------------------------------------

@njit(nogil=True)
def _reflect(i, n):
    if n <= 1:
        return 0
    while i < 0 or i >= n:
        if i < 0:
            i = -i - 1
        if i >= n:
            i = 2 * n - 1 - i
    return i

@njit(nogil=True)
def _reflect101(i, n):
    if n <= 1:
        return 0
    while i < 0 or i >= n:
        if i < 0:
            i = -i
        if i >= n:
            i = 2 * (n - 1) - i
    return i

@njit(nogil=True)
def _norm_px(val, lut, mode, u16_scale, inv255):
    if mode == 0:
        return lut[np.intp(val)]
    return (np.float32(val) * u16_scale) / inv255 if mode == 1 else np.float32(val) / inv255

@njit(nogil=True)
def _read_bgr_px(raw, lut, mode, y, x, u16_scale, inv255):
    return (_norm_px(raw[y, x, 0], lut, mode, u16_scale, inv255),
            _norm_px(raw[y, x, 1], lut, mode, u16_scale, inv255),
            _norm_px(raw[y, x, 2], lut, mode, u16_scale, inv255))

@njit(nogil=True)
def _njit_extract_channel_rows(raw, ch, lut, mode, out, y0, y1):
    w = out.shape[1]
    u16_scale, inv255 = np.float32(255.0 / 65535.0), np.float32(255.0)
    if raw.ndim == 2:
        for y in range(y0, y1):
            for x in range(w):
                out[y, x] = _norm_px(raw[y, x], lut, mode, u16_scale, inv255)
    else:
        for y in range(y0, y1):
            for x in range(w):
                out[y, x] = _norm_px(raw[y, x, ch], lut, mode, u16_scale, inv255)

@njit(nogil=True)
def _njit_scharr_focus_score_rows(gray, y0, y1):
    h, w = gray.shape
    if h <= 2 or w <= 2:
        return 0.0
    c3, c10, total = np.float32(3.0), np.float32(10.0), 0.0
    for y in range(max(1, y0), min(h - 1, y1)):
        row_sum = 0.0
        for x in range(1, w - 1):
            a00, a01, a02 = gray[y - 1, x - 1], gray[y - 1, x], gray[y - 1, x + 1]
            a10, a12 = gray[y, x - 1], gray[y, x + 1]
            a20, a21, a22 = gray[y + 1, x - 1], gray[y + 1, x], gray[y + 1, x + 1]
            gx = (-c3 * a00 - c10 * a01 - c3 * a02) + (c3 * a20 + c10 * a21 + c3 * a22)
            gy = (-c3 * a00 + c3 * a02) + (-c10 * a10 + c10 * a12) + (-c3 * a20 + c3 * a22)
            row_sum += float(gx * gx + gy * gy)
        total += row_sum
    return total

@njit(nogil=True)
def _njit_scharr_focus_score_exact(gray):
    h, w = gray.shape
    return np.float32(0.0) if (h <= 2 or w <= 2) else np.float32(_njit_scharr_focus_score_rows(gray, 1, h - 1) / ((h - 2) * (w - 2)))

@njit(nogil=True)
def _gfg_grad_pixel(g00, g01, g02, g10, g11, g12, g20, g21, g22):
    t1, t2, t4, half = np.float32(1.0 / 16.0), np.float32(2.0 / 16.0), np.float32(4.0 / 16.0), np.float32(0.5)
    p = ((g00 * t1 + g01 * t2) + g02 * t1 + g10 * t2 + g11 * t4) + g12 * t2
    p = ((p + g20 * t1) + g21 * t2) + g22 * t1
    return (abs(g12 - p) + abs(g10 - p) + abs(g21 - p) + abs(g01 - p)) * half

@njit(nogil=True)
def _ia_px(g, val, thr, use_blur, csum_x, inv):
    if g >= thr:
        return g
    return abs(val - np.float32(csum_x * inv)) if use_blur else np.float32(0.0)

@njit(nogil=True)
def _gfg_ia_row(gray, y, h, w, thr, use_blur, csum, inv, out_row):
    ym, yp = _reflect(y - 1, h), _reflect(y + 1, h)
    if w <= 2:
        for x in range(w):
            xm, xp = _reflect(x - 1, w), _reflect(x + 1, w)
            g = _gfg_grad_pixel(gray[ym, xm], gray[ym, x], gray[ym, xp], gray[y, xm], gray[y, x], gray[y, xp],
                                gray[yp, xm], gray[yp, x], gray[yp, xp])
            out_row[x] = _ia_px(g, gray[y, x], thr, use_blur, csum[x], inv)
        return
    g0 = _gfg_grad_pixel(gray[ym, 0], gray[ym, 0], gray[ym, 1], gray[y, 0], gray[y, 0], gray[y, 1],
                         gray[yp, 0], gray[yp, 0], gray[yp, 1])
    out_row[0] = _ia_px(g0, gray[y, 0], thr, use_blur, csum[0], inv)
    for x in range(1, w - 1):
        g = _gfg_grad_pixel(gray[ym, x - 1], gray[ym, x], gray[ym, x + 1], gray[y, x - 1], gray[y, x], gray[y, x + 1],
                            gray[yp, x - 1], gray[yp, x], gray[yp, x + 1])
        out_row[x] = _ia_px(g, gray[y, x], thr, use_blur, csum[x], inv)
    wm1, wm2 = w - 1, w - 2
    gn = _gfg_grad_pixel(gray[ym, wm2], gray[ym, wm1], gray[ym, wm1], gray[y, wm2], gray[y, wm1], gray[y, wm1],
                         gray[yp, wm2], gray[yp, wm1], gray[yp, wm1])
    out_row[wm1] = _ia_px(gn, gray[y, wm1], thr, use_blur, csum[wm1], inv)

@njit(nogil=True)
def _blur1_step_row(gray, sy, xidx, k, w, pref, ring, slot, csum, replace):
    acc = pref[0] = 0.0
    for i in range(xidx.size):
        acc += float(gray[sy, xidx[i]])
        pref[i + 1] = acc
    for x in range(w):
        s = pref[x + k] - pref[x]
        csum[x] += (s - ring[slot, x]) if replace else s
        ring[slot, x] = s

@njit(nogil=True)
def _init_blur1(gray, h, w, mean_ksize, y_start):
    rad = mean_ksize // 2
    k = 2 * rad + 1
    ring, csum, pref, xidx = np.empty((k, w), np.float64), np.zeros(w, np.float64), np.empty(w + k, np.float64), np.empty(w + 2 * rad, np.int32)
    for i in range(w + 2 * rad):
        xidx[i] = _reflect101(i - rad, w)
    for d in range(-rad, rad + 1):
        _blur1_step_row(gray, _reflect101(y_start + d, h), xidx, k, w, pref, ring, d + rad, csum, False)
    return rad, k, 1.0 / (k * k), ring, csum, pref, xidx

@njit(nogil=True)
def _njit_gfg_gradient_exact(gray, threshold):
    h, w = gray.shape
    out, thr, dummy = np.empty((h, w), np.float32), np.float32(threshold), np.empty(1, np.float64)
    for y in range(h):
        _gfg_ia_row(gray, y, h, w, thr, False, dummy, 1.0, out[y])
    return out

@njit(nogil=True)
def _njit_gfg_focus_ia_rows(gray, mean_ksize, threshold, ia, y0, y1):
    if y0 >= y1:
        return
    h, w, thr = gray.shape[0], gray.shape[1], np.float32(threshold)
    if mean_ksize <= 1:
        dummy = np.empty(1, np.float64)
        for y in range(y0, y1):
            _gfg_ia_row(gray, y, h, w, thr, False, dummy, 1.0, ia[y])
        return
    rad, k, inv, ring, csum, pref, xidx = _init_blur1(gray, h, w, mean_ksize, y0)
    head = 0
    for y in range(y0, y1):
        if y > y0:
            _blur1_step_row(gray, _reflect101(y + rad, h), xidx, k, w, pref, ring, head, csum, True)
            head = (head + 1) if head + 1 < k else 0
        _gfg_ia_row(gray, y, h, w, thr, True, csum, inv, ia[y])

@njit(nogil=True)
def _njit_gfg_focus_ia_exact(gray, mean_ksize, threshold):
    ia = np.empty(gray.shape, np.float32)
    _njit_gfg_focus_ia_rows(gray, mean_ksize, threshold, ia, 0, gray.shape[0])
    return ia

@njit(nogil=True)
def _njit_gfg_focus_ia_area4_rows(gray, mean_ksize, threshold, I_sub, p_sub, ys0, ys1):
    if ys0 >= ys1:
        return
    h, w = gray.shape
    ws, zero, thr, inv16, y_start = w // 4, np.float32(0.0), np.float32(threshold), np.float32(1.0 / 16.0), ys0 * 4
    ia_row, accI, accP = np.empty(w, np.float32), np.empty(ws, np.float32), np.empty(ws, np.float32)
    use_blur = mean_ksize > 1
    if use_blur:
        rad, k, inv, ring, csum, pref, xidx = _init_blur1(gray, h, w, mean_ksize, y_start)
    else:
        rad, k, inv = 0, 1, 1.0
        ring, csum, pref, xidx = np.empty((1, 1), np.float64), np.zeros(1, np.float64), np.empty(1, np.float64), np.empty(1, np.int32)
    head = 0
    for ys in range(ys0, ys1):
        for xs in range(ws):
            accI[xs] = accP[xs] = zero
        for dy in range(4):
            y = ys * 4 + dy
            if use_blur and y > y_start:
                _blur1_step_row(gray, _reflect101(y + rad, h), xidx, k, w, pref, ring, head, csum, True)
                head = (head + 1) if head + 1 < k else 0
            _gfg_ia_row(gray, y, h, w, thr, use_blur, csum, inv, ia_row)
            for xs in range(ws):
                x0 = xs * 4
                accI[xs] += (gray[y, x0] + gray[y, x0 + 1]) + (gray[y, x0 + 2] + gray[y, x0 + 3])
                accP[xs] += (ia_row[x0] + ia_row[x0 + 1]) + (ia_row[x0 + 2] + ia_row[x0 + 3])
        for xs in range(ws):
            I_sub[ys, xs], p_sub[ys, xs] = accI[xs] * inv16, accP[xs] * inv16

@njit(nogil=True)
def _njit_area4_channel_and_mask_roi(raw, lut, mode, ch, idm_map, frame_i, sy0, sx0, sh, sw, I_sub, p_sub, ry0, ry1):
    inv16, u16_scale, inv255 = np.float32(1.0 / 16.0), np.float32(255.0 / 65535.0), np.float32(255.0)
    for ry in range(ry0, ry1):
        y0 = (sy0 + ry) * 4
        for rx in range(sw):
            x0, sI, cnt = (sx0 + rx) * 4, np.float32(0.0), 0
            for dy in range(4):
                yy = y0 + dy
                for dx in range(4):
                    xx = x0 + dx
                    if raw.ndim == 2:
                        sI += _norm_px(raw[yy, xx], lut, mode, u16_scale, inv255)
                    else:
                        sI += _norm_px(raw[yy, xx, ch], lut, mode, u16_scale, inv255)
                    if idm_map[yy, xx] == frame_i:
                        cnt += 1
            I_sub[ry, rx], p_sub[ry, rx] = sI * inv16, np.float32(cnt) * inv16

@njit(nogil=True)
def _sub_stage1_row(I_sub, p_sub, sy, xidx, k, w, pI, pp, pIp, pII, ring4, slot, csum4, replace):
    aI = ap = aIp = aII = pI[0] = pp[0] = pIp[0] = pII[0] = 0.0
    for i in range(xidx.size):
        xx = xidx[i]
        iv, pv = I_sub[sy, xx], p_sub[sy, xx]
        aI += float(iv)
        ap += float(pv)
        aIp += float(iv * pv)
        aII += float(iv * iv)
        pI[i + 1], pp[i + 1], pIp[i + 1], pII[i + 1] = aI, ap, aIp, aII
    for x in range(w):
        s0, s1, s2, s3 = pI[x + k] - pI[x], pp[x + k] - pp[x], pIp[x + k] - pIp[x], pII[x + k] - pII[x]
        for c, sv in ((0, s0), (1, s1), (2, s2), (3, s3)):
            csum4[x, c] += (sv - ring4[slot, x, c]) if replace else sv
            ring4[slot, x, c] = sv

@njit(nogil=True)
def _sub_stage2_row_masked(a_buf, b_buf, active, ry, xloc, k, mw, pa, pb, ring2, slot, csum2, replace):
    if active:
        aa = ab = pa[0] = pb[0] = 0.0
        for i in range(xloc.size):
            lx = xloc[i]
            if lx >= 0:
                aa += float(a_buf[ry, lx])
                ab += float(b_buf[ry, lx])
            pa[i + 1], pb[i + 1] = aa, ab
        for ix in range(mw):
            sa, sb = pa[ix + k] - pa[ix], pb[ix + k] - pb[ix]
            csum2[ix, 0] += (sa - ring2[slot, ix, 0]) if replace else sa
            csum2[ix, 1] += (sb - ring2[slot, ix, 1]) if replace else sb
            ring2[slot, ix, 0], ring2[slot, ix, 1] = sa, sb
    else:
        for ix in range(mw):
            if replace:
                csum2[ix, 0] -= ring2[slot, ix, 0]
                csum2[ix, 1] -= ring2[slot, ix, 1]
            ring2[slot, ix, 0] = ring2[slot, ix, 1] = 0.0

@njit(nogil=True)
def _njit_fgf_coeffs_exact_roi(I_sub, p_sub, full_hs, full_ws, sub_y0, sub_x0,
                               ay0, ay1, ax0, ax1, my0, my1, mx0, mx1, r_sub, eps):
    rad = max(0, int(r_sub))
    k = 2 * rad + 1
    inv, eps32, zero, ah, aw = 1.0 / (k * k), np.float32(eps), np.float32(0.0), ay1 - ay0, ax1 - ax0
    a_buf, b_buf = np.empty((ah, aw), np.float32), np.empty((ah, aw), np.float32)
    ring4, csum4 = np.empty((k, aw, 4), np.float64), np.zeros((aw, 4), np.float64)
    pI, pp, pIp, pII = np.empty(aw + k, np.float64), np.empty(aw + k, np.float64), np.empty(aw + k, np.float64), np.empty(aw + k, np.float64)
    xidx = np.empty(aw + 2 * rad, np.int32)
    for i in range(aw + 2 * rad):
        xidx[i] = _reflect101(ax0 + i - rad, full_ws) - sub_x0
    head = 0
    for ry in range(ah):
        d_lo, d_hi = (-rad, rad + 1) if ry == 0 else (ry + rad, ry + rad + 1)
        for d in range(d_lo, d_hi):
            _sub_stage1_row(I_sub, p_sub, _reflect101(ay0 + d, full_hs) - sub_y0, xidx, k, aw,
                            pI, pp, pIp, pII, ring4, d + rad if ry == 0 else head, csum4, ry > 0)
        if ry > 0:
            head = (head + 1) if head + 1 < k else 0
        for x in range(aw):
            if csum4[x, 1] == 0.0:
                a_buf[ry, x] = b_buf[ry, x] = zero
            else:
                mI, mp, mIp, mII = np.float32(csum4[x, 0] * inv), np.float32(csum4[x, 1] * inv), np.float32(csum4[x, 2] * inv), np.float32(csum4[x, 3] * inv)
                a = (mIp - mI * mp) / ((mII - mI * mI) + eps32)
                a_buf[ry, x], b_buf[ry, x] = a, mp - a * mI

    mh, mw = my1 - my0, mx1 - mx0
    mean_a, mean_b = np.empty((mh, mw), np.float32), np.empty((mh, mw), np.float32)
    ring2, csum2 = np.empty((k, mw, 2), np.float64), np.zeros((mw, 2), np.float64)
    pa, pb, xloc = np.empty(mw + k, np.float64), np.empty(mw + k, np.float64), np.empty(mw + 2 * rad, np.int32)
    for i in range(mw + 2 * rad):
        fx = _reflect101(mx0 + i - rad, full_ws)
        xloc[i] = fx - ax0 if (ax0 <= fx < ax1) else -1
    head = 0
    for ry_m in range(mh):
        d_lo, d_hi = (-rad, rad + 1) if ry_m == 0 else (ry_m + rad, ry_m + rad + 1)
        for d in range(d_lo, d_hi):
            fy = _reflect101(my0 + d, full_hs)
            active = ay0 <= fy < ay1
            _sub_stage2_row_masked(a_buf, b_buf, active, fy - ay0 if active else 0, xloc, k, mw, pa, pb,
                                   ring2, d + rad if ry_m == 0 else head, csum2, ry_m > 0)
        if ry_m > 0:
            head = (head + 1) if head + 1 < k else 0
        for ix in range(mw):
            mean_a[ry_m, ix], mean_b[ry_m, ix] = np.float32(csum2[ix, 0] * inv), np.float32(csum2[ix, 1] * inv)
    return mean_a, mean_b

@njit(nogil=True)
def _njit_fgf_coeffs_exact(I_sub, p_sub, r_sub, eps):
    h, w = I_sub.shape
    return _njit_fgf_coeffs_exact_roi(I_sub, p_sub, h, w, 0, 0, 0, h, 0, w, 0, h, 0, w, r_sub, eps)

@njit(nogil=True)
def _njit_fgf_apply_q(mean_a, I, mean_b):
    h, w = I.shape
    out = np.empty((h, w), np.float32)
    for y in range(h):
        for x in range(w):
            out[y, x] = mean_a[y, x] * I[y, x] + mean_b[y, x]
    return out

@njit(nogil=True)
def _upsample4_y_weights(y, hs):
    ys, dy = y >> 2, y & 3
    if dy < 2:
        return (ys - 1 if ys > 0 else 0), ys, ((np.float32(0.625) if dy == 0 else np.float32(0.875)) if ys > 0 else np.float32(1.0))
    return ys, (ys + 1 if ys + 1 < hs else hs - 1), ((np.float32(0.125) if dy == 2 else np.float32(0.375)) if ys + 1 < hs else np.float32(0.0))

@njit(nogil=True)
def _interp4_x(v_l, v_c, v_r, has_left, has_right):
    c0625, c0375, c0875, c0125 = np.float32(0.625), np.float32(0.375), np.float32(0.875), np.float32(0.125)
    v0, v1 = (v_l * c0375 + v_c * c0625, v_l * c0125 + v_c * c0875) if has_left else (v_c, v_c)
    v2, v3 = (v_c * c0875 + v_r * c0125, v_c * c0625 + v_r * c0375) if has_right else (v_c, v_c)
    return v0, v1, v2, v3

@njit(nogil=True)
def _eval_upsample4_row(mean_a_sub, mean_b_sub, gray, hs, ws, y, dst_row):
    y0, y1, wy1 = _upsample4_y_weights(y, hs)
    wy0 = np.float32(1.0) - wy1
    for xs in range(ws):
        xm, xp = (xs - 1 if xs > 0 else 0), (xs + 1 if xs + 1 < ws else ws - 1)
        a_l, a_c, a_r = mean_a_sub[y0, xm] * wy0 + mean_a_sub[y1, xm] * wy1, mean_a_sub[y0, xs] * wy0 + mean_a_sub[y1, xs] * wy1, mean_a_sub[y0, xp] * wy0 + mean_a_sub[y1, xp] * wy1
        b_l, b_c, b_r = mean_b_sub[y0, xm] * wy0 + mean_b_sub[y1, xm] * wy1, mean_b_sub[y0, xs] * wy0 + mean_b_sub[y1, xs] * wy1, mean_b_sub[y0, xp] * wy0 + mean_b_sub[y1, xp] * wy1
        a0, a1, a2, a3 = _interp4_x(a_l, a_c, a_r, xs > 0, xs + 1 < ws)
        b0, b1, b2, b3 = _interp4_x(b_l, b_c, b_r, xs > 0, xs + 1 < ws)
        x0 = xs * 4
        dst_row[x0], dst_row[x0 + 1], dst_row[x0 + 2], dst_row[x0 + 3] = (
            a0 * gray[y, x0] + b0, a1 * gray[y, x0 + 1] + b1, a2 * gray[y, x0 + 2] + b2, a3 * gray[y, x0 + 3] + b3)

@njit(nogil=True)
def _sobel_update_px(r_prev, r_curr, r_next, xm, x, xp, y, val, sob_best, idx, frame_i, eps, first_valid):
    two = np.float32(2.0)
    gx = ((r_prev[xp] - r_prev[xm]) + (r_next[xp] - r_next[xm])) + two * (r_curr[xp] - r_curr[xm])
    gy = ((r_next[xm] + r_next[xp]) + two * r_next[x]) - ((r_prev[xm] + r_prev[xp]) + two * r_prev[x])
    s, v = abs(gx) + abs(gy), r_curr[x]
    if first_valid or (v - val[y, x] > eps) or (abs(v - val[y, x]) <= eps and s > sob_best[y, x]):
        val[y, x], sob_best[y, x], idx[y, x] = v, s, frame_i

@njit(nogil=True)
def _sobel_row_decision(r_prev, r_curr, r_next, y, w, val, sob_best, idx, frame_i, eps, first_valid):
    if w <= 2:
        for x in range(w):
            _sobel_update_px(r_prev, r_curr, r_next, _reflect101(x - 1, w), x, _reflect101(x + 1, w), y, val, sob_best, idx, frame_i, eps, first_valid)
        return
    _sobel_update_px(r_prev, r_curr, r_next, _reflect101(-1, w), 0, 1, y, val, sob_best, idx, frame_i, eps, first_valid)
    for x in range(1, w - 1):
        _sobel_update_px(r_prev, r_curr, r_next, x - 1, x, x + 1, y, val, sob_best, idx, frame_i, eps, first_valid)
    _sobel_update_px(r_prev, r_curr, r_next, w - 2, w - 1, _reflect101(w, w), y, val, sob_best, idx, frame_i, eps, first_valid)

@njit(nogil=True)
def _njit_fgf_upsample4_sobel_decision_rows(mean_a_sub, mean_b_sub, gray, val, sob_best, idx, frame_i, tie_eps, first_valid, y_start, y_stop):
    if y_start >= y_stop:
        return
    h, w = gray.shape
    hs, ws = mean_a_sub.shape
    eps, r_prev, r_curr, r_next = np.float32(tie_eps), np.empty(w, np.float32), np.empty(w, np.float32), np.empty(w, np.float32)
    _eval_upsample4_row(mean_a_sub, mean_b_sub, gray, hs, ws, _reflect101(y_start - 1, h), r_prev)
    _eval_upsample4_row(mean_a_sub, mean_b_sub, gray, hs, ws, y_start, r_curr)
    for y in range(y_start, y_stop):
        _eval_upsample4_row(mean_a_sub, mean_b_sub, gray, hs, ws, _reflect101(y + 1, h), r_next)
        _sobel_row_decision(r_prev, r_curr, r_next, y, w, val, sob_best, idx, frame_i, eps, first_valid)
        r_prev, r_curr, r_next = r_curr, r_next, r_prev

@njit(nogil=True)
def _njit_gfg_sobel_decision_rows(afm, val, sob_best, idx, frame_i, tie_eps, first_valid, y0, y1):
    if y0 >= y1:
        return
    h, w, eps = afm.shape[0], afm.shape[1], np.float32(tie_eps)
    for y in range(y0, y1):
        _sobel_row_decision(afm[_reflect101(y - 1, h)], afm[y], afm[_reflect101(y + 1, h)], y, w, val, sob_best, idx, frame_i, eps, first_valid)

@njit(nogil=True)
def _njit_sobel_abs_sum(gx, gy, out):
    h, w = gx.shape
    for y in range(h):
        for x in range(w):
            out[y, x] = abs(gx[y, x]) + abs(gy[y, x])

@njit(nogil=True)
def _njit_active_bboxes_i32_rows(idx, num_imgs, y0, y1):
    h, w = idx.shape
    wins = np.zeros(num_imgs, np.int64)
    ymin, ymax = np.full(num_imgs, h, np.int32), np.full(num_imgs, -1, np.int32)
    xmin, xmax = np.full(num_imgs, w, np.int32), np.full(num_imgs, -1, np.int32)
    for y in range(y0, y1):
        for x in range(w):
            k = idx[y, x]
            wins[k] += 1
            ymin[k], ymax[k] = min(ymin[k], y), max(ymax[k], y)
            xmin[k], xmax[k] = min(xmin[k], x), max(xmax[k], x)
    return wins, ymin, ymax, xmin, xmax

@njit(nogil=True)
def _sample_mab_roi(mean_a, mean_b, my0, my1, mx0, mx1, ys, xs):
    return (mean_a[ys - my0, xs - mx0], mean_b[ys - my0, xs - mx0]) if (my0 <= ys < my1 and mx0 <= xs < mx1) else (np.float32(0.0), np.float32(0.0))

@njit(nogil=True)
def _njit_upsample4_accum_roi_rows(raw, lut, mode, ch, mean_a, mean_b, hs, ws, my0, my1, mx0, mx1,
                                   out_x0, out_x1, acc, sum_w, y_start, y_stop):
    if y_start >= y_stop:
        return
    zero, u16_scale, inv255 = np.float32(0.0), np.float32(255.0 / 65535.0), np.float32(255.0)
    xs_lo, xs_hi = out_x0 >> 2, min(ws, (out_x1 + 3) >> 2)
    for y in range(y_start, y_stop):
        y0, y1, wy1 = _upsample4_y_weights(y, hs)
        wy0 = np.float32(1.0) - wy1
        for xs in range(xs_lo, xs_hi):
            xm, xp = (xs - 1 if xs > 0 else 0), (xs + 1 if xs + 1 < ws else ws - 1)
            a0l, b0l = _sample_mab_roi(mean_a, mean_b, my0, my1, mx0, mx1, y0, xm)
            a1l, b1l = _sample_mab_roi(mean_a, mean_b, my0, my1, mx0, mx1, y1, xm)
            a0c, b0c = _sample_mab_roi(mean_a, mean_b, my0, my1, mx0, mx1, y0, xs)
            a1c, b1c = _sample_mab_roi(mean_a, mean_b, my0, my1, mx0, mx1, y1, xs)
            a0r, b0r = _sample_mab_roi(mean_a, mean_b, my0, my1, mx0, mx1, y0, xp)
            a1r, b1r = _sample_mab_roi(mean_a, mean_b, my0, my1, mx0, mx1, y1, xp)
            a_l, b_l = a0l * wy0 + a1l * wy1, b0l * wy0 + b1l * wy1
            a_c, b_c = a0c * wy0 + a1c * wy1, b0c * wy0 + b1c * wy1
            a_r, b_r = a0r * wy0 + a1r * wy1, b0r * wy0 + b1r * wy1
            if a_l == zero and b_l == zero and a_c == zero and b_c == zero and a_r == zero and b_r == zero:
                continue
            a0, a1, a2, a3 = _interp4_x(a_l, a_c, a_r, xs > 0, xs + 1 < ws)
            b0, b1, b2, b3 = _interp4_x(b_l, b_c, b_r, xs > 0, xs + 1 < ws)
            for dx in range(4):
                x = xs * 4 + dx
                if x < out_x0 or x >= out_x1:
                    continue
                aa = a0 if dx == 0 else (a1 if dx == 1 else (a2 if dx == 2 else a3))
                bb = b0 if dx == 0 else (b1 if dx == 1 else (b2 if dx == 2 else b3))
                if aa == zero and bb == zero:
                    continue
                if raw.ndim == 2:
                    v = _norm_px(raw[y, x], lut, mode, u16_scale, inv255)
                    c0 = c1 = c2 = g = v
                else:
                    c0, c1, c2 = _read_bgr_px(raw, lut, mode, y, x, u16_scale, inv255)
                    g = c0 if ch == 0 else (c1 if ch == 1 else c2)
                wt = aa * g + bb
                sum_w[y, x] += wt
                acc[y, x, 0] += c0 * wt
                acc[y, x, 1] += c1 * wt
                acc[y, x, 2] += c2 * wt

@njit(nogil=True)
def _njit_accumulate_gfg(raw, lut, mode, weight, acc, sum_w):
    h, w = weight.shape
    u16_scale, inv255 = np.float32(255.0 / 65535.0), np.float32(255.0)
    for y in range(h):
        for x in range(w):
            wt = weight[y, x]
            sum_w[y, x] += wt
            if raw.ndim == 2:
                c0 = c1 = c2 = _norm_px(raw[y, x], lut, mode, u16_scale, inv255)
            else:
                c0, c1, c2 = _read_bgr_px(raw, lut, mode, y, x, u16_scale, inv255)
            acc[y, x, 0] += c0 * wt
            acc[y, x, 1] += c1 * wt
            acc[y, x, 2] += c2 * wt

@njit(nogil=True)
def _njit_normalize_gfg_rows(acc, sum_w, start, stop):
    w, eps, has_zero = sum_w.shape[1], np.float32(1e-6), False
    for y in range(start, stop):
        for x in range(w):
            den = sum_w[y, x]
            if den > eps:
                acc[y, x, 0] /= den
                acc[y, x, 1] /= den
                acc[y, x, 2] /= den
            else:
                has_zero = True
    return has_zero

@njit(nogil=True)
def _njit_fill_zero_weight_rows(raw, lut, mode, idm_map, sum_w, frame_i, acc, start, stop):
    w, eps, u16_scale, inv255 = sum_w.shape[1], np.float32(1e-6), np.float32(255.0 / 65535.0), np.float32(255.0)
    for y in range(start, stop):
        for x in range(w):
            if sum_w[y, x] <= eps and idm_map[y, x] == frame_i:
                if raw.ndim == 2:
                    c0 = c1 = c2 = _norm_px(raw[y, x], lut, mode, u16_scale, inv255)
                else:
                    c0, c1, c2 = _read_bgr_px(raw, lut, mode, y, x, u16_scale, inv255)
                acc[y, x, 0], acc[y, x, 1], acc[y, x, 2] = c0, c1, c2

@njit(nogil=True)
def _njit_quantize_gfg_rows(acc, out, start, stop):
    w, scale, zero = acc.shape[1], np.float32(255.0), np.float32(0.0)
    for y in range(start, stop):
        for x in range(w):
            for c in range(3):
                v = acc[y, x, c] * scale
                out[y, x, c] = zero if v < zero else (scale if v > scale else v)


# --------------------------------------------------------------------------
# Pure-NumPy tier: bit-exact vectorized fallbacks for frozen, numba-free
# builds. Accumulation order, float32 operation order, and the skip/clamp
# decisions match the Numba kernels above.
# --------------------------------------------------------------------------

_U16_SCALE = np.float32(255.0 / 65535.0)
_INV255 = np.float32(255.0)
_INV16 = np.float32(1.0 / 16.0)
_NORM_EPS = np.float32(1e-6)


def _np_reflect(i, n):
    """_reflect as plain Python for the NumPy tier."""
    if n <= 1:
        return 0
    while i < 0 or i >= n:
        if i < 0:
            i = -i - 1
        if i >= n:
            i = 2 * n - 1 - i
    return i


def _np_reflect101(i, n):
    """_reflect101 as plain Python for the NumPy tier."""
    if n <= 1:
        return 0
    while i < 0 or i >= n:
        if i < 0:
            i = -i
        if i >= n:
            i = 2 * (n - 1) - i
    return i


def _np_reflect_arr(i, n, reflect101=False):
    """Loop-equivalent vectorized reflection over an integer array."""
    if n <= 1:
        return np.zeros(np.shape(i), np.intp)
    i = np.asarray(i, np.intp)
    while bool(np.any((i < 0) | (i >= n))):
        if reflect101:
            i = np.where(i < 0, -i, i)
        else:
            i = np.where(i < 0, -i - 1, i)
        i = np.where(i >= n, (2 * (n - 1) - i) if reflect101 else (2 * n - 1 - i), i)
    return i


def _np_norm_values(vals, lut, mode):
    """_norm_px vectorized over a block of raw samples."""
    if mode == 0:
        return lut[np.asarray(vals).astype(np.intp)]
    v = vals.astype(np.float32)
    if mode == 1:
        return (v * _U16_SCALE) / _INV255
    return v / _INV255


def _np_channels(raw_region, lut, mode):
    """Normalized (rows, w, 3) float32 channels of a 2-D or 3-channel raw region."""
    if raw_region.ndim == 2:
        v = _np_norm_values(raw_region, lut, mode)
        return np.repeat(v[:, :, None], 3, axis=2)
    return _np_norm_values(raw_region[:, :, :3], lut, mode)


def _np_extract_channel_rows(raw, ch, lut, mode, out, y0, y1):
    w = out.shape[1]
    src = raw[y0:y1, :w]
    if raw.ndim == 3:
        src = src[:, :, ch]
    out[y0:y1, :w] = _np_norm_values(src, lut, mode)


def _np_scharr_focus_score_rows(gray, y0, y1):
    h, w = gray.shape
    if h <= 2 or w <= 2:
        return 0.0
    c3, c10 = np.float32(3.0), np.float32(10.0)
    total = 0.0
    for y in range(max(1, y0), min(h - 1, y1)):
        a00, a01, a02 = gray[y - 1, 0:w - 2], gray[y - 1, 1:w - 1], gray[y - 1, 2:w]
        a10, a12 = gray[y, 0:w - 2], gray[y, 2:w]
        a20, a21, a22 = gray[y + 1, 0:w - 2], gray[y + 1, 1:w - 1], gray[y + 1, 2:w]
        gx = (-c3 * a00 - c10 * a01 - c3 * a02) + (c3 * a20 + c10 * a21 + c3 * a22)
        gy = (-c3 * a00 + c3 * a02) + (-c10 * a10 + c10 * a12) + (-c3 * a20 + c3 * a22)
        total += float(np.sum((gx * gx + gy * gy).astype(np.float64)))
    return total


def _np_scharr_focus_score_exact(gray):
    h, w = gray.shape
    if h <= 2 or w <= 2:
        return np.float32(0.0)
    return np.float32(_np_scharr_focus_score_rows(gray, 1, h - 1) / ((h - 2) * (w - 2)))


def _np_grad_row(gray, ym, y, yp, w):
    """_gfg_grad_pixel over one row triple; reflect edges match _gfg_ia_row."""
    x = np.arange(w, dtype=np.intp)
    xm = _np_reflect_arr(x - 1, w)
    xp = _np_reflect_arr(x + 1, w)
    rm, ry, rp = gray[ym], gray[y], gray[yp]
    t1, t2 = np.float32(1.0 / 16.0), np.float32(2.0 / 16.0)
    t4, half = np.float32(4.0 / 16.0), np.float32(0.5)
    a00, a01, a02 = rm[xm], rm[x], rm[xp]
    a10, a11, a12 = ry[xm], ry[x], ry[xp]
    a20, a21, a22 = rp[xm], rp[x], rp[xp]
    p = ((a00 * t1 + a01 * t2) + a02 * t1 + a10 * t2 + a11 * t4) + a12 * t2
    p = ((p + a20 * t1) + a21 * t2) + a22 * t1
    return (np.abs(a12 - p) + np.abs(a10 - p) + np.abs(a21 - p) + np.abs(a01 - p)) * half


def _np_ia_row(gray, y, h, w, thr, use_blur, csum, inv):
    ym, yp = _np_reflect(y - 1, h), _np_reflect(y + 1, h)
    g = _np_grad_row(gray, ym, y, yp, w)
    val = gray[y]
    if use_blur:
        low = np.abs(val - (csum * inv).astype(np.float32))
    else:
        low = np.zeros(w, np.float32)
    return np.where(g >= thr, g, low)


def _np_gfg_gradient_exact(gray, threshold):
    h, w = gray.shape
    thr = np.float32(threshold)
    out = np.empty((h, w), np.float32)
    for y in range(h):
        out[y] = _np_ia_row(gray, y, h, w, thr, False, None, 1.0)
    return out


def _np_blur1(gray, h, w, mean_ksize, y_start):
    """_init_blur1 state plus its per-row stepping closure."""
    rad = mean_ksize // 2
    k = 2 * rad + 1
    inv = 1.0 / (k * k)
    xidx = _np_reflect_arr(np.arange(w + 2 * rad, dtype=np.intp) - rad, w, reflect101=True)
    ring = np.zeros((k, w), np.float64)
    csum = np.zeros(w, np.float64)
    pref = np.empty(w + k, np.float64)

    def step(sy, slot, replace):
        nonlocal csum
        vals = gray[sy, xidx].astype(np.float64)
        pref[0] = 0.0
        np.cumsum(vals, out=pref[1:])
        s = pref[k:] - pref[:w]
        csum += (s - ring[slot]) if replace else s
        ring[slot] = s

    for d in range(-rad, rad + 1):
        step(_np_reflect101(y_start + d, h), d + rad, False)
    return rad, k, inv, ring, csum, step


def _np_gfg_focus_ia_rows(gray, mean_ksize, threshold, ia, y0, y1):
    if y0 >= y1:
        return
    h, w = gray.shape
    thr = np.float32(threshold)
    if mean_ksize <= 1:
        for y in range(y0, y1):
            ia[y] = _np_ia_row(gray, y, h, w, thr, False, None, 1.0)
        return
    rad, k, inv, ring, csum, step = _np_blur1(gray, h, w, mean_ksize, y0)
    head = 0
    for y in range(y0, y1):
        if y > y0:
            step(_np_reflect101(y + rad, h), head, True)
            head = (head + 1) if head + 1 < k else 0
        ia[y] = _np_ia_row(gray, y, h, w, thr, True, csum, inv)


def _np_gfg_focus_ia_exact(gray, mean_ksize, threshold):
    ia = np.empty(gray.shape, np.float32)
    _np_gfg_focus_ia_rows(gray, mean_ksize, threshold, ia, 0, gray.shape[0])
    return ia


def _np_gfg_focus_ia_area4_rows(gray, mean_ksize, threshold, I_sub, p_sub, ys0, ys1):
    if ys0 >= ys1:
        return
    h, w = gray.shape
    ws = w // 4
    thr = np.float32(threshold)
    y_start = ys0 * 4
    use_blur = mean_ksize > 1
    if use_blur:
        rad, k, inv, ring, csum, step = _np_blur1(gray, h, w, mean_ksize, y_start)
    accI = np.zeros(ws, np.float32)
    accP = np.zeros(ws, np.float32)
    head = 0
    for ys in range(ys0, ys1):
        accI[...] = 0
        accP[...] = 0
        for dy in range(4):
            y = ys * 4 + dy
            if use_blur:
                if y > y_start:
                    step(_np_reflect101(y + rad, h), head, True)
                    head = (head + 1) if head + 1 < k else 0
                ia_row = _np_ia_row(gray, y, h, w, thr, True, csum, inv)
            else:
                ia_row = _np_ia_row(gray, y, h, w, thr, False, None, 1.0)
            g4 = gray[y, :4 * ws].reshape(ws, 4)
            accI += (g4[:, 0] + g4[:, 1]) + (g4[:, 2] + g4[:, 3])
            i4 = ia_row[:4 * ws].reshape(ws, 4)
            accP += (i4[:, 0] + i4[:, 1]) + (i4[:, 2] + i4[:, 3])
        I_sub[ys] = accI * _INV16
        p_sub[ys] = accP * _INV16


def _np_area4_channel_and_mask_roi(raw, lut, mode, ch, idm_map, frame_i, sy0, sx0, sh, sw,
                                   I_sub, p_sub, ry0, ry1):
    for ry in range(ry0, ry1):
        y0 = (sy0 + ry) * 4
        x_base = sx0 * 4
        rows = raw[y0:y0 + 4]
        cols = rows[:, x_base:x_base + 4 * sw]
        if raw.ndim == 3:
            cols = cols[:, :, ch]
        vals = _np_norm_values(cols, lut, mode).reshape(4, sw, 4)
        mask = idm_map[y0:y0 + 4, x_base:x_base + 4 * sw].reshape(4, sw, 4)
        sI = np.zeros(sw, np.float32)
        cnt = np.zeros(sw, np.int64)
        for dy in range(4):
            for dx in range(4):
                sI += vals[dy, :, dx]
                cnt += (mask[dy, :, dx] == frame_i).astype(np.int64)
        I_sub[ry, :sw] = sI * _INV16
        p_sub[ry, :sw] = cnt.astype(np.float32) * _INV16


def _np_fgf_coeffs_exact_roi(I_sub, p_sub, full_hs, full_ws, sub_y0, sub_x0,
                             ay0, ay1, ax0, ax1, my0, my1, mx0, mx1, r_sub, eps):
    rad = max(0, int(r_sub))
    k = 2 * rad + 1
    inv = 1.0 / (k * k)
    eps32 = np.float32(eps)
    ah, aw = ay1 - ay0, ax1 - ax0
    a_buf = np.empty((ah, aw), np.float32)
    b_buf = np.empty((ah, aw), np.float32)
    ring4 = np.zeros((k, aw, 4), np.float64)
    csum4 = np.zeros((aw, 4), np.float64)
    xidx = _np_reflect_arr(np.arange(aw + 2 * rad, dtype=np.intp) + ax0 - rad, full_ws,
                           reflect101=True) - sub_x0
    head = 0
    for ry in range(ah):
        d_lo, d_hi = (-rad, rad + 1) if ry == 0 else (ry + rad, ry + rad + 1)
        for d in range(d_lo, d_hi):
            sy = _np_reflect101(ay0 + d, full_hs) - sub_y0
            slot = d + rad if ry == 0 else head
            iv = I_sub[sy, xidx]
            pv = p_sub[sy, xidx]
            aI = np.concatenate(([0.0], np.cumsum(iv.astype(np.float64))))
            ap = np.concatenate(([0.0], np.cumsum(pv.astype(np.float64))))
            aIp = np.concatenate(([0.0], np.cumsum((iv * pv).astype(np.float64))))
            aII = np.concatenate(([0.0], np.cumsum((iv * iv).astype(np.float64))))
            s0 = aI[k:] - aI[:aw]
            s1 = ap[k:] - ap[:aw]
            s2 = aIp[k:] - aIp[:aw]
            s3 = aII[k:] - aII[:aw]
            csum4[:, 0] += (s0 - ring4[slot, :, 0]) if ry > 0 else s0
            csum4[:, 1] += (s1 - ring4[slot, :, 1]) if ry > 0 else s1
            csum4[:, 2] += (s2 - ring4[slot, :, 2]) if ry > 0 else s2
            csum4[:, 3] += (s3 - ring4[slot, :, 3]) if ry > 0 else s3
            ring4[slot, :, 0] = s0
            ring4[slot, :, 1] = s1
            ring4[slot, :, 2] = s2
            ring4[slot, :, 3] = s3
        if ry > 0:
            head = (head + 1) if head + 1 < k else 0
        sp = csum4[:, 1]
        mI = (csum4[:, 0] * inv).astype(np.float32)
        mp = (csum4[:, 1] * inv).astype(np.float32)
        mIp = (csum4[:, 2] * inv).astype(np.float32)
        mII = (csum4[:, 3] * inv).astype(np.float32)
        a = (mIp - mI * mp) / ((mII - mI * mI) + eps32)
        b = mp - a * mI
        zero_row = sp == 0.0
        a_buf[ry] = np.where(zero_row, np.float32(0.0), a)
        b_buf[ry] = np.where(zero_row, np.float32(0.0), b)

    mh, mw = my1 - my0, mx1 - mx0
    mean_a = np.empty((mh, mw), np.float32)
    mean_b = np.empty((mh, mw), np.float32)
    ring2 = np.zeros((k, mw, 2), np.float64)
    csum2 = np.zeros((mw, 2), np.float64)
    fx = _np_reflect_arr(np.arange(mw + 2 * rad, dtype=np.intp) + mx0 - rad, full_ws,
                         reflect101=True)
    xloc = np.where((ax0 <= fx) & (fx < ax1), fx - ax0, -1)
    head = 0
    for ry_m in range(mh):
        d_lo, d_hi = (-rad, rad + 1) if ry_m == 0 else (ry_m + rad, ry_m + rad + 1)
        for d in range(d_lo, d_hi):
            fy = _np_reflect101(my0 + d, full_hs)
            active = ay0 <= fy < ay1
            slot = d + rad if ry_m == 0 else head
            replace = ry_m > 0
            if active:
                ry_loc = fy - ay0
                inc_a = np.zeros(xloc.size, np.float64)
                inc_b = np.zeros(xloc.size, np.float64)
                sel = xloc >= 0
                inc_a[sel] = a_buf[ry_loc, xloc[sel]].astype(np.float64)
                inc_b[sel] = b_buf[ry_loc, xloc[sel]].astype(np.float64)
                pa = np.empty(xloc.size + 1, np.float64)
                pb = np.empty(xloc.size + 1, np.float64)
                pa[0] = pb[0] = 0.0
                np.cumsum(inc_a, out=pa[1:])
                np.cumsum(inc_b, out=pb[1:])
                sa = pa[k:] - pa[:mw]
                sb = pb[k:] - pb[:mw]
                csum2[:, 0] += (sa - ring2[slot, :, 0]) if replace else sa
                csum2[:, 1] += (sb - ring2[slot, :, 1]) if replace else sb
                ring2[slot, :, 0] = sa
                ring2[slot, :, 1] = sb
            else:
                if replace:
                    csum2[:, 0] -= ring2[slot, :, 0]
                    csum2[:, 1] -= ring2[slot, :, 1]
                ring2[slot, :, 0] = 0.0
                ring2[slot, :, 1] = 0.0
        if ry_m > 0:
            head = (head + 1) if head + 1 < k else 0
        mean_a[ry_m] = (csum2[:, 0] * inv).astype(np.float32)
        mean_b[ry_m] = (csum2[:, 1] * inv).astype(np.float32)
    return mean_a, mean_b


def _np_fgf_coeffs_exact(I_sub, p_sub, r_sub, eps):
    h, w = I_sub.shape
    return _np_fgf_coeffs_exact_roi(I_sub, p_sub, h, w, 0, 0, 0, h, 0, w, 0, h, 0, w, r_sub, eps)


def _np_fgf_apply_q(mean_a, I, mean_b):
    return mean_a * I + mean_b


def _np_upsample4_y_weights(y, hs):
    ys, dy = y >> 2, y & 3
    if dy < 2:
        y0 = ys - 1 if ys > 0 else 0
        wy1 = ((np.float32(0.625) if dy == 0 else np.float32(0.875)) if ys > 0 else np.float32(1.0))
        return y0, ys, wy1
    y1 = (ys + 1 if ys + 1 < hs else hs - 1)
    wy1 = ((np.float32(0.125) if dy == 2 else np.float32(0.375)) if ys + 1 < hs else np.float32(0.0))
    return ys, y1, wy1


def _np_interp4_x(v_l, v_c, v_r, has_left, has_right):
    c0625, c0375 = np.float32(0.625), np.float32(0.375)
    c0875, c0125 = np.float32(0.875), np.float32(0.125)
    v0 = np.where(has_left, v_l * c0375 + v_c * c0625, v_c)
    v1 = np.where(has_left, v_l * c0125 + v_c * c0875, v_c)
    v2 = np.where(has_right, v_c * c0875 + v_r * c0125, v_c)
    v3 = np.where(has_right, v_c * c0625 + v_r * c0375, v_c)
    return v0, v1, v2, v3


def _np_eval_upsample4_row(mean_a_sub, mean_b_sub, gray, hs, ws, y, dst_row):
    y0, y1, wy1 = _np_upsample4_y_weights(y, hs)
    wy0 = np.float32(1.0) - wy1
    xs = np.arange(ws, dtype=np.intp)
    xm = np.where(xs > 0, xs - 1, 0)
    xp = np.where(xs + 1 < ws, xs + 1, ws - 1)
    a_l = mean_a_sub[y0, xm] * wy0 + mean_a_sub[y1, xm] * wy1
    a_c = mean_a_sub[y0, xs] * wy0 + mean_a_sub[y1, xs] * wy1
    a_r = mean_a_sub[y0, xp] * wy0 + mean_a_sub[y1, xp] * wy1
    b_l = mean_b_sub[y0, xm] * wy0 + mean_b_sub[y1, xm] * wy1
    b_c = mean_b_sub[y0, xs] * wy0 + mean_b_sub[y1, xs] * wy1
    b_r = mean_b_sub[y0, xp] * wy0 + mean_b_sub[y1, xp] * wy1
    has_left, has_right = xs > 0, xs + 1 < ws
    a0, a1, a2, a3 = _np_interp4_x(a_l, a_c, a_r, has_left, has_right)
    b0, b1, b2, b3 = _np_interp4_x(b_l, b_c, b_r, has_left, has_right)
    x0 = xs * 4
    grow = gray[y]
    for dx in range(4):
        dst_row[x0 + dx] = (a0, a1, a2, a3)[dx] * grow[x0 + dx] + (b0, b1, b2, b3)[dx]


def _np_sobel_update_px(r_prev, r_curr, r_next, xm, x, xp, y, val, sob_best, idx,
                        frame_i, eps, first_valid):
    two = np.float32(2.0)
    gx = ((r_prev[xp] - r_prev[xm]) + (r_next[xp] - r_next[xm])) + two * (r_curr[xp] - r_curr[xm])
    gy = ((r_next[xm] + r_next[xp]) + two * r_next[x]) - ((r_prev[xm] + r_prev[xp]) + two * r_prev[x])
    s = np.abs(gx) + np.abs(gy)
    v = r_curr[x]
    cur = val[y][x]
    diff = v - cur
    win = (diff > eps) | ((np.abs(diff) <= eps) & (s > sob_best[y][x]))
    if first_valid:
        win = np.ones(win.shape, bool)
    val[y][x] = np.where(win, v, cur)
    sob_best[y][x] = np.where(win, s, sob_best[y][x])
    idx[y][x] = np.where(win, frame_i, idx[y][x])


def _np_sobel_row_decision(r_prev, r_curr, r_next, y, w, val, sob_best, idx,
                           frame_i, eps, first_valid):
    xs = np.arange(w, dtype=np.intp)
    if w <= 2:
        xm = _np_reflect_arr(xs - 1, w, reflect101=True)
        xp = _np_reflect_arr(xs + 1, w, reflect101=True)
    else:
        xm = np.empty(w, np.intp)
        xp = np.empty(w, np.intp)
        xm[0], xp[0] = _np_reflect101(-1, w), 1
        xm[1:w - 1] = xs[1:w - 1] - 1
        xp[1:w - 1] = xs[1:w - 1] + 1
        xm[w - 1], xp[w - 1] = w - 2, _np_reflect101(w, w)
    _np_sobel_update_px(r_prev, r_curr, r_next, xm, xs, xp, y, val, sob_best, idx,
                        frame_i, eps, first_valid)


def _np_fgf_upsample4_sobel_decision_rows(mean_a_sub, mean_b_sub, gray, val, sob_best, idx,
                                          frame_i, tie_eps, first_valid, y_start, y_stop):
    if y_start >= y_stop:
        return
    h, w = gray.shape
    hs, ws = mean_a_sub.shape
    eps = np.float32(tie_eps)
    r_prev = np.empty(w, np.float32)
    r_curr = np.empty(w, np.float32)
    r_next = np.empty(w, np.float32)
    _np_eval_upsample4_row(mean_a_sub, mean_b_sub, gray, hs, ws, _np_reflect101(y_start - 1, h), r_prev)
    _np_eval_upsample4_row(mean_a_sub, mean_b_sub, gray, hs, ws, y_start, r_curr)
    for y in range(y_start, y_stop):
        _np_eval_upsample4_row(mean_a_sub, mean_b_sub, gray, hs, ws, _np_reflect101(y + 1, h), r_next)
        _np_sobel_row_decision(r_prev, r_curr, r_next, y, w, val, sob_best, idx,
                               frame_i, eps, first_valid)
        r_prev, r_curr, r_next = r_curr, r_next, r_prev


def _np_gfg_sobel_decision_rows(afm, val, sob_best, idx, frame_i, tie_eps, first_valid, y0, y1):
    if y0 >= y1:
        return
    h, w = afm.shape
    eps = np.float32(tie_eps)
    for y in range(y0, y1):
        _np_sobel_row_decision(afm[_np_reflect101(y - 1, h)], afm[y],
                               afm[_np_reflect101(y + 1, h)], y, w, val, sob_best, idx,
                               frame_i, eps, first_valid)


def _np_sobel_abs_sum(gx, gy, out):
    out[...] = np.abs(gx) + np.abs(gy)


def _np_active_bboxes_i32_rows(idx, num_imgs, y0, y1):
    h, w = idx.shape
    wins = np.zeros(num_imgs, np.int64)
    ymin = np.full(num_imgs, h, np.int32)
    ymax = np.full(num_imgs, -1, np.int32)
    xmin = np.full(num_imgs, w, np.int32)
    xmax = np.full(num_imgs, -1, np.int32)
    if y1 > y0:
        flat_k = idx[y0:y1].ravel()
        flat_y = np.repeat(np.arange(y0, y1, dtype=np.int32), w)
        flat_x = np.tile(np.arange(w, dtype=np.int32), y1 - y0)
        np.add.at(wins, flat_k, 1)
        np.minimum.at(ymin, flat_k, flat_y)
        np.maximum.at(ymax, flat_k, flat_y)
        np.minimum.at(xmin, flat_k, flat_x)
        np.maximum.at(xmax, flat_k, flat_x)
    return wins, ymin, ymax, xmin, xmax


def _np_sample_mab_roi(mean_a, mean_b, my0, my1, mx0, mx1, ys, xs):
    if my0 <= ys < my1 and mx0 <= xs < mx1:
        return mean_a[ys - my0, xs - mx0], mean_b[ys - my0, xs - mx0]
    return np.float32(0.0), np.float32(0.0)


def _np_upsample4_accum_roi_rows(raw, lut, mode, ch, mean_a, mean_b, hs, ws, my0, my1,
                                 mx0, mx1, out_x0, out_x1, acc, sum_w, y_start, y_stop):
    if y_start >= y_stop:
        return
    zero = np.float32(0.0)
    xs_lo, xs_hi = out_x0 >> 2, min(ws, (out_x1 + 3) >> 2)
    mh, mw = mean_a.shape
    for y in range(y_start, y_stop):
        y0, y1, wy1 = _np_upsample4_y_weights(y, hs)
        wy0 = np.float32(1.0) - wy1
        xs = np.arange(xs_lo, xs_hi, dtype=np.intp)
        if xs.size == 0:
            continue
        xm = np.where(xs > 0, xs - 1, 0)
        xp = np.where(xs + 1 < ws, xs + 1, ws - 1)

        def sample(yy, xx):
            inside = (my0 <= yy < my1) and ((mx0 <= xx) & (xx < mx1))
            ys_c = np.clip(yy - my0, 0, mh - 1)
            xs_c = np.clip(xx - mx0, 0, mw - 1)
            return (np.where(inside, mean_a[ys_c, xs_c], zero),
                    np.where(inside, mean_b[ys_c, xs_c], zero))

        a0l, b0l = sample(y0, xm)
        a1l, b1l = sample(y1, xm)
        a0c, b0c = sample(y0, xs)
        a1c, b1c = sample(y1, xs)
        a0r, b0r = sample(y0, xp)
        a1r, b1r = sample(y1, xp)
        a_l = a0l * wy0 + a1l * wy1
        b_l = b0l * wy0 + b1l * wy1
        a_c = a0c * wy0 + a1c * wy1
        b_c = b0c * wy0 + b1c * wy1
        a_r = a0r * wy0 + a1r * wy1
        b_r = b0r * wy0 + b1r * wy1
        keep = ~((a_l == zero) & (b_l == zero) & (a_c == zero) & (b_c == zero)
                 & (a_r == zero) & (b_r == zero))
        if not bool(keep.any()):
            continue
        xs = xs[keep]
        xm = xm[keep]
        xp = xp[keep]
        a_l, b_l = a_l[keep], b_l[keep]
        a_c, b_c = a_c[keep], b_c[keep]
        a_r, b_r = a_r[keep], b_r[keep]
        a0, a1, a2, a3 = _np_interp4_x(a_l, a_c, a_r, xs > 0, xs + 1 < ws)
        b0, b1, b2, b3 = _np_interp4_x(b_l, b_c, b_r, xs > 0, xs + 1 < ws)
        for dx in range(4):
            x = xs * 4 + dx
            aa = (a0, a1, a2, a3)[dx]
            bb = (b0, b1, b2, b3)[dx]
            sel = (x >= out_x0) & (x < out_x1) & ~((aa == zero) & (bb == zero))
            if not bool(sel.any()):
                continue
            xk = x[sel]
            aak, bbk = aa[sel], bb[sel]
            if raw.ndim == 2:
                v = _np_norm_values(raw[y, xk], lut, mode)
                c0 = c1 = c2 = g = v
            else:
                c0 = _np_norm_values(raw[y, xk, 0], lut, mode)
                c1 = _np_norm_values(raw[y, xk, 1], lut, mode)
                c2 = _np_norm_values(raw[y, xk, 2], lut, mode)
                g = (c0, c1, c2)[ch if ch <= 1 else 2]
            wt = aak * g + bbk
            sum_w[y, xk] += wt
            acc[y, xk, 0] += c0 * wt
            acc[y, xk, 1] += c1 * wt
            acc[y, xk, 2] += c2 * wt


def _np_accumulate_gfg(raw, lut, mode, weight, acc, sum_w):
    if raw.ndim == 2:
        v = _np_norm_values(raw, lut, mode)
        c0 = c1 = c2 = v
    else:
        c0 = _np_norm_values(raw[:, :, 0], lut, mode)
        c1 = _np_norm_values(raw[:, :, 1], lut, mode)
        c2 = _np_norm_values(raw[:, :, 2], lut, mode)
    sum_w += weight
    acc[:, :, 0] += c0 * weight
    acc[:, :, 1] += c1 * weight
    acc[:, :, 2] += c2 * weight


def _np_normalize_gfg_rows(acc, sum_w, start, stop):
    den = sum_w[start:stop]
    mask = den > _NORM_EPS
    has_zero = bool((~mask).any())
    if bool(mask.any()):
        block = acc[start:stop]
        den_safe = np.where(mask, den, np.float32(1.0))
        for c in range(3):
            ch_data = block[:, :, c]
            block[:, :, c] = np.where(mask, ch_data / den_safe, ch_data)
    return has_zero


def _np_fill_zero_weight_rows(raw, lut, mode, idm_map, sum_w, frame_i, acc, start, stop):
    den = sum_w[start:stop]
    sel = (den <= _NORM_EPS) & (idm_map[start:stop] == frame_i)
    if not bool(sel.any()):
        return
    chans = _np_channels(raw[start:stop], lut, mode)
    block = acc[start:stop]
    for c in range(3):
        block[:, :, c][sel] = chans[:, :, c][sel]


def _np_quantize_gfg_rows(acc, out, start, stop):
    scale, zero = np.float32(255.0), np.float32(0.0)
    v = acc[start:stop] * scale
    v = np.where(v < zero, zero, np.where(v > scale, scale, v))
    if out.dtype == np.uint8:
        out[start:stop] = v.astype(np.uint8)
    else:
        out[start:stop] = v


# --------------------------------------------------------------------------
# Public dispatch: native C++ kernels, then Numba, then the NumPy fallback.
# --------------------------------------------------------------------------

def _gfg_kernel(name):
    """Resolve one ``of_gfg_*`` native export, or None without the extension."""
    mod = _native.load_native()
    return None if mod is None else getattr(mod, name, None)


def extract_channel_rows(raw, ch, lut, mode, out, y0, y1):
    native = _gfg_kernel('of_gfg_extract_channel_rows')
    if native is not None:
        native(raw, ch, lut, mode, out, y0, y1)
        return
    if _HAS_NUMBA:
        _njit_extract_channel_rows(raw, ch, lut, mode, out, y0, y1)
        return
    _np_extract_channel_rows(raw, ch, lut, mode, out, y0, y1)


def scharr_focus_score_rows(gray, y0, y1):
    native = _gfg_kernel('of_gfg_scharr_focus_score_rows')
    if native is not None:
        return native(gray, y0, y1)
    if _HAS_NUMBA:
        return _njit_scharr_focus_score_rows(gray, y0, y1)
    return _np_scharr_focus_score_rows(gray, y0, y1)


def scharr_focus_score_exact(gray):
    native = _gfg_kernel('of_gfg_scharr_focus_score_exact')
    if native is not None:
        return native(gray)
    if _HAS_NUMBA:
        return _njit_scharr_focus_score_exact(gray)
    return _np_scharr_focus_score_exact(gray)


def gfg_gradient_exact(gray, threshold):
    native = _gfg_kernel('of_gfg_gfg_gradient_exact')
    if native is not None:
        out = np.empty(gray.shape, np.float32)
        native(gray, threshold, out)
        return out
    if _HAS_NUMBA:
        return _njit_gfg_gradient_exact(gray, threshold)
    return _np_gfg_gradient_exact(gray, threshold)


def gfg_focus_ia_rows(gray, mean_ksize, threshold, ia, y0, y1):
    native = _gfg_kernel('of_gfg_gfg_focus_ia_rows')
    if native is not None:
        native(gray, mean_ksize, threshold, ia, y0, y1)
        return
    if _HAS_NUMBA:
        _njit_gfg_focus_ia_rows(gray, mean_ksize, threshold, ia, y0, y1)
        return
    _np_gfg_focus_ia_rows(gray, mean_ksize, threshold, ia, y0, y1)


def gfg_focus_ia_exact(gray, mean_ksize, threshold):
    ia = np.empty(gray.shape, np.float32)
    gfg_focus_ia_rows(gray, mean_ksize, threshold, ia, 0, gray.shape[0])
    return ia


def gfg_focus_ia_area4_rows(gray, mean_ksize, threshold, I_sub, p_sub, ys0, ys1):
    native = _gfg_kernel('of_gfg_gfg_focus_ia_area4_rows')
    if native is not None:
        native(gray, mean_ksize, threshold, I_sub, p_sub, ys0, ys1)
        return
    if _HAS_NUMBA:
        _njit_gfg_focus_ia_area4_rows(gray, mean_ksize, threshold, I_sub, p_sub, ys0, ys1)
        return
    _np_gfg_focus_ia_area4_rows(gray, mean_ksize, threshold, I_sub, p_sub, ys0, ys1)


def area4_channel_and_mask_roi(raw, lut, mode, ch, idm_map, frame_i, sy0, sx0, sh, sw,
                               I_sub, p_sub, ry0, ry1):
    native = _gfg_kernel('of_gfg_area4_channel_and_mask_roi')
    if native is not None:
        native(raw, lut, mode, ch, idm_map, frame_i, sy0, sx0, sh, sw, I_sub, p_sub, ry0, ry1)
        return
    if _HAS_NUMBA:
        _njit_area4_channel_and_mask_roi(raw, lut, mode, ch, idm_map, frame_i, sy0, sx0, sh, sw,
                                         I_sub, p_sub, ry0, ry1)
        return
    _np_area4_channel_and_mask_roi(raw, lut, mode, ch, idm_map, frame_i, sy0, sx0, sh, sw,
                                   I_sub, p_sub, ry0, ry1)


def fgf_coeffs_exact_roi(I_sub, p_sub, full_hs, full_ws, sub_y0, sub_x0,
                         ay0, ay1, ax0, ax1, my0, my1, mx0, mx1, r_sub, eps):
    native = _gfg_kernel('of_gfg_fgf_coeffs_exact_roi')
    if native is not None:
        mean_a = np.empty((my1 - my0, mx1 - mx0), np.float32)
        mean_b = np.empty((my1 - my0, mx1 - mx0), np.float32)
        native(I_sub, p_sub, full_hs, full_ws, sub_y0, sub_x0, ay0, ay1, ax0, ax1,
               my0, my1, mx0, mx1, r_sub, eps, mean_a, mean_b)
        return mean_a, mean_b
    if _HAS_NUMBA:
        return _njit_fgf_coeffs_exact_roi(I_sub, p_sub, full_hs, full_ws, sub_y0, sub_x0,
                                          ay0, ay1, ax0, ax1, my0, my1, mx0, mx1, r_sub, eps)
    return _np_fgf_coeffs_exact_roi(I_sub, p_sub, full_hs, full_ws, sub_y0, sub_x0,
                                    ay0, ay1, ax0, ax1, my0, my1, mx0, mx1, r_sub, eps)


def fgf_coeffs_exact(I_sub, p_sub, r_sub, eps):
    h, w = I_sub.shape
    return fgf_coeffs_exact_roi(I_sub, p_sub, h, w, 0, 0, 0, h, 0, w, 0, h, 0, w, r_sub, eps)


def fgf_apply_q(mean_a, I, mean_b):
    native = _gfg_kernel('of_gfg_fgf_apply_q')
    if native is not None:
        out = np.empty(I.shape, np.float32)
        native(mean_a, I, mean_b, out)
        return out
    if _HAS_NUMBA:
        return _njit_fgf_apply_q(mean_a, I, mean_b)
    return _np_fgf_apply_q(mean_a, I, mean_b)


def fgf_upsample4_sobel_decision_rows(mean_a_sub, mean_b_sub, gray, val, sob_best, idx,
                                      frame_i, tie_eps, first_valid, y_start, y_stop):
    native = _gfg_kernel('of_gfg_fgf_upsample4_sobel_decision_rows')
    if native is not None:
        native(mean_a_sub, mean_b_sub, gray, val, sob_best, idx, frame_i, tie_eps,
               first_valid, y_start, y_stop)
        return
    if _HAS_NUMBA:
        _njit_fgf_upsample4_sobel_decision_rows(mean_a_sub, mean_b_sub, gray, val, sob_best, idx,
                                                frame_i, tie_eps, first_valid, y_start, y_stop)
        return
    _np_fgf_upsample4_sobel_decision_rows(mean_a_sub, mean_b_sub, gray, val, sob_best, idx,
                                          frame_i, tie_eps, first_valid, y_start, y_stop)


def gfg_sobel_decision_rows(afm, val, sob_best, idx, frame_i, tie_eps, first_valid, y0, y1):
    native = _gfg_kernel('of_gfg_gfg_sobel_decision_rows')
    if native is not None:
        native(afm, val, sob_best, idx, frame_i, tie_eps, first_valid, y0, y1)
        return
    if _HAS_NUMBA:
        _njit_gfg_sobel_decision_rows(afm, val, sob_best, idx, frame_i, tie_eps, first_valid, y0, y1)
        return
    _np_gfg_sobel_decision_rows(afm, val, sob_best, idx, frame_i, tie_eps, first_valid, y0, y1)


def sobel_abs_sum(gx, gy, out):
    native = _gfg_kernel('of_gfg_sobel_abs_sum')
    if native is not None:
        native(gx, gy, out)
        return
    if _HAS_NUMBA:
        _njit_sobel_abs_sum(gx, gy, out)
        return
    _np_sobel_abs_sum(gx, gy, out)


def active_bboxes_i32_rows(idx, num_imgs, y0, y1):
    h, w = idx.shape
    native = _gfg_kernel('of_gfg_active_bboxes_i32_rows')
    if native is not None:
        wins = np.zeros(num_imgs, np.int64)
        ymin = np.full(num_imgs, h, np.int32)
        ymax = np.full(num_imgs, -1, np.int32)
        xmin = np.full(num_imgs, w, np.int32)
        xmax = np.full(num_imgs, -1, np.int32)
        native(idx, num_imgs, y0, y1, wins, ymin, ymax, xmin, xmax)
        return wins, ymin, ymax, xmin, xmax
    if _HAS_NUMBA:
        return _njit_active_bboxes_i32_rows(idx, num_imgs, y0, y1)
    return _np_active_bboxes_i32_rows(idx, num_imgs, y0, y1)


def upsample4_accum_roi_rows(raw, lut, mode, ch, mean_a, mean_b, hs, ws, my0, my1, mx0, mx1,
                             out_x0, out_x1, acc, sum_w, y_start, y_stop):
    native = _gfg_kernel('of_gfg_upsample4_accum_roi_rows')
    if native is not None:
        native(raw, lut, mode, ch, mean_a, mean_b, hs, ws, my0, my1, mx0, mx1,
               out_x0, out_x1, acc, sum_w, y_start, y_stop)
        return
    if _HAS_NUMBA:
        _njit_upsample4_accum_roi_rows(raw, lut, mode, ch, mean_a, mean_b, hs, ws, my0, my1,
                                       mx0, mx1, out_x0, out_x1, acc, sum_w, y_start, y_stop)
        return
    _np_upsample4_accum_roi_rows(raw, lut, mode, ch, mean_a, mean_b, hs, ws, my0, my1,
                                 mx0, mx1, out_x0, out_x1, acc, sum_w, y_start, y_stop)


def accumulate_gfg(raw, lut, mode, weight, acc, sum_w):
    native = _gfg_kernel('of_gfg_accumulate_gfg')
    if native is not None:
        native(raw, lut, mode, weight, acc, sum_w)
        return
    if _HAS_NUMBA:
        _njit_accumulate_gfg(raw, lut, mode, weight, acc, sum_w)
        return
    _np_accumulate_gfg(raw, lut, mode, weight, acc, sum_w)


def normalize_gfg_rows(acc, sum_w, start, stop):
    native = _gfg_kernel('of_gfg_normalize_gfg_rows')
    if native is not None:
        return native(acc, sum_w, start, stop)
    if _HAS_NUMBA:
        return _njit_normalize_gfg_rows(acc, sum_w, start, stop)
    return _np_normalize_gfg_rows(acc, sum_w, start, stop)


def fill_zero_weight_rows(raw, lut, mode, idm_map, sum_w, frame_i, acc, start, stop):
    native = _gfg_kernel('of_gfg_fill_zero_weight_rows')
    if native is not None:
        native(raw, lut, mode, idm_map, sum_w, frame_i, acc, start, stop)
        return
    if _HAS_NUMBA:
        _njit_fill_zero_weight_rows(raw, lut, mode, idm_map, sum_w, frame_i, acc, start, stop)
        return
    _np_fill_zero_weight_rows(raw, lut, mode, idm_map, sum_w, frame_i, acc, start, stop)


def quantize_gfg_rows(acc, out, start, stop):
    native = _gfg_kernel('of_gfg_quantize_gfg_rows')
    if native is not None:
        native(acc, out, start, stop)
        return
    if _HAS_NUMBA:
        _njit_quantize_gfg_rows(acc, out, start, stop)
        return
    _np_quantize_gfg_rows(acc, out, start, stop)