"""Disk-cached native CPU homography ECC solver for OpenFocus registration."""
from __future__ import annotations

import math
import threading
import cv2
import numpy as np

from fusion_methods._depth_kernel import njit

_HANN_CACHE: dict[tuple[int, int], np.ndarray] = {}
_HANN_LOCK = threading.Lock()


def _hann_window(height: int, width: int) -> np.ndarray:
    key = (height, width)
    with _HANN_LOCK:
        if (win := _HANN_CACHE.get(key)) is None:
            wy = np.hanning(height + 2)[1:-1].astype(np.float32) if height > 2 else np.ones(height, dtype=np.float32)
            wx = np.hanning(width + 2)[1:-1].astype(np.float32) if width > 2 else np.ones(width, dtype=np.float32)
            win = np.outer(wy, wx).astype(np.float32)
            win.setflags(write=False)
            if len(_HANN_CACHE) >= 32:
                _HANN_CACHE.clear()
            _HANN_CACHE[key] = win
        return win


def _phase_correlate_np(tpl: np.ndarray, src: np.ndarray) -> tuple[float, float, float]:
    h, w = tpl.shape
    win = _hann_window(h, w)
    cross = np.conj(np.fft.rfft2((tpl - float(tpl.mean())) * win)) * np.fft.rfft2((src - float(src.mean())) * win)
    cross /= np.maximum(np.abs(cross), np.float32(1e-12))
    corr = np.fft.irfft2(cross, s=(h, w))
    py, px = np.unravel_index(int(np.argmax(corr)), corr.shape)
    ym, yp, xm, xp = (py - 1) % h, (py + 1) % h, (px - 1) % w, (px + 1) % w
    denom_x = 2.0 * corr[py, px] - corr[py, xm] - corr[py, xp]
    denom_y = 2.0 * corr[py, px] - corr[ym, px] - corr[yp, px]
    dx_s = 0.5 * (corr[py, xp] - corr[py, xm]) / denom_x if denom_x > 1e-12 else 0.0
    dy_s = 0.5 * (corr[yp, px] - corr[ym, px]) / denom_y if denom_y > 1e-12 else 0.0
    dx_s = dx_s if -1.0 <= dx_s <= 1.0 else 0.0
    dy_s = dy_s if -1.0 <= dy_s <= 1.0 else 0.0
    return (float((px + dx_s) if px <= w // 2 else (px - w + dx_s)),
            float((py + dy_s) if py <= h // 2 else (py - h + dy_s)), float(corr[py, px]))


@njit(nogil=True, fastmath=False, inline='always')
def _bilinear(src, sx, sy, w, h):
    ix, iy = min(max(int(sx), 0), w - 2), min(max(int(sy), 0), h - 2)
    fx, fy = sx - np.float64(ix), sy - np.float64(iy)
    v00, v01 = np.float64(src[iy, ix]), np.float64(src[iy, ix + 1])
    v10, v11 = np.float64(src[iy + 1, ix]), np.float64(src[iy + 1, ix + 1])
    return (v00 + fx * (v01 - v00)) * (1.0 - fy) + (v10 + fx * (v11 - v10)) * fy


@njit(nogil=True, fastmath=False, inline='always')
def _jacobian(jv, gx, gy, u, v, is_affine):
    if is_affine:
        jv[0], jv[1], jv[2], jv[3], jv[4], jv[5] = gx * u, gy * u, gx * v, gy * v, gx, gy
    else:
        guv = gx * u + gy * v
        jv[0], jv[1], jv[2], jv[3] = gx * u, gy * u, -u * guv, gx * v
        jv[4], jv[5], jv[6], jv[7] = gy * v, -v * guv, gx, gy


@njit(nogil=True, fastmath=False)
def _check_identical_and_stats(tpl, src):
    h, w = tpl.shape
    t_min = t_max = np.float64(tpl[0, 0])
    s_min = s_max = np.float64(src[0, 0])
    if not (math.isfinite(t_min) and math.isfinite(s_min)):
        return False, False, False, -2.0
    max_diff = st = st2 = sw = sw2 = stw = 0.0
    for y in range(h):
        for x in range(w):
            tv, sv = np.float64(tpl[y, x]), np.float64(src[y, x])
            if not (math.isfinite(tv) and math.isfinite(sv)):
                return False, False, False, -2.0
            t_min, t_max = min(t_min, tv), max(t_max, tv)
            s_min, s_max = min(s_min, sv), max(s_max, sv)
            max_diff = max(max_diff, abs(tv - sv))
            st += tv
            st2 += tv * tv
            sw += sv
            sw2 += sv * sv
            stw += tv * sv
    if (t_max - t_min) <= 1e-6 or (s_max - s_min) <= 1e-6:
        return True, False, False, -2.0
    if max_diff <= 1e-7:
        return True, True, True, 1.0
    inv_n = 1.0 / np.float64(h * w)
    var_t, var_w = st2 - st * st * inv_n, sw2 - sw * sw * inv_n
    if var_t <= 1e-12 or var_w <= 1e-12:
        return True, True, False, -2.0
    return True, True, False, (stw - st * sw * inv_n) / math.sqrt(var_t * var_w)


@njit(nogil=True, fastmath=False)
def _eval_rho_warped(tpl, src, W, y0, y1, x0, x1, all_in):
    h, w = src.shape
    w00, w01, w02 = np.float64(W[0, 0]), np.float64(W[0, 1]), np.float64(W[0, 2])
    w10, w11, w12 = np.float64(W[1, 0]), np.float64(W[1, 1]), np.float64(W[1, 2])
    w20, w21, w22 = np.float64(W[2, 0]), np.float64(W[2, 1]), np.float64(W[2, 2])
    w_max, h_max = np.float64(w - 1), np.float64(h - 1)
    is_affine = abs(w20) < 1e-13 and abs(w21) < 1e-13 and abs(w22 - 1.0) < 1e-12
    st = st2 = sw = sw2 = stw = 0.0
    cnt = 0
    for y in range(y0, y1):
        yf = np.float64(y)
        nx, ny = w00 * np.float64(x0) + w01 * yf + w02, w10 * np.float64(x0) + w11 * yf + w12
        nd = w20 * np.float64(x0) + w21 * yf + w22
        for x in range(x0, x1):
            valid, sx, sy = False, 0.0, 0.0
            if is_affine:
                sx, sy = nx, ny
                valid = all_in or (0.0 <= sx <= w_max and 0.0 <= sy <= h_max)
            elif nd > 1e-7:
                inv_d = 1.0 / nd
                sx, sy = nx * inv_d, ny * inv_d
                valid = all_in or (0.0 <= sx <= w_max and 0.0 <= sy <= h_max)
            if valid:
                iw, tv = _bilinear(src, sx, sy, w, h), np.float64(tpl[y, x])
                st += tv
                st2 += tv * tv
                sw += iw
                sw2 += iw * iw
                stw += tv * iw
                cnt += 1
            nx += w00
            ny += w10
            nd += w20
    if cnt == 0 or cnt * 4 < (y1 - y0) * (x1 - x0):
        return -2.0, 0
    inv_n = 1.0 / np.float64(cnt)
    var_t, var_w = st2 - st * st * inv_n, sw2 - sw * sw * inv_n
    if var_t <= 1e-12 or var_w <= 1e-12:
        return -2.0, cnt
    return (stw - st * sw * inv_n) / math.sqrt(var_t * var_w), cnt


@njit(nogil=True, fastmath=False)
def _prepare_level(tpl, y0, y1, x0, x1, cx, cy, s, inv_s, is_affine):
    rh, rw = y1 - y0, x1 - x0
    inv_n = 1.0 / np.float64(rh * rw)
    sum_t = 0.0
    for y in range(y0, y1):
        for x in range(x0, x1):
            sum_t += np.float64(tpl[y, x])
    mean_t = sum_t * inv_n
    T0 = np.empty((rh, rw), dtype=np.float32)
    gx_arr, gy_arr = np.empty((rh, rw), dtype=np.float32), np.empty((rh, rw), dtype=np.float32)
    g_scale, stride2, p = np.float64(s) * 0.125, rh >= 64 and rw >= 64, 6 if is_affine else 8
    norm_T2 = 0.0
    j_sum, t_vec = np.zeros(p, dtype=np.float64), np.zeros(p, dtype=np.float64)
    H, jv = np.zeros((p, p), dtype=np.float64), np.empty(8, dtype=np.float64)
    for ry in range(rh):
        y = y0 + ry
        v, sample_h_row = (np.float64(y) - cy) * inv_s, ((ry & 1) == 0) or (not stride2)
        for rx in range(rw):
            x = x0 + rx
            u, t0 = (np.float64(x) - cx) * inv_s, np.float64(tpl[y, x]) - mean_t
            tl, tc, tr = np.float64(tpl[y - 1, x - 1]), np.float64(tpl[y - 1, x]), np.float64(tpl[y - 1, x + 1])
            ml, mr = np.float64(tpl[y, x - 1]), np.float64(tpl[y, x + 1])
            bl, bc, br = np.float64(tpl[y + 1, x - 1]), np.float64(tpl[y + 1, x]), np.float64(tpl[y + 1, x + 1])
            gx = ((tr + 2.0 * mr + br) - (tl + 2.0 * ml + bl)) * g_scale
            gy = ((bl + 2.0 * bc + br) - (tl + 2.0 * tc + tr)) * g_scale
            T0[ry, rx], gx_arr[ry, rx], gy_arr[ry, rx] = np.float32(t0), np.float32(gx), np.float32(gy)
            norm_T2 += t0 * t0
            _jacobian(jv, gx, gy, u, v, is_affine)
            for r in range(p):
                jr = jv[r]
                j_sum[r] += jr
                t_vec[r] += jr * t0
            if sample_h_row and ((rx & 1) == 0 or not stride2):
                for r in range(p):
                    jr = jv[r]
                    for c in range(r, p):
                        H[r, c] += jr * jv[c]
    h_scale = 4.0 if stride2 else 1.0
    for r in range(p):
        for c in range(r, p):
            H[r, c] = H[c, r] = H[r, c] * h_scale - j_sum[r] * j_sum[c] * inv_n
    return T0, gx_arr, gy_arr, norm_T2, j_sum, t_vec, H


@njit(nogil=True, fastmath=False)
def _ic_pass(T0, gx_arr, gy_arr, src, M, y0, y1, x0, x1, cx, cy, s, inv_s, all_in, is_affine):
    h, w = src.shape
    rh, rw = T0.shape
    m00, m01, m02 = np.float64(M[0, 0]), np.float64(M[0, 1]), np.float64(M[0, 2])
    m10, m11, m12 = np.float64(M[1, 0]), np.float64(M[1, 1]), np.float64(M[1, 2])
    m20, m21, m22 = np.float64(M[2, 0]), np.float64(M[2, 1]), np.float64(M[2, 2])
    u0, d_den = (np.float64(x0) - cx) * inv_s, m20 * inv_s
    d_nsx, d_nsy = m00 + cx * d_den, m10 + cy * d_den
    w_max, h_max, p = np.float64(w - 1), np.float64(h - 1), 6 if is_affine else 8
    cnt, sum_iw, sum_iw2, sum_tiw, oob_t, oob_t2 = 0, 0.0, 0.0, 0.0, 0.0, 0.0
    raw_g, oob_j, oob_jt = np.zeros(p, dtype=np.float64), np.zeros(p, dtype=np.float64), np.zeros(p, dtype=np.float64)
    jv = np.empty(8, dtype=np.float64)
    for ry in range(rh):
        v = (np.float64(y0 + ry) - cy) * inv_s
        nu0, nv0 = m00 * u0 + m01 * v + m02, m10 * u0 + m11 * v + m12
        den = 1.0 if is_affine else (m20 * u0 + m21 * v + m22)
        nsx, nsy, u = nu0 * s + cx * den, nv0 * s + cy * den, u0
        for rx in range(rw):
            t0, gx, gy = np.float64(T0[ry, rx]), np.float64(gx_arr[ry, rx]), np.float64(gy_arr[ry, rx])
            valid, sx, sy = False, 0.0, 0.0
            if is_affine:
                sx, sy = nsx, nsy
                valid = all_in or (0.0 <= sx <= w_max and 0.0 <= sy <= h_max)
            elif all_in or den > 1e-7:
                inv_d = 1.0 / den
                sx, sy = nsx * inv_d, nsy * inv_d
                valid = all_in or (0.0 <= sx <= w_max and 0.0 <= sy <= h_max)
            _jacobian(jv, gx, gy, u, v, is_affine)
            if valid:
                iw = _bilinear(src, sx, sy, w, h)
                sum_iw += iw
                sum_iw2 += iw * iw
                sum_tiw += t0 * iw
                for k in range(p):
                    raw_g[k] += jv[k] * iw
                cnt += 1
            else:
                oob_t += t0
                oob_t2 += t0 * t0
                for k in range(p):
                    oob_j[k] += jv[k]
                    oob_jt[k] += jv[k] * t0
            if is_affine:
                nsx += m00
                nsy += m10
            else:
                nsx += d_nsx
                nsy += d_nsy
                den += d_den
            u += inv_s
    return cnt, sum_iw, sum_iw2, sum_tiw, oob_t, oob_t2, raw_g, oob_j, oob_jt


def _centered_mats(w: int, h: int):
    cx, cy, s = (w - 1) * 0.5, (h - 1) * 0.5, max(w, h) * 0.5
    inv_s = 1.0 / s
    T = np.array([[inv_s, 0.0, -cx * inv_s], [0.0, inv_s, -cy * inv_s], [0.0, 0.0, 1.0]], dtype=np.float64)
    T_inv = np.array([[s, 0.0, cx], [0.0, s, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    return cx, cy, s, inv_s, T, T_inv


def _roi_all_in(W: np.ndarray, w: int, h: int, y0: int, y1: int, x0: int, x1: int) -> bool:
    pts = np.array([[float(x0), float(y0), 1.0], [float(x1 - 1), float(y0), 1.0],
                    [float(x1 - 1), float(y1 - 1), 1.0], [float(x0), float(y1 - 1), 1.0]]) @ W.T
    dens = pts[:, 2]
    if np.any(dens <= 1e-4):
        return False
    xs, ys = pts[:, 0] / dens, pts[:, 1] / dens
    return bool(np.all(xs >= 0.001) and np.all(xs <= w - 1.002) and np.all(ys >= 0.001) and np.all(ys <= h - 1.002))


def _inscribed_roi(W: np.ndarray, w: int, h: int) -> tuple[int, int, int, int, bool]:
    if _roi_all_in(W, w, h, 1, h - 1, 1, w - 1):
        return 1, h - 1, 1, w - 1, True
    if min(w, h) < 64:
        return 1, h - 1, 1, w - 1, False
    try:
        W_inv = np.linalg.inv(W)
    except np.linalg.LinAlgError:
        return 1, h - 1, 1, w - 1, False
    mapped = np.array([[1.0, 1.0, 1.0], [w - 2.0, 1.0, 1.0], [w - 2.0, h - 2.0, 1.0], [1.0, h - 2.0, 1.0]]) @ W_inv.T
    if np.any(mapped[:, 2] <= 1e-4):
        return 1, h - 1, 1, w - 1, False
    tx, ty = mapped[:, 0] / mapped[:, 2], mapped[:, 1] / mapped[:, 2]
    x0, x1 = max(1, int(math.ceil(max(tx[0], tx[3])))), min(w - 1, int(math.floor(min(tx[1], tx[2]))) + 1)
    y0, y1 = max(1, int(math.ceil(max(ty[0], ty[1])))), min(h - 1, int(math.floor(min(ty[2], ty[3]))) + 1)
    if x1 - x0 < 12 or y1 - y0 < 12 or (x1 - x0) * (y1 - y0) * 4 < w * h:
        return 1, h - 1, 1, w - 1, False
    return y0, y1, x0, x1, _roi_all_in(W, w, h, y0, y1, x0, x1)


def _max_corner_step_px(M_new: np.ndarray, M_old: np.ndarray, cx: float, cy: float, s: float,
                        w: int, h: int) -> float:
    u_min, u_max, v_min, v_max = (0.0 - cx) / s, (w - 1.0 - cx) / s, (0.0 - cy) / s, (h - 1.0 - cy) / s
    corners = np.array([[u_min, v_min, 1.0], [u_max, v_min, 1.0], [u_max, v_max, 1.0], [u_min, v_max, 1.0]])
    p1, p0 = corners @ M_new.T, corners @ M_old.T
    if np.any(np.abs(p1[:, 2]) < 1e-6) or np.any(np.abs(p0[:, 2]) < 1e-6):
        return float("inf")
    dx, dy = (p1[:, 0] / p1[:, 2] - p0[:, 0] / p0[:, 2]) * s, (p1[:, 1] / p1[:, 2] - p0[:, 1] / p0[:, 2]) * s
    return float(np.sqrt(np.max(dx * dx + dy * dy)))


def _solve_linear(H_reg: np.ndarray, rhs: np.ndarray):
    try:
        return np.linalg.solve(H_reg, rhs)
    except np.linalg.LinAlgError:
        return None


def _solve_level(tpl: np.ndarray, src: np.ndarray, W_init: np.ndarray,
                 *, is_affine: bool, max_iter: int, eps_px: float) -> tuple[np.ndarray, float]:
    h, w = tpl.shape
    cx, cy, s, inv_s, T, T_inv = _centered_mats(w, h)
    y0, y1, x0, x1, all_in = _inscribed_roi(W_init, w, h)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return W_init.copy(), -2.0
    T0, gx_arr, gy_arr, norm_T2, j_sum, t_vec, H = _prepare_level(tpl, y0, y1, x0, x1, cx, cy, s, inv_s, is_affine)
    max_diag = float(np.max(np.diag(H))) if H.size else 0.0
    if norm_T2 <= 1e-12 or not np.isfinite(max_diag) or max_diag <= 1e-15:
        return W_init.copy(), -2.0
    H_reg = H.copy()
    H_reg[np.diag_indices_from(H_reg)] += max(1e-12, 1e-8 * max_diag)
    if (hp_base := _solve_linear(H_reg, t_vec)) is None:
        return W_init.copy(), -2.0
    A_base, M = norm_T2 - float(np.dot(t_vec, hp_base)), T @ W_init @ T_inv
    if not np.isfinite(A_base) or A_base <= 1e-12 or abs(M[2, 2]) <= 1e-9:
        return W_init.copy(), -2.0
    M /= M[2, 2]
    if is_affine:
        M[2, :] = (0.0, 0.0, 1.0)
    n_pix, best_rho, best_M, prev_rho, last_eval_M, converged = (y1 - y0) * (x1 - x0), -2.0, M.copy(), -2.0, None, False
    for it in range(max_iter):
        roi_all_in = all_in if it == 0 else _roi_all_in(T_inv @ M @ T, w, h, y0, y1, x0, x1)
        cnt, sum_iw, sum_iw2, sum_tiw, oob_t, oob_t2, raw_g, oob_j, oob_jt = _ic_pass(
            T0, gx_arr, gy_arr, src, M, y0, y1, x0, x1, cx, cy, s, inv_s, roi_all_in, is_affine)
        if cnt * 4 < n_pix:
            break
        n_f = float(cnt)
        mean_iw = sum_iw / n_f
        var_iw = sum_iw2 - sum_iw * mean_iw
        if not np.isfinite(var_iw) or var_iw <= 1e-12:
            break
        if cnt == n_pix:
            norm_T2_v, cov, j_sum_v, hp, A = norm_T2, sum_tiw, j_sum, hp_base, A_base
        else:
            sum_t_v = -oob_t
            mean_t_v = sum_t_v / n_f
            norm_T2_v = (norm_T2 - oob_t2) - sum_t_v * mean_t_v
            if not np.isfinite(norm_T2_v) or norm_T2_v <= 1e-12:
                break
            cov, j_sum_v = sum_tiw - mean_t_v * sum_iw, j_sum - oob_j
            t_vec_v = (t_vec - oob_jt) - mean_t_v * j_sum_v
            if (hp := _solve_linear(H_reg, t_vec_v)) is None:
                break
            A = norm_T2_v - float(np.dot(t_vec_v, hp))
            if not np.isfinite(A) or A <= 1e-12:
                break
        rho = cov / math.sqrt(norm_T2_v * var_iw)
        if not np.isfinite(rho):
            break
        last_eval_M = M
        if rho > best_rho:
            best_rho, best_M = rho, M.copy()
        if it >= 3 and rho < prev_rho - 2e-3:
            break
        prev_rho, g = rho, raw_g - mean_iw * j_sum_v
        if (hw := _solve_linear(H_reg, g)) is None:
            break
        lam_d = cov - float(np.dot(g, hp))
        if not np.isfinite(lam_d) or lam_d <= 1e-12 * A:
            break
        dp = (A / lam_d) * hw - hp
        M_inc = (np.array([[1.0 + dp[0], dp[2], dp[4]], [dp[1], 1.0 + dp[3], dp[5]], [0.0, 0.0, 1.0]], dtype=np.float64)
                 if is_affine else
                 np.array([[1.0 + dp[0], dp[3], dp[6]], [dp[1], 1.0 + dp[4], dp[7]], [dp[2], dp[5], 1.0]], dtype=np.float64))
        if abs(np.linalg.det(M_inc)) <= 1e-6 or (inv_inc := _solve_linear(M_inc, np.eye(3))) is None:
            break
        M_cand = M @ inv_inc
        if not np.all(np.isfinite(M_cand)) or abs(M_cand[2, 2]) <= 1e-7:
            break
        M_cand /= M_cand[2, 2]
        if is_affine:
            M_cand[2, :] = (0.0, 0.0, 1.0)
        step_px = _max_corner_step_px(M_cand, M, cx, cy, s, w, h)
        if not np.isfinite(step_px) or step_px > 0.5 * max(w, h):
            break
        M = M_cand
        if step_px < eps_px:
            converged = True
            break
    if last_eval_M is not M and abs((W_last := T_inv @ M @ T)[2, 2]) > 1e-7:
        W_last /= W_last[2, 2]
        rho_last, valid_last = _eval_rho_warped(tpl, src, W_last, y0, y1, x0, x1, _roi_all_in(W_last, w, h, y0, y1, x0, x1))
        if valid_last > 0 and (rho_last > best_rho or (converged and rho_last >= best_rho - 5e-3)):
            best_rho, best_M = rho_last, M
    W_best = T_inv @ best_M @ T
    if not np.all(np.isfinite(W_best)) or abs(W_best[2, 2]) <= 1e-7:
        return W_init.copy(), -2.0
    return W_best / W_best[2, 2], float(best_rho)


def _scale_homography(W: np.ndarray, sx: float, sy: float) -> np.ndarray:
    out = W.copy()
    out[0, 1] *= sx / sy
    out[0, 2] *= sx
    out[1, 0] *= sy / sx
    out[1, 2] *= sy
    out[2, 0] /= sx
    out[2, 1] /= sy
    return out / out[2, 2]


def _homography_plausible(W: np.ndarray, w: int, h: int) -> bool:
    if not np.all(np.isfinite(W)) or abs(W[2, 2]) <= 1e-6:
        return False
    W = W / W[2, 2]
    pts = np.array([[0.0, 0.0, 1.0], [w - 1.0, 0.0, 1.0], [w - 1.0, h - 1.0, 1.0], [0.0, h - 1.0, 1.0]]) @ W.T
    dens = pts[:, 2]
    if np.any(dens <= 0.2) or np.any(dens >= 5.0):
        return False
    px, py = pts[:, 0] / dens, pts[:, 1] / dens
    area2 = sum(px[i] * py[(i + 1) & 3] - px[(i + 1) & 3] * py[i] for i in range(4))
    img_area, det_ul = float(w * h), W[0, 0] * W[1, 1] - W[0, 1] * W[1, 0]
    return 0.1 * img_area < area2 < 10.0 * img_area and 0.1 < det_ul < 10.0


def build_ecc_pyramid(img: np.ndarray) -> list[np.ndarray]:
    """Build contiguous float32 coarsening pyramid (level 0 is full resolution)."""
    cur = np.ascontiguousarray(img, dtype=np.float32)
    pyr: list[np.ndarray] = [cur]
    for _ in range(3):
        ch, cw = cur.shape
        nh, nw = (ch + 1) // 2, (cw + 1) // 2
        if max(ch, cw) <= 192 or min(ch, cw) < 48 or min(nh, nw) < 24:
            break
        cur = np.ascontiguousarray(cv2.resize(cur, (nw, nh), interpolation=cv2.INTER_AREA))
        pyr.append(cur)
    return pyr


def _coarsest_initial_warp(tc: np.ndarray, sc: np.ndarray, native_mod,
                          W_warm: np.ndarray | None = None) -> np.ndarray:
    hc, wc = tc.shape
    W = np.eye(3, 3, dtype=np.float64)
    eval_rho = native_mod.ecc_eval_rho_warped if native_mod is not None else _eval_rho_warped
    best_rho_c, _ = eval_rho(tc, sc, W, 1, hc - 1, 1, wc - 1, True)
    if W_warm is not None:
        W_warm = np.asarray(W_warm, dtype=np.float64)
        if (np.all(np.isfinite(W_warm)) and abs(W_warm[2, 2]) > 1e-9
                and _homography_plausible(W_warm, wc, hc)):
            W_warm = W_warm / W_warm[2, 2]
            y0, y1, x0, x1, all_in = _inscribed_roi(W_warm, wc, hc)
            rho_warm, valid_warm = eval_rho(tc, sc, W_warm, y0, y1, x0, x1, all_in)
            if valid_warm > 0 and rho_warm > best_rho_c:
                best_rho_c, W = float(rho_warm), W_warm
    if best_rho_c < 0.995:
        dx, dy, response = _phase_correlate_np(tc, sc)
        if np.isfinite(dx) and np.isfinite(dy) and max(abs(dx), abs(dy)) <= 0.38 * max(wc, hc) and response > 0.02:
            for sgn in (1.0, -1.0):
                W_try = np.array([[1.0, 0.0, sgn * dx], [0.0, 1.0, sgn * dy], [0.0, 0.0, 1.0]], dtype=np.float64)
                y0, y1, x0, x1, all_in = _inscribed_roi(W_try, wc, hc)
                rho_try, valid_try = eval_rho(tc, sc, W_try, y0, y1, x0, x1, all_in)
                if valid_try > 0 and rho_try > best_rho_c + 0.005:
                    best_rho_c, W = rho_try, W_try
    return W


def _validate_and_stats(tpl: np.ndarray, src: np.ndarray, num_threads: int):
    if (not isinstance(tpl, np.ndarray) or not isinstance(src, np.ndarray)
            or tpl.ndim != 2 or src.ndim != 2 or tpl.shape != src.shape or min(tpl.shape) < 16):
        return None
    from core._native import load_native
    mod = load_native()
    native_mod = mod if (mod is not None and hasattr(mod, 'ecc_refine_pyramids')) else None
    stats = (native_mod.ecc_check_identical_and_stats(tpl, src, int(num_threads))
             if native_mod is not None else _check_identical_and_stats(tpl, src))
    return native_mod, stats


def find_transform_ecc_homography_pyramids(
    tpl_pyr: list[np.ndarray], src_pyr: list[np.ndarray], *,
    max_iter: int = 50, eps: float = 1e-4, num_threads: int = 1, _prechecked=None,
    w_init: np.ndarray | None = None, fast: bool = False, use_gpu: bool = False,
) -> tuple[float | None, np.ndarray | None]:
    """Estimate 3x3 ECC homography from prebuilt float32 pyramids.

    ``w_init`` optionally seeds the coarsest level with a full-resolution 3x3
    homography; it is compared against identity by coarsest-level rho.
    ``fast`` selects the FP32 fast path (OpenCL when ``use_gpu``, otherwise the
    native FP32 row kernels) with a clean fallback to the exact solver.
    """
    if not tpl_pyr or len(tpl_pyr) != len(src_pyr):
        return None, None
    tpl_f, src_f = tpl_pyr[0], src_pyr[0]
    checked = _prechecked or _validate_and_stats(tpl_f, src_f, num_threads)
    if checked is None:
        return None, None
    native_mod, (is_finite, is_nonflat, is_identical, rho_ident_full) = checked
    if not is_finite or not is_nonflat:
        return None, None
    if is_identical:
        return 1.0, np.eye(3, 3, dtype=np.float32)
    h, w = tpl_f.shape
    W_warm = None
    if w_init is not None:
        arr = np.asarray(w_init, dtype=np.float64)
        if arr.shape != (3, 3):
            raise ValueError("w_init must have shape (3, 3)")
        if np.all(np.isfinite(arr)) and abs(arr[2, 2]) > 1e-9:
            ch, cw = tpl_pyr[-1].shape
            W_warm = _scale_homography(arr / arr[2, 2], cw / float(w), ch / float(h))
    W, eps = _coarsest_initial_warp(tpl_pyr[-1], src_pyr[-1], native_mod, W_warm), float(eps)
    if fast:
        if use_gpu:
            try:
                from core._ecc_gpu import find_transform_ecc_homography_pyramids_gpu
                gpu_cc, gpu_W = find_transform_ecc_homography_pyramids_gpu(
                    tpl_pyr, src_pyr, max_iter=max_iter, eps=eps,
                    W_coarsest_init=W, rho_ident_full=float(rho_ident_full))
            except (ImportError, RuntimeError):
                gpu_cc = gpu_W = None
            if gpu_cc is not None and gpu_W is not None:
                return gpu_cc, gpu_W
        if native_mod is not None and hasattr(native_mod, 'ecc_refine_pyramids_fast') \
                and not str(native_mod.simd_info()).startswith('AVX2'):
            ok, final_cc, W_f32 = native_mod.ecc_refine_pyramids_fast(
                tpl_pyr, src_pyr, W, float(rho_ident_full), int(max_iter), eps, int(num_threads))
            return (float(final_cc), np.asarray(W_f32, dtype=np.float32)) if ok else (None, None)
    if native_mod is not None:
        ok, final_cc, W_f32 = native_mod.ecc_refine_pyramids(
            tpl_pyr, src_pyr, W, float(rho_ident_full), int(max_iter), eps, int(num_threads))
        return (float(final_cc), np.asarray(W_f32, dtype=np.float32)) if ok else (None, None)
    n_levels = len(tpl_pyr)
    for lvl in range(n_levels - 1, -1, -1):
        tl, sl = tpl_pyr[lvl], src_pyr[lvl]
        hl, wl = tl.shape
        W_next, _ = _solve_level(
            tl, sl, W, is_affine=lvl > 0,
            max_iter=min(max_iter, 16 if lvl == n_levels - 1 else 12) if lvl > 0 else max_iter,
            eps_px=eps * (10.0 if lvl > 0 else 2.0))
        if _homography_plausible(W_next, wl, hl):
            W = W_next
        if lvl > 0:
            hf, wf = tpl_pyr[lvl - 1].shape
            W = _scale_homography(W, wf / float(wl), hf / float(hl))
    if not _homography_plausible(W, w, h):
        return None, None
    final_cc, valid_final = _eval_rho_warped(tpl_f, src_f, W, 0, h, 0, w, _roi_all_in(W, w, h, 0, h, 0, w))
    if valid_final == 0 or not np.isfinite(final_cc):
        return None, None
    if final_cc < 0.25 or final_cc < rho_ident_full - 1e-3:
        if rho_ident_full > final_cc and rho_ident_full > 0.9999:
            return float(rho_ident_full), np.eye(3, 3, dtype=np.float32)
        return None, None
    return float(final_cc), W.astype(np.float32)


def find_transform_ecc_homography(
    tpl: np.ndarray, src: np.ndarray, *, max_iter: int = 50, eps: float = 1e-4, num_threads: int = 1,
) -> tuple[float | None, np.ndarray | None]:
    """Estimate a 3x3 homography aligning ``src`` onto ``tpl`` via ECC."""
    if (not isinstance(tpl, np.ndarray) or not isinstance(src, np.ndarray)
            or tpl.ndim != 2 or src.ndim != 2 or tpl.shape != src.shape or min(tpl.shape) < 16):
        return None, None
    tpl_f, src_f = np.ascontiguousarray(tpl, dtype=np.float32), np.ascontiguousarray(src, dtype=np.float32)
    checked = _validate_and_stats(tpl_f, src_f, num_threads)
    assert checked is not None
    _, (is_finite, is_nonflat, is_identical, _) = checked
    if not is_finite or not is_nonflat:
        return None, None
    if is_identical:
        return 1.0, np.eye(3, 3, dtype=np.float32)
    return find_transform_ecc_homography_pyramids(
        build_ecc_pyramid(tpl_f), build_ecc_pyramid(src_f),
        max_iter=max_iter, eps=eps, num_threads=num_threads, _prechecked=checked)
