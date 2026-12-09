"""OpenCL ECC solver for the homography registration path.

The template level is prepared once on the device (gradients, normalized
coordinates and the 6/8-DOF Jacobian statistics), then each inverse-composition
iteration only samples the source through the hardware bilinear sampler
(``image2d`` + ``CLK_FILTER_LINEAR``) and reduces the 6x6 / 8x8 normal equations
in double.  The tiny normal-equation system is solved on the CPU and the warp
is updated there, so a full iteration round-trips only a few hundred bytes.

Every entry point raises :class:`GpuError` when the device cannot run the
requested level; callers fall back to the CPU solver.
"""
from __future__ import annotations

from threading import Lock

import numpy as np

from fusion_methods._openfocus_gpu_base import GpuError
from utils.logging_setup import get_logger

_LOG = get_logger(__name__)
_cache_lock = Lock()
_PROGRAM_CACHE = None
_MAX_WG_PRECOMPUTE = 64
_MAX_WG_IC = 128
_MAX_PRE_THREADS = 16384
_MAX_IC_THREADS = 16384

_SOURCE = r'''
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#pragma OPENCL FP_CONTRACT OFF

#define PRECOMPUTE_K(P) (1 + 2 * (P) + (P) * ((P) + 1) / 2)
#define IC_K(P) (6 + 3 * (P))

__kernel void k_ecc_precompute(
    __global const float* tpl, const int tw, const int th,
    __global float* t0_buf, __global float* gx_buf, __global float* gy_buf,
    __global double* partial,
    const int y0, const int x0, const int rh, const int rw,
    const double cx, const double cy, const double inv_s,
    const double mean_t, const double g_scale,
    const int P, const int sample_step)
{
    const int tid = get_local_id(0);
    const int wg = get_local_size(0);
    const int gid = get_group_id(0);
    const int lid = gid * wg + tid;
    const int K = PRECOMPUTE_K(8);
    __local double lred[PRECOMPUTE_K(8) * 64];

    double priv[PRECOMPUTE_K(8)];
    for (int k = 0; k < K; ++k) priv[k] = 0.0;

    for (int idx = lid; idx < rh * rw; idx += get_global_size(0)) {
        const int ry = idx / rw;
        const int rx = idx - ry * rw;
        const int y = y0 + ry, x = x0 + rx;
        const double v = ((double)y - cy) * inv_s;
        const double u = ((double)x - cx) * inv_s;

        const int row = y * tw;
        const double t0 = (double)tpl[row + x] - mean_t;
        const double tl = tpl[row - tw + x - 1], tc = tpl[row - tw + x], tr = tpl[row - tw + x + 1];
        const double ml = tpl[row + x - 1], mr = tpl[row + x + 1];
        const double bl = tpl[row + tw + x - 1], bc = tpl[row + tw + x], br = tpl[row + tw + x + 1];
        const double gx = ((tr + 2.0 * mr + br) - (tl + 2.0 * ml + bl)) * g_scale;
        const double gy = ((bl + 2.0 * bc + br) - (tl + 2.0 * tc + tr)) * g_scale;

        t0_buf[ry * rw + rx] = (float)t0;
        gx_buf[ry * rw + rx] = (float)gx;
        gy_buf[ry * rw + rx] = (float)gy;

        double J[8];
        J[0] = gx * u; J[1] = gy * u; J[2] = gx * v; J[3] = gy * v;
        J[4] = gx;     J[5] = gy;
        if (P == 6) {
            J[6] = 0.0; J[7] = 0.0;
        } else {
            const double guv = gx * u + gy * v;
            J[2] = -u * guv; J[3] = gx * v; J[4] = gy * v; J[5] = -v * guv; J[6] = gx; J[7] = gy;
        }
        priv[0] += t0 * t0;
        for (int r = 0; r < 8; ++r) {
            if (r < P) {
                priv[1 + r] += J[r];
                priv[1 + 8 + r] += J[r] * t0;
            }
        }
        if ((ry % sample_step) == 0 && ((rx & 1) == 0 || sample_step == 1)) {
            int hidx = 1 + 16;
            for (int r = 0; r < 8; ++r)
                for (int c = r; c < 8; ++c) {
                    if (r < P && c < P) priv[hidx] += J[r] * J[c];
                    ++hidx;
                }
        }
    }

    for (int k = 0; k < K; ++k) lred[k * wg + tid] = priv[k];
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = wg >> 1; stride > 0; stride >>= 1) {
        if (tid < stride)
            for (int k = 0; k < K; ++k) lred[k * wg + tid] += lred[k * wg + tid + stride];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (tid == 0)
        for (int k = 0; k < K; ++k) partial[gid * K + k] = lred[k * wg];
}

__kernel void k_ecc_ic_step(
    __read_only image2d_t src_img,
    sampler_t smp,
    __global const float* t0_buf, __global const float* gx_buf, __global const float* gy_buf,
    __global double* partial,
    const int y0, const int x0, const int rh, const int rw,
    const int img_w, const int img_h,
    const double cx, const double cy, const double s, const double inv_s,
    const double m00, const double m01, const double m02,
    const double m10, const double m11, const double m12,
    const double m20, const double m21, const double m22,
    const int P, const int all_in)
{
    const int tid = get_local_id(0);
    const int wg = get_local_size(0);
    const int gid = get_group_id(0);
    const int lid = gid * wg + tid;
    const int K = IC_K(8);
    __local double lred[IC_K(8) * 128];

    double priv[IC_K(8)];
    for (int k = 0; k < K; ++k) priv[k] = 0.0;

    for (int idx = lid; idx < rh * rw; idx += get_global_size(0)) {
        const int ry = idx / rw;
        const int rx = idx - ry * rw;
        const float v = ((float)(y0 + ry) - (float)cy) * (float)inv_s;
        const float u = ((float)(x0 + rx) - (float)cx) * (float)inv_s;
        const float w_max = (float)(img_w - 1);
        const float h_max = (float)(img_h - 1);
        const float m00f = (float)m00, m01f = (float)m01, m02f = (float)m02;
        const float m10f = (float)m10, m11f = (float)m11, m12f = (float)m12;
        const float m20f = (float)m20, m21f = (float)m21, m22f = (float)m22;
        const float sf = (float)s, cxf = (float)cx, cyf = (float)cy;

        float sx, sy, den = 1.0f;
        if (P == 6) {
            sx = (m00f * u + m01f * v + m02f) * sf + cxf;
            sy = (m10f * u + m11f * v + m12f) * sf + cyf;
        } else {
            den = m20f * u + m21f * v + m22f;
            sx = ((m00f * u + m01f * v + m02f) * sf + cxf * den) / den;
            sy = ((m10f * u + m11f * v + m12f) * sf + cyf * den) / den;
        }
        bool valid = all_in != 0;
        if (!valid) {
            if (P == 8 && !(den > 1e-7f)) valid = false;
            else valid = (sx >= 0.0f && sx <= w_max && sy >= 0.0f && sy <= h_max);
        }

        const float2 coord = (float2)(sx + 0.5f, sy + 0.5f);
        const float iw = read_imagef(src_img, smp, coord).x;
        const int pos = ry * rw + rx;
        const float t0 = t0_buf[pos];
        const float gx = gx_buf[pos];
        const float gy = gy_buf[pos];
        float J[8];
        if (valid) {
            const float gxw = gx * iw;
            const float gyw = gy * iw;
            priv[0] += (double)iw;
            priv[1] += (double)iw * (double)iw;
            priv[2] += (double)t0 * (double)iw;
            J[0] = gxw * u; J[1] = gyw * u; J[2] = gxw * v; J[3] = gyw * v;
            J[4] = gxw;     J[5] = gyw;
            if (P == 6) {
                J[6] = 0.0f; J[7] = 0.0f;
            } else {
                const float guvw = gxw * u + gyw * v;
                J[2] = -u * guvw; J[3] = gxw * v; J[4] = gyw * v; J[5] = -v * guvw; J[6] = gxw; J[7] = gyw;
            }
            for (int k = 0; k < 8; ++k) if (k < P) priv[4 + k] += (double)J[k];
            priv[3] += 1.0;
        } else {
            J[0] = gx * u; J[1] = gy * u; J[2] = gx * v; J[3] = gy * v;
            J[4] = gx;     J[5] = gy;
            if (P == 6) {
                J[6] = 0.0f; J[7] = 0.0f;
            } else {
                const float guv = gx * u + gy * v;
                J[2] = -u * guv; J[3] = gx * v; J[4] = gy * v; J[5] = -v * guv; J[6] = gx; J[7] = gy;
            }
            priv[12] += (double)t0;
            priv[13] += (double)t0 * (double)t0;
            for (int k = 0; k < 8; ++k) if (k < P) {
                priv[14 + k] += (double)J[k];
                priv[22 + k] += (double)J[k] * (double)t0;
            }
        }
    }

    for (int k = 0; k < K; ++k) lred[k * wg + tid] = priv[k];
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = wg >> 1; stride > 0; stride >>= 1) {
        if (tid < stride)
            for (int k = 0; k < K; ++k) lred[k * wg + tid] += lred[k * wg + tid + stride];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (tid == 0)
        for (int k = 0; k < K; ++k) partial[gid * K + k] = lred[k * wg];
}

__kernel void k_ecc_reduce(
    __global const double* partial,
    __global double* out,
    const int groups, const int K)
{
    const int k = get_global_id(0);
    double acc = 0.0;
    for (int g = 0; g < groups; ++g) acc += partial[g * K + k];
    out[k] = acc;
}
'''


def _opencl_device():
    import pyopencl as cl
    from fusion_methods._openfocus_gpu import _device

    device = _device(cl)
    if device is None:
        raise GpuError('No available OpenCL GPU')
    return cl, device


def _get_or_build_program(cl, device):
    global _PROGRAM_CACHE
    from fusion_methods._openfocus_gpu import (
        _build_cached_program, _device_cache_key, _get_shared_context,
    )
    key = _device_cache_key(device)
    with _cache_lock:
        context = _get_shared_context(cl, device)
        if _PROGRAM_CACHE is not None and _PROGRAM_CACHE[0] == key and _PROGRAM_CACHE[1] is context:
            program = _PROGRAM_CACHE[2]
        else:
            program = _build_cached_program(cl, device, context, _SOURCE)
            _PROGRAM_CACHE = (key, context, program)
    # A queue and its kernel objects are per-thread so independent frame pairs
    # can overlap on the device instead of serializing behind one shared queue.
    queue = cl.CommandQueue(context, device=device)
    kernels = {'precompute': cl.Kernel(program, 'k_ecc_precompute'),
               'ic_step': cl.Kernel(program, 'k_ecc_ic_step'),
               'reduce': cl.Kernel(program, 'k_ecc_reduce')}
    return queue, context, kernels


def _invalidate_program_cache(context=None):
    global _PROGRAM_CACHE
    from fusion_methods._openfocus_gpu import _invalidate_shared_context
    with _cache_lock:
        _PROGRAM_CACHE = None
        _invalidate_shared_context(context)


def gpu_available() -> bool:
    try:
        _opencl_device()
        return True
    except Exception:
        return False


class _Workspace:
    """Per-call device buffers, sized for the current pyramid level."""

    def __init__(self, cl, context, queue, kernels):
        self._cl, self._context, self._queue, self._kernels = cl, context, queue, kernels
        self._buffers = {}
        self._sampler = cl.Sampler(
            context, False, cl.addressing_mode.CLAMP_TO_EDGE, cl.filter_mode.LINEAR)

    def _buf(self, key, nbytes, flags=None):
        buf = self._buffers.get(key)
        if buf is None or getattr(buf, 'size', 0) < nbytes:
            from fusion_methods._openfocus_gpu_base import _release_buffers
            if buf is not None:
                _release_buffers(buf)
            flags = flags or self._cl.mem_flags.READ_WRITE
            buf = self._cl.Buffer(self._context, flags, nbytes)
            self._buffers[key] = buf
        return buf

    def close(self):
        from fusion_methods._openfocus_gpu_base import _release_buffers
        _release_buffers(list(self._buffers.values()))
        self._buffers.clear()

    def _reduce(self, K, part_buf, groups):
        cl, q = self._cl, self._queue
        out_buf = self._buf('out', K * 8)
        self._kernels['reduce'](q, (K,), None, part_buf, out_buf, np.int32(groups), np.int32(K))
        out_host = np.empty(K, np.float64)
        cl.enqueue_copy(q, out_host, out_buf, is_blocking=True)
        return out_host

    def precompute(self, tpl, y0, y1, x0, x1, mean_t, g_scale, cx, cy, inv_s, P):
        cl, q = self._cl, self._queue
        rh, rw = y1 - y0, x1 - x0
        n = rh * rw
        wg = min(_MAX_WG_PRECOMPUTE, max(1, n))
        groups = max(1, min((n + wg - 1) // wg, _MAX_PRE_THREADS // wg))
        K = 1 + 2 * 8 + 8 * 9 // 2
        tpl_buf = self._buf('tpl', tpl.nbytes, cl.mem_flags.READ_ONLY)
        cl.enqueue_copy(q, tpl_buf, tpl.reshape(-1), is_blocking=False)
        t0_buf = self._buf('t0', n * 4)
        gx_buf = self._buf('gx', n * 4)
        gy_buf = self._buf('gy', n * 4)
        part_buf = self._buf('pre_part', groups * K * 8)
        stride2 = rh >= 64 and rw >= 64
        self._kernels['precompute'](
            q, (groups * wg,), (wg,), tpl_buf, np.int32(tpl.shape[1]), np.int32(tpl.shape[0]),
            t0_buf, gx_buf, gy_buf, part_buf,
            np.int32(y0), np.int32(x0), np.int32(rh), np.int32(rw),
            np.float64(cx), np.float64(cy), np.float64(inv_s),
            np.float64(mean_t), np.float64(g_scale), np.int32(P), np.int32(2 if stride2 else 1))
        acc = self._reduce(K, part_buf, groups)
        H_tri = acc[17:]
        h_scale = 4.0 if stride2 else 1.0
        inv_n = 1.0 / n
        H = np.zeros((P, P), np.float64)
        for r in range(P):
            for c in range(r, P):
                hidx = 8 * r - r * (r - 1) // 2 + (c - r)
                val = H_tri[hidx] * h_scale - acc[1 + r] * acc[1 + c] * inv_n
                H[r, c] = H[c, r] = val
        return {'T0': t0_buf, 'gx': gx_buf, 'gy': gy_buf, 'rw': rw, 'rh': rh,
                'norm_T2': float(acc[0]), 'j_sum': acc[1:1 + P].copy(),
                't_vec': acc[9:9 + P].copy(), 'H': H}

    def ic_step(self, img, prep, M, y0, x0, cx, cy, s, inv_s, P, all_in):
        cl, q = self._cl, self._queue
        rh, rw = prep['rh'], prep['rw']
        n = rh * rw
        wg = min(_MAX_WG_IC, max(1, n))
        groups = max(1, min((n + wg - 1) // wg, _MAX_IC_THREADS // wg))
        K = 6 + 3 * 8
        part_buf = self._buf('ic_part', groups * K * 8)
        self._kernels['ic_step'](
            q, (groups * wg,), (wg,), img, self._sampler, prep['T0'], prep['gx'], prep['gy'], part_buf,
            np.int32(y0), np.int32(x0), np.int32(rh), np.int32(rw),
            np.int32(img.shape[1]), np.int32(img.shape[0]),
            np.float64(cx), np.float64(cy), np.float64(s), np.float64(inv_s),
            *(np.float64(v) for v in M.ravel()), np.int32(P), np.int32(1 if all_in else 0))
        acc = self._reduce(K, part_buf, groups)
        return {'sum_iw': float(acc[0]), 'sum_iw2': float(acc[1]), 'sum_tiw': float(acc[2]),
                'oob_t': float(acc[12]), 'oob_t2': float(acc[13]),
                'cnt': int(round(acc[3])), 'raw_g': acc[4:4 + P].copy(),
                'oob_j': acc[14:14 + P].copy(), 'oob_jt': acc[22:22 + P].copy()}


def _solve_linear(A, b):
    try:
        return np.linalg.solve(np.asarray(A, np.float64), np.asarray(b, np.float64))
    except np.linalg.LinAlgError:
        return None


def _solve_level_gpu(ws, img_buf, tpl, src, W_init, P, max_iter, eps_px):
    from core import _ecc_native as cpu

    h, w = tpl.shape
    cx, cy, s, inv_s, T, T_inv = cpu._centered_mats(w, h)
    y0, y1, x0, x1, all_in = cpu._inscribed_roi(W_init, w, h)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None, -2.0

    roi = tpl[y0:y1, x0:x1]
    mean_t = float(np.sum(roi, dtype=np.float64) / roi.size)
    prep = ws.precompute(np.ascontiguousarray(tpl), y0, y1, x0, x1, mean_t, s * 0.125, cx, cy, inv_s, P)
    if prep['norm_T2'] <= 1e-12:
        return None, -2.0
    max_diag = float(np.max(np.diag(prep['H'])))
    if not np.isfinite(max_diag) or max_diag <= 1e-15:
        return None, -2.0
    H_reg = prep['H'].copy()
    reg = max(1e-12, 1e-8 * max_diag)
    H_reg[np.diag_indices(P)] += reg
    hp_base = _solve_linear(H_reg, prep['t_vec'])
    if hp_base is None:
        return None, -2.0
    A_base = prep['norm_T2'] - float(prep['t_vec'] @ hp_base)
    if not np.isfinite(A_base) or A_base <= 1e-12:
        return None, -2.0

    tmp = T @ W_init
    M = tmp @ T_inv
    if abs(M[2, 2]) <= 1e-9:
        return None, -2.0
    M = M / M[2, 2]
    if P == 6:
        M[2, :] = (0.0, 0.0, 1.0)

    n_pix = float((y1 - y0) * (x1 - x0))
    best_rho, best_M, prev_rho = -2.0, M.copy(), -2.0
    eval_matches_M, converged = False, False
    for it in range(max_iter):
        iter_all_in = all_in if it == 0 else cpu._roi_all_in(T_inv @ M @ T, w, h, y0, y1, x0, x1)
        acc = ws.ic_step(img_buf, prep, M, y0, x0, cx, cy, s, inv_s, P, iter_all_in)
        if acc['cnt'] * 4 < n_pix or acc['cnt'] <= 0:
            break
        n_f = float(acc['cnt'])
        mean_iw = acc['sum_iw'] / n_f
        var_iw = acc['sum_iw2'] - acc['sum_iw'] * mean_iw
        if not np.isfinite(var_iw) or var_iw <= 1e-12:
            break
        norm_T2_v, cov = prep['norm_T2'], acc['sum_tiw']
        A = A_base
        if acc['cnt'] == int(n_pix):
            j_sum_v, hp = prep['j_sum'], hp_base
        else:
            sum_t_v = -acc['oob_t']
            mean_t_v = sum_t_v / n_f
            norm_T2_v = (prep['norm_T2'] - acc['oob_t2']) - sum_t_v * mean_t_v
            if not np.isfinite(norm_T2_v) or norm_T2_v <= 1e-12:
                break
            cov = acc['sum_tiw'] - mean_t_v * acc['sum_iw']
            j_sum_v = prep['j_sum'] - acc['oob_j']
            t_vec_v = (prep['t_vec'] - acc['oob_jt']) - mean_t_v * j_sum_v
            hp = _solve_linear(H_reg, t_vec_v)
            if hp is None:
                break
            A = norm_T2_v - float(t_vec_v @ hp)
            if not np.isfinite(A) or A <= 1e-12:
                break
        rho = cov / np.sqrt(norm_T2_v * var_iw)
        if not np.isfinite(rho):
            break
        eval_matches_M = True
        if rho > best_rho:
            best_rho, best_M = float(rho), M.copy()
        if it >= 3 and rho < prev_rho - 2e-3:
            break
        prev_rho = rho
        g = acc['raw_g'] - mean_iw * j_sum_v
        hw = _solve_linear(H_reg, g)
        if hw is None:
            break
        lam_d = cov - float(g @ hp)
        if not np.isfinite(lam_d) or lam_d <= 1e-12 * A:
            break
        lam = A / lam_d
        dp = lam * hw - hp
        M_inc = np.eye(3)
        if P == 6:
            M_inc[0, 0] += dp[0]; M_inc[0, 1] = dp[2]; M_inc[0, 2] = dp[4]
            M_inc[1, 0] = dp[1]; M_inc[1, 1] += dp[3]; M_inc[1, 2] = dp[5]
        else:
            M_inc[0, 0] += dp[0]; M_inc[0, 1] = dp[3]; M_inc[0, 2] = dp[6]
            M_inc[1, 0] = dp[1]; M_inc[1, 1] += dp[4]; M_inc[1, 2] = dp[7]
            M_inc[2, 0] = dp[2]; M_inc[2, 1] = dp[5]
        try:
            M_cand = M @ np.linalg.inv(M_inc)
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(M_cand)) or abs(M_cand[2, 2]) <= 1e-7:
            break
        M_cand = M_cand / M_cand[2, 2]
        if P == 6:
            M_cand[2, :] = (0.0, 0.0, 1.0)
        step_px = cpu._max_corner_step_px(M_cand, M, cx, cy, s, w, h)
        if not np.isfinite(step_px) or step_px > 0.5 * max(w, h):
            break
        M = M_cand
        eval_matches_M = False
        if step_px < eps_px:
            converged = True
            break

    if not eval_matches_M:
        W_last = T_inv @ M @ T
        if abs(W_last[2, 2]) > 1e-7:
            W_last = W_last / W_last[2, 2]
            last_all_in = cpu._roi_all_in(W_last, w, h, y0, y1, x0, x1)
            rho_last, valid_last = cpu._eval_rho_warped(
                tpl, src, W_last, y0, y1, x0, x1, last_all_in)
            if valid_last > 0 and (rho_last > best_rho or (converged and rho_last >= best_rho - 5e-3)):
                best_rho, best_M = float(rho_last), M.copy()

    W_best = T_inv @ best_M @ T
    if not np.all(np.isfinite(W_best)) or abs(W_best[2, 2]) <= 1e-7:
        return None, -2.0
    return W_best / W_best[2, 2], best_rho


def find_transform_ecc_homography_pyramids_gpu(
    tpl_pyr: list[np.ndarray], src_pyr: list[np.ndarray], *,
    max_iter: int = 50, eps: float = 1e-4,
    W_coarsest_init: np.ndarray | None = None, rho_ident_full: float | None = None,
) -> tuple[float | None, np.ndarray | None]:
    """GPU variant of :func:`core._ecc_native.find_transform_ecc_homography_pyramids`.

    Raises :class:`GpuError` when the device cannot build or run the kernels.
    """
    from core import _ecc_native as cpu

    if not tpl_pyr or len(tpl_pyr) != len(src_pyr):
        return None, None
    tpl_f, src_f = tpl_pyr[0], src_pyr[0]
    h, w = tpl_f.shape
    if W_coarsest_init is not None:
        W = np.asarray(W_coarsest_init, dtype=np.float64).copy()
        if rho_ident_full is None:
            rho_ident_full = 0.0
    else:
        checked = cpu._validate_and_stats(tpl_f, src_f, 1)
        if checked is None:
            return None, None
        native_mod, (is_finite, is_nonflat, is_identical, rho_ident) = checked
        if not is_finite or not is_nonflat:
            return None, None
        if is_identical:
            return 1.0, np.eye(3, dtype=np.float32)
        rho_ident_full = rho_ident
        W = cpu._coarsest_initial_warp(tpl_pyr[-1], src_pyr[-1], native_mod)
    n_levels = len(tpl_pyr)
    try:
        cl, device = _opencl_device()
        queue, context, kernels = _get_or_build_program(cl, device)
        ws = _Workspace(cl, context, queue, kernels)
        try:
            for lvl in range(n_levels - 1, -1, -1):
                tl, sl = tpl_pyr[lvl], src_pyr[lvl]
                hl, wl = tl.shape
                P = 6 if lvl > 0 else 8
                lvl_iter = min(max_iter, (16 if lvl == n_levels - 1 else 12)) if lvl > 0 else max_iter
                lvl_eps = eps * (10.0 if lvl > 0 else 2.0)
                fmt = cl.ImageFormat(cl.channel_order.R, cl.channel_type.FLOAT)
                img = cl.Image(context, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, fmt,
                               shape=(sl.shape[1], sl.shape[0]), hostbuf=np.ascontiguousarray(sl))
                try:
                    W_next, _rho = _solve_level_gpu(ws, img, tl, sl, W, P, lvl_iter, lvl_eps)
                finally:
                    img.release()
                if W_next is not None and cpu._homography_plausible(W_next, wl, hl):
                    W = W_next
                if lvl > 0:
                    hf, wf = tpl_pyr[lvl - 1].shape
                    W = cpu._scale_homography(W, wf / float(wl), hf / float(hl))
        finally:
            ws.close()
    except GpuError:
        raise
    except Exception as exc:
        raise GpuError('OpenCL ECC failed') from exc

    if not cpu._homography_plausible(W, w, h):
        return None, None
    final_cc, valid_final = cpu._eval_rho_warped(
        tpl_f, src_f, W, 0, h, 0, w, cpu._roi_all_in(W, w, h, 0, h, 0, w))
    if valid_final == 0 or not np.isfinite(final_cc):
        return None, None
    if final_cc < 0.25 or final_cc < rho_ident_full - 1e-3:
        if rho_ident_full > final_cc and rho_ident_full > 0.9999:
            return float(rho_ident_full), np.eye(3, dtype=np.float32)
        return None, None
    return float(final_cc), W.astype(np.float32)
