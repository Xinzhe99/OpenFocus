"""Exact CPU kernels for Guided Filter fusion.

Every public kernel dispatches to the C++ ``core._openfocus_native`` GFF
kernels (``of_gff_*`` exports) when the native extension is built, and to
the reference kernel bodies below otherwise, mirroring the dispatch tiering
of fusion_methods/_gfg_kernels.py.
"""
import numpy as np

from core import _native
from core.resource_policy import ResourceLimitError

try:
    from fusion_methods._depth_kernel import NUMBA_AVAILABLE as _NUMBA_OK
    from fusion_methods._depth_kernel import njit
except (ImportError, ResourceLimitError):
    # No compiler runtime, or its startup memory admission was refused: the
    # kernels stay plain functions and the native or Python tier carries
    # every call.
    _NUMBA_OK = False

    def njit(*args, **kwargs):
        """Identity decorator keeping kernel bodies defined without numba."""
        if len(args) == 1 and not kwargs and callable(args[0]):
            return args[0]
        return lambda function: function

from fusion_methods._gfg_kernels import _norm_px, _reflect, _reflect101, active_bboxes_i32_rows

active_bboxes_rows = active_bboxes_i32_rows


# --------------------------------------------------------------------------
# Reference tier: exact kernels, unchanged from the original Guided Filter
# port. Numba compiles them when available; plain Python runs them otherwise.
# --------------------------------------------------------------------------

@njit(nogil=True)
def _njit_sum_to_f32_rows(raw, lut, mode, out, y0, y1):
    """Sum normalized BGR channels of 2D/3-ch/4-ch rows [y0:y1] into out."""
    w = out.shape[1]
    u16_scale, inv255 = np.float32(255.0 / 65535.0), np.float32(255.0)
    if raw.ndim == 2:
        for y in range(y0, y1):
            for x in range(w):
                v = _norm_px(raw[y, x], lut, mode, u16_scale, inv255)
                out[y, x] = (v + v) + v
    else:
        for y in range(y0, y1):
            for x in range(w):
                b = _norm_px(raw[y, x, 0], lut, mode, u16_scale, inv255)
                g = _norm_px(raw[y, x, 1], lut, mode, u16_scale, inv255)
                r = _norm_px(raw[y, x, 2], lut, mode, u16_scale, inv255)
                out[y, x] = (b + g) + r


@njit(nogil=True)
def _njit_prep_bgr_roi_rows(raw, lut, mode, out, roi_y0, roi_x0, ry0, ry1):
    """Convert ROI rows [ry0:ry1] to float32 [0, 1] BGR."""
    rw = out.shape[1]
    u16_scale, inv255 = np.float32(255.0 / 65535.0), np.float32(255.0)
    if raw.ndim == 2:
        for ry in range(ry0, ry1):
            sy = roi_y0 + ry
            for rx in range(rw):
                v = _norm_px(raw[sy, roi_x0 + rx], lut, mode, u16_scale, inv255)
                out[ry, rx, 0] = out[ry, rx, 1] = out[ry, rx, 2] = v
    else:
        for ry in range(ry0, ry1):
            sy = roi_y0 + ry
            for rx in range(rw):
                sx = roi_x0 + rx
                for c in range(3):
                    out[ry, rx, c] = _norm_px(raw[sy, sx, c], lut, mode, u16_scale, inv255)


@njit(nogil=True)
def _njit_argmax_update_rows(sal, best, max_indices, k, start, stop):
    """Update winner index using strict `>` to preserve first-frame ties."""
    width = sal.shape[1]
    for y in range(start, stop):
        for x in range(width):
            val = sal[y, x]
            if val > best[y, x]:
                best[y, x] = val
                max_indices[y, x] = k


@njit(nogil=True)
def _box3_step_row_roi(img_roi, sy_local, xidx_local, k, rw,
                       p0, p1, p2, ring, slot, csum, replace):
    a0 = a1 = a2 = 0.0
    p0[0] = p1[0] = p2[0] = 0.0
    for i in range(xidx_local.size):
        xx = xidx_local[i]
        a0 += float(img_roi[sy_local, xx, 0])
        a1 += float(img_roi[sy_local, xx, 1])
        a2 += float(img_roi[sy_local, xx, 2])
        p0[i + 1], p1[i + 1], p2[i + 1] = a0, a1, a2
    for ix in range(rw):
        s0, s1, s2 = p0[ix + k] - p0[ix], p1[ix + k] - p1[ix], p2[ix + k] - p2[ix]
        csum[ix, 0] += s0 - ring[slot, ix, 0] if replace else s0
        csum[ix, 1] += s1 - ring[slot, ix, 1] if replace else s1
        csum[ix, 2] += s2 - ring[slot, ix, 2] if replace else s2
        ring[slot, ix, 0], ring[slot, ix, 1], ring[slot, ix, 2] = s0, s1, s2


@njit(nogil=True)
def _njit_box3_exact_region_roi_rows(img_roi, full_h, full_w, roi_y0, roi_x0,
                                     rad, y0, x0, rw, out, ry_start, ry_stop):
    """Exact cv2.blur(..., BORDER_REFLECT) for rows [ry_start:ry_stop] of [y0:y1, x0:x1]."""
    if ry_start >= ry_stop:
        return
    if rad <= 0:
        for ry in range(ry_start, ry_stop):
            sy = y0 + ry - roi_y0
            for rx in range(rw):
                sx = x0 + rx - roi_x0
                for c in range(3):
                    out[ry, rx, c] = img_roi[sy, sx, c]
        return
    k = 2 * rad + 1
    inv = 1.0 / (k * k)
    ring = np.empty((k, rw, 3), np.float64)
    csum = np.zeros((rw, 3), np.float64)
    p0, p1, p2 = np.empty(rw + k, np.float64), np.empty(rw + k, np.float64), np.empty(rw + k, np.float64)
    xidx_local = np.empty(rw + 2 * rad, np.int32)
    for i in range(rw + 2 * rad):
        xidx_local[i] = _reflect(x0 + i - rad, full_w) - roi_x0
    head = 0
    for ry in range(ry_start, ry_stop):
        if ry == ry_start:
            for d in range(-rad, rad + 1):
                _box3_step_row_roi(img_roi, _reflect(y0 + ry_start + d, full_h) - roi_y0,
                                   xidx_local, k, rw, p0, p1, p2, ring, d + rad, csum, False)
        else:
            _box3_step_row_roi(img_roi, _reflect(y0 + ry + rad, full_h) - roi_y0,
                               xidx_local, k, rw, p0, p1, p2, ring, head, csum, True)
            head = (head + 1) if head + 1 < k else 0
        for ix in range(rw):
            for c in range(3):
                out[ry, ix, c] = np.float32(csum[ix, c] * inv)


@njit(nogil=True)
def _gf_stage1_row_roi(gray_roi, max_indices, frame_k, sy_global, roi_y0, roi_x0,
                       xidx_global, k, aw, pI, pp, pIp, pII, ring4, slot, csum4, replace):
    aI = ap = aIp = aII = 0.0
    pI[0] = pp[0] = pIp[0] = pII[0] = 0.0
    sy_local = sy_global - roi_y0
    for i in range(xidx_global.size):
        gx = xidx_global[i]
        iv = gray_roi[sy_local, gx - roi_x0]
        aI += float(iv)
        aII += float(iv * iv)
        if max_indices[sy_global, gx] == frame_k:
            ap += 1.0
            aIp += float(iv)
        pI[i + 1], pp[i + 1], pIp[i + 1], pII[i + 1] = aI, ap, aIp, aII
    for ix in range(aw):
        s0, s1 = pI[ix + k] - pI[ix], pp[ix + k] - pp[ix]
        s2, s3 = pIp[ix + k] - pIp[ix], pII[ix + k] - pII[ix]
        csum4[ix, 0] += s0 - ring4[slot, ix, 0] if replace else s0
        csum4[ix, 1] += s1 - ring4[slot, ix, 1] if replace else s1
        csum4[ix, 2] += s2 - ring4[slot, ix, 2] if replace else s2
        csum4[ix, 3] += s3 - ring4[slot, ix, 3] if replace else s3
        ring4[slot, ix, 0], ring4[slot, ix, 1] = s0, s1
        ring4[slot, ix, 2], ring4[slot, ix, 3] = s2, s3


@njit(nogil=True)
def _gf_stage1_emit_ab(csum4, inv, eps32, aw, a_buf, b_buf, row_out):
    zero = np.float32(0.0)
    for ix in range(aw):
        sp = csum4[ix, 1]
        if sp == 0.0:
            a_buf[row_out, ix] = b_buf[row_out, ix] = zero
        else:
            mI, mp = np.float32(csum4[ix, 0] * inv), np.float32(sp * inv)
            mIp, mII = np.float32(csum4[ix, 2] * inv), np.float32(csum4[ix, 3] * inv)
            a = (mIp - mI * mp) / ((mII - mI * mI) + eps32)
            a_buf[row_out, ix] = a
            b_buf[row_out, ix] = mp - a * mI


@njit(nogil=True)
def _njit_gf_stage1_roi_rows(gray_roi, max_indices, frame_k, rad, eps, full_h, full_w,
                             roi_y0, roi_x0, ay0, ax0, aw, a_buf, b_buf, ry_start, ry_stop):
    """Exact Stage-1 guided-filter (a, b) for rows [ry_start:ry_stop] of [ay0:ay1, ax0:ax1]."""
    if ry_start >= ry_stop:
        return
    k = 2 * rad + 1
    inv, eps32 = 1.0 / (k * k), np.float32(eps)
    ring4 = np.empty((k, aw, 4), np.float64)
    csum4 = np.zeros((aw, 4), np.float64)
    pI, pp = np.empty(aw + k, np.float64), np.empty(aw + k, np.float64)
    pIp, pII = np.empty(aw + k, np.float64), np.empty(aw + k, np.float64)
    xidx_global = np.empty(aw + 2 * rad, np.int32)
    for i in range(aw + 2 * rad):
        xidx_global[i] = _reflect101(ax0 + i - rad, full_w)
    head = 0
    for ry in range(ry_start, ry_stop):
        if ry == ry_start:
            for d in range(-rad, rad + 1):
                _gf_stage1_row_roi(
                    gray_roi, max_indices, frame_k, _reflect101(ay0 + ry_start + d, full_h),
                    roi_y0, roi_x0, xidx_global, k, aw, pI, pp, pIp, pII, ring4, d + rad, csum4, False)
        else:
            _gf_stage1_row_roi(
                gray_roi, max_indices, frame_k, _reflect101(ay0 + ry + rad, full_h),
                roi_y0, roi_x0, xidx_global, k, aw, pI, pp, pIp, pII, ring4, head, csum4, True)
            head = (head + 1) if head + 1 < k else 0
        _gf_stage1_emit_ab(csum4, inv, eps32, aw, a_buf, b_buf, ry)


@njit(nogil=True)
def _gf_stage2_row(a_buf, b_buf, active_row, ry, xloc, k, qw, pa, pb, ring2, slot, csum2, replace):
    if active_row:
        aa = ab = 0.0
        pa[0] = pb[0] = 0.0
        for i in range(xloc.size):
            lx = xloc[i]
            if lx >= 0:
                aa += float(a_buf[ry, lx])
                ab += float(b_buf[ry, lx])
            pa[i + 1], pb[i + 1] = aa, ab
        for ix in range(qw):
            sa, sb = pa[ix + k] - pa[ix], pb[ix + k] - pb[ix]
            csum2[ix, 0] += (sa - ring2[slot, ix, 0]) if replace else sa
            csum2[ix, 1] += (sb - ring2[slot, ix, 1]) if replace else sb
            ring2[slot, ix, 0], ring2[slot, ix, 1] = sa, sb
    else:
        for ix in range(qw):
            if replace:
                csum2[ix, 0] -= ring2[slot, ix, 0]
                csum2[ix, 1] -= ring2[slot, ix, 1]
            ring2[slot, ix, 0] = ring2[slot, ix, 1] = 0.0


@njit(nogil=True)
def _njit_gf_stage2_roi_rows(gray_roi, a_buf, b_buf, rad, full_h, full_w, roi_y0, roi_x0,
                             ay0, ay1, ax0, ax1, qy0, qx0, qw, q_out, ry_start, ry_stop):
    """Exact Stage-2 guided-filter weight q for rows [ry_start:ry_stop] of [qy0:qy1, qx0:qx1]."""
    if ry_start >= ry_stop:
        return
    k = 2 * rad + 1
    inv = 1.0 / (k * k)
    ring2, csum2 = np.empty((k, qw, 2), np.float64), np.zeros((qw, 2), np.float64)
    pa, pb = np.empty(qw + k, np.float64), np.empty(qw + k, np.float64)
    xloc = np.empty(qw + 2 * rad, np.int32)
    for i in range(qw + 2 * rad):
        fx = _reflect101(qx0 + i - rad, full_w)
        xloc[i] = fx - ax0 if (ax0 <= fx < ax1) else -1
    gx_off, head = qx0 - roi_x0, 0
    for ry_q in range(ry_start, ry_stop):
        if ry_q == ry_start:
            for d in range(-rad, rad + 1):
                fy = _reflect101(qy0 + ry_start + d, full_h)
                active = ay0 <= fy < ay1
                _gf_stage2_row(a_buf, b_buf, active, fy - ay0 if active else 0,
                               xloc, k, qw, pa, pb, ring2, d + rad, csum2, False)
        else:
            fy = _reflect101(qy0 + ry_q + rad, full_h)
            active = ay0 <= fy < ay1
            _gf_stage2_row(a_buf, b_buf, active, fy - ay0 if active else 0,
                           xloc, k, qw, pa, pb, ring2, head, csum2, True)
            head = (head + 1) if head + 1 < k else 0
        gy_local = qy0 + ry_q - roi_y0
        for ix in range(qw):
            q_out[ry_q, ix] = (np.float32(csum2[ix, 0] * inv) * gray_roi[gy_local, gx_off + ix]
                               + np.float32(csum2[ix, 1] * inv))


@njit(nogil=True)
def _njit_accumulate_frame_region_roi_rows(bgr_roi, roi_y0, roi_x0, base_patch, base_y0, base_x0,
                                           wb, by0, by1, bx0, bx1, wd, dy0, dy1, dx0, dx1,
                                           bn, bd, dn, dd, y_start, y_stop):
    """Accumulate base and detail weighted contributions for global rows [y_start:y_stop]."""
    zero = np.float32(0.0)
    for y in range(max(by0, y_start), min(by1, y_stop)):
        wy, py = y - by0, y - base_y0
        for x in range(bx0, bx1):
            w = wb[wy, x - bx0]
            if w != zero:
                px = x - base_x0
                bd[y, x] += w
                for c in range(3):
                    bn[y, x, c] += base_patch[py, px, c] * w
    for y in range(max(dy0, y_start), min(dy1, y_stop)):
        wy, py, ry = y - dy0, y - base_y0, y - roi_y0
        for x in range(dx0, dx1):
            w = wd[wy, x - dx0]
            if w != zero:
                px, rx = x - base_x0, x - roi_x0
                dd[y, x] += w
                for c in range(3):
                    dn[y, x, c] += (bgr_roi[ry, rx, c] - base_patch[py, px, c]) * w


@njit(nogil=True)
def _njit_reconstruct_rows(bn, bd, dn, dd, out, start, stop):
    """Normalize and clamp [start:stop] rows into uint8 or float32 output."""
    width = out.shape[1]
    eps, scale, zero = np.float32(1e-6), np.float32(255.0), np.float32(0.0)
    for y in range(start, stop):
        for x in range(width):
            bden, dden = max(eps, bd[y, x]), max(eps, dd[y, x])
            for c in range(3):
                val = ((bn[y, x, c] / bden) + (dn[y, x, c] / dden)) * scale
                out[y, x, c] = zero if val < zero else (scale if val > scale else val)


# --------------------------------------------------------------------------
# Public dispatch: native C++ kernels, then the reference kernels above.
# --------------------------------------------------------------------------

def _gff_kernel(name):
    """Resolve one ``of_gff_*`` native export, or None without the extension."""
    mod = _native.load_native()
    return None if mod is None else getattr(mod, name, None)


def sum_to_f32_rows(raw, lut, mode, out, y0, y1):
    native = _gff_kernel('of_gff_sum_to_f32_rows')
    if native is not None:
        native(raw, lut, mode, out, y0, y1)
        return
    _njit_sum_to_f32_rows(raw, lut, mode, out, y0, y1)


def prep_bgr_roi_rows(raw, lut, mode, out, roi_y0, roi_x0, ry0, ry1):
    native = _gff_kernel('of_gff_prep_bgr_roi_rows')
    if native is not None:
        native(raw, lut, mode, out, roi_y0, roi_x0, ry0, ry1)
        return
    _njit_prep_bgr_roi_rows(raw, lut, mode, out, roi_y0, roi_x0, ry0, ry1)


def argmax_update_rows(sal, best, max_indices, k, start, stop):
    native = _gff_kernel('of_gff_argmax_update_rows')
    if native is not None:
        native(sal, best, max_indices, k, start, stop)
        return
    _njit_argmax_update_rows(sal, best, max_indices, k, start, stop)


def box3_exact_region_roi_rows(img_roi, full_h, full_w, roi_y0, roi_x0,
                               rad, y0, x0, rw, out, ry_start, ry_stop):
    native = _gff_kernel('of_gff_box3_exact_region_roi_rows')
    if native is not None:
        native(img_roi, full_h, full_w, roi_y0, roi_x0, rad, y0, x0, rw, out, ry_start, ry_stop)
        return
    _njit_box3_exact_region_roi_rows(img_roi, full_h, full_w, roi_y0, roi_x0,
                                     rad, y0, x0, rw, out, ry_start, ry_stop)


def gf_stage1_roi_rows(gray_roi, max_indices, frame_k, rad, eps, full_h, full_w,
                       roi_y0, roi_x0, ay0, ax0, aw, a_buf, b_buf, ry_start, ry_stop):
    native = _gff_kernel('of_gff_stage1_roi_rows')
    if native is not None:
        native(gray_roi, max_indices, frame_k, rad, eps, full_h, full_w, roi_y0, roi_x0,
               ay0, ax0, aw, a_buf, b_buf, ry_start, ry_stop)
        return
    _njit_gf_stage1_roi_rows(gray_roi, max_indices, frame_k, rad, eps, full_h, full_w,
                             roi_y0, roi_x0, ay0, ax0, aw, a_buf, b_buf, ry_start, ry_stop)


def gf_stage2_roi_rows(gray_roi, a_buf, b_buf, rad, full_h, full_w, roi_y0, roi_x0,
                       ay0, ay1, ax0, ax1, qy0, qx0, qw, q_out, ry_start, ry_stop):
    native = _gff_kernel('of_gff_stage2_roi_rows')
    if native is not None:
        native(gray_roi, a_buf, b_buf, rad, full_h, full_w, roi_y0, roi_x0, ay0, ay1,
               ax0, ax1, qy0, qx0, qw, q_out, ry_start, ry_stop)
        return
    _njit_gf_stage2_roi_rows(gray_roi, a_buf, b_buf, rad, full_h, full_w, roi_y0, roi_x0,
                             ay0, ay1, ax0, ax1, qy0, qx0, qw, q_out, ry_start, ry_stop)


def accumulate_frame_region_roi_rows(bgr_roi, roi_y0, roi_x0, base_patch, base_y0, base_x0,
                                     wb, by0, by1, bx0, bx1, wd, dy0, dy1, dx0, dx1,
                                     bn, bd, dn, dd, y_start, y_stop):
    native = _gff_kernel('of_gff_accumulate_frame_region_roi_rows')
    if native is not None:
        native(bgr_roi, roi_y0, roi_x0, base_patch, base_y0, base_x0, wb, by0, by1, bx0, bx1,
               wd, dy0, dy1, dx0, dx1, bn, bd, dn, dd, y_start, y_stop)
        return
    _njit_accumulate_frame_region_roi_rows(bgr_roi, roi_y0, roi_x0, base_patch, base_y0, base_x0,
                                           wb, by0, by1, bx0, bx1, wd, dy0, dy1, dx0, dx1,
                                           bn, bd, dn, dd, y_start, y_stop)


def reconstruct_rows(bn, bd, dn, dd, out, start, stop):
    native = _gff_kernel('of_gff_reconstruct_rows')
    if native is not None:
        native(bn, bd, dn, dd, out, start, stop)
        return
    _njit_reconstruct_rows(bn, bd, dn, dd, out, start, stop)