"""Gated Gauss-Newton refinement for the wide OpenFocus alignment chain.

Extracted from core.openfocus_alignment; that module re-exports every symbol
defined here because its tests and monkeypatch targets bind on the importer.
"""
import math

import numpy as np

from core import _alignment_kernels as _native_kernels

_REFINE_LEVEL_CAP = 1024
_REFINE_CORR_GATE = 0.9928
_REFINE_SUPPORT_GATE = 0.5
_REFINE_COND_LIMIT = 1.e5
_REFINE_MIN_SAMPLES = 50
_REFINE_TEXTURE_SHARE = 1.e-3
_REFINE_MIN_LEVEL = 32
_REFINE_GRID_X = 80
_REFINE_GRID_Y = 64
_REFINE_RIM = 4
_REFINE_RIM_LONG_SIDE = 768
_REFINE_MAX_STEPS = 6
_REFINE_STEP_CORR_FLOOR = 0.5
_REFINE_CHANGE_MIN = 0.004
_REFINE_CHANGE_MAX = 3.0
_REFINE_TOP_MIN_SIDE = 192


def _blur5(img):
    """Separable binomial low-pass with reflected borders and one final rounding."""
    h, w = img.shape
    if h < 5 or w < 5:
        return img
    native = _native_kernels.blur5_u16(img)
    if native is not None:
        return native
    import cv2

    # Both integer passes and the rounding offset fit exactly in float32.
    kernel = np.array([1, 4, 6, 4, 1], np.float32)
    rows = min(h, max(1, (512 * 1024) // (4 * w)))
    scratch = np.empty((min(h, rows + 4), w), np.float32)
    result = np.empty((h, w), np.uint16)
    for start in range(0, h, rows):
        stop = min(h, start + rows)
        top, bottom = max(0, start - 2), min(h, stop + 2)
        cv2.sepFilter2D(img[top:bottom], cv2.CV_32F, kernel, kernel,
                        dst=scratch[:bottom - top], borderType=cv2.BORDER_REFLECT_101)
        band = scratch[start - top:stop - top]
        band += 128
        band *= 1 / 256
        result[start:stop] = band
    return result


def _sample_val(image, u, v):
    """One bilinear tap in float64; out-of-range points read zero."""
    from core.openfocus_alignment import _axis_samples, _bilinear_accumulate
    ix, jx, fx, invalid_x = _axis_samples(u, image.shape[1])
    iy, jy, fy, invalid_y = _axis_samples(v, image.shape[0])
    return _bilinear_accumulate(
        image, iy, jy, ix, jx, np.uint32(256) - fx, fx, np.uint32(256) - fy, fy,
        invalid_x | invalid_y, floating=True)


def _sample5(image, u, v):
    """Point values and central differences at the refinement grid coordinates."""
    native = _native_kernels.sample_gradient_u16(image, u, v)
    if native is not None:
        return native
    return (_sample_val(image, u, v),
            (_sample_val(image, u + 1, v) - _sample_val(image, u - 1, v)) * .5,
            (_sample_val(image, u, v + 1) - _sample_val(image, u, v - 1)) * .5)


def _refine_params(f8, scale, x0, y0):
    """Level-relative (c, s, u0, v0) projection of one f8 at one pyramid scale."""
    tx, ty, cx, cy, theta, m = (float(v) for v in f8[:6])
    c, s = math.cos(math.radians(theta)) / m, math.sin(math.radians(theta)) / m
    offset = (scale - 1) * .5
    dx = (x0 * scale + offset - cx) / scale
    dy = (y0 * scale + offset - cy) / scale
    return c, s, (tx - offset) / scale + c * dx - s * dy, (ty - offset) / scale + s * dx + c * dy


def _gated_fit_grid(h, w, x0, y0, long_side):
    """Sampling grid for the fit, with the acceptance-grid phase offset kept aside."""
    stepx = max(1, math.ceil(w / _REFINE_GRID_X))
    stepy = max(1, math.ceil(h / _REFINE_GRID_Y))
    # A fixed 4 px rim lets the acceptance grid straddle the blurred border on
    # large levels; keep the rim proportional there.
    margin = max(_REFINE_RIM, min(h, w) // 16) if long_side > _REFINE_RIM_LONG_SIDE else _REFINE_RIM
    xs = np.arange(margin + stepx // 2, w - margin, stepx, dtype=np.float32)
    ys = np.arange(margin + stepy // 2, h - margin, stepy, dtype=np.float32)
    xx, yy = np.tile(xs, ys.size), np.repeat(ys, xs.size)
    return xx, yy, xx - x0, yy - y0, stepx, stepy


def _gated_columns(gx, gy, xs, ys, rad, hx, hy, mag, rot):
    """Jacobian columns for the free parameters (shift, magnification, rotation)."""
    cols = []
    if hx:
        cols.append(gx)
    if hy:
        cols.append(gy)
    if mag:
        cols.append((gx * xs + gy * ys) / rad)
    if rot:
        cols.append((gy * xs - gx * ys) / rad)
    return cols


def _gated_centered_gram(cols):
    """Mean-centered design stack, its Gram matrix and the conditioning number."""
    j = np.array(cols)
    j -= j.mean(axis=1)[:, None]
    gram = j @ j.T
    return j, gram, float(np.linalg.cond(gram))


def _refine_gated(a, b, f, hx, hy, rot, mag, scale, init, long_side, range_box,
                  should_cancel=None):
    """Gauss-Newton refinement of one blurred pyramid level (no LM damping).

    The fit grid drives the steps; acceptance is judged on an independent
    grid offset by half a step: correlation, support, per-axis texture,
    Jacobian conditioning and the range against the chain initial f8.
    Returns (f8 | None, diagnostics); None means keep the input transform.
    """
    from core.openfocus_alignment import _check_cancel
    h, w = a.shape
    diag = {'accept': False, 'reason': 'small', 'score': -1., 'support': 0.,
            'steps': 0, 'range': True, 'r_eval': -1., 'r_wide': -1., 'cond': -1.}
    if min(h, w) < _REFINE_MIN_LEVEL:
        return None, diag
    x0, y0 = (w - 1) * .5, (h - 1) * .5
    tx, ty, cx, cy, theta, m = (float(v) for v in f[:6])
    offset = (scale - 1) * .5
    c, s, u0, v0 = _refine_params(f, scale, x0, y0)
    xx, yy, x, y, stepx, stepy = _gated_fit_grid(h, w, x0, y0, long_side)
    a0 = _sample5(a, xx, yy)
    rad = max(x0, y0)
    best = None
    score = -1.
    for step in range(_REFINE_MAX_STEPS):
        _check_cancel(should_cancel)
        u, v = u0 + c * x - s * y, v0 + s * x + c * y
        ok = (u >= 3) & (v >= 3) & (u < w - 3) & (v < h - 3)
        if ok.sum() < _REFINE_MIN_SAMPLES:
            break
        av, ax, ay = a0[0][ok], a0[1][ok], a0[2][ok]
        bv, bx, by = _sample5(b, u[ok], v[ok])
        av -= av.mean()
        bv -= bv.mean()
        aa = av @ av
        bb = bv @ bv
        if aa < 1 or bb < 1:
            break
        correlation = (av @ bv) / math.sqrt(aa * bb)
        if not math.isfinite(correlation) or correlation < _REFINE_STEP_CORR_FLOOR or correlation <= score:
            break
        best = (c, s, u0, v0)
        score = correlation
        diag['score'] = score
        diag['steps'] = step + 1
        diag['support'] = float(ok.sum()) / float(ok.size)
        if step == _REFINE_MAX_STEPS - 1:
            break
        gain = math.sqrt(aa / bb)
        r = av - bv * gain
        gx = (bx * gain + (c * ax - s * ay) / (c * c + s * s)) * .5
        gy = (by * gain + (s * ax + c * ay) / (c * c + s * s)) * .5
        cols = _gated_columns(gx, gy, x[ok], y[ok], rad, hx, hy, mag, rot)
        if not cols:
            break
        j, gram, cond = _gated_centered_gram(cols)
        if not math.isfinite(cond) or cond > _REFINE_COND_LIMIT:
            break
        if cond > 1e3:
            gram = gram + np.eye(len(gram), dtype=gram.dtype) * max(1e-6, float(np.trace(gram)) / len(gram) * 1e-4)
        picks = iter(np.linalg.solve(gram, j @ r))
        du, dv = next(picks) if hx else 0., next(picks) if hy else 0.
        dc, ds = next(picks) / rad if mag else 0., next(picks) / rad if rot else 0.
        change = math.hypot(du, dv) + math.hypot(dc, ds) * rad
        if not math.isfinite(change) or change < _REFINE_CHANGE_MIN:
            break
        if change > _REFINE_CHANGE_MAX:
            du, dv, dc, ds = (v * (_REFINE_CHANGE_MAX / change) for v in (du, dv, dc, ds))
        u0, v0, c, s = u0 + du, v0 + dv, c + dc, s + ds
        if not mag:
            norm = math.hypot(c, s) * m
            if norm <= 0:
                break
            c /= norm
            s /= norm
        if not rot:
            s = math.tan(math.radians(theta)) * c
    _check_cancel(should_cancel)
    if best is None:
        diag['reason'] = 'no-improvement'
        return None, diag
    c, s, u0, v0 = best
    r = math.degrees(math.atan2(s, c))
    zoom = 1 / math.hypot(c, s)
    bnd_x, bnd_y, rot_bound, mag_bound = range_box
    uc = (tx - offset) / scale - u0
    vc = (ty - offset) / scale - v0
    out_cx = (x0 + (c * uc + s * vc) / (c * c + s * s)) * scale + offset if hx else cx
    out_cy = (y0 + (c * vc - s * uc) / (c * c + s * s)) * scale + offset if hy else cy
    out = np.array([tx, ty, out_cx, out_cy,
                    r if rot else theta, zoom if mag else m, zoom if mag else m, 1.],
                   dtype=np.float32)
    if not np.isfinite(out).all():
        diag['reason'] = 'nonfinite'
        return None, diag
    range_ok = (abs(out[2] - init[2]) <= bnd_x * long_side + 1e-6
                and abs(out[3] - init[3]) <= bnd_y * long_side + 1e-6
                and abs(out[4] - init[4]) <= rot_bound + 1e-6
                and abs(out[5] - init[5]) <= mag_bound + 1e-6)
    diag['range'] = range_ok
    if not range_ok:
        diag['reason'] = 'range'
        return None, diag
    # Same phase as the fit grid: an integer offset keeps both grids off the
    # half-pixel interpolation seam.
    exx, eyy = xx + max(.5, stepx // 2), yy + max(.5, stepy // 2)
    a0e = _sample5(a, exx, eyy)
    xe, ye = exx - x0, eyy - y0
    ec, es, eu0, ev0 = _refine_params(out, scale, x0, y0)
    ue = eu0 + ec * xe - es * ye
    ve = ev0 + es * xe + ec * ye
    oke = (ue >= 3) & (ve >= 3) & (ue < w - 3) & (ve < h - 3)
    wc, ws, wu0, wv0 = _refine_params(f, scale, x0, y0)
    uw = wu0 + wc * xe - ws * ye
    vw = wv0 + ws * xe + wc * ye
    okw = (uw >= 3) & (vw >= 3) & (uw < w - 3) & (vw < h - 3)
    both = oke & okw
    if both.sum() < _REFINE_MIN_SAMPLES:
        diag['reason'] = 'coverage'
        return None, diag
    support = float(both.sum()) / float(both.size)
    diag['support'] = support
    if support < _REFINE_SUPPORT_GATE:
        diag['reason'] = 'coverage'
        return None, diag
    ave = a0e[0][both]
    bve = _sample5(b, ue[both], ve[both])
    bvw = _sample_val(b, uw[both], vw[both])
    ave = ave - ave.mean()
    bv_ref = bve[0] - bve[0].mean()
    bv_wide = bvw - bvw.mean()
    aa = ave @ ave
    rr = bv_ref @ bv_ref
    rw = bv_wide @ bv_wide
    if aa < 1 or rr < 1 or rw < 1:
        diag['reason'] = 'texture'
        return None, diag
    r_eval = float((ave @ bv_ref) / math.sqrt(aa * rr))
    r_wide = float((ave @ bv_wide) / math.sqrt(aa * rw))
    diag['r_eval'] = r_eval
    diag['r_wide'] = r_wide
    ex = float(a0e[1][both] @ a0e[1][both])
    ey = float(a0e[2][both] @ a0e[2][both])
    total = ex + ey
    if total <= 0 or (hx and ex < _REFINE_TEXTURE_SHARE * total) \
            or (hy and ey < _REFINE_TEXTURE_SHARE * total):
        diag['reason'] = 'texture'
        return None, diag
    gain = math.sqrt(aa / rr)
    xe, ye = xe[both], ye[both]
    gx = (bve[1] * gain + (c * a0e[1][both] - s * a0e[2][both]) / (c * c + s * s)) * .5
    gy = (bve[2] * gain + (s * a0e[1][both] + c * a0e[2][both]) / (c * c + s * s)) * .5
    cols = _gated_columns(gx, gy, xe, ye, rad, hx, hy, mag, rot)
    if not cols:
        diag['reason'] = 'singular'
        return None, diag
    _j, _gram, cond = _gated_centered_gram(cols)
    diag['cond'] = cond
    if not math.isfinite(cond) or cond > _REFINE_COND_LIMIT:
        diag['reason'] = 'singular'
        return None, diag
    accept = r_eval >= _REFINE_CORR_GATE and r_eval > r_wide
    diag['accept'] = bool(accept)
    diag['reason'] = '' if accept else 'correlation'
    _check_cancel(should_cancel)
    return (out, diag) if accept else (None, diag)
