"""Pure 4D search-grid and scoring math for the wide similarity detector.

Extracted from core.openfocus_alignment (float32 evaluation order). Helpers
that live back in core.openfocus_alignment are imported lazily inside the
functions that need them to avoid a circular import.
"""
import math

import numpy as np

from core import _alignment_kernels as _native_kernels

F32 = np.float32
_PI_F32 = F32(math.pi)
_180_F32 = F32(180.0)
_HALF_F32 = F32(0.5)
_ONE_F32 = F32(1.0)
_FLIP = np.uint32(0x80000000)
_BIG = F32(1.0e6)


def _rot_trig_f32(rot_vals):
    rot_bits = rot_vals.view(np.uint32) ^ _FLIP
    rad = rot_bits.view(np.float32) * _PI_F32 / _180_F32
    return np.sin(rad).astype(np.float32), np.cos(rad).astype(np.float32)


def _div_f32_safe(num, denom):
    out = np.full(np.broadcast_shapes(num.shape, denom.shape), _BIG, dtype=np.float32)
    np.divide(num, denom, out=out, where=denom != F32(0.0))
    return out


def gpu_params(f8):
    """Candidate f8 {tx,ty,cx,cy,rot,magx,magy,bright} -> inverse-map fields."""
    f8 = np.asarray(f8, dtype=np.float32)
    single = f8.ndim == 1
    if single:
        f8 = f8[None, :]
    s, c = _rot_trig_f32(f8[..., 4])
    magx, magy = f8[..., 5], f8[..., 6]
    fields = dict(P08=_div_f32_safe(s, magx), P0C=_div_f32_safe(s, magy),
                  P18=_div_f32_safe(c, magx), P1C=_div_f32_safe(c, magy),
                  tx=f8[..., 0], ty=f8[..., 1], cx=f8[..., 2], cy=f8[..., 3])
    return {k: v[0] for k, v in fields.items()} if single else fields


def map_coords(uv_fields, xs, ys):
    """Detector inverse map using float32 operations."""
    dx_ = xs - uv_fields["cx"][..., None, None]
    dy_ = ys - uv_fields["cy"][..., None, None]
    v = dy_ * uv_fields["P1C"][..., None, None] - dx_ * uv_fields["P08"][..., None, None] + uv_fields["ty"][..., None, None]
    u = dx_ * uv_fields["P18"][..., None, None] + dy_ * uv_fields["P0C"][..., None, None] + uv_fields["tx"][..., None, None]
    return u, v


def _centered_coord(count, t, step, base_val, M=None):
    d = (F32(1 - count) * _HALF_F32 + t) * step
    if M is not None:
        d = d * M
        d = d + d
    return d + base_val


def enumerate_candidates(cfg8, cnts, steps, M, start=0, stop=None):
    """cfg8: 8 f32 {rng0,rng1,rng2,rng3,rot,magx,magy,bright}. Returns (N, f8 (N,8) f32)."""
    n0, n1, n2, n3 = (int(c) for c in cnts)
    N = n0 * n1 * n2 * n3
    if N <= 0:
        return N, None
    i = np.arange(start, N if stop is None else min(stop, N), dtype=np.int64)
    N = len(i)

    def _crem(ii, n):
        q = np.trunc(ii / n).astype(np.int64)
        return ii - q * n

    t0 = _crem(i, n0).astype(np.float32)
    i = np.trunc(i / n0).astype(np.int64)
    t1 = _crem(i, n1).astype(np.float32)
    i = np.trunc(i / n1).astype(np.int64)
    t2 = _crem(i, n2).astype(np.float32)
    t3 = _crem(np.trunc(i / n2).astype(np.int64), n3).astype(np.float32)

    step0, step1, step2, step3 = (F32(x) for x in steps)
    cfg = np.asarray(cfg8, dtype=np.float32)

    out = np.empty((N, 8), dtype=np.float32)
    out[:, 0] = cfg[0]
    out[:, 1] = cfg[1]
    out[:, 2] = _centered_coord(n0, t0, step0, cfg[2], M)
    out[:, 3] = _centered_coord(n1, t1, step1, cfg[3], M)
    out[:, 4] = _centered_coord(n3, t3, step3, cfg[4])
    mag = _centered_coord(n2, t2, step2, cfg[5])
    out[:, 5] = mag
    out[:, 6] = mag
    out[:, 7] = _ONE_F32
    return N, out


def _grid_4d_tables(cfg8, cnts, steps, M):
    """Precompute exact float32 coordinate and trigonometric axis tables."""
    n0, n1, n2, n3 = (int(c) for c in cnts)
    cfg = np.asarray(cfg8, dtype=np.float32)
    step0, step1, step2, step3 = (F32(x) for x in steps)
    cx_tab = _centered_coord(n0, np.arange(n0, dtype=np.float32), step0, cfg[2], M)
    cy_tab = _centered_coord(n1, np.arange(n1, dtype=np.float32), step1, cfg[3], M)
    mag_tab = _centered_coord(n2, np.arange(n2, dtype=np.float32), step2, cfg[5])
    rot_tab = _centered_coord(n3, np.arange(n3, dtype=np.float32), step3, cfg[4])
    s_tab, c_tab = _rot_trig_f32(rot_tab[:, None])
    mag_row = mag_tab[None, :]
    return (
        cx_tab, cy_tab, mag_tab, rot_tab,
        _div_f32_safe(s_tab, mag_row), _div_f32_safe(c_tab, mag_row),
    )


def _score_chunk(img_a, img_b, xs, ys, cand, *, _ref=None):
    """Score candidate transforms over a uint16 level with oob-skip semantics."""
    from core.openfocus_alignment import _alignment_workers, _bilinear_points, _run_parallel_ranges

    fields = gpu_params(cand)
    # Grid candidates carry magx==magy, so P0C==P08 and P1C==P18.
    x_lo, x_hi = np.float32(xs[0]), np.float32(xs[-1])
    y_lo, y_hi = np.float32(ys[0]), np.float32(ys[-1])
    dx0, dx1 = x_lo - fields['cx'], x_hi - fields['cx']
    dy0, dy1 = y_lo - fields['cy'], y_hi - fields['cy']

    def _span(a, b, origin):
        ax0, ax1 = dx0 * a, dx1 * a
        by0, by1 = dy0 * b, dy1 * b
        return (np.minimum(ax0, ax1) + np.minimum(by0, by1) + origin,
                np.maximum(ax0, ax1) + np.maximum(by0, by1) + origin)

    u_lo, u_hi = _span(fields['P18'], fields['P0C'], fields['tx'])
    v_lo, v_hi = _span(-fields['P08'], fields['P1C'], fields['ty'])
    W, Hh = np.float32(img_b.shape[1]), np.float32(img_b.shape[0])
    alive = (u_hi >= np.float32(0.0)) & (u_lo < W) & (v_hi >= np.float32(0.0)) & (v_lo < Hh)

    C = cand.shape[0]
    ssum = np.zeros(C, dtype=np.int64)
    ssq = np.zeros(C, dtype=np.int64)
    cnt = np.zeros(C, dtype=np.int64)
    if not alive.any():
        return ssum, ssq, cnt
    idx = np.nonzero(alive)[0]
    if (_native_kernels.available() and img_a.dtype == np.uint16
            and img_b.dtype == np.uint16 and img_a.ndim == 2 and img_b.ndim == 2):
        ref = _ref if _ref is not None else np.ascontiguousarray(
            img_a[ys.astype(np.int64)[:, None], xs.astype(np.int64)[None, :]], dtype=np.uint16,
        )
        xs_f, ys_f = np.ascontiguousarray(xs, dtype=np.float32), np.ascontiguousarray(ys, dtype=np.float32)
        n_alive = len(idx)
        workers = (_alignment_workers(n_alive * ref.size, min_items=32_768) if n_alive >= 16 else 1)
        workers = min(workers, max(1, n_alive // 8))
        args = (ref, img_b, xs_f, ys_f, fields["P08"], fields["P0C"], fields["P18"], fields["P1C"],
                fields["tx"], fields["ty"], fields["cx"], fields["cy"], idx)
        output = (ssum, ssq, cnt)
        kernel = _native_kernels.score_chunk_u16_slice
        if workers <= 1 or not _run_parallel_ranges(kernel, args, (
            (n_alive * i // workers, n_alive * (i + 1) // workers) for i in range(workers)
        ), output):
            kernel(*args, 0, n_alive, *output)
        return ssum, ssq, cnt
    u, v = map_coords({k: v[idx] for k, v in fields.items()}, xs[None, :], ys[:, None])
    nyy, nxx = len(ys), len(xs)
    t, oob = _bilinear_points(img_b, np.ascontiguousarray(u).reshape(-1), np.ascontiguousarray(v).reshape(-1))
    t = t.reshape(len(idx), nyy, nxx)
    oob = oob.reshape(len(idx), nyy, nxx)
    ref = img_a[ys.astype(np.int64)[:, None], xs.astype(np.int64)[None, :]].astype(np.int64)
    d = np.where(oob, np.int64(0), ref[None, :, :] - t)
    cnt[idx] = (~oob).sum(axis=(1, 2))
    ssum[idx] = d.sum(axis=(1, 2))
    ssq[idx] = (d * d).sum(axis=(1, 2))
    return ssum, ssq, cnt


def _decide(ssum, ssq, cnt):
    """Select the lowest float-domain variance with at least two samples."""
    denom = np.maximum(cnt.astype(np.float32), _ONE_F32).astype(np.float64)
    msq_f = (ssq.astype(np.float64) / denom).astype(np.float32)
    msu_f = (ssum.astype(np.float64) / denom).astype(np.float32)
    var_f = msq_f - msu_f * msu_f
    with np.errstate(invalid="ignore"):
        score = np.sqrt(var_f).astype(np.float32)
    ok = (cnt >= 2) & ~np.isnan(score)
    score = np.where(ok, score, np.float32(np.inf))
    win = int(np.argmin(score))
    return (-1, np.float32(np.inf)) if not np.isfinite(score[win]) else (win, score[win])


def validate_homography_inliers(H_local, mask, pts_curr, pts_last, match_count: int) -> str | None:
    """Return a rejection reason when RANSAC homography lacks inliers or geometric accuracy."""
    if H_local is None:
        return 'homography estimation failed'
    if mask is None:
        return None
    import cv2
    inlier_idx = mask.ravel().astype(bool)
    inliers = int(np.count_nonzero(inlier_idx))
    min_inliers = max(4, min(match_count, min(20, max(6 if match_count >= 8 else 4, int(math.ceil(0.25 * match_count))))))
    if inliers < min_inliers:
        return f'insufficient homography inliers ({inliers}/{match_count})'
    reproj = np.linalg.norm(cv2.perspectiveTransform(pts_curr[inlier_idx], H_local) - pts_last[inlier_idx], axis=-1)
    if reproj.size and (not np.all(np.isfinite(reproj)) or float(np.median(reproj)) > 5.0):
        return 'homography reprojection error too high'
    return None
