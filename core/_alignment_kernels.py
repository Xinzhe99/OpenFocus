"""Native CPU kernels for OpenFocus translation and similarity alignment.

These mirror the row-wise definitions in core.openfocus_alignment exactly:
uint32 accumulation, truncating integer division, edge replication and the
float32 sampler clamp order. Numba is optional; callers fall back to NumPy.
"""
import threading

import numpy as np

from core._native import load_native

prange = range
_NUMBA_LOCK = threading.Lock()
_NUMBA_READY = False
_NUMBA_AVAILABLE = None
_LAZY_NUMBA_TARGETS = []
_INT_SRC_DTYPES = (np.uint8, np.uint16)
_INT_DST_DTYPES = (np.uint8, np.uint16, np.uint32)
_FLT_DTYPES = (np.float32, np.float64)


class _LazyNjit:
    """Defer numba import and JIT compilation until fallback execution."""

    __slots__ = ("_fn", "_kwargs")

    def __init__(self, fn, kwargs):
        self._fn = fn
        self._kwargs = kwargs

    @property
    def signatures(self):
        compiled = globals().get(self._fn.__name__)
        return () if compiled is self else compiled.signatures

    def __call__(self, *args, **kwargs):
        _check_numba()
        return globals()[self._fn.__name__](*args, **kwargs)


def njit(*args, **kwargs):
    """Register a Numba kernel without importing numba at module load time."""
    if args and callable(args[0]) and len(args) == 1 and not kwargs:
        fn = args[0]
        _LAZY_NUMBA_TARGETS.append((fn.__name__, {}, fn))
        return _LazyNjit(fn, {})

    def _decorator(fn):
        _LAZY_NUMBA_TARGETS.append((fn.__name__, kwargs, fn))
        return _LazyNjit(fn, kwargs)

    return _decorator


_WEIGHTS = (12, 64, 37, 2)


def _native():
    mod = load_native()
    if mod is not None and hasattr(mod, "of_align_gray16_rows"):
        return mod
    return None


def _as_ndarray(arr):
    return arr if type(arr) is np.ndarray else arr.view(np.ndarray)


def available():
    if _native() is not None:
        return True
    if _NUMBA_AVAILABLE is False:
        return False
    try:
        _check_numba()
    except (ImportError, OSError, RuntimeError):
        return False
    return True


@njit(cache=True, nogil=True)
def _nb_swap_rgb_to_bgr_rows(src, dst, y_start, y_stop):
    w = src.shape[1]
    for y in range(y_start, y_stop):
        for x in range(w):
            dst[y, x, 0] = src[y, x, 2]
            dst[y, x, 1] = src[y, x, 1]
            dst[y, x, 2] = src[y, x, 0]


@njit(cache=True, nogil=True)
def _nb_swap_bgr_inplace_rows(arr, y_start, y_stop):
    w = arr.shape[1]
    for y in range(y_start, y_stop):
        for x in range(w):
            v0 = arr[y, x, 0]
            arr[y, x, 0] = arr[y, x, 2]
            arr[y, x, 2] = v0


@njit(cache=True, nogil=True)
def _nb_gray16_rows(image, out, y_start, y_stop, shift):
    w = image.shape[1]
    sh = np.uint32(shift)
    if image.ndim == 2:
        for y in range(y_start, y_stop):
            for x in range(w):
                out[y, x] = np.uint16(np.uint32(image[y, x]) << sh)
    elif image.shape[2] >= 3:
        for y in range(y_start, y_stop):
            for x in range(w):
                value = (
                    np.uint32(image[y, x, 0])
                    + np.uint32(image[y, x, 1])
                    + np.uint32(image[y, x, 2])
                ) // np.uint32(3)
                out[y, x] = np.uint16(value << sh)
    else:
        take = image.shape[2]
        for y in range(y_start, y_stop):
            for x in range(w):
                value = np.uint32(0)
                for c in range(take):
                    value += np.uint32(image[y, x, c])
                out[y, x] = np.uint16((value // np.uint32(take)) << sh)
    return out


@njit(cache=True, nogil=True)
def _nb_down_half_rows(src, out, oy_start, oy_stop):
    h, w = src.shape
    ow = out.shape[1]
    scratch = np.empty(w, np.uint32)
    for oy in range(oy_start, oy_stop):
        y = 2 * oy
        for x in range(w):
            v = np.uint32(0)
            for i in range(4):
                sy = min(max(y - 1 + i, 0), h - 1)
                v += np.uint32(src[sy, x]) * np.uint32(_WEIGHTS[i])
            scratch[x] = (v + np.uint32(57)) // np.uint32(115)
        for ox in range(ow):
            v = np.uint32(0)
            for i in range(4):
                sx = min(max(2 * ox - 1 + i, 0), w - 1)
                v += scratch[sx] * np.uint32(_WEIGHTS[i])
            out[oy, ox] = np.uint16((v + np.uint32(57)) // np.uint32(115))
    return out


@njit(cache=True, nogil=True)
def _axis(coord, length):
    extent = length
    invalid = coord >= np.float32(extent) or coord < np.float32(0)
    if coord >= np.float32(extent - 1):
        coord = np.float32(extent) - np.float32(1.0010000467300415)
    if coord < np.float32(0):
        coord = np.float32(0)
    index = np.int32(coord)
    frac = np.uint32((coord - np.float32(index)) * np.float32(256))
    lo = min(max(index, 0), length - 1)
    hi = min(max(index + 1, 0), length - 1)
    return lo, hi, frac, invalid


@njit(cache=True, nogil=True)
def _map_uv_row(y, cy, p1c, p0c):
    dy_ = np.float32(np.float32(y) - cy)
    return np.float32(dy_ * p1c), np.float32(dy_ * p0c)


@njit(cache=True, nogil=True)
def _map_uv_col(x, cx, p08, p18, tx, ty, v_dy, u_dy):
    dx_ = np.float32(np.float32(x) - cx)
    v = np.float32(np.float32(v_dy - np.float32(dx_ * p08)) + ty)
    u = np.float32(np.float32(np.float32(dx_ * p18) + u_dy) + tx)
    return u, v


@njit(cache=True, nogil=True)
def _bilinear_u32_2d(image, iy, jy, ix, jx, gx, fx, gy, fy):
    top = np.uint32(image[iy, ix]) * gx + np.uint32(image[iy, jx]) * fx
    bottom = np.uint32(image[jy, ix]) * gx + np.uint32(image[jy, jx]) * fx
    return (top * gy + bottom * fy) >> np.uint32(16)


@njit(cache=True, nogil=True)
def _bilinear_u32_ch(image, iy, jy, ix, jx, gx, fx, gy, fy, c):
    top = np.uint32(image[iy, ix, c]) * gx + np.uint32(image[iy, jx, c]) * fx
    bottom = np.uint32(image[jy, ix, c]) * gx + np.uint32(image[jy, jx, c]) * fx
    return (top * gy + bottom * fy) >> np.uint32(16)


@njit(cache=True, nogil=True)
def _bilinear_f64_2d(image, iy, jy, ix, jx, fgx, ffx, fgy, ffy):
    top = np.float64(image[iy, ix]) * fgx + np.float64(image[iy, jx]) * ffx
    bottom = np.float64(image[jy, ix]) * fgx + np.float64(image[jy, jx]) * ffx
    return (top * fgy + bottom * ffy) / np.float64(65536.0)


@njit(cache=True, nogil=True)
def _bilinear_f64_ch(image, iy, jy, ix, jx, fgx, ffx, fgy, ffy, c):
    top = np.float64(image[iy, ix, c]) * fgx + np.float64(image[iy, jx, c]) * ffx
    bottom = np.float64(image[jy, ix, c]) * fgx + np.float64(image[jy, jx, c]) * ffx
    return (top * fgy + bottom * ffy) / np.float64(65536.0)


@njit(cache=True, nogil=True)
def _nb_fast_downsize_u16_rows(img, out, oy_start, oy_stop):
    """2x2 mean (sum+2)>>2 matching fast_downsize with odd edge replication."""
    h, w = img.shape
    ow = out.shape[1]
    for oy in range(oy_start, oy_stop):
        y0 = 2 * oy
        y1 = y0 + 1 if y0 + 1 < h else h - 1
        for ox in range(ow):
            x0 = 2 * ox
            x1 = x0 + 1 if x0 + 1 < w else w - 1
            total = (
                np.uint32(img[y0, x0])
                + np.uint32(img[y0, x1])
                + np.uint32(img[y1, x0])
                + np.uint32(img[y1, x1])
                + np.uint32(2)
            ) >> np.uint32(2)
            out[oy, ox] = np.uint16(total)


@njit(cache=True, nogil=True)
def _nb_score_chunk_u16_slice(ref, img_b, xs, ys, p08, p0c, p18, p1c, tx, ty, cx, cy,
                              idx, k_start, k_stop, ssum, ssq, cnt):
    """Score a slice [k_start, k_stop) of alive candidates over a uint16 level."""
    h, w = img_b.shape
    h_f, w_f = np.float32(h), np.float32(w)
    nyy, nxx = ys.shape[0], xs.shape[0]
    for k in range(k_start, k_stop):
        c_idx = idx[k]
        p08_k, p0c_k = p08[c_idx], p0c[c_idx]
        p18_k, p1c_k = p18[c_idx], p1c[c_idx]
        tx_k, ty_k, cx_k, cy_k = tx[c_idx], ty[c_idx], cx[c_idx], cy[c_idx]
        acc_sum = np.int64(0)
        acc_sq = np.int64(0)
        acc_cnt = np.int64(0)
        for iy_i in range(nyy):
            v_dy, u_dy = _map_uv_row(ys[iy_i], cy_k, p1c_k, p0c_k)
            for ix_i in range(nxx):
                u, v = _map_uv_col(xs[ix_i], cx_k, p08_k, p18_k, tx_k, ty_k, v_dy, u_dy)
                if not (u >= np.float32(0.0) and u < w_f and v >= np.float32(0.0) and v < h_f):
                    continue
                ix, jx, fx, _ = _axis(u, w)
                iy, jy, fy, _ = _axis(v, h)
                val = _bilinear_u32_2d(
                    img_b, iy, jy, ix, jx, np.uint32(256) - fx, fx, np.uint32(256) - fy, fy,
                )
                diff = np.int64(ref[iy_i, ix_i]) - np.int64(val)
                acc_sum += diff
                acc_sq += diff * diff
                acc_cnt += 1
        ssum[c_idx] = acc_sum
        ssq[c_idx] = acc_sq
        cnt[c_idx] = acc_cnt


@njit(cache=True, nogil=True)
def _nb_valid_mask_rows(mask, h, w, tx, ty, cx, cy, p08, p0c, p18, p1c, y_start, y_stop):
    """Geometric validity mask matching alignment_valid_mask float32 boundaries."""
    h_f, w_f = np.float32(h), np.float32(w)
    for y in range(y_start, y_stop):
        v_dy, u_dy = _map_uv_row(np.float32(y), cy, p1c, p0c)
        for x in range(w):
            u, v = _map_uv_col(np.float32(x), cx, p08, p18, tx, ty, v_dy, u_dy)
            mask[y, x] = (
                u >= np.float32(0.0) and u < w_f
                and v >= np.float32(0.0) and v < h_f
            )


@njit(cache=True, nogil=True)
def _axis_pad(coord, length, pad):
    extent = length + 2 * pad
    invalid = coord >= np.float32(extent) or coord < np.float32(0)
    if coord >= np.float32(extent - 1):
        coord = np.float32(extent) - np.float32(1.0010000467300415)
    if coord < np.float32(0):
        coord = np.float32(0)
    index = np.int32(coord)
    frac = np.uint32((coord - np.float32(index)) * np.float32(256))
    lo = min(max(index - pad, 0), length - 1)
    hi = min(max(index + 1 - pad, 0), length - 1)
    return lo, hi, frac, invalid


@njit(cache=True, nogil=True)
def _nb_refine_level(a, b, c_dx, c_dy, half, step, crop):
    h, w = a.shape
    pad = np.int32(np.ceil(max(abs(c_dx), abs(c_dy), np.float32(1.0)) + half)) + 1
    n = min(crop, h, w)
    cy, cx = (h - n) // 2, (w - n) // 2
    count = np.int32(round(2.0 * half / step)) | 1
    centre = (count - 1) // 2
    best_score = np.float32(np.finfo(np.float32).max)
    best_dx = np.float32(0.0)
    best_dy = np.float32(0.0)
    found = False
    for oy in range(count):
        dy = np.float32(c_dy + np.float32((oy - centre) * step))
        for ox in range(count):
            dx = np.float32(c_dx + np.float32((ox - centre) * step))
            ssum = np.float64(0.0)
            ssq = np.float64(0.0)
            for yy in range(cy, cy + n):
                iy, jy, fy, inv_y = _axis_pad(np.float32(np.float32(yy) + np.float32(pad) - dy), h, pad)
                gy = np.uint32(256) - fy
                for xx in range(cx, cx + n):
                    ix, jx, fx, inv_x = _axis_pad(np.float32(np.float32(xx) + np.float32(pad) - dx), w, pad)
                    sample = (np.uint32(0) if (inv_y or inv_x)
                              else _bilinear_u32_2d(b, iy, jy, ix, jx, np.uint32(256) - fx, fx, gy, fy))
                    diff = np.float64(a[yy, xx]) - np.float64(sample)
                    ssum += diff
                    ssq += diff * diff
            total = np.float64(n * n)
            mean = ssum / total
            score = np.float64(np.sqrt(max(ssq / total - mean * mean, 0.0)))
            if score < np.float64(best_score):
                best_score = np.float32(score)
                best_dx, best_dy, found = dx, dy, True
    return best_dx, best_dy, found


@njit(cache=True, nogil=True, fastmath=False)
def _nb_score_grid_4d_slice(ref, img_b, xs, ys, tx0, ty0, cx_tab, cy_tab, p08_tab, p18_tab,
                            n0, n1, n2, n3, k_start, k_stop, out_best_k, out_best_sc, slot):
    """Fused candidate generation, bbox culling, bilinear scoring, and min reduction."""
    h, w = img_b.shape
    h_f, w_f = np.float32(h), np.float32(w)
    w_m1, h_m1 = np.float32(w - 1), np.float32(h - 1)
    w_clamp = max(np.float32(0.0), np.float32(w_f - np.float32(1.0010000467300415)))
    h_clamp = max(np.float32(0.0), np.float32(h_f - np.float32(1.0010000467300415)))
    f256, zero_f = np.float32(256), np.float32(0.0)
    nyy, nxx = ys.shape[0], xs.shape[0]
    x_lo, x_hi = xs[0], xs[nxx - 1]

    best_sc = np.float32(np.inf)
    best_k = np.int64(-1)
    if k_start >= k_stop:
        out_best_k[slot] = best_k
        out_best_sc[slot] = best_sc
        return

    v_dy_row = np.empty(nyy, np.float32)
    u_dy_row = np.empty(nyy, np.float32)
    ux_col = np.empty(nxx, np.float32)
    vx_col = np.empty(nxx, np.float32)

    rem = k_start
    t0 = rem % n0
    rem //= n0
    t1 = rem % n1
    rem //= n1
    t2 = rem % n2
    t3 = rem // n2

    p08_k, p18_k = p08_tab[t3, t2], p18_tab[t3, t2]
    cy_k = cy_tab[t1]
    for iy_i in range(nyy):
        dy_ = np.float32(np.float32(ys[iy_i]) - cy_k)
        v_dy_row[iy_i] = np.float32(dy_ * p18_k)
        u_dy_row[iy_i] = np.float32(dy_ * p08_k)

    for k in range(k_start, k_stop):
        cx_k = cx_tab[t0]
        dx0, dx1 = x_lo - cx_k, x_hi - cx_k
        ux0, ux1 = dx0 * p18_k, dx1 * p18_k
        vx0, vx1 = dx0 * p08_k, dx1 * p08_k
        uy0, uy1 = u_dy_row[0], u_dy_row[nyy - 1]
        vy0, vy1 = v_dy_row[0], v_dy_row[nyy - 1]
        u_lo = min(ux0, ux1) + min(uy0, uy1) + tx0
        u_hi = max(ux0, ux1) + max(uy0, uy1) + tx0
        v_lo = min(vy0, vy1) - max(vx0, vx1) + ty0
        v_hi = max(vy0, vy1) - min(vx0, vx1) + ty0

        if u_hi >= zero_f and u_lo < w_f and v_hi >= zero_f and v_lo < h_f:
            for ix_i in range(nxx):
                dx_ = np.float32(np.float32(xs[ix_i]) - cx_k)
                ux_col[ix_i] = np.float32(dx_ * p18_k)
                vx_col[ix_i] = np.float32(dx_ * p08_k)
            acc_sum = np.int64(0)
            acc_sq = np.int64(0)
            acc_cnt = np.int64(0)
            for iy_i in range(nyy):
                v_dy, u_dy = v_dy_row[iy_i], u_dy_row[iy_i]
                for ix_i in range(nxx):
                    v = np.float32(np.float32(v_dy - vx_col[ix_i]) + ty0)
                    u = np.float32(np.float32(ux_col[ix_i] + u_dy) + tx0)
                    if zero_f <= u < w_f and zero_f <= v < h_f:
                        uc = w_clamp if u >= w_m1 else u
                        vc = h_clamp if v >= h_m1 else v
                        ix, iy = np.int32(uc), np.int32(vc)
                        fx = np.uint32((uc - np.float32(ix)) * f256)
                        fy = np.uint32((vc - np.float32(iy)) * f256)
                        jx = ix + 1 if ix + 1 < w else w - 1
                        jy = iy + 1 if iy + 1 < h else h - 1
                        val = _bilinear_u32_2d(
                            img_b, iy, jy, ix, jx, np.uint32(256) - fx, fx, np.uint32(256) - fy, fy,
                        )
                        diff = np.int64(ref[iy_i, ix_i]) - np.int64(val)
                        acc_sum += diff
                        acc_sq += diff * diff
                        acc_cnt += 1

            if acc_cnt >= 2:
                denom = np.float64(np.float32(acc_cnt))
                msq_f = np.float32(np.float64(acc_sq) / denom)
                msu_f = np.float32(np.float64(acc_sum) / denom)
                var_f = np.float32(msq_f - np.float32(msu_f * msu_f))
                if var_f >= zero_f:
                    sc = np.sqrt(var_f)
                    if sc < best_sc:
                        best_sc, best_k = sc, k

        if k + 1 < k_stop:
            t0 += 1
            if t0 == n0:
                t0 = 0
                t1 += 1
                if t1 == n1:
                    t1 = 0
                    t2 += 1
                    if t2 == n2:
                        t2 = 0
                        t3 += 1
                    p08_k, p18_k = p08_tab[t3, t2], p18_tab[t3, t2]
                cy_k = cy_tab[t1]
                for iy_i in range(nyy):
                    dy_ = np.float32(np.float32(ys[iy_i]) - cy_k)
                    v_dy_row[iy_i] = np.float32(dy_ * p18_k)
                    u_dy_row[iy_i] = np.float32(dy_ * p08_k)

    out_best_k[slot] = best_k
    out_best_sc[slot] = best_sc


@njit(cache=True, nogil=True)
def _nb_perspective_has_rounding_edge(inverse, x0, x1, y0, y1, bins, tolerance):
    for y in range(y0, y1):
        nx0 = inverse[0, 1] * y + inverse[0, 2]
        ny0 = inverse[1, 1] * y + inverse[1, 2]
        denom0 = inverse[2, 1] * y + inverse[2, 2]
        for x in range(x0, x1):
            scale = bins / (denom0 + inverse[2, 0] * x)
            nx = (nx0 + inverse[0, 0] * x) * scale
            ny = (ny0 + inverse[1, 0] * x) * scale
            if (abs(nx - np.floor(nx) - 0.5) <= tolerance
                    or abs(ny - np.floor(ny) - 0.5) <= tolerance):
                return True
    return False


@njit(cache=True, nogil=True)
def _nb_zero_pixel(out, oy, ox):
    if out.ndim == 2:
        out[oy, ox] = 0
    else:
        for c in range(out.shape[2]):
            out[oy, ox, c] = 0


@njit(cache=True, nogil=True)
def _nb_sample_write_u32(image, out, oy, ox, iy_b, jy_b, ix, jx, fx, fy, bgr_rev):
    gx, gy = np.uint32(256) - fx, np.uint32(256) - fy
    if out.ndim == 2:
        out[oy, ox] = _bilinear_u32_2d(image, iy_b, jy_b, ix, jx, gx, fx, gy, fy)
    elif out.shape[2] == 3 or bgr_rev:
        c0, c1, c2 = (2, 1, 0) if bgr_rev else (0, 1, 2)
        out[oy, ox, 0] = _bilinear_u32_ch(image, iy_b, jy_b, ix, jx, gx, fx, gy, fy, c0)
        out[oy, ox, 1] = _bilinear_u32_ch(image, iy_b, jy_b, ix, jx, gx, fx, gy, fy, c1)
        out[oy, ox, 2] = _bilinear_u32_ch(image, iy_b, jy_b, ix, jx, gx, fx, gy, fy, c2)
    else:
        for c in range(out.shape[2]):
            out[oy, ox, c] = _bilinear_u32_ch(image, iy_b, jy_b, ix, jx, gx, fx, gy, fy, c)


@njit(cache=True, nogil=True)
def _nb_sample_write_f64(image, out, oy, ox, iy_b, jy_b, ix, jx, fx, fy):
    fgx, ffx = np.float64(np.uint32(256) - fx), np.float64(fx)
    fgy, ffy = np.float64(np.uint32(256) - fy), np.float64(fy)
    if out.ndim == 2:
        out[oy, ox] = _bilinear_f64_2d(image, iy_b, jy_b, ix, jx, fgx, ffx, fgy, ffy)
    else:
        for c in range(out.shape[2]):
            out[oy, ox, c] = _bilinear_f64_ch(image, iy_b, jy_b, ix, jx, fgx, ffx, fgy, ffy, c)


@njit(cache=True, nogil=True)
def _nb_warp_alignment_region_int_rows(image, out, src_h, src_w, src_y0, x_off, y_off,
                                       tx, ty, cx, cy, p08, p0c, p18, p1c,
                                       oy_start, oy_stop, bgr_rev):
    """Similarity warp for uint8/uint16 2D or 3D image/band buffers."""
    rw = out.shape[1]
    for oy in range(oy_start, oy_stop):
        v_dy, u_dy = _map_uv_row(np.float32(y_off + oy), cy, p1c, p0c)
        for ox in range(rw):
            u, v = _map_uv_col(np.float32(x_off + ox), cx, p08, p18, tx, ty, v_dy, u_dy)
            ix, jx, fx, inv_x = _axis(u, src_w)
            iy, jy, fy, inv_y = _axis(v, src_h)
            if inv_x or inv_y:
                _nb_zero_pixel(out, oy, ox)
            else:
                _nb_sample_write_u32(
                    image, out, oy, ox, iy - src_y0, jy - src_y0, ix, jx, fx, fy, bgr_rev,
                )


@njit(cache=True, nogil=True)
def _nb_warp_alignment_region_float_rows(image, out, src_h, src_w, src_y0, x_off, y_off,
                                         tx, ty, cx, cy, p08, p0c, p18, p1c, oy_start, oy_stop):
    """Similarity warp for internal float32/float64 2D or 3D images."""
    rw = out.shape[1]
    for oy in range(oy_start, oy_stop):
        v_dy, u_dy = _map_uv_row(np.float32(y_off + oy), cy, p1c, p0c)
        for ox in range(rw):
            u, v = _map_uv_col(np.float32(x_off + ox), cx, p08, p18, tx, ty, v_dy, u_dy)
            ix, jx, fx, inv_x = _axis(u, src_w)
            iy, jy, fy, inv_y = _axis(v, src_h)
            if inv_x or inv_y:
                _nb_zero_pixel(out, oy, ox)
            else:
                _nb_sample_write_f64(
                    image, out, oy, ox, iy - src_y0, jy - src_y0, ix, jx, fx, fy,
                )


@njit(cache=True, nogil=True)
def _nb_warp_translation_region_int_rows(image, out, src_h, src_w, src_y0, x_off, y_off,
                                         dx, dy, oy_start, oy_stop, bgr_rev):
    """Translation warp for uint8/uint16 2D or 3D image/band buffers."""
    rw = out.shape[1]
    dx32, dy32 = np.float32(dx), np.float32(dy)
    ix = np.empty(rw, np.int32)
    jx = np.empty(rw, np.int32)
    fx = np.empty(rw, np.uint32)
    inv_x = np.empty(rw, np.bool_)
    for ox in range(rw):
        ix[ox], jx[ox], fx[ox], inv_x[ox] = _axis(np.float32(x_off + ox) - dx32, src_w)
    for oy in range(oy_start, oy_stop):
        iy, jy, fy, inv_y = _axis(np.float32(y_off + oy) - dy32, src_h)
        if inv_y:
            for ox in range(rw):
                _nb_zero_pixel(out, oy, ox)
            continue
        iy_b, jy_b = iy - src_y0, jy - src_y0
        for ox in range(rw):
            if inv_x[ox]:
                _nb_zero_pixel(out, oy, ox)
            else:
                _nb_sample_write_u32(
                    image, out, oy, ox, iy_b, jy_b, ix[ox], jx[ox], fx[ox], fy, bgr_rev,
                )


def _check_numba():
    global _NUMBA_READY, _NUMBA_AVAILABLE, njit, prange
    if _NUMBA_READY:
        return
    with _NUMBA_LOCK:
        if _NUMBA_READY:
            return
        try:
            from numba import njit as _numba_njit, prange as _numba_prange
            mod_globals = globals()
            for name, kw, fn in _LAZY_NUMBA_TARGETS:
                mod_globals[name] = _numba_njit(**kw)(fn)
            njit = _numba_njit
            prange = _numba_prange
        except Exception as exc:
            _NUMBA_AVAILABLE = False
            raise RuntimeError("Neither native C++ alignment kernels nor Numba are available") from exc
        _NUMBA_AVAILABLE = True
        _NUMBA_READY = True


def _int_warp_ok(img, dst, bgr_rev):
    if img.dtype not in _INT_SRC_DTYPES or dst.dtype not in _INT_DST_DTYPES:
        return False
    if bgr_rev:
        return img.ndim == 3 and dst.ndim == 3 and img.shape[2] >= 3 and dst.shape[2] >= 3
    return img.ndim in (2, 3) and dst.ndim == img.ndim


def _float_warp_ok(img, dst):
    return (img.dtype in _FLT_DTYPES and dst.dtype in _FLT_DTYPES
            and img.ndim in (2, 3) and dst.ndim == img.ndim)


def _f32_tuple(*vals):
    return tuple(float(np.float32(v)) for v in vals)


def swap_rgb_to_bgr_rows_u8(src, dst, y_start, y_stop):
    _swap_rgb_to_bgr_rows(src, dst, y_start, y_stop, np.uint8)


def swap_rgb_to_bgr_rows_u16(src, dst, y_start, y_stop):
    _swap_rgb_to_bgr_rows(src, dst, y_start, y_stop, np.uint16)


def _swap_rgb_to_bgr_rows(src, dst, y_start, y_stop, dtype):
    mod, s, d = _native(), _as_ndarray(src), _as_ndarray(dst)
    if (mod is not None and s.dtype == dtype and d.dtype == dtype
            and s.ndim == 3 and d.ndim == 3 and s.shape[2] >= 3 and d.shape[2] >= 3):
        mod.of_align_swap_rgb_to_bgr_rows(s, d, int(y_start), int(y_stop))
        return
    _check_numba()
    _nb_swap_rgb_to_bgr_rows(s, d, int(y_start), int(y_stop))


def swap_bgr_inplace_rows_u8(arr, y_start, y_stop):
    _swap_bgr_inplace_rows(arr, y_start, y_stop, np.uint8)


def swap_bgr_inplace_rows_u16(arr, y_start, y_stop):
    _swap_bgr_inplace_rows(arr, y_start, y_stop, np.uint16)


def _swap_bgr_inplace_rows(arr, y_start, y_stop, dtype):
    mod, a = _native(), _as_ndarray(arr)
    if (mod is not None and a.dtype == dtype and a.ndim == 3
            and a.shape[2] >= 3 and a.flags.writeable):
        mod.of_align_swap_bgr_inplace_rows(a, int(y_start), int(y_stop))
        return
    _check_numba()
    _nb_swap_bgr_inplace_rows(a, int(y_start), int(y_stop))


def _gray16_rows(image, out, y_start, y_stop, dtype, shift):
    mod, img, dst = _native(), _as_ndarray(image), _as_ndarray(out)
    if (mod is not None and img.dtype == dtype and dst.dtype == np.uint16
            and img.ndim in (2, 3) and dst.ndim == 2):
        mod.of_align_gray16_rows(img, dst, int(y_start), int(y_stop))
        return out
    _check_numba()
    return _nb_gray16_rows(img, dst, int(y_start), int(y_stop), shift)


def gray16_u8_rows(image, out, y_start, y_stop):
    return _gray16_rows(image, out, y_start, y_stop, np.uint8, 8)


def gray16_u8(image, out=None):
    out = np.empty(image.shape[:2], dtype=np.uint16) if out is None else out
    return gray16_u8_rows(image, out, 0, image.shape[0])


def gray16_u16_rows(image, out, y_start, y_stop):
    return _gray16_rows(image, out, y_start, y_stop, np.uint16, 0)


def gray16_u16(image, out=None):
    out = np.empty(image.shape[:2], dtype=np.uint16) if out is None else out
    return gray16_u16_rows(image, out, 0, image.shape[0])


def blur5_u16(image):
    mod = _native()
    if mod is None or not hasattr(mod, 'of_align_blur5'):
        return None
    result = np.empty(image.shape, dtype=np.uint16)
    mod.of_align_blur5(_as_ndarray(image), result)
    return result


def sample_gradient_u16(image, u, v):
    mod = _native()
    if mod is None or not hasattr(mod, 'of_align_sample_gradient'):
        return None
    result = np.empty((3, u.size), dtype=np.float64)
    mod.of_align_sample_gradient(_as_ndarray(image), u, v, result)
    return result


def down_half_rows(src, out, oy_start, oy_stop):
    mod, s, d = _native(), _as_ndarray(src), _as_ndarray(out)
    if mod is not None and s.dtype == np.uint16 and d.dtype == np.uint16 and s.ndim == d.ndim == 2:
        mod.of_align_down_half_rows(s, d, int(oy_start), int(oy_stop))
        return out
    _check_numba()
    return _nb_down_half_rows(s, d, int(oy_start), int(oy_stop))


def down_half(src):
    oh, ow = (src.shape[0] + 1) // 2, (src.shape[1] + 1) // 2
    return down_half_rows(src, np.empty((oh, ow), np.uint16), 0, oh)


def fast_downsize_u16_rows(img, out, oy_start, oy_stop):
    mod, s, d = _native(), _as_ndarray(img), _as_ndarray(out)
    if mod is not None and s.dtype == np.uint16 and d.dtype == np.uint16 and s.ndim == d.ndim == 2:
        mod.of_align_fast_downsize_u16_rows(s, d, int(oy_start), int(oy_stop))
        return
    _check_numba()
    _nb_fast_downsize_u16_rows(s, d, int(oy_start), int(oy_stop))


def _dispatch_warp_translation(image, out, dx, dy, y_start, y_stop, bgr_rev, region=None):
    mod, img, dst = _native(), _as_ndarray(image), _as_ndarray(out)
    if mod is not None and _int_warp_ok(img, dst, bgr_rev):
        if region is None:
            mod.of_align_warp_int_rows(
                img, dst, *_f32_tuple(dx, dy), int(y_start), int(y_stop), bgr_rev,
            )
        else:
            src_h, src_w, src_y0, x_off, y_off = region
            mod.of_align_warp_translation_region_int_rows(
                img, dst, int(src_h), int(src_w), int(src_y0), int(x_off), int(y_off),
                *_f32_tuple(dx, dy), int(y_start), int(y_stop), bgr_rev,
            )
        return
    _check_numba()
    src_h, src_w, src_y0, x_off, y_off = (
        (img.shape[0], img.shape[1], 0, 0, 0) if region is None else region
    )
    _nb_warp_translation_region_int_rows(
        img, dst, int(src_h), int(src_w), int(src_y0), int(x_off), int(y_off),
        dx, dy, int(y_start), int(y_stop), bgr_rev,
    )


def warp_int_rows(image, out, dx, dy, y_start, y_stop):
    _dispatch_warp_translation(image, out, dx, dy, y_start, y_stop, False)


def warp_int_rows_bgr_rev(src_rgb, out, dx, dy, y_start, y_stop):
    _dispatch_warp_translation(src_rgb, out, dx, dy, y_start, y_stop, True)


def warp_u16(image, dx, dy):
    out = np.empty_like(_as_ndarray(image))
    warp_int_rows(image, out, dx, dy, 0, image.shape[0])
    return out


def warp_translation_region_int_rows(image, out, src_h, src_w, src_y0, x_off, y_off,
                                     dx, dy, oy_start, oy_stop):
    _dispatch_warp_translation(
        image, out, dx, dy, oy_start, oy_stop, False,
        region=(src_h, src_w, src_y0, x_off, y_off),
    )


def warp_translation_region_int_rows_bgr_rev(src_rgb, out, src_h, src_w, src_y0, x_off, y_off,
                                             dx, dy, oy_start, oy_stop):
    _dispatch_warp_translation(
        src_rgb, out, dx, dy, oy_start, oy_stop, True,
        region=(src_h, src_w, src_y0, x_off, y_off),
    )


def _dispatch_warp_alignment(image, out, tx, ty, cx, cy, p08, p0c, p18, p1c,
                             y_start, y_stop, *, bgr_rev=False, floating=False, region=None):
    mod, img, dst = _native(), _as_ndarray(image), _as_ndarray(out)
    ok = _float_warp_ok(img, dst) if floating else _int_warp_ok(img, dst, bgr_rev)
    if mod is not None and ok:
        f32p = _f32_tuple(tx, ty, cx, cy, p08, p0c, p18, p1c)
        if region is None:
            if floating:
                mod.of_align_warp_alignment_float_rows(img, dst, *f32p, int(y_start), int(y_stop))
            else:
                mod.of_align_warp_alignment_int_rows(img, dst, *f32p, int(y_start), int(y_stop), bgr_rev)
        else:
            r_args = tuple(int(v) for v in region)
            if floating:
                mod.of_align_warp_alignment_region_float_rows(
                    img, dst, *r_args, *f32p, int(y_start), int(y_stop),
                )
            else:
                mod.of_align_warp_alignment_region_int_rows(
                    img, dst, *r_args, *f32p, int(y_start), int(y_stop), bgr_rev,
                )
        return
    _check_numba()
    src_h, src_w, src_y0, x_off, y_off = (
        (img.shape[0], img.shape[1], 0, 0, 0) if region is None else region
    )
    if floating:
        _nb_warp_alignment_region_float_rows(
            img, dst, int(src_h), int(src_w), int(src_y0), int(x_off), int(y_off),
            tx, ty, cx, cy, p08, p0c, p18, p1c, int(y_start), int(y_stop),
        )
    else:
        _nb_warp_alignment_region_int_rows(
            img, dst, int(src_h), int(src_w), int(src_y0), int(x_off), int(y_off),
            tx, ty, cx, cy, p08, p0c, p18, p1c, int(y_start), int(y_stop), bgr_rev,
        )


def warp_alignment_int_rows(image, out, tx, ty, cx, cy, p08, p0c, p18, p1c, y_start, y_stop):
    _dispatch_warp_alignment(image, out, tx, ty, cx, cy, p08, p0c, p18, p1c, y_start, y_stop)


def warp_alignment_int_rows_bgr_rev(src_rgb, out, tx, ty, cx, cy, p08, p0c, p18, p1c,
                                    y_start, y_stop):
    _dispatch_warp_alignment(
        src_rgb, out, tx, ty, cx, cy, p08, p0c, p18, p1c, y_start, y_stop, bgr_rev=True,
    )


def warp_alignment_float_rows(image, out, tx, ty, cx, cy, p08, p0c, p18, p1c, y_start, y_stop):
    _dispatch_warp_alignment(
        image, out, tx, ty, cx, cy, p08, p0c, p18, p1c, y_start, y_stop, floating=True,
    )


def warp_alignment_region_int_rows(image, out, src_h, src_w, src_y0, x_off, y_off,
                                   tx, ty, cx, cy, p08, p0c, p18, p1c, oy_start, oy_stop):
    _dispatch_warp_alignment(
        image, out, tx, ty, cx, cy, p08, p0c, p18, p1c, oy_start, oy_stop,
        region=(src_h, src_w, src_y0, x_off, y_off),
    )


def warp_alignment_region_int_rows_bgr_rev(src_rgb, out, src_h, src_w, src_y0, x_off, y_off,
                                           tx, ty, cx, cy, p08, p0c, p18, p1c, oy_start, oy_stop):
    _dispatch_warp_alignment(
        src_rgb, out, tx, ty, cx, cy, p08, p0c, p18, p1c, oy_start, oy_stop,
        bgr_rev=True, region=(src_h, src_w, src_y0, x_off, y_off),
    )


def warp_alignment_region_float_rows(image, out, src_h, src_w, src_y0, x_off, y_off,
                                     tx, ty, cx, cy, p08, p0c, p18, p1c, oy_start, oy_stop):
    _dispatch_warp_alignment(
        image, out, tx, ty, cx, cy, p08, p0c, p18, p1c, oy_start, oy_stop,
        floating=True, region=(src_h, src_w, src_y0, x_off, y_off),
    )


def valid_mask_rows(mask, h, w, tx, ty, cx, cy, p08, p0c, p18, p1c, y_start, y_stop):
    mod, m = _native(), _as_ndarray(mask)
    if mod is not None and m.dtype == np.bool_ and m.ndim == 2 and m.flags.writeable:
        mod.of_align_valid_mask_rows(
            m.view(np.uint8), int(h), int(w),
            *_f32_tuple(tx, ty, cx, cy, p08, p0c, p18, p1c), int(y_start), int(y_stop),
        )
        return
    _check_numba()
    _nb_valid_mask_rows(
        m, int(h), int(w), tx, ty, cx, cy, p08, p0c, p18, p1c, int(y_start), int(y_stop),
    )


def refine_level(a, b, c_dx, c_dy, half, step, crop):
    mod, aa, bb = _native(), _as_ndarray(a), _as_ndarray(b)
    if mod is not None and aa.dtype == np.uint16 and bb.dtype == np.uint16 and aa.ndim == bb.ndim == 2:
        dx, dy, found = mod.of_align_refine_level(
            aa, bb, float(np.float32(c_dx)), float(np.float32(c_dy)),
            float(half), float(step), int(crop),
        )
        return np.float32(dx), np.float32(dy), bool(found)
    _check_numba()
    return _nb_refine_level(aa, bb, c_dx, c_dy, half, step, int(crop))


def score_chunk_u16_slice(ref, img_b, xs, ys, p08, p0c, p18, p1c, tx, ty, cx, cy,
                          idx, k_start, k_stop, ssum, ssq, cnt):
    mod = _native()
    r, b = _as_ndarray(ref), _as_ndarray(img_b)
    o_sum, o_sq, o_cnt = _as_ndarray(ssum), _as_ndarray(ssq), _as_ndarray(cnt)
    if (mod is not None and r.dtype == np.uint16 and b.dtype == np.uint16
            and r.ndim == b.ndim == 2
            and o_sum.dtype == o_sq.dtype == o_cnt.dtype == np.int64
            and o_sum.ndim == o_sq.ndim == o_cnt.ndim == 1
            and o_sum.flags.c_contiguous and o_sq.flags.c_contiguous and o_cnt.flags.c_contiguous):
        f32 = tuple(
            np.ascontiguousarray(_as_ndarray(arr), dtype=np.float32)
            for arr in (xs, ys, p08, p0c, p18, p1c, tx, ty, cx, cy)
        )
        mod.of_align_score_chunk_u16_slice(
            r, b, *f32, np.ascontiguousarray(_as_ndarray(idx), dtype=np.int64),
            int(k_start), int(k_stop), o_sum, o_sq, o_cnt,
        )
        return
    _check_numba()
    _nb_score_chunk_u16_slice(
        r, b, xs, ys, p08, p0c, p18, p1c, tx, ty, cx, cy,
        idx, int(k_start), int(k_stop), o_sum, o_sq, o_cnt,
    )


def score_chunk_u16(ref, img_b, xs, ys, p08, p0c, p18, p1c, tx, ty, cx, cy,
                    idx, ssum, ssq, cnt):
    score_chunk_u16_slice(
        ref, img_b, xs, ys, p08, p0c, p18, p1c, tx, ty, cx, cy,
        idx, 0, idx.shape[0], ssum, ssq, cnt,
    )


def score_grid_4d_slice(ref, img_b, xs, ys, tx0, ty0, cx_tab, cy_tab, p08_tab, p18_tab,
                        n0, n1, n2, n3, k_start, k_stop, out_best_k, out_best_sc, slot):
    mod = _native()
    r, b = _as_ndarray(ref), _as_ndarray(img_b)
    p08t, p18t = _as_ndarray(p08_tab), _as_ndarray(p18_tab)
    ok, osc = _as_ndarray(out_best_k), _as_ndarray(out_best_sc)
    if (mod is not None and r.dtype == np.uint16 and b.dtype == np.uint16
            and r.ndim == b.ndim == 2
            and p08t.dtype == np.float32 and p18t.dtype == np.float32
            and ok.dtype == np.int64 and osc.dtype == np.float32
            and ok.ndim == osc.ndim == 1
            and ok.flags.c_contiguous and osc.flags.c_contiguous):
        f32 = tuple(
            np.ascontiguousarray(_as_ndarray(arr), dtype=np.float32)
            for arr in (xs, ys, cx_tab, cy_tab)
        )
        mod.of_align_score_grid_4d_slice(
            r, b, f32[0], f32[1], float(np.float32(tx0)), float(np.float32(ty0)),
            f32[2], f32[3], p08t, p18t,
            int(n0), int(n1), int(n2), int(n3), int(k_start), int(k_stop), ok, osc, int(slot),
        )
        return
    _check_numba()
    _nb_score_grid_4d_slice(
        r, b, xs, ys, tx0, ty0, cx_tab, cy_tab, p08_tab, p18_tab,
        int(n0), int(n1), int(n2), int(n3), int(k_start), int(k_stop), ok, osc, int(slot),
    )


def has_grid_4d_parallel() -> bool:
    mod = _native()
    return mod is not None and hasattr(mod, 'of_align_score_grid_4d_parallel')


def score_grid_4d_parallel(ref, img_b, xs, ys, tx0, ty0, cx_tab, cy_tab, p08_tab, p18_tab,
                           n0, n1, n2, n3, k_start, k_stop, num_threads):
    mod = _native()
    r, b = _as_ndarray(ref), _as_ndarray(img_b)
    p08t, p18t = _as_ndarray(p08_tab), _as_ndarray(p18_tab)
    if (mod is None or not hasattr(mod, 'of_align_score_grid_4d_parallel')
            or r.dtype != np.uint16 or b.dtype != np.uint16 or r.ndim != 2 or b.ndim != 2
            or p08t.dtype != np.float32 or p18t.dtype != np.float32):
        return None
    f32 = tuple(
        np.ascontiguousarray(_as_ndarray(arr), dtype=np.float32)
        for arr in (xs, ys, cx_tab, cy_tab)
    )
    return mod.of_align_score_grid_4d_parallel(
        r, b, f32[0], f32[1], float(np.float32(tx0)), float(np.float32(ty0)),
        f32[2], f32[3], p08t, p18t,
        int(n0), int(n1), int(n2), int(n3), int(k_start), int(k_stop), int(num_threads),
    )


def score_grid_4d_waves(args, total, samples, workers, check_cancel, should_cancel):
    """Run score_grid_4d_parallel across cancellation-bounded waves."""
    best_k, best_score = -1, np.float32(np.inf)
    wave = total if should_cancel is None else min(total, max(1, 4_194_304 // samples) * workers)
    for lo in range(0, total, wave):
        check_cancel(should_cancel)
        res = score_grid_4d_parallel(*args, lo, min(total, lo + wave), workers)
        if res is not None:
            k_win, sc_win = int(res[0]), np.float32(res[1])
            if k_win >= 0 and (sc_win < best_score or (sc_win == best_score and (best_k < 0 or k_win < best_k))):
                best_k, best_score = k_win, sc_win
    return best_k, best_score


def perspective_has_rounding_edge(inverse, x0, x1, y0, y1, bins, tolerance):
    mod = _native()
    inv = np.ascontiguousarray(_as_ndarray(inverse), dtype=np.float64)
    if mod is not None and inv.ndim == 2 and inv.shape[0] >= 3 and inv.shape[1] >= 3:
        return bool(mod.of_align_perspective_has_rounding_edge(
            inv, int(x0), int(x1), int(y0), int(y1), float(bins), float(tolerance),
        ))
    _check_numba()
    return _nb_perspective_has_rounding_edge(
        inv, int(x0), int(x1), int(y0), int(y1), bins, tolerance,
    )
