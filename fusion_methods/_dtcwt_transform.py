"""Self-contained 2D Dual-Tree Complex Wavelet Transform (Kingsbury near_sym_a / qshift_a).

Replaces the unmaintained third-party ``dtcwt==0.14.0`` package (and its
``scipy`` / ``six`` runtime dependencies) with a pure-NumPy implementation
matching the exact filter bank, symmetric extension, and subband layout.
"""
from __future__ import annotations

import numpy as np

# Kingsbury near-symmetric level-1 biorthogonal filters ("near_sym_a").
_NEAR_SYM_A: tuple[np.ndarray, ...] = (
    np.array([-0.05, 0.25, 0.6, 0.25, -0.05], dtype=np.float64),
    np.array([
        -0.010714285714285713, -0.05357142857142857, 0.26071428571428573,
        0.6071428571428571, 0.26071428571428573, -0.05357142857142857,
        -0.010714285714285713,
    ], dtype=np.float64),
    np.array([
        0.010714285714285713, -0.05357142857142857, -0.26071428571428573,
        0.6071428571428571, -0.26071428571428573, -0.05357142857142857,
        0.010714285714285713,
    ], dtype=np.float64),
    np.array([-0.05, -0.25, 0.6, -0.25, -0.05], dtype=np.float64),
)

# Kingsbury 10-tap quarter-sample shift filters ("qshift_a").
_QSHIFT_A_BASE = np.array([
    0.051130405283831656, -0.013975370246888838, -0.10983605166597087,
    0.26383956105893763, 0.7666284677930372, 0.5636557101270515,
    0.0008736226952170968, -0.1002312195074762, -0.0016896812725281543,
    -0.006181881892116438,
], dtype=np.float64)
_QSHIFT_A_REV = _QSHIFT_A_BASE[::-1].copy()
_QSHIFT_ALT = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0], dtype=np.float64)
_QSHIFT_A_H1A = _QSHIFT_A_REV * _QSHIFT_ALT
_QSHIFT_A_H1B = _QSHIFT_A_H1A[::-1].copy()
_QSHIFT_A: tuple[np.ndarray, ...] = (
    _QSHIFT_A_BASE, _QSHIFT_A_REV,
    _QSHIFT_A_REV, _QSHIFT_A_BASE,
    _QSHIFT_A_H1A, _QSHIFT_A_H1B,
    _QSHIFT_A_H1B, _QSHIFT_A_H1A,
)


def biort(name: str = "near_sym_a") -> tuple[np.ndarray, ...]:
    if name != "near_sym_a":
        raise ValueError(f"Unsupported biort wavelet: {name!r}")
    return _NEAR_SYM_A


def qshift(name: str = "qshift_a") -> tuple[np.ndarray, ...]:
    if name != "qshift_a":
        raise ValueError(f"Unsupported qshift wavelet: {name!r}")
    return _QSHIFT_A


def _asfarray(arr) -> np.ndarray:
    a = np.asanyarray(arr)
    if a.dtype.kind in ("f", "c"):
        return a
    return np.asarray(a, dtype=np.float64)


def _complex_dtype_for(arr: np.ndarray):
    if arr.dtype == np.complex64 or arr.dtype == np.float32:
        return np.complex64
    return np.complex128


def reflect(x, minx: float, maxx: float) -> np.ndarray:
    """Symmetric extension matching Kingsbury's DTCWT reflection."""
    arr = np.asanyarray(x)
    rng = maxx - minx
    rng2 = 2.0 * rng
    mod = np.fmod(arr - minx, rng2)
    normed = np.where(mod < 0, mod + rng2, mod)
    out = np.where(normed >= rng, rng2 - normed, normed) + minx
    return np.asarray(out, dtype=arr.dtype)


def _column_convolve(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    h_vec = np.asarray(h, dtype=x.dtype).ravel()
    h_size = int(h_vec.shape[0])
    n_rows = int(x.shape[0])
    if n_rows >= h_size:
        out_len = n_rows - h_size + 1
        out = np.zeros((out_len,) + x.shape[1:], dtype=x.dtype)
        for idx in range(h_size):
            start = h_size - 1 - idx
            out += x[start:start + out_len] * h_vec[idx]
        return out
    full_size = n_rows + h_size - 1
    buf = np.zeros((full_size,) + x.shape[1:], dtype=x.dtype)
    for idx in range(h_size):
        buf[idx:idx + n_rows] += x * h_vec[idx]
    out_len = h_size - n_rows + 1
    start = (full_size - out_len) // 2
    return buf[start:start + out_len]


def colfilter(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    x = _asfarray(x)
    h_vec = np.asarray(h).ravel()
    r = x.shape[0]
    m2 = int(h_vec.shape[0] // 2)
    xe = reflect(np.arange(-m2, r + m2, dtype=np.int64), -0.5, r - 0.5)
    return _column_convolve(x[xe, :], h_vec)


def coldfilt(x: np.ndarray, ha: np.ndarray, hb: np.ndarray) -> np.ndarray:
    x = _asfarray(x)
    ha = _asfarray(ha).ravel()
    hb = _asfarray(hb).ravel()
    r, c = x.shape
    if r % 4 != 0:
        raise ValueError("No. of rows in X must be a multiple of 4")
    if ha.shape != hb.shape:
        raise ValueError("Shapes of ha and hb must be the same")
    m = int(ha.shape[0])
    if m % 2 != 0:
        raise ValueError("Lengths of ha and hb must be even")
    xe = reflect(np.arange(-m, r + m, dtype=np.int64), -0.5, r - 0.5)
    hao, hae = ha[0:m:2], ha[1:m:2]
    hbo, hbe = hb[0:m:2], hb[1:m:2]
    t = np.arange(5, r + 2 * m - 2, 4)
    r2 = r // 2
    y = np.zeros((r2, c), dtype=x.dtype)
    if float(np.sum(ha * hb)) > 0.0:
        s1, s2 = slice(0, r2, 2), slice(1, r2, 2)
    else:
        s2, s1 = slice(0, r2, 2), slice(1, r2, 2)
    y[s1, :] = _column_convolve(x[xe[t - 1], :], hao) + _column_convolve(x[xe[t - 3], :], hae)
    y[s2, :] = _column_convolve(x[xe[t], :], hbo) + _column_convolve(x[xe[t - 2], :], hbe)
    return y


def colifilt(x: np.ndarray, ha: np.ndarray, hb: np.ndarray) -> np.ndarray:
    x = _asfarray(x)
    ha = _asfarray(ha).ravel()
    hb = _asfarray(hb).ravel()
    r, c = x.shape
    if r % 2 != 0:
        raise ValueError("No. of rows in X must be a multiple of 2")
    if ha.shape != hb.shape:
        raise ValueError("Shapes of ha and hb must be the same")
    m = int(ha.shape[0])
    if m % 2 != 0:
        raise ValueError("Lengths of ha and hb must be even")
    m2 = m // 2
    y = np.zeros((r * 2, c), dtype=x.dtype)
    if not np.any(x):
        return y
    xe = reflect(np.arange(-m2, r + m2, dtype=np.int64), -0.5, r - 0.5)
    hao, hae = ha[0:m:2], ha[1:m:2]
    hbo, hbe = hb[0:m:2], hb[1:m:2]
    s = np.arange(0, r * 2, 4)
    pos_dot = float(np.sum(ha * hb)) > 0.0
    if m2 % 2 == 0:
        t = np.arange(3, r + m, 2)
        ta, tb = (t, t - 1) if pos_dot else (t - 1, t)
        y[s, :] = _column_convolve(x[xe[tb - 2], :], hae)
        y[s + 1, :] = _column_convolve(x[xe[ta - 2], :], hbe)
        y[s + 2, :] = _column_convolve(x[xe[tb], :], hao)
        y[s + 3, :] = _column_convolve(x[xe[ta], :], hbo)
    else:
        t = np.arange(2, r + m - 1, 2)
        ta, tb = (t, t - 1) if pos_dot else (t - 1, t)
        y[s, :] = _column_convolve(x[xe[tb], :], hao)
        y[s + 1, :] = _column_convolve(x[xe[ta], :], hbo)
        y[s + 2, :] = _column_convolve(x[xe[tb], :], hae)
        y[s + 3, :] = _column_convolve(x[xe[ta], :], hbe)
    return y


def q2c(y: np.ndarray) -> np.ndarray:
    j2 = (np.sqrt(0.5) * np.array([1.0, 1.0j])).astype(_complex_dtype_for(y))
    p = y[0::2, 0::2] * j2[0] + y[0::2, 1::2] * j2[1]
    q = y[1::2, 1::2] * j2[0] - y[1::2, 0::2] * j2[1]
    return np.dstack((p - q, p + q))


def c2q(w: np.ndarray, gain: np.ndarray) -> np.ndarray:
    x = np.zeros((w.shape[0] << 1, w.shape[1] << 1), dtype=w.real.dtype)
    sc = np.sqrt(0.5) * gain
    p = w[:, :, 0] * sc[0] + w[:, :, 1] * sc[1]
    q = w[:, :, 0] * sc[0] - w[:, :, 1] * sc[1]
    x[0::2, 0::2] = p.real
    x[0::2, 1::2] = p.imag
    x[1::2, 0::2] = q.imag
    x[1::2, 1::2] = -q.real
    return x


class Pyramid:
    """Transform-domain DTCWT representation matching ``dtcwt.Pyramid``."""

    def __init__(self, lowpass, highpasses, scales=None):
        self.lowpass: np.ndarray = _asfarray(lowpass)
        self.highpasses: tuple[np.ndarray, ...] = tuple(_asfarray(x) for x in highpasses)
        self.scales: tuple[np.ndarray, ...] | None = (
            tuple(_asfarray(x) for x in scales) if scales is not None else None
        )


class Transform2d:
    """2D Dual-Tree Complex Wavelet Transform (forward and inverse)."""

    def __init__(self, biort_spec="near_sym_a", qshift_spec="qshift_a"):
        self.biort = biort(biort_spec) if isinstance(biort_spec, str) else biort_spec
        self.qshift = qshift(qshift_spec) if isinstance(qshift_spec, str) else qshift_spec

    def forward(self, x, nlevels: int = 3, include_scale: bool = False) -> Pyramid:
        h0o, _g0o, h1o, _g1o = self.biort[:4]
        h0a, h0b, _g0a, _g0b, h1a, h1b, _g1a, _g1b = self.qshift[:8]
        arr = np.atleast_2d(_asfarray(x))
        if arr.ndim >= 3:
            raise ValueError(f"Expected 2D array for DTCWT Transform2d, got shape {arr.shape}")
        if arr.shape[0] % 2 != 0:
            arr = np.vstack((arr, arr[[-1], :]))
        if arr.shape[1] % 2 != 0:
            arr = np.hstack((arr, arr[:, [-1]]))
        if nlevels == 0:
            return Pyramid(arr, (), () if include_scale else None)
        complex_dtype = _complex_dtype_for(arr)
        yh: list[np.ndarray] = []
        yscale: list[np.ndarray] = []
        lo = colfilter(arr, h0o).T
        hi = colfilter(arr, h1o).T
        lolo = colfilter(lo, h0o).T
        hp0 = np.zeros((lolo.shape[0] >> 1, lolo.shape[1] >> 1, 6), dtype=complex_dtype)
        hp0[:, :, 0:6:5] = q2c(colfilter(hi, h0o).T)
        hp0[:, :, 2:4:1] = q2c(colfilter(lo, h1o).T)
        hp0[:, :, 1:5:3] = q2c(colfilter(hi, h1o).T)
        yh.append(hp0)
        if include_scale:
            yscale.append(lolo)
        for _ in range(1, nlevels):
            if lolo.shape[0] % 4 != 0:
                lolo = np.vstack((lolo[:1, :], lolo, lolo[-1:, :]))
            if lolo.shape[1] % 4 != 0:
                lolo = np.hstack((lolo[:, :1], lolo, lolo[:, -1:]))
            lo = coldfilt(lolo, h0b, h0a).T
            hi = coldfilt(lolo, h1b, h1a).T
            lolo = coldfilt(lo, h0b, h0a).T
            hpk = np.zeros((lolo.shape[0] >> 1, lolo.shape[1] >> 1, 6), dtype=complex_dtype)
            hpk[:, :, 0:6:5] = q2c(coldfilt(hi, h0b, h0a).T)
            hpk[:, :, 2:4:1] = q2c(coldfilt(lo, h1b, h1a).T)
            hpk[:, :, 1:5:3] = q2c(coldfilt(hi, h1b, h1a).T)
            yh.append(hpk)
            if include_scale:
                yscale.append(lolo)
        return Pyramid(lolo, tuple(yh), tuple(yscale) if include_scale else None)

    def inverse(self, pyramid: Pyramid, gain_mask=None) -> np.ndarray:
        _h0o, g0o, _h1o, g1o = self.biort[:4]
        _h0a, _h0b, g0a, g0b, _h1a, _h1b, g1a, g1b = self.qshift[:8]
        yl, yh = pyramid.lowpass, pyramid.highpasses
        nlevels = len(yh)
        gm = np.ones((6, nlevels), dtype=np.float64) if gain_mask is None else np.asarray(gain_mask)
        z = yl
        for lvl in range(nlevels - 1, 0, -1):
            hp = yh[lvl]
            lh = c2q(hp[:, :, [0, 5]], gm[[0, 5], lvl])
            hl = c2q(hp[:, :, [2, 3]], gm[[2, 3], lvl])
            hh = c2q(hp[:, :, [1, 4]], gm[[1, 4], lvl])
            y1 = colifilt(z, g0b, g0a) + colifilt(lh, g1b, g1a)
            y2 = colifilt(hl, g0b, g0a) + colifilt(hh, g1b, g1a)
            z = (colifilt(y1.T, g0b, g0a) + colifilt(y2.T, g1b, g1a)).T
            exp_r, exp_c = 2 * yh[lvl - 1].shape[0], 2 * yh[lvl - 1].shape[1]
            if z.shape[0] != exp_r:
                z = z[1:-1, :]
            if z.shape[1] != exp_c:
                z = z[:, 1:-1]
            if z.shape != (exp_r, exp_c):
                raise ValueError("Sizes of highpasses are not valid for DTCWT inverse")
        if nlevels >= 1:
            hp0 = yh[0]
            lh = c2q(hp0[:, :, [0, 5]], gm[[0, 5], 0])
            hl = c2q(hp0[:, :, [2, 3]], gm[[2, 3], 0])
            hh = c2q(hp0[:, :, [1, 4]], gm[[1, 4], 0])
            y1 = colfilter(z, g0o) + colfilter(lh, g1o)
            y2 = colfilter(hl, g0o) + colfilter(hh, g1o)
            z = (colfilter(y1.T, g0o) + colfilter(y2.T, g1o)).T
        return z
