"""Automatic background replacement for a fused focus stack."""
from __future__ import annotations

import contextlib
import contextvars
import math
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import cv2
import numpy as np

from core import _background_smooth as _smooth, _native, frame_storage as _fs, resource_policy as _rp, source_frames as _sf
from core._background_composite import (
    blend_halo_zone as _blend_halo_zone,
    composite_background_image as _composite_background_image_impl,
)
from utils.logging_setup import get_logger

log = get_logger(__name__)

PRESETS = ("auto", "soft", "sharp")
MAX_SUBJECT_DEFAULT = 0.90
AUTO_SHARP_SHARE = 0.15
REFERENCE_LONG_SIDE = 5216
SCALE_OVERRIDE: Optional[float] = None
_SCALE = contextvars.ContextVar("background_fill_scale", default=1.0)


def _px(value):
    return value if (s := _SCALE.get()) == 1.0 else value * s


def _ksize(size):
    return size if (s := _SCALE.get()) == 1.0 else max(1, int(round(size * s))) | 1


def _area(count):
    return count if (s := _SCALE.get()) == 1.0 else max(1, int(round(count * s * s)))


def _sigma(value):
    return value if (s := _SCALE.get()) == 1.0 else max(0.5, value * s)


def _check_cancel(cancelled):
    if cancelled is not None and cancelled():
        raise BackgroundFillCancelled()


def _ellipse(k):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def _notify(cb, *args):
    if cb is not None:
        cb(*args)


def _dist_l2(mask, *, invert=False, precise=False):
    src = (~mask if invert else mask).astype(np.uint8)
    return cv2.distanceTransform(src, cv2.DIST_L2, cv2.DIST_MASK_PRECISE if precise else 5)


def _morph(mask, op, k, *, ellipse=True):
    kernel = _ellipse(k) if ellipse else np.ones((k, k), np.uint8)
    return cv2.morphologyEx(mask.astype(np.uint8), op, kernel)


def _smoothstep(t):
    return t * t * (3.0 - 2.0 * t)


def _bgr_lum(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) / 257.0


def _sobel_mag(img):
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    return (np.max(mag, axis=2) if img.ndim == 3 else mag) / 8.0


def _resize_hw(img, shape_hw, interp=cv2.INTER_LINEAR):
    return cv2.resize(img, (shape_hw[1], shape_hw[0]), interpolation=interp)


def _laplacian_energy(src, smooth, *, pre_sigma=0.0, lap=None, tmp=None, out=None):
    if pre_sigma > 0:
        if tmp is None:
            tmp = cv2.GaussianBlur(src, (0, 0), pre_sigma)
        else:
            cv2.GaussianBlur(src, (0, 0), pre_sigma, dst=tmp)
        src = tmp
    if lap is None:
        lap = cv2.Laplacian(src, cv2.CV_32F, ksize=3)
    else:
        cv2.Laplacian(src, cv2.CV_32F, dst=lap, ksize=3)
    np.square(lap, out=lap)
    if out is None:
        return cv2.GaussianBlur(lap, (0, 0), smooth)
    cv2.GaussianBlur(lap, (0, 0), smooth, dst=out)
    return out


def _bandpass_energy(g, s1, s2, smooth):
    d = cv2.GaussianBlur(g, (0, 0), s1)
    d -= cv2.GaussianBlur(g, (0, 0), s2)
    np.square(d, out=d)
    return cv2.GaussianBlur(d, (0, 0), smooth)


def _filter_components(mask, min_pixels, connectivity=8):
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= min_pixels
    return keep[lab], keep, lab


def _touching_components(mask, seed, connectivity=8):
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity)
    touches = np.zeros(n, bool)
    touches[np.unique(lab[seed & (mask > 0)])] = True
    touches[0] = False
    return touches[lab], touches, lab, st


def _voronoi_propagate(mask, values):
    src = np.where(mask, 0, 1).astype(np.uint8)
    dist, labels = cv2.distanceTransformWithLabels(src, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    return values[labels - 1], dist


def _weighted_median(values, weights):
    o = np.argsort(values)
    cw = np.cumsum(np.asarray(weights)[o])
    return float(np.asarray(values)[o][np.searchsorted(cw, cw[-1] / 2)])


class BackgroundFillCancelled(Exception):
    pass


class BackgroundFillError(ValueError):
    pass


def _gray_stack_bytes(height, width, count):
    return (height // 2) * (width // 2) * count * np.dtype(np.float32).itemsize


def background_working_set_bytes(height: int, width: int, frame_count: int, *,
                                 disk_backed=False, use_gpu=True, decode_bytes=0, prepare_workers=1) -> int:
    pixels = int(height) * int(width)
    stack = _gray_stack_bytes(height, width, frame_count)
    resident = 0 if disk_backed else stack
    gpu_energy = resident if use_gpu and stack >= _GPU_FOCUS_MIN_BYTES else 0
    samples = _smooth.places_bytes(int(height) // 2, int(width) // 2) * frame_count  # in RAM until every photo is prepared
    peak = max(resident + max(32 * pixels + gpu_energy, 20 * pixels + samples + decode_bytes),
               resident + 50 * pixels, max(100 * pixels, 78 * pixels + decode_bytes))
    overhead = min(stack, _CPU_FOCUS_STRIPE_BYTES) + 4096 * frame_count + 1024 * 1024
    return peak + overhead + max(0, int(prepare_workers) - 1) * decode_bytes


@dataclass
class MissingData:
    background: np.ndarray
    hidden: np.ndarray
    out_of_range: np.ndarray
    featureless: np.ndarray

    def layers(self):
        return (("background", self.background, (255, 0, 255)), ("hidden", self.hidden, (255, 255, 0)),
                ("out_of_range", self.out_of_range, (0, 220, 255)), ("featureless", self.featureless, (200, 140, 90)))


@dataclass
class BackgroundFillResult:
    image: np.ndarray
    changed: bool
    background_frame: int
    far_end: int
    subject_fraction: float
    missing: MissingData
    preset_used: str = "soft"
    recorded_share: float = 0.0
    stats: dict = field(default_factory=dict)


def _to16f(img: np.ndarray) -> np.ndarray:
    dtype = img.dtype
    if img.ndim == 2:
        img = cv2.cvtColor(np.asarray(img, np.float32), cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = img[..., :3]
    out = np.asarray(img, np.float32)
    return out if dtype == np.uint16 else out * 257.0


def _from16f(img16: np.ndarray, like: np.ndarray) -> np.ndarray:
    if like.ndim == 2:
        img16 = cv2.cvtColor(np.asarray(img16, np.float32), cv2.COLOR_BGR2GRAY)
    if like.dtype == np.uint16:
        out = np.clip(img16, 0, 65535).astype(np.uint16)
    elif like.dtype == np.uint8:
        out = np.clip(np.round(img16 / 257.0), 0, 255).astype(np.uint8)
    else:
        out = (img16 / 257.0).astype(like.dtype)
    return np.dstack([out, like[..., 3]]) if like.ndim == 3 and like.shape[2] == 4 else out


INDEX_MEDIAN_BAND_BYTES = 16 * 1024 * 1024


def _median_blur_index(idx: np.ndarray, size: int, *, cancelled=None) -> np.ndarray:
    size = int(size) | 1
    if size <= 1:
        return np.array(idx, copy=True)
    if idx.dtype == np.uint8 or size <= 5:
        return cv2.medianBlur(idx, size)
    from utils.ndimage import median_filter_nearest
    height, width = idx.shape[:2]
    pad = size // 2
    rows = max(1, min(height, INDEX_MEDIAN_BAND_BYTES // max(width * max(int(idx.dtype.itemsize), 1), 1) - 2 * pad))
    out = np.empty_like(idx)
    for start in range(0, height, rows):
        _check_cancel(cancelled)
        stop = min(height, start + rows)
        low, high = max(0, start - pad), min(height, stop + pad)
        out[start:stop] = median_filter_nearest(idx[low:high], size)[start - low:start - low + stop - start]
    return out


_GPU_FOCUS_MIN_BYTES = 128 << 20
_CPU_FOCUS_STRIPE_BYTES = 32 << 20


def _reduce_energy_bands(energy, peak, median, indices, check_cancel, progress_cb=None):
    frames, height, width = energy.shape
    rows = max(1, (2 << 20) // max(1, frames * width * energy.dtype.itemsize))
    kernel = _native.misc_kernel("background_reduce_energy_f32")
    if (kernel is not None and energy.dtype == peak.dtype == median.dtype == np.float32
            and indices.dtype in (np.uint8, np.uint16)
            and all(a.flags.c_contiguous for a in (energy, peak, median, indices))):
        for y in range(0, height, rows):
            check_cancel()
            y_stop = min(height, y + rows)
            kernel(energy, peak, median, indices, y, y_stop)
            _notify(progress_cb, y_stop / height)
        return
    for y in range(0, height, rows):
        check_cancel()
        band = slice(y, y + rows)
        values = np.ascontiguousarray(energy[:, band].transpose(1, 2, 0))
        winner = values.argmax(axis=-1)
        indices[band], peak[band] = winner, np.take_along_axis(values, winner[..., None], axis=-1)[..., 0]
        median[band] = np.median(values, axis=-1, overwrite_input=True)
        _notify(progress_cb, min(height, y + rows) / height)


def _focus_cpu_stripes(G, sigma, peak, median, indices, check, progress):
    frames, height, width = G.shape
    pad = max(2, int(math.ceil(max(float(sigma), 0.0) * 4.0)) + 2)
    stripe_rows = max(1, min(height, _CPU_FOCUS_STRIPE_BYTES // max(1, frames * width * G.dtype.itemsize)))
    stripe_E, laplacian = np.empty((frames, stripe_rows, width), dtype=G.dtype), None
    for y0 in range(0, height, stripe_rows):
        y1 = min(height, y0 + stripe_rows)
        bh, sy0, sy1 = y1 - y0, max(0, y0 - pad), min(height, y1 + pad)
        if laplacian is None or laplacian.shape[0] != sy1 - sy0:
            laplacian, blurred = np.empty((sy1 - sy0, width), np.float32), np.empty((sy1 - sy0, width), np.float32)
        valid_rows = slice(y0 - sy0, y1 - sy0)
        for i in range(frames):
            check()
            _laplacian_energy(G[i, sy0:sy1], sigma, lap=laplacian, out=blurred)
            stripe_E[i, :bh] = blurred[valid_rows]
            _notify(progress, 0.98 * (y0 + bh * 0.6 * (i + 1) / frames) / height)
        _reduce_energy_bands(
            stripe_E[:, :bh], peak[y0:y1], median[y0:y1], indices[y0:y1], check,
            None if progress is None else lambda f, y0=y0, bh=bh: progress(0.98 * (y0 + bh * (0.6 + 0.4 * f)) / height))


def focus_measures(G, sigma=None, *, cancelled=None, use_gpu=True, progress=None, resource_notice=None):
    """Per-pixel focus measures from smoothed Laplacian energy E across the stack."""
    check = lambda: _check_cancel(cancelled)
    check()
    sigma = _sigma(6.0) if sigma is None else sigma
    frames, height, width = G.shape
    indices_dtype, median_dtype = (np.uint8 if frames <= 256 else np.uint16), (np.float64 if G.dtype.kind in 'biu' else G.dtype)
    E = None
    if bool(use_gpu and G.nbytes >= _GPU_FOCUS_MIN_BYTES and G.dtype == np.float32):
        if isinstance(G, np.memmap):
            try:
                E = _fs.create_frame(G.shape, G.dtype)
            except _fs.ScratchSpaceError as exc:
                # The exception traceback holds this frame and its mapped stack.
                log.info('Background focus using CPU bands: %s', str(exc))
                _notify(resource_notice, 'cpu_focus')
        else:
            E = np.empty(G.shape, dtype=G.dtype)
    if E is not None:
        laplacian = np.empty((height, width), np.float32)
        for i in range(frames):
            check()
            out_slice = E[i] if E.dtype == np.float32 else None
            res = _laplacian_energy(G[i], sigma, lap=laplacian, out=out_slice)
            if out_slice is None:
                E[i] = res
            _notify(progress, 0.6 * (i + 1) / frames)
        del laplacian
        check()
        reduced = None
        from ._background_focus_gpu import GpuError, reduce_focus
        try:
            reduced = reduce_focus(E, check)
        except GpuError as exc:
            log.warning('Background focus reduction using CPU: %s', exc.__cause__ or exc)
        if reduced is None:
            _notify(resource_notice, 'cpu_focus')
            peak, median, indices = np.empty((height, width), E.dtype), np.empty((height, width), median_dtype), np.empty((height, width), indices_dtype)
            _reduce_energy_bands(E, peak, median, indices, check, None if progress is None else lambda f: progress(0.6 + 0.38 * f))
        else:
            peak, median, indices = reduced
            _notify(progress, 0.98)
        del E
    else:
        peak, median, indices = np.empty((height, width), G.dtype), np.empty((height, width), median_dtype), np.empty((height, width), indices_dtype)
        _focus_cpu_stripes(G, sigma, peak, median, indices, check, progress)
    check()
    measures = {"ratio": np.log10((peak + 1e-10) / (median + 1e-10)), "peak": np.log10(peak + 1e-10)}
    _notify(progress, 1.0)
    return measures, indices


def otsu_threshold(m):
    lo, hi = np.percentile(m, [0.5, 99.5])
    t8, _ = cv2.threshold((np.clip((m - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return lo + t8 / 255.0 * (hi - lo)


def subject_mask(measures, use, thresh=None, min_island=2e-5):
    """Union of the chosen measures' Otsu masks, cleaned."""
    h, w = next(iter(measures.values())).shape
    sub, used = np.zeros((h, w), np.uint8), {}
    for name in use:
        t = thresh if (thresh is not None and len(use) == 1) else otsu_threshold(measures[name])
        sub |= (measures[name] > t).astype(np.uint8)
        used[name] = t
    sub = _morph(_morph(sub, cv2.MORPH_CLOSE, _ksize(5)), cv2.MORPH_OPEN, _ksize(5))
    return _fill_enclosed(_filter_components(sub, min_island * h * w)[0].astype(np.uint8)).astype(bool), used


def _fill_enclosed(sub: np.ndarray) -> np.ndarray:
    """Set every 4-connected hole of a 0/1 uint8 mask that does not touch the image border."""
    h, w = sub.shape
    _, lab, st, _ = cv2.connectedComponentsWithStats(1 - sub, 4)
    x, y, ww, hh = st[:, cv2.CC_STAT_LEFT], st[:, cv2.CC_STAT_TOP], st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT]
    enclosed = ~((x == 0) | (y == 0) | (x + ww == w) | (y + hh == h))
    enclosed[0] = False
    out = sub.copy()
    out[enclosed[lab]] = 1
    return out


def _box(x, r):
    return cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REFLECT)


def guided_filter_color(I, p, r, eps):
    """He et al. guided filter with a 3-channel guide I (float32 0-1)."""
    h, w = p.shape
    kernel = _native.misc_kernel("guided_filter_color")
    if (kernel is not None and isinstance(r, (int, np.integer)) and r >= 0
            and I.dtype == np.float32 and p.dtype == np.float32
            and I.ndim == 3 and I.shape == (h, w, 3) and p.flags.c_contiguous
            and I.flags.c_contiguous):
        out = np.empty((h, w), np.float32)
        kernel(I, p, out, int(r), float(eps))
        return out
    b = [I[..., c] for c in range(3)]
    m, mp, tmp = [_box(bc, r) for bc in b], _box(p, r), np.empty((h, w), np.float32)
    def cov(x, y, mx, my, diag_eps=0.0):
        np.multiply(x, y, out=tmp)
        res = _box(tmp, r)
        np.multiply(mx, my, out=tmp)
        res -= tmp
        if diag_eps:
            res += np.float32(diag_eps)
        return res
    a = [cov(b[c], p, m[c], mp) for c in range(3)]
    (v00, v01, v02), (v11, v12), (v22,) = [[cov(b[i], b[j], m[i], m[j], eps if i == j else 0.0) for j in range(i, 3)] for i in range(3)]
    del tmp
    for y0 in range(0, h, 64):
        s = slice(y0, y0 + 64)
        u00, u01, u02 = v00[s].astype(np.float64), v01[s].astype(np.float64), v02[s].astype(np.float64)
        u11, u12, u22 = v11[s].astype(np.float64), v12[s].astype(np.float64), v22[s].astype(np.float64)
        r0, r1, r2 = a[0][s].astype(np.float64), a[1][s].astype(np.float64), a[2][s].astype(np.float64)
        k00, k01, k02 = u11 * u22 - u12 * u12, u02 * u12 - u01 * u22, u01 * u12 - u02 * u11
        k11, k12, k22 = u00 * u22 - u02 * u02, u01 * u02 - u00 * u12, u00 * u11 - u01 * u01
        det = u00 * k00 + u01 * k01 + u02 * k02
        with np.errstate(divide="ignore", invalid="ignore"):
            inv_det = np.where(det != 0.0, 1.0 / det, 0.0)
        for c, (k0, k1, k2) in enumerate(((k00, k01, k02), (k01, k11, k12), (k02, k12, k22))):
            xc = ((k0 * r0 + k1 * r1 + k2 * r2) * inv_det).astype(np.float32)
            a[c][s] = xc
            mp[s] -= xc * m[c][s]
    del v00, v01, v02, v11, v12, v22, m
    ksize, out, tmp = (2 * r + 1, 2 * r + 1), _box(a[0], r) * b[0], np.empty((h, w), np.float32)
    for c in (1, 2):
        cv2.boxFilter(a[c], -1, ksize, dst=tmp, borderType=cv2.BORDER_REFLECT)
        out += tmp * b[c]
    cv2.boxFilter(mp, -1, ksize, dst=tmp, borderType=cv2.BORDER_REFLECT)
    return out + tmp


def _outline_local_color(color, region, peel, sigma):
    reg, est, pending = region.astype(np.float32), np.zeros_like(color), peel.copy()
    for sg in (sigma, 3 * sigma, 9 * sigma):
        x, y, w, h = cv2.boundingRect(pending)
        if not w:
            break
        halo = math.ceil(4 * sg) + 1
        roi = np.s_[max(0, y - halo):y + h + halo, max(0, x - halo):x + w + halo]
        weights = reg[roi]
        den = cv2.GaussianBlur(weights, (0, 0), sg)
        ok = (pending[roi] != 0) & (den > 0.02)
        if np.any(ok):
            est[roi][ok] = cv2.GaussianBlur(color[roi] * weights[..., None], (0, 0), sg)[ok] / den[ok, None]
            pending[roi][ok] = 0
    return est


def _stack_max_energy(G, sigma, *, pre_sigma=0.0, keep_k=None, cancelled=None):
    shape = G.shape[1:]
    lap, energy = np.empty(shape, np.float32), np.empty(shape, np.float32)
    tmp = np.empty(shape, np.float32) if pre_sigma > 0 else None
    e_max = e_keep = None
    for k, g in enumerate(G):
        _check_cancel(cancelled)
        _laplacian_energy(g, sigma, pre_sigma=pre_sigma, lap=lap, tmp=tmp, out=energy)
        if k == keep_k:
            e_keep = energy.copy()
        e_max = energy.copy() if e_max is None else np.maximum(e_max, energy, out=e_max)
    return e_max, e_keep


def _outline_band_and_ring():
    return max(_px(20), 1.0), (_px(3), max(_px(15), 2.0))


def fine_outline(sub_half, G, color=None, band=None, sigma=1.5, sliver=None, bg_ring=None, step=2.5 / 255,
                 wall_k=None, *, cancelled=None):
    default_band, default_ring = _outline_band_and_ring()
    band = default_band if band is None else band
    sliver = int(round(_px(3))) if sliver is None else sliver
    bg_ring, wall_k = (default_ring if bg_ring is None else bg_ring), (_ksize(5) if wall_k is None else wall_k)
    peak = np.log10(_stack_max_energy(G, sigma, cancelled=cancelled)[0] + 1e-10)
    fine = _morph(peak > otsu_threshold(peak), cv2.MORPH_CLOSE, _ksize(5))
    d_in = _dist_l2(sub_half)
    peel = (sub_half & (fine == 0) & (d_in <= band)).astype(np.uint8)
    outside = cv2.dilate((~sub_half).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    if color is not None:
        d_out, sigma_color = _dist_l2(sub_half, invert=True), _sigma(12)
        bg_col = _outline_local_color(color, (~sub_half) & (d_out > bg_ring[0]) & (d_out < bg_ring[1]), peel, sigma_color)
        sub_col = _outline_local_color(color, sub_half & (d_in > band), peel, sigma_color)
        c = cv2.GaussianBlur(color, (0, 0), 1.0)
        chrom = lambda x: x / np.maximum(x.sum(axis=2, keepdims=True), 1e-4)
        bg_like = ((np.linalg.norm(c - bg_col, axis=2) < np.linalg.norm(c - sub_col, axis=2))
                   | (np.linalg.norm(chrom(c) - chrom(bg_col), axis=2) < np.linalg.norm(chrom(c) - chrom(sub_col), axis=2)))
        wall = cv2.dilate((_sobel_mag(c) >= step).astype(np.uint8), _ellipse(wall_k)) > 0
        peel &= (bg_like | _touching_components((peel > 0) & ~wall, outside)[0]).astype(np.uint8)
    touches = _touching_components(_morph(peel, cv2.MORPH_OPEN, 2 * sliver + 1), outside)[0]
    return _fill_enclosed((sub_half & ~touches).astype(np.uint8)).astype(bool)


def protect_missed_subject(sub_half, G, k_far, min_area, near=None, sigma=None, *, cancelled=None):
    near, sigma, n_frames = (int(round(_px(6))) if near is None else near), (_sigma(4.0) if sigma is None else sigma), len(G)
    if not -n_frames <= k_far < n_frames:
        raise IndexError(f"k_far index {k_far} out of range for stack of {n_frames} frames")
    e_max, e_far = _stack_max_energy(G, sigma, pre_sigma=1.0, keep_k=k_far % n_frames, cancelled=cancelled)
    R = np.log10((e_max + 1e-9) / (e_far + 1e-9))
    del e_max, e_far
    away = _dist_l2(sub_half, invert=True) > _px(30)
    t = min(otsu_threshold(R), max(0.8, (np.percentile(R[away], 99.9) if away.any() else 0.8) + 0.05))
    covered = cv2.dilate(sub_half.astype(np.uint8), _ellipse(2 * near + 1))
    kept, keep, _ = _filter_components(_morph((R > t) & (covered == 0), cv2.MORPH_OPEN, 3, ellipse=False), min_area)
    missed = cv2.dilate(kept.astype(np.uint8), np.ones((_ksize(5), _ksize(5)), np.uint8))
    return sub_half | (missed > 0), t, int(keep[1:].sum()), float(missed.mean() * 100)


def refine_subject(sub_half, fused, band=24, r=12, eps=2e-4):
    guide = _resize_hw(fused, sub_half.shape, cv2.INTER_AREA).astype(np.float32) / 65535.0
    p = sub_half.astype(np.float32)
    q = np.clip(guided_filter_color(guide, p, r, eps), 0, 1)
    matte = np.where((_dist_l2(sub_half) < band) & (_dist_l2(sub_half, invert=True) < band), q, p).astype(np.float32)
    return _resize_hw(matte, fused.shape[:2], cv2.INTER_LINEAR)


def edge_frame_map(sub_half, idx_half, inner=None, *, cancelled=None):
    inner = (_px(3), _px(20)) if inner is None else inner
    d_in = _dist_l2(sub_half)
    ring = sub_half & (d_in >= inner[0]) & (d_in <= inner[1])
    if not ring.any():
        ring = sub_half
    if not ring.any():
        raise BackgroundFillError("no subject found to replace the background around")
    return _voronoi_propagate(ring, _median_blur_index(idx_half, _ksize(5), cancelled=cancelled)[ring])[0]


FIELD_STOP_CORE = 0.08
FIELD_STOP_DIM = 0.35


def field_stop_mask(lum, ref, rim):
    core = lum < FIELD_STOP_CORE * ref
    if not core.any():
        return np.zeros(lum.shape, bool)
    return (_dist_l2(core, invert=True) < rim) & (lum < FIELD_STOP_DIM * ref)


def _composite_rows(shape):
    height, width = shape
    rows = max(1, (128 << 10) // max(1, width))
    for y in range(0, height, rows):
        yield slice(y, y + rows)


def fill_halo_zone(bg, dist, sub, width, scale=4):
    shape_s, width = (dist.shape[0] // scale, dist.shape[1] // scale), np.asarray(width, np.float32)
    bs, ds = _resize_hw(bg, shape_s, cv2.INTER_AREA), _resize_hw(dist, shape_s, cv2.INTER_NEAREST)
    ws = _resize_hw(width, shape_s, cv2.INTER_LINEAR) if width.ndim else width
    lum_s = bs.mean(axis=2)
    usable = (~field_stop_mask(lum_s, float(np.median(lum_s[ds > ws])), max(4.0 * float(np.median(ws)), _px(32.0)))
              if (ds > ws).any() else np.ones_like(lum_s, bool))
    if (~usable).any():
        usable &= ~(_dist_l2(usable) < max(float(np.median(ws)), _px(8.0)))
    known = ((ds > ws) & usable).astype(np.float32)
    del ds, ws, lum_s, usable
    r = (float(np.median(width)) if width.ndim else float(width)) / scale
    est = _resize_hw(normconv(bs, known, (r / 2, r, 2 * r, 4 * r, 8 * r, 16 * r)), dist.shape, cv2.INTER_LINEAR)
    del bs, known
    grain, width, far = _noise_high_pass(bg), (np.broadcast_to(width, dist.shape) if width.ndim else width), np.empty(dist.shape, bool)
    for rows in _composite_rows(dist.shape):
        np.greater(dist[rows], 2 * (width[rows] if width.ndim else width), out=far[rows])
    if not far.any():
        np.greater(dist, np.percentile(dist, 75), out=far)
    medians = [np.median(np.abs(s := grain[..., c][far], out=s), overwrite_input=True) for c in range(grain.shape[2])]
    del far
    lim = 3 * 1.4826 * np.asarray(medians)
    dtype = np.result_type(bg, est, grain, lim, np.float32)
    result = grain if grain.dtype == dtype else np.empty_like(bg, dtype=dtype)
    kern = _native.misc_kernel("of_background_halo_blend") if _native else None
    _blend_halo_zone(bg, est, grain, dist, width, lim, result, kern, _composite_rows, _smoothstep)
    return result, est


def edge_width_map(fz, est, sub, dist, lo=None, hi=None):
    lo, hi = (_px(6.0) if lo is None else lo), (_px(48.0) if hi is None else hi)
    lf, le = _bgr_lum(fz), _bgr_lum(est)
    grad = _sobel_mag(cv2.GaussianBlur(lf, (0, 0), 1.0))
    d_in = _dist_l2(sub)
    inner = (sub & (d_in > _px(3)) & (d_in < _px(15))).astype(np.float32)
    sg = _sigma(8)
    sub_lvl = cv2.GaussianBlur(lf * inner, (0, 0), sg) / np.maximum(cv2.GaussianBlur(inner, (0, 0), sg), 1e-3)
    band = (dist < _px(12)) & ((~sub) | (d_in < _px(6)))
    slope = cv2.dilate(np.where(band, grad, 0).astype(np.float32), np.ones((_ksize(13), _ksize(13)), np.uint8))
    width = np.clip(np.abs(sub_lvl - le) / np.maximum(slope, 0.05), lo, hi)
    ring = sub & (d_in <= max(_px(2), 1.0))
    return cv2.GaussianBlur(_voronoi_propagate(ring, width[ring])[0].astype(np.float32), (0, 0), _sigma(6))


class _DistanceBins:
    """Group selected pixels by distance while retaining raster order within each bin."""

    def __init__(self, distance, edges):
        self.labels = np.searchsorted(np.asarray(edges, distance.dtype), distance).astype(np.uint8).ravel()
        self.count = len(edges) - 1

    def select(self, selection):
        pixels = np.flatnonzero(selection)
        labels = self.labels[pixels]
        sizes = np.bincount(labels, minlength=self.count + 2)
        pixels = pixels[np.argsort(labels, kind="stable")]
        return np.split(pixels, np.cumsum(sizes)[:-1])[1:-1]


def _bin_means(image, groups):
    flat = image.ravel()
    minimum = _area(200)
    return np.array([float(flat[group].mean()) if group.size > minimum else np.nan for group in groups])


def occlusion_width(G, sub_half, k_edge, *, cancelled=None):
    d, edges = _dist_l2(sub_half, invert=True) * 2, [_px(e) for e in (0, 8, 16, 24, 32, 48, 64, 96, 128, 160, 320)]
    bins, widths, weights, table = _DistanceBins(d, edges), [], [], {}
    for k in np.unique(k_edge[~sub_half]):
        _check_cancel(cancelled)
        sel = (~sub_half) & (k_edge == k)
        if sel.sum() < _area(3000):
            continue
        prof = _bin_means(cv2.GaussianBlur(G[k], (0, 0), _sigma(2)), bins.select(sel))
        if not (np.isfinite(base := prof[-1]) and np.isfinite(prof[0])) or (dev := np.abs(prof - base))[0] < 0.03 * base:
            continue
        w = edges[1]
        for hi, v in zip(edges[1:-1], dev[:-1]):
            if not np.isfinite(v) or v <= 0.25 * dev[0]:
                break
            w = hi
        table[int(k)] = w
        widths.append(w)
        weights.append(int(sel.sum()))
    return (_weighted_median(widths, weights), table) if widths else (_px(32.0), table)


def missing_data_map(sub, dist, k_edge_full, peak_half, peak_t, N, k_far, c_raw, w_occ, k_occ, size_cap=None, *, cancelled=None):
    side = 1 if k_far >= N // 2 else -1
    k_B, ks = k_occ + side * 2.0 * w_occ / max(c_raw, 1e-3), np.arange(N, dtype=np.float32)
    W_by_ke = {}
    for ke in range(N):
        _check_cancel(cancelled)
        W_by_ke[ke] = float(np.maximum(c_raw * np.abs(ks - ke), c_raw * np.abs(ks - k_B) / 2.0).min())
    W = np.fromiter((W_by_ke[ke] for ke in range(N)), np.float32, count=N)[k_edge_full]
    if size_cap is not None:
        W = np.minimum(W, size_cap)
    within = np.clip(1.0 - dist / np.maximum(W, 1.0), 0, 1)
    sg = max(float(np.median(W[~sub])) if (~sub).any() else _px(32.0), _px(8.0)) / 2
    blocked = _resize_hw(blur(_resize_hw(sub.astype(np.float32), (sub.shape[0] // 4, sub.shape[1] // 4), cv2.INTER_AREA), sg / 4),
                         sub.shape, cv2.INTER_LINEAR)
    enclosed = np.clip((blocked - 0.2) / 0.5, 0, 1)
    bg_missing = np.clip(within * (0.35 + 0.65 * enclosed) + 0.5 * enclosed * (dist < W), 0, 1) * (~sub)
    soft = _resize_hw(np.clip((peak_t - peak_half) / 0.5, 0, 1).astype(np.float32), sub.shape, cv2.INTER_LINEAR) * sub
    return bg_missing.astype(np.float32), soft.astype(np.float32), W_by_ke, k_B, W


def natural_near_background(bgf, fz, sub, dist, reach, sigma=None, scale=4):
    sigma = _px(6.0) if sigma is None else sigma
    bgmask = (~sub) & (dist > _px(2))
    shift = _resize_hw(lp_background(fz, bgmask, sigma, scale) - lp_background(bgf, bgmask, sigma, scale), dist.shape, cv2.INTER_LINEAR)
    reach = np.asarray(reach)
    reach = np.broadcast_to(reach, dist.shape) if reach.ndim else reach
    result = shift if shift.dtype == np.result_type(bgf, shift) else np.empty_like(bgf, dtype=np.result_type(bgf, shift))
    for rows in _composite_rows(dist.shape):
        rr = reach[rows] if reach.ndim else reach
        wnear = 1.0 - _smoothstep(np.clip(dist[rows] / np.maximum(rr, 1.0), 0, 1).astype(np.float32))
        result[rows] = bgf[rows] + shift[rows] * wnear[..., None]
    return result


def blur(x, sigma):
    h, w = x.shape[:2]
    sigma = float(min(sigma, 2 * max(h, w)))
    if sigma <= 12:
        return cv2.GaussianBlur(x, (0, 0), sigma)
    levels, cur, shapes = 0, x, []
    while sigma / (2 ** levels) > 6 and min(cur.shape[:2]) > 16:
        shapes.append(cur.shape[:2])
        cur = cv2.pyrDown(cur)
        levels += 1
    rem2 = (sigma / (2 ** levels)) ** 2 - sum(1.0 / (4 ** i) for i in range(1, levels + 1))
    cur = cv2.GaussianBlur(cur, (0, 0), float(np.sqrt(max(rem2, 0.25))))
    for hh, ww in reversed(shapes):
        cur = cv2.pyrUp(cur, dstsize=(ww, hh))
    return cur


def normconv(img, mask, sigmas, eps=0.03):
    m = mask.astype(np.float32)
    num, den = np.zeros_like(img, dtype=np.float32), np.zeros(m.shape, np.float32)
    for i, s in enumerate(sigmas):
        wgt = eps ** i
        num += wgt * blur(img * m[..., None], s)
        den += wgt * blur(m, s)
    return num / np.maximum(den, 1e-12)[..., None]


def _bridge_attached_or_near(sub_half, keep, ring, open_k, *, min_area=None, attach_to_subject=False):
    far = _morph(keep & (_dist_l2(sub_half, invert=True) > ring), cv2.MORPH_OPEN, open_k)
    reach = 4 * int(round(ring)) + 1
    if attach_to_subject:
        _, ok, lab = _filter_components(far, min_area * far.size)
        near_subject = cv2.dilate(sub_half.astype(np.uint8), _ellipse(reach)) > 0
        attached = np.zeros(len(ok), bool)
        attached[np.unique(lab[near_subject & (far > 0)])] = True
        far = (ok & attached)[lab].astype(np.uint8)
    region = keep & ((far > 0) | (cv2.dilate(far, _ellipse(reach)) > 0))
    return _fill_enclosed((sub_half | region).astype(np.uint8)).astype(bool), region


def _protect_detail_mask(sub_half, G, k_bg, fused_half, energy_fn, factor, ratio, keep_share,
                         ring, open_k, *, min_area=None, attach_to_subject=False, levels=None, cancelled=None):
    levels = _smooth.brightness_levels(G, k_bg) if levels is None else levels
    eb = energy_fn(G[k_bg])
    ef = None
    for k in range(len(G)):
        _check_cancel(cancelled)
        if k == k_bg:
            continue
        m = energy_fn(G[k] * np.float32(levels[k_bg] / levels[k]))
        ef = m if ef is None else np.maximum(ef, m, out=ef)
    if ef is None:
        return sub_half, 0.0
    keep = (ef > factor * np.percentile(ef, 1)) & (ef > ratio * eb)
    if fused_half is not None:
        keep &= energy_fn(fused_half) > keep_share * ef
    keep = _morph(keep, cv2.MORPH_CLOSE, _ksize(9)) > 0
    sub, _ = _bridge_attached_or_near(
        sub_half, keep, ring, open_k, min_area=min_area, attach_to_subject=attach_to_subject)
    return sub, float(keep.mean())


def protect_visible_detail(sub_half, G, k_bg, fused_half=None, factor=4.0, ratio=3.0, spread=None,
                           keep_share=0.25, levels=None, *, cancelled=None):
    """Never replace what the stacked image clearly shows."""
    spread = _px(6) if spread is None else spread
    smooth = _sigma(3)
    return _protect_detail_mask(
        sub_half, G, k_bg, fused_half, lambda g: _laplacian_energy(g, smooth, pre_sigma=0.8),
        factor, ratio, keep_share, spread + _px(2), _ksize(5),
        levels=levels, cancelled=cancelled)


NEAR_FOREGROUND_CURVE_SHARE = 0.05


def near_foreground(sub_half, G, near_end, far_end, levels=None, ratio=4.0, factor=4.0,
                    min_area=1e-3, max_gap=1e-2, *, valid=None, cancelled=None):
    fine, coarse = max(1.0, _px(1.5)), max(8.0 / 3.0, _px(4.0))
    eligible = ~sub_half
    if valid is not None:
        radius = 2 * math.ceil(4 * coarse)
        valid = cv2.erode(valid.view(np.uint8), np.ones((2 * radius + 1,) * 2, np.uint8)).view(bool)
        if not valid.any():
            return np.zeros_like(sub_half)
        eligible &= valid
    levels = _smooth.brightness_levels(G, far_end) if levels is None else levels
    near = G[near_end] * np.float32(levels[far_end] / levels[near_end])
    def band(gray):
        _check_cancel(cancelled)
        return _bandpass_energy(gray, fine, coarse, coarse)
    e_near, e_far = band(near), band(G[far_end])
    floor = np.percentile(e_near if valid is None else e_near[valid], 1)
    front = eligible & (e_near > ratio * e_far) & (e_near > factor * floor)
    del e_near, e_far
    front = _morph(_morph(front, cv2.MORPH_OPEN, _ksize(7)), cv2.MORPH_CLOSE, _ksize(21)) & eligible
    front, keep, _ = _filter_components(front, min_area * front.size)
    broad = _smooth.near_areas(sub_half, near, G[far_end], _px(32.0), valid) & eligible
    if not keep.any():
        return broad
    count, labels, stats, _ = cv2.connectedComponentsWithStats((eligible & ~front).astype(np.uint8), connectivity=4)
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    touching = np.zeros(count, bool)
    touching[labels[cv2.dilate(front.astype(np.uint8), cross) > 0]] = True
    (height, width), (x, y, w, h, area) = front.shape, stats.T
    enclosed = (x > 0) & (y > 0) & (x + w < width) & (y + h < height)
    enclosed[labels[cv2.dilate((~eligible).astype(np.uint8), cross) > 0]] = False
    keep_gap = touching & (enclosed | (area < max_gap * front.size))
    keep_gap[0] = False
    return front | keep_gap[labels] | broad


def protect_focused_objects(sub_half, G, k_bg, fused_half, ratio=6.0, factor=4.0, keep_share=0.25,
                            ring=None, min_area=2e-4, levels=None, *, cancelled=None):
    ring = _px(22) if ring is None else ring
    s1, s2, smooth = _sigma(1.5), _sigma(4.0), _sigma(4)
    return _protect_detail_mask(
        sub_half, G, k_bg, fused_half, lambda g: _bandpass_energy(g, s1, s2, smooth),
        factor, ratio, keep_share, ring, _ksize(7), min_area=min_area,
        attach_to_subject=True, levels=levels, cancelled=cancelled)[0]


def object_size_cap(sub_half, shape, factor=6.0, floor=None):
    floor = _px(32.0) if floor is None else floor
    sub8 = sub_half.astype(np.uint8)
    d_in = _dist_l2(sub8) * 2
    n, lab = cv2.connectedComponents(sub8, connectivity=8)
    rad = np.zeros(n, np.float32)
    np.maximum.at(rad, lab.ravel(), d_in.ravel())
    cap_half = np.maximum(factor * rad[_voronoi_propagate(sub_half, lab[sub8 > 0])[0]], floor).astype(np.float32)
    return _resize_hw(blur(cv2.erode(cap_half, _ellipse(_ksize(49))), _sigma(12.0)), shape, cv2.INTER_LINEAR)


def lp_background(img, bgmask, sigma, scale=4):
    shape_s = (bgmask.shape[0] // scale, bgmask.shape[1] // scale)
    sg = sigma / scale
    return normconv(_resize_hw(img, shape_s, cv2.INTER_AREA),
                    _resize_hw(bgmask.astype(np.float32), shape_s, cv2.INTER_AREA), (sg, 3 * sg, 9 * sg, 27 * sg))


def _range_area(image, mask, size, gains=None, threads=1):
    """Apply the exposure gain and validity weights before area averaging."""
    if (isinstance(gains, np.ndarray) and gains.dtype == np.float32 and gains.shape == (3,)
            and image.dtype == np.uint16 and image.ndim == 3 and image.shape[2] == 3
            and image.flags.c_contiguous and min(image.shape[:2]) >= 16
            and size == (image.shape[1] // 4, image.shape[0] // 4)
            and image.shape[0] % 4 == image.shape[1] % 4 == 0
            and (mask is None or (mask.dtype == np.bool_ and mask.ndim == 2
                                  and mask.shape == image.shape[:2] and mask.flags.c_contiguous))):
        from core._native import load_native
        kernel = getattr(load_native(), "background_area4", None)
        if kernel is not None:
            small = np.empty((size[1], size[0], 3), np.float32)
            coverage = None if mask is None else np.empty(small.shape[:2], np.float32)
            kernel(image, mask, np.ascontiguousarray(gains), small, coverage, threads)
            return small, coverage
    if gains is not None:
        image = _apply_match_gains(image, gains)
    coverage = None
    if mask is not None:
        coverage = cv2.resize(mask.astype(np.float32), size, interpolation=cv2.INTER_AREA)
        image = cv2.copyTo(image, mask.view(np.uint8)) if mask.dtype == np.bool_ else image * mask[..., None]
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA), coverage


def _background_threads(thread_count, resource_preference=_rp.PREFERENCE_DEFAULT) -> int:
    """Resolve the thread allowance for work on one frame at a time."""
    if thread_count is None or (requested := max(0, int(thread_count))) == 1:
        return 1
    ceiling = _rp.native_thread_ceiling(preference=resource_preference, user_threads=requested)
    return ceiling if requested > 0 else min(max(1, cv2.getNumThreads()), ceiling)


def recorded_range(count, load_matched, shape, sigma=None, scale=4, valid_masks=None, *,
                   cancelled=None, progress=None, match_frame=None, threads=1, resource_preference=None):
    sigma = _px(6.0) if sigma is None else sigma
    if resource_preference is not None:
        threads = _background_threads(threads, resource_preference)
    H, W = shape
    size, lo, hi, seen = (W // scale, H // scale), None, None, None
    for k in range(count):
        _check_cancel(cancelled)
        f, mask = load_matched(k)
        if valid_masks is not None:
            mask = valid_masks[k]
        f, gains = match_frame(k, f, mask) if match_frame is not None else (f, None)
        small, m = _range_area(f, mask, size, gains, threads)
        del f
        q, usable = cv2.GaussianBlur(small, (0, 0), sigma / scale), None
        if m is not None:
            denominator = cv2.GaussianBlur(m, (0, 0), sigma / scale)
            usable = denominator > 1e-3
            np.maximum(denominator, 1e-12, out=denominator)
            q /= denominator[..., None]
        if lo is None:
            lo, hi, seen = np.full_like(q, np.inf), np.full_like(q, -np.inf), np.zeros(q.shape[:2], bool)
        if usable is None or usable.all():
            np.minimum(lo, q, out=lo)
            np.maximum(hi, q, out=hi)
            seen.fill(True)
        else:
            np.minimum(lo, q, out=lo, where=usable[..., None])
            np.maximum(hi, q, out=hi, where=usable[..., None])
            seen |= usable
        _notify(progress, (k + 1) / count)
    lo[~seen], hi[~seen] = -np.inf, np.inf
    return lo, hi


def contour_profile(D, sub_q, zone_q, seg=None, dbin=None):
    """The part of a deviation field that follows the subject outline."""
    seg, dbin = (max(4, int(round(_px(24)))) if seg is None else seg), (_px(2) if dbin is None else dbin)
    cs, _ = cv2.findContours(sub_q.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    seg_of, next_seg, neighbours = np.full(sub_q.shape, -1, np.int64), 0, {}
    for c in cs:
        pts = c[:, 0]
        if len(pts) < seg:
            continue
        ids = next_seg + np.arange(len(pts)) // seg
        n = int(ids.max() - next_seg + 1)
        for j in range(n):
            neighbours[next_seg + j] = [next_seg + (j + o) % n for o in (-1, 1)]
        seg_of[pts[:, 1], pts[:, 0]] = ids
        next_seg += n
    if next_seg == 0:
        return np.zeros_like(D)
    pix_seg, dq = _voronoi_propagate(seg_of >= 0, seg_of[seg_of >= 0])
    sel = zone_q & (~sub_q)
    nb = int(np.ceil(dq[sel].max() / dbin)) + 1 if sel.any() else 1
    key, vals = pix_seg[sel] * nb + (dq[sel] / dbin).astype(np.int64), D[sel]
    uk, inv = np.unique(key, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    bounds = np.searchsorted(inv[order], np.arange(len(uk) + 1))
    med = {int(k_): np.median(vals[order[bounds[j]:bounds[j + 1]]], axis=0)
           for j, k_ in enumerate(uk) if bounds[j + 1] - bounds[j] >= 4}
    by_seg = {}
    for k_ in med:
        sg_, b = divmod(k_, nb)
        by_seg.setdefault(sg_, []).append(b)
    for sg_, bs in by_seg.items():
        bs = sorted(bs)
        vals_b = np.stack([med[sg_ * nb + b] for b in bs])
        resid = vals_b - np.broadcast_to(vals_b[-2:].mean(axis=0), vals_b.shape)
        for j, b in enumerate(bs):
            med[sg_ * nb + b] = resid[j]
    smooth = np.zeros((len(uk), D.shape[2]), np.float32)
    for j, k_ in enumerate(uk):
        sg_, b = divmod(int(k_), nb)
        hits = [(med[s2 * nb + b], wt) for s2, wt in ((sg_, 2.0), *[(x, 1.0) for x in neighbours.get(sg_, [])]) if s2 * nb + b in med]
        if hits:
            smooth[j] = sum(wt * v for v, wt in hits) / sum(wt for _v, wt in hits)
    size = int(uk.max()) + 2 if len(uk) else 1
    table, have = np.zeros((size, D.shape[2]), np.float32), np.zeros(size, bool)
    table[uk], have[uk] = smooth, True
    pos = dq[sel] / dbin - 0.5
    b0 = np.clip(np.floor(pos).astype(np.int64), 0, nb - 1)
    frac, prof = np.clip(pos - b0, 0, 1)[:, None], np.zeros_like(D)
    k0, k1 = np.clip(pix_seg[sel] * nb + b0, 0, size - 1), np.clip(pix_seg[sel] * nb + np.minimum(b0 + 1, nb - 1), 0, size - 1)
    v0 = table[k0]
    prof[sel] = v0 * (1 - frac) + np.where(have[k1][:, None], table[k1], v0) * frac
    msk = sel.astype(np.float32)
    num, den = cv2.GaussianBlur(prof * msk[..., None], (0, 0), _sigma(3.0)), cv2.GaussianBlur(msk, (0, 0), _sigma(3.0))
    return np.where(sel[..., None], num / np.maximum(den, 1e-3)[..., None], 0).astype(np.float32)


def halo_directions(prof, bg, img_q, sub_q, ring=None):
    ring = _px(6) if ring is None else ring
    inner = sub_q & (_dist_l2(sub_q) <= ring)
    if not inner.any():
        return prof
    subc = normconv(img_q.astype(np.float32), inner, tuple(_sigma(v) for v in (3, 9, 27, 81)))
    u1, u2 = subc - bg, -bg
    a11, a22, a12 = (u1 * u1).sum(2), (u2 * u2).sum(2), (u1 * u2).sum(2)
    b1, b2, det = (u1 * prof).sum(2), (u2 * prof).sum(2), a11 * a22 - a12 * a12
    ok = np.abs(det) > 1e-6 * np.maximum(a11 * a22, 1e-12)
    safe_det = np.where(ok, det, 1)
    c1, c2 = np.where(ok, (b1 * a22 - b2 * a12) / safe_det, 0), np.where(ok, (b2 * a11 - b1 * a12) / safe_det, 0)
    both = (c1 >= 0) & (c2 >= 0)
    s1, s2 = np.clip(b1 / np.maximum(a11, 1e-12), 0, None), np.clip(b2 / np.maximum(a22, 1e-12), 0, None)
    use1 = ((prof - s1[..., None] * u1) ** 2).sum(2) <= ((prof - s2[..., None] * u2) ** 2).sum(2)
    return (np.where(both, c1, np.where(use1, s1, 0))[..., None] * u1
            + np.where(both, c2, np.where(use1, 0, s2))[..., None] * u2).astype(np.float32)


def clean_edges(fz, est, sub, dist, Wmap, lo_q, hi_q, strength, scale=4):
    H, W = dist.shape
    shape_q = (H // scale, W // scale)
    lpf = lp_background(fz, (~sub) & (dist > _px(2)), _px(6.0), scale)
    D, dq = lpf - _resize_hw(est, shape_q, cv2.INTER_AREA), _resize_hw(dist, shape_q, cv2.INTER_NEAREST)
    Wq = _resize_hw(Wmap, shape_q, cv2.INTER_LINEAR)
    sub_q, fz_q = _resize_hw(sub.astype(np.uint8), shape_q, cv2.INTER_NEAREST) > 0, _resize_hw(fz, shape_q, cv2.INTER_AREA)
    prof = halo_directions(contour_profile(D, sub_q, (dq > 0) & (dq < 1.2 * Wq)), lpf, fz_q, sub_q)
    cap = 0.12 * np.abs(lpf)
    corrected = np.clip(np.clip(lpf - prof, lo_q, hi_q), lpf - cap, lpf + cap)
    weight = _smoothstep(np.clip(1.0 - dq / np.maximum(1.2 * Wq, 1.0), 0, 1)) * strength
    lum = cv2.cvtColor(fz_q, cv2.COLOR_BGR2GRAY)
    ref = np.median(lum[~sub_q]) if (~sub_q).any() else np.median(lum)
    dark = ((lum < 0.35 * ref) & ~sub_q).astype(np.uint8)
    if dark.any():
        near_dark = _dist_l2(1 - dark) < np.maximum(1.5 * Wq / scale, _px(8))
        weight = cv2.GaussianBlur((weight * (~near_dark)).astype(np.float32), (0, 0), _sigma(4))
    shift_q = (corrected - lpf) * weight[..., None] * (~sub_q)[..., None]
    if (~sub_q).any():
        shift_q = normconv(shift_q, ~sub_q, tuple(_sigma(v) for v in (1.0, 2.0, 4.0)))
    return _resize_hw(shift_q, (H, W), cv2.INTER_LINEAR)


def classify_never_sharp(sub, peak_half, peak_t, idx_half, N, fused, dist, *, cancelled=None):
    h, w = peak_half.shape
    never = np.clip((peak_t - peak_half) / 0.5, 0, 1).astype(np.float32)
    ends = _median_blur_index(idx_half, _ksize(5), cancelled=cancelled)
    at_end = ((ends == 0) | (ends == N - 1)).astype(np.float32)
    g = _resize_hw(cv2.cvtColor(fused.astype(np.float32) / 257.0, cv2.COLOR_BGR2GRAY), (h, w), cv2.INTER_AREA)
    noise = 1.4826 * float(np.median(np.abs(g - cv2.GaussianBlur(g, (0, 0), 1.5)))) + 1e-3
    sg = _sigma(3)
    local = np.sqrt(np.maximum(cv2.GaussianBlur(g * g, (0, 0), sg) - cv2.GaussianBlur(g, (0, 0), sg) ** 2, 0))
    flat = np.clip((4 * noise - local) / (2 * noise), 0, 1).astype(np.float32)
    sub_h = _resize_hw(sub.astype(np.uint8), (h, w), cv2.INTER_NEAREST)
    step = ((_sobel_mag(ends.astype(np.float32)) > 0.6) & (sub_h > 0)).astype(np.uint8)
    outline = cv2.morphologyEx(sub_h, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    near_block = (_dist_l2(np.maximum(step, outline) == 0) < _px(30)).astype(np.float32)
    up = lambda x: _resize_hw(x, sub.shape, cv2.INTER_LINEAR) * sub
    rest = never * (1 - at_end)
    return up(rest * np.maximum(near_block, 1 - flat)), up(never * at_end), up(rest * (1 - near_block) * flat)


def _noise_high_pass(img):
    high = cv2.GaussianBlur(img, (0, 0), 1.5)
    np.subtract(img, high, out=high)
    return high


def _masked_noise_median(high, mask, count):
    samples = np.empty((count, *high.shape[2:]), high.dtype)
    offset = 0
    for rows in _composite_rows(mask.shape):
        selected = high[rows][mask[rows]]
        end = offset + len(selected)
        samples[offset:end] = selected
        offset = end
    np.abs(samples, out=samples)
    return np.median(samples.reshape(-1), overwrite_input=True)


def match_noise(bgf, fz, dist):
    """Scale the background frame's fine grain to the fused image's."""
    far = dist > _px(150)
    count = int(far.sum())
    if count < _area(10000):
        return bgf, 1.0
    hb = _noise_high_pass(bgf)
    ratio = float(np.clip(_masked_noise_median(_noise_high_pass(fz), far, count)
                          / max(_masked_noise_median(hb, far, count), 1e-6), 0.3, 1.0))
    del far
    dtype = np.result_type(hb, 1 - ratio)
    result = hb if hb.dtype == dtype else np.empty_like(bgf, dtype=dtype)
    for rows in _composite_rows(dist.shape):
        result[rows] = bgf[rows] - hb[rows] * (1 - ratio)
    return result, ratio


def soft_object_mask(fz, est, dist, sub, width):
    """Objects the fused result clearly shows inside the rebuilt zone."""
    lf, le = _bgr_lum(fz), _bgr_lum(est)
    obj = _morph((dist > 0) & (dist < 1.5 * width) & (np.abs(lf - le) > np.maximum(1.0 * le, 10.0)),
                 cv2.MORPH_OPEN, 3, ellipse=False)
    near = cv2.dilate(sub.astype(np.uint8), np.ones((_ksize(5), _ksize(5)), np.uint8))
    touching, _, _, _ = _touching_components(obj, near > 0)
    return cv2.GaussianBlur(cv2.dilate(touching.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32),
                            (0, 0), 1.5)


def _spill_radius_results(G, sub_half, k_edge, k_fars, floor=None, map_targets=None, *, cancelled=None):
    floor = _px(16.0) if floor is None else floor
    targets = tuple(dict.fromkeys(int(k) for k in k_fars))
    wanted_maps, background = set(targets if map_targets is None else map(int, map_targets)), ~sub_half
    d = _dist_l2(background) * 2
    farzone = background & (d > _px(256))
    has_farzone = bool(farzone.any())
    lowpass = lambda k: cv2.GaussianBlur(
        G[k] / max(float(np.median(G[k][farzone])), 1e-6) if has_farzone else G[k], (0, 0), _sigma(3))
    far_images = {k: lowpass(k) for k in targets}
    edges = [_px(e) for e in (0, 16, 32, 48, 64, 96, 128, 192, 256, 384)]
    bins = _DistanceBins(d, edges)
    ratios, weights = {k: [] for k in targets}, {k: [] for k in targets}
    for frame in np.unique(k_edge[background]):
        _check_cancel(cancelled)
        frame, sel = int(frame), background & (k_edge == int(frame))
        weight = int(sel.sum())
        active = [k for k in targets if abs(k - frame) >= 2 and weight >= _area(2000)]
        if not active:
            continue
        near = far_images[frame] if frame in far_images else lowpass(frame)
        groups, tail = bins.select(sel), sel & farzone
        tail_count = int(tail.sum())
        for k_far in active:
            diff = np.abs(far_images[k_far] - near)
            prof = _bin_means(diff, groups)
            if not np.isfinite(prof[0]):
                continue
            base = min(float(np.median(diff[tail])) if tail_count > _area(500) else np.inf, np.nanmin(prof))
            far_mean = np.nanmean(prof[6:]) if np.isfinite(prof[6:]).any() else base
            if prof[0] < 1.5 * far_mean:
                continue
            limit, radius = base + 0.15 * (prof[0] - base), edges[1]
            for hi, value in zip(edges[1:], prof):
                if not np.isfinite(value) or value <= limit:
                    break
                radius = hi
            ratios[k_far].append(radius / abs(k_far - frame))
            weights[k_far].append(weight)
    results = {}
    for k_far in targets:
        per_step = 1.5 * _weighted_median(ratios[k_far], weights[k_far]) if ratios[k_far] else _px(48.0) / max(len(G) // 2, 1)
        table = {dk: float(np.clip(per_step * dk, floor, _px(384))) for dk in range(len(G))}
        table["per_step_raw"] = per_step / 1.5
        rmap = (cv2.GaussianBlur(np.fromiter((table[abs(k_far - k)] for k in range(len(G))), np.float32, count=len(G))[k_edge],
                                 (0, 0), _sigma(8)) if k_far in wanted_maps else None)
        results[k_far] = rmap, table
    return results


def spill_radius_map(G, sub_half, k_edge, k_far, floor=None):
    """Per-pixel distance (full-res px) over which the far frame still shows defocus glow."""
    return _spill_radius_results(G, sub_half, k_edge, (k_far,), floor)[int(k_far)]


def background_curve(G, bgmask, *, cancelled=None):
    """Coarse-scale background detail per frame (rises toward the far end)."""
    shape_q = (G.shape[1] // 4, G.shape[2] // 4)
    m = _resize_hw(bgmask.astype(np.uint8), shape_q, cv2.INTER_NEAREST) > 0
    out = []
    for g in G:
        _check_cancel(cancelled)
        lap = cv2.Laplacian(_resize_hw(g, shape_q, cv2.INTER_AREA), cv2.CV_32F, ksize=3)
        out.append(float((lap[m] ** 2).mean()))
    return np.array(out)


def _u16(img: np.ndarray) -> np.ndarray:
    """Any project image -> uint16 BGR (8-bit x257, float 0-255 scaled)."""
    if img.ndim == 3 and img.shape[2] == 3:
        if img.dtype == np.uint16:
            return np.ascontiguousarray(img)
        if img.dtype == np.uint8:
            return np.ascontiguousarray(img, dtype=np.uint16) * np.uint16(257)
    return np.clip(_to16f(img), 0, 65535).astype(np.uint16)


def _match_medians(image, sample, count):
    """Exact channel medians in uint16 intensity units on a nonempty mask."""
    levels = 256 if image.dtype == np.uint8 else 65536
    result = np.empty(3, np.float32)
    channels = 1 if image.ndim == 2 else 3
    for c in range(channels):
        if levels <= count <= 1 << 24:
            hist = cv2.calcHist([image], [c], sample.view(np.uint8), [levels], [0, levels])
            middle = hist.cumsum(dtype=np.int64).searchsorted(((count + 1) // 2, count // 2 + 1))
            result[c] = (middle[0] + middle[1]) * 0.5
        else:
            channel = image if image.ndim == 2 else image[..., c]
            result[c] = np.median(channel[sample], overwrite_input=True)
    if channels == 1:
        result[1:] = result[0]
    if levels == 256:
        result *= 257
    return result


_U8_LEVELS_16F = (np.arange(256, dtype=np.float32) * 257).reshape(256, 1, 1)


def _apply_match_gains(image, gains):
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    if image.dtype == np.uint8:
        return cv2.LUT(image, _U8_LEVELS_16F * gains)
    return cv2.multiply(image, tuple(map(float, gains)), dtype=cv2.CV_32F)


def replace_background(frames: Sequence[np.ndarray], fused: np.ndarray, **kwargs) -> BackgroundFillResult:
    """Replace the background of `fused` with one of `frames`."""
    scale = (max(fused.shape[:2]) / REFERENCE_LONG_SIDE if fused.ndim >= 2 else 1.0) if SCALE_OVERRIDE is None else SCALE_OVERRIDE
    token = _SCALE.set(float(scale))
    try:
        with _fs.scratch_directory():
            return _replace_background(frames, fused, **kwargs)
    finally:
        _SCALE.reset(token)


def _validate_bg_inputs(frames, fused, preset, near_end, valid_masks, aligned, composite_onto):
    N, (H, W) = len(frames), fused.shape[:2]
    bad_near = near_end is not None and (not isinstance(near_end, (int, np.integer)) or isinstance(near_end, bool) or near_end not in (0, N - 1))
    checks = (
        (preset not in PRESETS, f"unknown preset {preset!r}"),
        (N < 2, "background replacement needs at least two frames"),
        (bad_near, "near_end must be the first or the last frame"),
        (composite_onto is not None and (composite_onto.shape != fused.shape or composite_onto.dtype != fused.dtype),
         "composite_onto must match the stacked image's shape and type"),
        (H < 64 or W < 64, "image too small for background replacement"),
        (any(f.shape[:2] != (H, W) for f in frames), "every frame must match the result's size"),
        (not isinstance(aligned, bool) and len(aligned) != N, "aligned flags must match the frame count"),
        (valid_masks is not None and len(valid_masks) != N, "valid_masks must match the frame count"),
        (valid_masks is not None and any(m is not None and np.shape(m) != (H, W) for m in valid_masks),
         "every validity mask must match the result's size"),
    )
    for cond, msg in checks:
        if cond:
            raise BackgroundFillError(msg)
    near_end = None if near_end is None else int(near_end)
    return near_end, None if near_end is None else N - 1 - near_end, H, W


def _dark_level(frames):
    return _smooth.DARK_8_BIT if any(frame.dtype == np.uint8 for frame in frames) else _smooth.DARK


def _build_gray_stack(frames, H, W, near_end, known_far, disk_backed, gpu_focus,
                      prepare_workers, decode_threads, thread_count, resource_preference,
                      load_frame, load_mask, cancelled, advance, resource_notice):
    N, shape = len(frames), (len(frames), H // 2, W // 2)
    G = _fs.create_frame(shape, np.float32) if disk_backed else np.empty(shape, np.float32)
    if disk_backed:
        _notify(resource_notice, 'disk_focus')
    places, valid_ends, g = [], None, np.empty((H, W), np.float32)
    with contextlib.ExitStack() as reads:
        if prepare_workers > 1 and any(_sf.frame_resolution_bytes(f, metadata_only=True) for f in frames):
            reads.enter_context(_sf.without_source_cache_growth())
            reads.enter_context(_sf.source_tiff_workers(1))
            loaded = reads.enter_context(contextlib.closing(_sf.resolve_frames_in_order(
                frames, prepare_workers, should_cancel=cancelled, thread_count=thread_count, resource_preference=resource_preference)))
        else:
            loaded = (load_frame(k) for k in range(N))
        for k in range(N):
            _check_cancel(cancelled)
            f = next(loaded)
            for y0 in range(0, H, 128):
                if y0:
                    _check_cancel(cancelled)
                rows = slice(y0, min(H, y0 + 128))
                cv2.cvtColor(_u16(f[rows]).astype(np.float32) / np.float32(65535.0), cv2.COLOR_BGR2GRAY, dst=g[rows])
            cv2.resize(g, (W // 2, H // 2), interpolation=cv2.INTER_AREA, dst=G[k])
            if k in (near_end, known_far) and (valid := load_mask(k, f)) is not None:
                np.logical_not(valid, out=g)
                valid = cv2.resize(g, (W // 2, H // 2), interpolation=cv2.INTER_AREA) == 0
                valid_ends = valid if valid_ends is None else (valid_ends & valid)
            places.append(_smooth.places(G[k]))
            del f
            _notify(advance, 0.5 + 0.5 * (k + 1) / N)
    reference, dark = places[N - 1 if near_end is None else known_far], _dark_level(frames)
    return G, [_smooth.brightness_level(own, reference, dark) for own in places], valid_ends


def _composite_background_image(fused, composite_onto, fz, bgf, alpha, sub, valid_bg, keep_front, shift, cancelled):
    return _composite_background_image_impl(fused, composite_onto, fz, bgf, alpha, sub, valid_bg, keep_front,
                                            shift, cancelled, _check_cancel, _u16, _from16f)


def _select_background_frame(G, sub_half, idx, away, near_end, known_far, N, preset, background_frame,
                             levels, dark, color_half, keep_soft_parts, min_island, max_subject, cancelled):
    curve = background_curve(G, away, cancelled=cancelled)
    far_end = N - 1 if curve[-1] >= curve[0] else 0
    if near_end is not None:
        if far_end != known_far:
            log.info("focus metadata puts the far end at frame %d, not %d", known_far, far_end)
        far_end = known_far
    tied = np.flatnonzero(curve <= curve.min() * 1.03)
    k_soft = int(tied[np.argmin(np.abs(tied - (float(np.median(idx[sub_half])) if sub_half.any() else N / 2)))])
    if background_frame is not None:
        if not 0 <= background_frame < N:
            raise BackgroundFillError("background frame index out of range")
        k_bg, used = int(background_frame), "forced"
    else:
        k_bg, used = (far_end, "sharp") if preset == "sharp" else (k_soft, "soft")
    sub_half, _t, _n, _pct = protect_missed_subject(sub_half, G, far_end, min_island * sub_half.size, cancelled=cancelled)
    gray_fused = cv2.cvtColor(color_half, cv2.COLOR_BGR2GRAY)
    fused_level = levels[far_end] * _smooth.brightness_level(_smooth.places(gray_fused), _smooth.places(G[far_end]), dark)
    protect = lambda k: protect_visible_detail(
        sub_half, G, k, gray_fused * np.float32(levels[k] / fused_level), levels=levels, cancelled=cancelled)[0]
    protected = protect(k_bg)
    free = max(1.0 - float(sub_half.mean()), 1e-6)
    recorded_share = float(protected.mean() - sub_half.mean()) / free
    if preset == "auto" and background_frame is None and far_end != k_soft and (recorded_share > AUTO_SHARP_SHARE or _smooth.outline_drop(
            sub_half, idx, G[k_soft] * np.float32(levels[far_end] / levels[k_soft]), G[far_end], far_end, N, _sigma(1.0)) > _smooth.MAX_DROP):
        k_bg, used, protected = far_end, "sharp", protect(far_end)
    if keep_soft_parts:
        protected = protect_focused_objects(
            protected, G, k_bg, gray_fused * np.float32(levels[k_bg] / fused_level),
            levels=levels, cancelled=cancelled)
    return _smooth.smooth_subject(protected, G, idx, far_end, _sigma(6.0), min_island * sub_half.size, color_half, max_subject, lambda: _check_cancel(cancelled), levels), k_bg, used, far_end, recorded_share, free


def _replace_background(frames: Sequence[np.ndarray], fused: np.ndarray, *, preset: str = "auto", clean: bool = True,
                        background_frame: Optional[int] = None, max_subject: float = MAX_SUBJECT_DEFAULT,
                        keep_soft_parts: bool = False, near_end: Optional[int] = None,
                        valid_masks: Optional[Sequence[Optional[np.ndarray]]] = None,
                        aligned: bool | Sequence[bool] = False, composite_onto: Optional[np.ndarray] = None,
                        use_gpu: bool = True, thread_count: int = 1, resource_preference: str = _rp.PREFERENCE_DEFAULT,
                        progress: Optional[Callable[[float, str], None]] = None,
                        resource_notice: Optional[Callable[[str], None]] = None,
                        cancelled: Optional[Callable[[], bool]] = None) -> BackgroundFillResult:
    from core.registration import deferred_ecc_warp_accelerator
    from core.render_context import _alignment_valid_mask
    N, (near_end, known_far, H, W) = len(frames), _validate_bg_inputs(frames, fused, preset, near_end, valid_masks, aligned, composite_onto)
    _check_cancel(cancelled)
    decode, stack_bytes = max(_sf.frame_resolution_bytes(f, metadata_only=True) for f in frames), _gray_stack_bytes(H, W, N)
    gpu_focus = use_gpu and stack_bytes >= _GPU_FOCUS_MIN_BYTES
    if gpu_focus:
        from ._background_focus_gpu import device_available
        gpu_focus = device_available()
    resident, plan_prep = background_working_set_bytes(H, W, N, use_gpu=gpu_focus, decode_bytes=decode), decode > 0 and thread_count not in (None, 1)
    snapshot = _rp.probe_resources() if plan_prep else _rp.probe_memory()
    disk_backed, prepare_workers = resident > _rp.ram_budget(snapshot), 1
    if plan_prep and not disk_backed:
        plan = _rp.plan_execution(_rp.Workload(algorithm="decode", frames=N, outer_tasks=min(8, N), fixed_bytes=resident - decode, per_worker_bytes=decode),
                                  snapshot=snapshot, preference=resource_preference, user_threads=thread_count)
        prepare_workers = min(plan.workers, plan.max_in_flight)
        _rp.require_memory(required := background_working_set_bytes(H, W, N, use_gpu=gpu_focus, decode_bytes=decode, prepare_workers=prepare_workers), snapshot)
    else:
        required = background_working_set_bytes(H, W, N, disk_backed=True, use_gpu=gpu_focus, decode_bytes=decode) if disk_backed else resident
        _rp.require_memory(required)
    scratch_bytes = stack_bytes * (1 + int(gpu_focus)) if disk_backed else 0
    log.info('Background working set: %d admitted RAM bytes, %d focus table scratch bytes, %d frames, up to %d preparation workers',
             required, scratch_bytes, N, prepare_workers)
    decode_threads = _background_threads(thread_count, resource_preference) if decode else 1
    def load_frame(index):
        with _sf.without_source_cache_growth(), _sf.source_tiff_workers(decode_threads):
            return _sf.resolve_frame(frames[index], should_cancel=cancelled)
    def load_mask(index, pixels):
        if valid_masks is not None:
            return None if (m := valid_masks[index]) is None else np.asarray(m, dtype=bool)
        return _alignment_valid_mask(pixels, should_cancel=cancelled) if (aligned if isinstance(aligned, bool) else aligned[index]) else None
    stage_index, stage_name, stage_count = -1, '', 12 + int(bool(clean))
    advance = (lambda frac: progress((stage_index + frac) / stage_count, stage_name)) if progress is not None else None
    def step(msg: str) -> None:
        nonlocal stage_index, stage_name
        _check_cancel(cancelled)
        stage_index, stage_name = stage_index + 1, msg
        _notify(advance, 0.)
    margin, feather, halo_fill, min_island, big = _px(2.0), _px(6.0), _px(32.0), 2e-5, 0.08 * float(np.hypot(H, W))
    step("preparing source frames")
    if disk_backed or decode:
        _sf.select_frame_scratch(frames, preferred_size=scratch_bytes + (sum(f.nbytes for f in frames) if clean and decode else 0), should_cancel=cancelled)
    if clean and decode:
        with _sf.without_source_cache_growth(), deferred_ecc_warp_accelerator(use_gpu), _sf.source_tiff_workers(1 if prepare_workers > 1 else decode_threads):
            try:
                frames = _sf.materialize_for_repeated_access(
                    frames, cancelled, thread_count=prepare_workers, staging_bytes=scratch_bytes,
                    resource_preference=resource_preference, required=True, parallel_processed=prepare_workers > 1,
                    progress_callback=None if advance is None else lambda done, total: advance(0.5 * done / total))
            except _fs.ScratchSpaceError as exc:
                log.info('Background reading aligned sources on demand: %s', str(exc))
                _notify(resource_notice, 'source_on_demand')
    G, levels, valid_ends = _build_gray_stack(
        frames, H, W, near_end, known_far, disk_backed, gpu_focus, prepare_workers,
        decode_threads, thread_count, resource_preference, load_frame, load_mask, cancelled, advance, resource_notice)
    step("analysing focus")
    measures, idx = focus_measures(G, cancelled=cancelled, use_gpu=gpu_focus, progress=advance, resource_notice=resource_notice)
    sub_half, thresh = subject_mask(measures, ["ratio", "peak"], None, min_island)
    peak, fused16 = measures["peak"], _u16(fused)
    del measures
    color_half = _resize_hw(fused16, G.shape[1:], cv2.INTER_AREA).astype(np.float32) / 65535.0
    step("finding the subject's outline")
    sub_half = fine_outline(sub_half, G, color_half, cancelled=cancelled)
    away = _dist_l2(sub_half, invert=True) > _px(20)
    if away.sum() < _area(64):
        raise BackgroundFillError("no background found: the whole frame looks like subject")
    front_half = None
    if near_end is not None:
        front_half = near_foreground(sub_half, G, near_end, known_far, levels, valid=valid_ends, cancelled=cancelled)
        del valid_ends
        if front_half.sum() >= NEAR_FOREGROUND_CURVE_SHARE * max(int((~sub_half).sum()), 1) and (spare := away & ~front_half).sum() >= _area(64):
            away = spare
    step("protecting smooth subject")
    sub_half, k_bg, used, far_end, recorded_share, free = _select_background_frame(
        G, sub_half, idx, away, near_end, known_far, N, preset, background_frame, levels, _dark_level(frames), color_half, keep_soft_parts, min_island, max_subject, cancelled)
    del color_half, away
    log.info("background frame %d (preset %s -> %s, far end %d, recorded detail %.1f%% of background)", k_bg, preset, used, far_end, recorded_share * 100)
    if front_half is not None:
        front_half &= ~sub_half
        if front_half.any():
            log.info("near foreground kept as stacked: %.1f%% of the background", 100 * float(front_half.mean()) / free)
    k_edge = edge_frame_map(sub_half, idx, cancelled=cancelled)
    spill_results = _spill_radius_results(G, sub_half, k_edge, (k_bg, far_end), map_targets=(k_bg,), cancelled=cancelled)
    rmap, c_raw = spill_results[k_bg][0], spill_results[far_end][1]["per_step_raw"]
    w_occ, _ = occlusion_width(G, sub_half, k_edge, cancelled=cancelled)
    del G, spill_results
    step("refining the outline")
    matte = refine_subject(sub_half, fused16, band=_px(6), r=max(1, int(round(_px(4)))))
    sub, dist = matte > 0.5, _dist_l2(matte > 0.5, invert=True, precise=True)
    alpha = np.minimum(_smoothstep(np.clip((dist - margin) / feather, 0, 1).astype(np.float32)), 1 - np.clip(matte, 0, 1))
    del matte
    fz, band, lum_f = fused16.astype(np.float32), (dist > max(_px(64), 2 * halo_fill)) & (dist < _px(600)), fused16.astype(np.float32).mean(axis=2)
    if (~sub).any():
        stop = field_stop_mask(_resize_hw(lum_f, (H // 4, W // 4), cv2.INTER_AREA), float(np.median(lum_f[~sub])), max(_px(8.0), halo_fill))
        band &= ~_resize_hw(stop.astype(np.uint8), (H, W), cv2.INTER_NEAREST).astype(bool)
    del lum_f
    if band.sum() < _area(10000):
        band = dist > margin + feather
    band_count, target_pixels, band_target, frame_gains = np.count_nonzero(band), (fused if fused.dtype == np.uint8 else fused16), None, {}
    def matching_inputs(k, frame, mask):
        nonlocal band_target
        if frame.dtype not in (np.uint8, np.uint16):
            frame = _u16(frame)
        if k not in frame_gains:
            sample, count = band, band_count
            if mask is not None:
                sample = band & mask
                if (count := np.count_nonzero(sample)) < _area(64):
                    sample, count = (~sub) & mask, np.count_nonzero((~sub) & mask)
                elif count == band_count:
                    sample = band
            if not count:
                raise BackgroundFillError(f"frame {k + 1} has no valid background pixels")
            if sample is band:
                band_target = band_target if band_target is not None else _match_medians(target_pixels, band, band_count)
                target = band_target
            else:
                target = _match_medians(target_pixels, sample, count)
            medians = _match_medians(frame, sample, count)
            frame_gains[k] = np.array([target[c] / max(medians[c], 1e-3) for c in range(3)], np.float32)
        return frame, frame_gains[k]
    step("checking aligned frames")
    selected = load_frame(k_bg)
    valid_bg = load_mask(k_bg, selected)
    step("matching the background frame")
    selected, gains = matching_inputs(k_bg, selected, valid_bg)
    bgf, size_cap = _apply_match_gains(selected, gains), object_size_cap(sub_half, (H, W))
    del selected
    fill_width = blur(np.maximum(np.float32(halo_fill), np.minimum(1.25 * _resize_hw(rmap, (H, W), cv2.INTER_LINEAR), size_cap)).astype(np.float32), _sigma(48.0))
    bgf, _ratio = match_noise(bgf, fz, dist)
    offset = lambda image, mask: blur(lp_background(fz, mask, big) - lp_background(image, mask, big), big / 16)
    real_offset = offset(bgf, (~sub) & (dist > 0.8 * fill_width))
    step("rebuilding the background beside the subject")
    bgf, est = fill_halo_zone(bgf, dist, sub, fill_width)
    alpha = np.minimum(alpha, _smoothstep(np.clip((dist - margin) / edge_width_map(fz, est, sub, dist, lo=feather), 0, 1).astype(np.float32)))
    step("matching the stack's shading")
    bgm, reach = (~sub) & (dist > _px(2)), np.clip(2.5 * np.asarray(fill_width, np.float32), _px(48), _px(400))
    bgf = natural_near_background(_smooth.add_offsets(
        bgf, est, offset(est, bgm), real_offset, lp_background(fz, bgm, _px(6.0)), dist, fill_width, reach), fz, sub, dist, reach)
    alpha = np.minimum(alpha, 1 - soft_object_mask(fz, est, dist, sub, fill_width))
    del fill_width, bgm, reach
    step("mapping missing data")
    ks_sub, peak_t = idx[sub_half], thresh.get("peak", otsu_threshold(peak))
    bg_miss, soft, _, _, Wmap = missing_data_map(
        sub, dist, _resize_hw(k_edge, (H, W), cv2.INTER_NEAREST), peak, peak_t, N, far_end, c_raw, w_occ,
        int(np.median(ks_sub)) if ks_sub.size else N // 2, size_cap, cancelled=cancelled)
    del size_cap, soft, k_edge, sub_half, ks_sub
    step("classifying unseen subject")
    hidden, out_range, featureless = classify_never_sharp(sub, peak, peak_t, idx, N, fused16, dist, cancelled=cancelled)
    to8 = lambda m: (np.clip(m, 0, 1) * 255).astype(np.uint8)
    missing = MissingData(to8(bg_miss), to8(hidden), to8(out_range), to8(featureless))
    del bg_miss, hidden, out_range, featureless, peak, idx
    shift = None
    if clean:
        step("cleaning edge flaws")
        lo_q, hi_q = recorded_range(
            N, lambda k: (f := load_frame(k), valid_bg if k == k_bg else load_mask(k, f)), (H, W),
            cancelled=cancelled, progress=advance, match_frame=matching_inputs, threads=thread_count, resource_preference=resource_preference)
        _check_cancel(cancelled)
        shift = clean_edges(fz, est, sub, dist, Wmap, lo_q, hi_q, 1.0)
        del lo_q, hi_q
    del est, Wmap
    step("compositing")
    if valid_bg is not None:
        np.copyto(alpha, np.float32(0), where=~valid_bg)
    keep_front = None
    if front_half is not None and front_half.any():
        keep_front = _resize_hw(cv2.GaussianBlur(front_half.astype(np.float32), (0, 0), _sigma(3.0)), (H, W), cv2.INTER_LINEAR)
        np.subtract(np.float32(1), keep_front, out=keep_front)
        alpha *= keep_front
    del front_half
    subject_fraction = float(sub.mean())
    changed = subject_fraction <= max_subject
    image = (_composite_background_image(fused, composite_onto, fz, bgf, alpha, sub, valid_bg, keep_front, shift, cancelled)
             if changed else (fused if composite_onto is None else composite_onto).copy())
    if not changed:
        log.info("subject covers %.1f%% of the frame: background left as stacked", subject_fraction * 100)
    for frame in frames:
        _check_cancel(cancelled)
        _sf.validate_frame_source(frame)
    step("done")
    return BackgroundFillResult(
        image=image, changed=changed, background_frame=k_bg, far_end=far_end, subject_fraction=subject_fraction,
        missing=missing, preset_used=used, recorded_share=recorded_share,
        stats={"gains": [float(g) for g in gains], "thresholds": {k: float(v) for k, v in thresh.items()}})


def missing_data_overlay(image: np.ndarray, missing: MissingData, dim: float = 0.55,
                         strength: float = 0.75) -> np.ndarray:
    """8-bit BGR preview: the image dimmed, each missing-data class tinted."""
    ov = (_to16f(image) / 257.0) * dim
    for _name, m, colour in missing.layers():
        amt = (m.astype(np.float32) / 255.0 * strength)[..., None]
        ov = ov * (1 - amt) + np.array(colour, np.float32) * amt
    return np.clip(ov, 0, 255).astype(np.uint8)
