"""Automatic background replacement for a fused focus stack.

A focus stack sharpens the subject and the background alike: the stacked
background is a patchwork of the frames' partial blurs, often with halos
along the subject's edges.  This module swaps that background for one real
frame (the blurriest background for the "soft" preset, the far-focus frame
for "sharp"), keeps everything the stack shows of the subject, and records
where no frame saw the scene cleanly.

Principles:

* Never add what was not there.  The new background is a frame the camera
  recorded; next to the subject, where every frame is darkened by partial
  occlusion or carries the subject's blurred light, the stacked result's
  own brightness is kept and only its grain comes from the frame.
* Preserve the subject.  Anything a frame shows in focus and the stack
  kept is subject, even where the focus measures miss it (a smooth cap).
* Keep the near foreground.  Out-of-focus objects in front of the stack's
  focus range (moss or leaves between the lens and the subject) are
  sharpest in the nearest frame, which the stack already used; the
  background frame would only blur them further, so they stay as stacked.
* Clean (default) removes only edge flaws that follow the outline and that
  a halo can physically cause (darkening, or a shift toward the subject's
  own colour), and never leaves the range the frames recorded at that pixel.
  Faithful (``clean=False``) keeps the stack's own edge look.
* The missing-data maps mark estimates of unreliable observations for
  inspection and source-frame retouching.

The module is UI-free.  `replace_background` takes the render's aligned
frames and its fused result (any project dtype) and returns a
`BackgroundFillResult`; it reports progress and honours cancellation
through optional callbacks.  `background_working_set_bytes` estimates the
incremental peak before any analysis arrays are allocated.
"""
from __future__ import annotations

import contextlib
import contextvars
import math
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import cv2
import numpy as np

from utils.logging_setup import get_logger

log = get_logger(__name__)

PRESETS = ("auto", "soft", "sharp")
MAX_SUBJECT_DEFAULT = 0.90
# "auto" keeps the soft background unless more than this share of the
# background is detail some frame recorded in focus (scene, not bokeh).
# Measured: 0-7% where soft looked best (Panaeolus, Dendrocollybia,
# Marthamyces), 24% on a pine-needle floor where soft smeared a log the
# stack had recorded sharply; ground-level scenes are 70%+.
AUTO_SHARP_SHARE = 0.15
# Every distance in this module (blur sizes, zone widths, glow-radius bins,
# margins, kernel sizes) was tuned on 20 MP stacks, 5216 px on the long side.
# They are written at that size and scaled with the image's long side while
# a run is in progress (`_px`, `_ksize`, `_area`), so a 12 MP or a 45 MP
# camera gets the same geometry relative to the frame.  At exactly the
# reference size every value is used unchanged.
REFERENCE_LONG_SIDE = 5216
SCALE_OVERRIDE: Optional[float] = None    # tests: force a scale (1.0 = as tuned)
_SCALE = contextvars.ContextVar("background_fill_scale", default=1.0)


def _px(value):
    """A distance or blur size in pixels at the reference size -> this image."""
    scale = _SCALE.get()
    return value if scale == 1.0 else value * scale


def _ksize(size):
    """An odd kernel size at the reference size -> this image (at least 1)."""
    scale = _SCALE.get()
    return size if scale == 1.0 else max(1, int(round(size * scale))) | 1


def _area(count):
    """A pixel-count threshold at the reference size -> this image."""
    scale = _SCALE.get()
    return count if scale == 1.0 else max(1, int(round(count * scale * scale)))


def _sigma(value):
    """A smoothing sigma at the reference size -> this image (never below 0.5)."""
    scale = _SCALE.get()
    return value if scale == 1.0 else max(0.5, value * scale)


class BackgroundFillCancelled(Exception):
    """Raised when the caller's `cancelled()` callback returns True."""


class BackgroundFillError(ValueError):
    """The inputs cannot be used (too few frames, mismatched sizes...)."""


def _gray_stack_bytes(height, width, count):
    return (height // 2) * (width // 2) * count * np.dtype(np.float32).itemsize


def background_working_set_bytes(height: int, width: int, frame_count: int, *,
                                 disk_backed=False, use_gpu=True, decode_bytes=0, prepare_workers=1) -> int:
    """Incremental RAM for one background job, excluding its supplied arrays."""
    pixels = int(height) * int(width)
    stack = _gray_stack_bytes(height, width, frame_count)
    resident = 0 if disk_backed else stack
    # Focus needs one gray conversion, half-resolution working planes and
    # either the energy stack or one bounded CPU/GPU reduction band.
    gpu_energy = resident if use_gpu and stack >= _GPU_FOCUS_MIN_BYTES else 0
    focus = resident + max(32 * pixels + gpu_energy, 20 * pixels + decode_bytes)
    # Half-size subject fitting, then full-size matte and colour operations.
    # The gray stack is released before the full-resolution colour passes.
    outline = resident + 50 * pixels
    composite = max(100 * pixels, 78 * pixels + decode_bytes)
    # The serial estimate includes one decode. Reserve each additional
    # in-flight frame at the largest source's full decode/warp peak.
    extra = max(0, int(prepare_workers) - 1) * decode_bytes
    overhead = min(stack, _CPU_FOCUS_STRIPE_BYTES) + 4096 * frame_count + 1024 * 1024
    return max(focus, outline, composite) + overhead + extra


@dataclass
class MissingData:
    """Where the result is not backed by a clean observation, uint8 0-255
    at full result resolution."""

    background: np.ndarray          # background no frame saw cleanly
    hidden: np.ndarray              # subject hidden from the camera
    out_of_range: np.ndarray        # subject beyond the stack's focus range
    featureless: np.ndarray         # too smooth/dark to judge sharpness

    def layers(self):
        """(name, map, BGR colour) in drawing order."""
        return (("background", self.background, (255, 0, 255)),
                ("hidden", self.hidden, (255, 255, 0)),
                ("out_of_range", self.out_of_range, (0, 220, 255)),
                ("featureless", self.featureless, (200, 140, 90)))


@dataclass
class BackgroundFillResult:
    image: np.ndarray               # same shape and dtype as the fused input
    changed: bool                   # False: left as stacked (ground-level scene)
    background_frame: int
    far_end: int
    subject_fraction: float
    missing: MissingData
    preset_used: str = "soft"       # "soft", "sharp" or "forced" (what "auto" resolved to)
    recorded_share: float = 0.0     # share of the background recorded in focus by some frame
    stats: dict = field(default_factory=dict)


def _to16f(img: np.ndarray) -> np.ndarray:
    """Any project image -> float32 BGR on a 0-65535 scale.

    8-bit is x257 (as uint16 would store it); float images in this project
    are 0-255 scaled."""
    dtype = img.dtype
    if img.ndim == 2:
        img = cv2.cvtColor(np.asarray(img, np.float32), cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = img[..., :3]
    if dtype == np.uint16:
        return np.asarray(img, np.float32)
    if dtype == np.uint8:
        return np.asarray(img, np.float32) * 257.0
    return np.asarray(img, np.float32) * 257.0


def _from16f(img16: np.ndarray, like: np.ndarray) -> np.ndarray:
    """Back to the fused input's dtype (and channel count)."""
    if like.ndim == 2:
        img16 = cv2.cvtColor(np.asarray(img16, np.float32), cv2.COLOR_BGR2GRAY)
    if like.dtype == np.uint16:
        out = np.clip(img16, 0, 65535).astype(np.uint16)
    elif like.dtype == np.uint8:
        out = np.clip(np.round(img16 / 257.0), 0, 255).astype(np.uint8)
    else:
        out = (img16 / 257.0).astype(like.dtype)
    if like.ndim == 3 and like.shape[2] == 4:
        out = np.dstack([out, like[..., 3]])
    return out


# OpenCV's medianBlur accepts 16-bit input only for 3x3 and 5x5 windows, but
# frame-index maps are uint16 above 256 frames and the tuned window scales
# past 5 on large sensors.  Clamping the window would change how far the
# depth labels are smoothed, so the wider window is filtered band-wise with
# edge replication; this budget caps the scratch held per band.
INDEX_MEDIAN_BAND_BYTES = 16 * 1024 * 1024


def _median_blur_index(idx: np.ndarray, size: int, *, cancelled=None) -> np.ndarray:
    """Median-filter a frame-index map, keeping the whole (scaled) window.

    `focus_measures` returns uint16 indices once a stack has more than 256
    frames, and OpenCV's ``medianBlur`` accepts 16-bit input only for 3x3 and
    5x5 windows (wider apertures are 8-bit only).  The scaled window
    (`_ksize(5)`) is wider than 5 on sensors above ~5.7 kpx, so those maps
    fall back to SciPy's median with ``mode="nearest"`` -- the same edge
    replication OpenCV uses -- applied band by band.  A band is the output
    rows plus a half-window halo on each side, so the result is identical to
    one whole-image filter while the scratch stays bounded by
    ``INDEX_MEDIAN_BAND_BYTES`` and the caller's cancel callback is checked
    between bands.
    """
    size = int(size) | 1
    if size <= 1:
        return np.array(idx, copy=True)
    if idx.dtype == np.uint8 or size <= 5:
        return cv2.medianBlur(idx, size)
    from scipy.ndimage import median_filter

    height, width = idx.shape[:2]
    pad = size // 2
    itemsize = max(int(idx.dtype.itemsize), 1)
    rows = INDEX_MEDIAN_BAND_BYTES // max(width * itemsize, 1) - 2 * pad
    rows = max(1, min(height, rows))
    out = np.empty_like(idx)
    for start in range(0, height, rows):
        if cancelled is not None and cancelled():
            raise BackgroundFillCancelled()
        stop = min(height, start + rows)
        low, high = max(0, start - pad), min(height, stop + pad)
        filtered = median_filter(idx[low:high], size=(size, size), mode="nearest")
        out[start:stop] = filtered[start - low:start - low + (stop - start)]
    return out


# ---------------------------------------------------------------------- helpers
_GPU_FOCUS_MIN_BYTES = 128 << 20
_CPU_FOCUS_STRIPE_BYTES = 32 << 20


def _reduce_energy_bands(energy, peak, median, indices, check_cancel, progress_cb=None):
    """Reduce a [frames, rows, width] energy block into preallocated output views."""
    frames, height, width = energy.shape
    rows = max(1, (2 << 20) // max(1, frames * width * energy.dtype.itemsize))
    for y in range(0, height, rows):
        check_cancel()
        band = slice(y, y + rows)
        # Argmax and partition both want the frame dimension contiguous. Pack
        # it once per cache-sized band, before the median changes frame order.
        values = np.ascontiguousarray(energy[:, band].transpose(1, 2, 0))
        winner = values.argmax(axis=-1)
        indices[band] = winner
        peak[band] = np.take_along_axis(values, winner[..., None], axis=-1)[..., 0]
        median[band] = np.median(values, axis=-1, overwrite_input=True)
        if progress_cb is not None:
            progress_cb(min(height, y + rows) / height)


def focus_measures(G, sigma=None, *, cancelled=None, use_gpu=True, progress=None,
                   resource_notice=None):
    """Per-pixel focus measures from smoothed Laplacian energy E across the stack.

    ratio = log10(max E / median E): how much the best frame stands out.
            Clean for thick subjects; fails where a thin subject is fairly
            sharp in most frames (median is high too).
    peak  = log10(max E): is there real structure in *any* frame, compared
            with the empty-background noise floor.
    """
    def check_cancel():
        if cancelled is not None and cancelled():
            raise BackgroundFillCancelled()

    check_cancel()
    sigma = _sigma(6.0) if sigma is None else sigma
    frames, height, width = G.shape
    indices_dtype = np.uint8 if frames <= 256 else np.uint16
    median_dtype = np.float64 if G.dtype.kind in 'biu' else G.dtype
    want_gpu = bool(use_gpu and G.nbytes >= _GPU_FOCUS_MIN_BYTES and G.dtype == np.float32)

    E = None
    if want_gpu:
        if isinstance(G, np.memmap):
            from core.frame_storage import ScratchSpaceError, create_frame
            try:
                E = create_frame(G.shape, G.dtype)
            except ScratchSpaceError as exc:
                log.info('Background focus using CPU bands: %s', exc)
                if resource_notice is not None:
                    resource_notice('cpu_focus')
        else:
            E = np.empty(G.shape, dtype=G.dtype)

    if E is not None:
        laplacian = np.empty((height, width), np.float32)
        for i in range(frames):
            check_cancel()
            cv2.Laplacian(G[i], cv2.CV_32F, dst=laplacian, ksize=3)
            np.square(laplacian, out=laplacian)
            if E.dtype == np.float32:
                cv2.GaussianBlur(laplacian, (0, 0), sigma, dst=E[i])
            else:
                E[i] = cv2.GaussianBlur(laplacian, (0, 0), sigma)
            if progress is not None:
                progress(0.6 * (i + 1) / frames)
        del laplacian
        check_cancel()
        reduced = None
        from ._background_focus_gpu import GpuError, reduce_focus
        try:
            reduced = reduce_focus(E, check_cancel)
        except GpuError as exc:
            log.warning('Background focus reduction using CPU: %s', exc.__cause__ or exc)
        if reduced is None:
            if resource_notice is not None:
                resource_notice('cpu_focus')
            peak = np.empty((height, width), E.dtype)
            median = np.empty(peak.shape, median_dtype)
            indices = np.empty((height, width), indices_dtype)
            _reduce_energy_bands(
                E, peak, median, indices, check_cancel,
                None if progress is None else lambda f: progress(0.6 + 0.38 * f),
            )
        else:
            peak, median, indices = reduced
            if progress is not None:
                progress(0.98)
        del E
    else:
        # Process overlapping spatial stripes on CPU so peak workspace stays
        # bounded even for long high-resolution stacks, with zero numerical drift.
        pad = max(2, int(math.ceil(max(float(sigma), 0.0) * 4.0)) + 2)
        row_bytes = max(1, frames * width * G.dtype.itemsize)
        stripe_rows = max(1, min(height, _CPU_FOCUS_STRIPE_BYTES // row_bytes))
        peak = np.empty((height, width), G.dtype)
        median = np.empty((height, width), median_dtype)
        indices = np.empty((height, width), indices_dtype)
        stripe_E = np.empty((frames, stripe_rows, width), dtype=G.dtype)
        laplacian = None
        blurred = None
        for y0 in range(0, height, stripe_rows):
            y1 = min(height, y0 + stripe_rows)
            bh = y1 - y0
            sy0 = max(0, y0 - pad)
            sy1 = min(height, y1 + pad)
            sh = sy1 - sy0
            if laplacian is None or laplacian.shape[0] != sh:
                laplacian = np.empty((sh, width), np.float32)
                blurred = np.empty((sh, width), np.float32)
            valid_rows = slice(y0 - sy0, y1 - sy0)
            for i in range(frames):
                check_cancel()
                cv2.Laplacian(G[i, sy0:sy1], cv2.CV_32F, dst=laplacian, ksize=3)
                np.square(laplacian, out=laplacian)
                cv2.GaussianBlur(laplacian, (0, 0), sigma, dst=blurred)
                stripe_E[i, :bh] = blurred[valid_rows]
                if progress is not None:
                    progress(0.98 * (y0 + bh * 0.6 * (i + 1) / frames) / height)
            _reduce_energy_bands(
                stripe_E[:, :bh], peak[y0:y1], median[y0:y1], indices[y0:y1], check_cancel,
                None if progress is None else lambda f, y0=y0, bh=bh: progress(
                    0.98 * (y0 + bh * (0.6 + 0.4 * f)) / height
                ),
            )
        del stripe_E, laplacian, blurred
    check_cancel()
    eps = 1e-10
    ratio = np.log10((peak + eps) / (median + eps))
    measures = {"ratio": ratio, "peak": np.log10(peak + eps)}
    if progress is not None:
        progress(1.0)
    return measures, indices


def otsu_threshold(m):
    lo, hi = np.percentile(m, [0.5, 99.5])
    u8 = (np.clip((m - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
    t8, _ = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return lo + t8 / 255.0 * (hi - lo)


def subject_mask(measures, use, thresh=None, min_island=2e-5):
    """Union of the chosen measures' Otsu masks, cleaned.

    min_island is a fraction of the image; the default only drops noise-sized
    specks so small real objects (spores, debris) stay with the subject."""
    h, w = next(iter(measures.values())).shape
    sub = np.zeros((h, w), np.uint8)
    used = {}
    for name in use:
        t = thresh if (thresh is not None and len(use) == 1) else otsu_threshold(measures[name])
        sub |= (measures[name] > t).astype(np.uint8)
        used[name] = t
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_ksize(5), _ksize(5)))
    sub = cv2.morphologyEx(sub, cv2.MORPH_CLOSE, k)
    sub = cv2.morphologyEx(sub, cv2.MORPH_OPEN, k)
    n, lab, st, _ = cv2.connectedComponentsWithStats(sub, 8)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= min_island * h * w
    sub = keep[lab].astype(np.uint8)
    sub = _fill_enclosed(sub)            # enclosed gaps belong to the subject
    return sub.astype(bool), used


def _fill_enclosed(sub: np.ndarray) -> np.ndarray:
    """Set every 4-connected hole of a 0/1 uint8 mask that does not touch
    the image border; one lookup over the labels, not one scan per hole."""
    h, w = sub.shape
    n, lab, st, _ = cv2.connectedComponentsWithStats(1 - sub, 4)
    x, y = st[:, cv2.CC_STAT_LEFT], st[:, cv2.CC_STAT_TOP]
    ww, hh = st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT]
    enclosed = ~((x == 0) | (y == 0) | (x + ww == w) | (y + hh == h))
    enclosed[0] = False                         # label 0: the mask itself
    out = sub.copy()
    out[enclosed[lab]] = 1
    return out


def _box(x, r):
    return cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REFLECT)


def guided_filter_color(I, p, r, eps):
    """He et al. guided filter with a 3-channel guide I (float32 0-1)."""
    h, w = p.shape
    b0, b1, b2 = I[..., 0], I[..., 1], I[..., 2]
    m0 = _box(b0, r)
    m1 = _box(b1, r)
    m2 = _box(b2, r)
    mp = _box(p, r)
    tmp = np.empty((h, w), np.float32)

    def cov(x, y, mx, my, diag_eps=0.0):
        np.multiply(x, y, out=tmp)
        res = _box(tmp, r)
        np.multiply(mx, my, out=tmp)
        res -= tmp
        if diag_eps:
            res += np.float32(diag_eps)
        return res

    # Solve into c0/c1/c2 and mp in-place across 64-row bands using the exact
    # closed-form symmetric 3x3 cofactor inverse in float64 precision.
    a0 = cov(b0, p, m0, mp)
    a1 = cov(b1, p, m1, mp)
    a2 = cov(b2, p, m2, mp)
    v00 = cov(b0, b0, m0, m0, eps)
    v01 = cov(b0, b1, m0, m1)
    v02 = cov(b0, b2, m0, m2)
    v11 = cov(b1, b1, m1, m1, eps)
    v12 = cov(b1, b2, m1, m2)
    v22 = cov(b2, b2, m2, m2, eps)
    del tmp

    for y0 in range(0, h, 64):
        s = slice(y0, y0 + 64)
        u00 = v00[s].astype(np.float64)
        u01 = v01[s].astype(np.float64)
        u02 = v02[s].astype(np.float64)
        u11 = v11[s].astype(np.float64)
        u12 = v12[s].astype(np.float64)
        u22 = v22[s].astype(np.float64)
        r0 = a0[s].astype(np.float64)
        r1 = a1[s].astype(np.float64)
        r2 = a2[s].astype(np.float64)
        k00 = u11 * u22 - u12 * u12
        k01 = u02 * u12 - u01 * u22
        k02 = u01 * u12 - u02 * u11
        k11 = u00 * u22 - u02 * u02
        k12 = u01 * u02 - u00 * u12
        k22 = u00 * u11 - u01 * u01
        det = u00 * k00 + u01 * k01 + u02 * k02
        with np.errstate(divide="ignore", invalid="ignore"):
            inv_det = np.where(det != 0.0, 1.0 / det, 0.0)
        x0 = ((k00 * r0 + k01 * r1 + k02 * r2) * inv_det).astype(np.float32)
        x1 = ((k01 * r0 + k11 * r1 + k12 * r2) * inv_det).astype(np.float32)
        x2 = ((k02 * r0 + k12 * r1 + k22 * r2) * inv_det).astype(np.float32)
        a0[s] = x0
        a1[s] = x1
        a2[s] = x2
        mp[s] -= x0 * m0[s] + x1 * m1[s] + x2 * m2[s]
    del v00, v01, v02, v11, v12, v22, m0, m1, m2

    ksize = (2 * r + 1, 2 * r + 1)
    out = _box(a0, r)
    out *= b0
    del a0
    tmp = _box(a1, r)
    tmp *= b1
    out += tmp
    del a1
    cv2.boxFilter(a2, -1, ksize, dst=tmp, borderType=cv2.BORDER_REFLECT)
    tmp *= b2
    out += tmp
    del a2
    cv2.boxFilter(mp, -1, ksize, dst=tmp, borderType=cv2.BORDER_REFLECT)
    out += tmp
    del mp, tmp
    return out


def _outline_band_and_ring():
    """fine_outline's band and background-sampling ring (half-res px), scaled.

    Floors keep both at least a pixel wide on tiny images: an empty ring made
    the background colour read as black."""
    return max(_px(20), 1.0), (_px(3), max(_px(15), 2.0))


def _outline_local_color(color, region, peel, sigma):
    """Estimate local color at candidate edge pixels, using the first supported scale."""
    reg = region.astype(np.float32)
    est = np.zeros_like(color)
    pending = peel.copy()
    for sg in (sigma, 3 * sigma, 9 * sigma):
        x, y, w, h = cv2.boundingRect(pending)
        if not w:
            break
        # OpenCV's implicit float Gaussian spans four sigma on each
        # side. Include its full support, even at image boundaries.
        halo = math.ceil(4 * sg) + 1
        roi = np.s_[max(0, y - halo):y + h + halo, max(0, x - halo):x + w + halo]
        weights = reg[roi]
        den = cv2.GaussianBlur(weights, (0, 0), sg)
        ok = (pending[roi] != 0) & (den > 0.02)
        if np.any(ok):
            num = cv2.GaussianBlur(color[roi] * weights[..., None], (0, 0), sg)
            est[roi][ok] = num[ok] / den[ok, None]
            pending[roi][ok] = 0
    return est


def fine_outline(sub_half, G, color=None, band=None, sigma=1.5, sliver=None, bg_ring=None, step=2.5 / 255,
                 wall_k=None, *, cancelled=None):
    """Re-decide the outer `band` half-res px of the subject at fine scale.

    The coarse measures are blurred (sigma 6) to beat noise, which pushes the
    outline ~25-30 full-res px out into the background; that strip then keeps
    the fused pixels and reads as a halo.  Peak Laplacian energy at sigma 1.5
    follows the real edge.  Deep inside the coarse mask stays subject; gaps
    the fine mask leaves on smooth surfaces are filled when enclosed."""
    default_band, default_ring = _outline_band_and_ring()
    band = default_band if band is None else band
    sliver = int(round(_px(3))) if sliver is None else sliver
    bg_ring = default_ring if bg_ring is None else bg_ring
    wall_k = _ksize(5) if wall_k is None else wall_k
    laplacian = np.empty(G.shape[1:], np.float32)
    energy = np.empty(G.shape[1:], np.float32)
    peak = None
    for g in G:
        if cancelled is not None and cancelled():
            raise BackgroundFillCancelled()
        cv2.Laplacian(g, cv2.CV_32F, dst=laplacian, ksize=3)
        np.square(laplacian, out=laplacian)
        cv2.GaussianBlur(laplacian, (0, 0), sigma, dst=energy)
        if peak is None:
            peak = energy.copy()
        else:
            np.maximum(peak, energy, out=peak)
    del laplacian, energy
    peak = np.log10(peak + 1e-10)
    fine = (peak > otsu_threshold(peak)).astype(np.uint8)
    fine = cv2.morphologyEx(fine, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_ksize(5), _ksize(5))))
    d_in = cv2.distanceTransform(sub_half.astype(np.uint8), cv2.DIST_L2, 5)
    # Candidate pixels to peel off: inside the coarse mask, near its outline,
    # without fine texture.  Only peel the overshoot band around the outside:
    # thin slivers (a peg's smooth core, the seam where two pegs cross) and
    # pieces not connected to the real background stay subject; peeling them
    # cut dark slits into the pegs.
    peel = (sub_half & (fine == 0) & (d_in <= band)).astype(np.uint8)
    if color is not None:
        # Smooth subject surface near the edge (a cap's untextured rim zone)
        # also lacks fine texture; only peel what looks like the background
        # just outside rather than the subject just inside.
        d_out = cv2.distanceTransform((~sub_half).astype(np.uint8), cv2.DIST_L2, 5)
        sigma_color = _sigma(12)
        bg_col = _outline_local_color(color, (~sub_half) & (d_out > bg_ring[0]) & (d_out < bg_ring[1]),
                                      peel, sigma_color)
        sub_col = _outline_local_color(color, sub_half & (d_in > band), peel, sigma_color)
        c = cv2.GaussianBlur(color, (0, 0), 1.0)
        bg_like = (np.linalg.norm(c - bg_col, axis=2) < np.linalg.norm(c - sub_col, axis=2))
        # Right beside an edge the background is darkened by partial
        # occlusion, which can make it closer in RGB to a dark subject than
        # to the lighter background further out (the bulge beside the
        # Panaeolus left stem, y 3590-3750).  Darkening scales brightness and
        # keeps the hue, so also count a pixel as background when its
        # chromaticity matches the background's.
        chrom = lambda x: x / np.maximum(x.sum(axis=2, keepdims=True), 1e-4)
        cc, cb, cs_ = chrom(c), chrom(bg_col), chrom(sub_col)
        bg_like |= np.linalg.norm(cc - cb, axis=2) < np.linalg.norm(cc - cs_, axis=2)
        # Light from a blurred dark stem mixes into the background beside it,
        # so that strip sits between the two colours and no colour test can
        # place it (the notch beside the Panaeolus left stem, y 3630-3720).
        # Its shape can: brightness ramps smoothly from the background into
        # it and jumps only at the textured edge, while a real smooth subject
        # surface (a cap rim) ends in a silhouette step.  Also peel what the
        # outside reaches without crossing a step.
        # Largest step in any channel: the brown cap and the green blade
        # behind it are equally bright, so a brightness step test bit the cap.
        gm = np.max(np.hypot(cv2.Sobel(c, cv2.CV_32F, 1, 0, ksize=3),
                             cv2.Sobel(c, cv2.CV_32F, 0, 1, ksize=3)), axis=2) / 8.0
        # Thicken the steps so a short weak stretch of a silhouette (where
        # the cap happens to match the background) cannot let the flood in.
        wall = cv2.dilate((gm >= step).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (wall_k, wall_k))) > 0
        passable = (peel > 0) & ~wall
        outside0 = cv2.dilate((~sub_half).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        n_, lab_, _, _ = cv2.connectedComponentsWithStats(passable.astype(np.uint8), 8)
        hit = np.zeros(n_, bool)
        hit[np.unique(lab_[outside0 & passable])] = True
        hit[0] = False
        bg_like |= hit[lab_]
        peel &= bg_like.astype(np.uint8)
    peel = cv2.morphologyEx(peel, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * sliver + 1, 2 * sliver + 1)))
    outside = cv2.dilate((~sub_half).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(peel, 8)
    touches = np.zeros(n, bool)
    touches[np.unique(lab[outside & (peel > 0)])] = True
    touches[0] = False
    sub = (sub_half & ~touches[lab]).astype(np.uint8)
    sub = _fill_enclosed(sub)            # enclosed gaps belong to the subject
    return sub.astype(bool)


def protect_missed_subject(sub_half, G, k_far, min_area, near=None, sigma=None, *, cancelled=None):
    """Add back subject the focus measures missed.

    Smooth, untextured parts (bare bristle segments, a stalk that swayed
    during the burst) are never *sharp* in any frame, so the focus measures
    call them background and the far frame would overwrite them.  But some
    frame still shows their edges far more clearly than the far frame does,
    whereas real background always has its most detail in the far frame.
    So R = log10(max_k E_k / E_far) is ~0 on background and high on anything
    in front of it.  Frames only, so fusion seams in the result cannot
    trigger it.  Pieces the focus mask does not already cover (within
    `near` half-res px) are added back."""
    near = int(round(_px(6))) if near is None else near
    sigma = _sigma(4.0) if sigma is None else sigma
    n_frames = len(G)
    if not -n_frames <= k_far < n_frames:
        raise IndexError(f"k_far index {k_far} out of range for stack of {n_frames} frames")
    k_far_idx = k_far % n_frames
    blurred = np.empty(G.shape[1:], np.float32)
    laplacian = np.empty(G.shape[1:], np.float32)
    energy = np.empty(G.shape[1:], np.float32)
    e_max = None
    e_far = None
    for k, g in enumerate(G):
        if cancelled is not None and cancelled():
            raise BackgroundFillCancelled()
        cv2.GaussianBlur(g, (0, 0), 1.0, dst=blurred)
        cv2.Laplacian(blurred, cv2.CV_32F, dst=laplacian, ksize=3)
        np.square(laplacian, out=laplacian)
        cv2.GaussianBlur(laplacian, (0, 0), sigma, dst=energy)
        if k == k_far_idx:
            e_far = energy.copy()
        if e_max is None:
            e_max = energy.copy()
        else:
            np.maximum(e_max, energy, out=e_max)
    del blurred, laplacian, energy
    R = np.log10((e_max + 1e-9) / (e_far + 1e-9))
    del e_max, e_far
    d = cv2.distanceTransform((~sub_half).astype(np.uint8), cv2.DIST_L2, 5)
    away = d > _px(30)
    bg_noise = np.percentile(R[away], 99.9) if away.any() else 0.8
    t = min(otsu_threshold(R), max(0.8, bg_noise + 0.05))
    covered = cv2.dilate(sub_half.astype(np.uint8),
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * near + 1, 2 * near + 1)))
    missed = ((R > t) & (covered == 0)).astype(np.uint8)
    missed = cv2.morphologyEx(missed, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(missed, 8)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= min_area
    missed = keep[lab].astype(np.uint8)
    missed = cv2.dilate(missed, np.ones((_ksize(5), _ksize(5)), np.uint8))   # join to the subject it touches
    return sub_half | (missed > 0), t, int(keep[1:].sum()), float(missed.mean() * 100)


def refine_subject(sub_half, fused, band=24, r=12, eps=2e-4):
    """Snap the coarse focus mask to the fused image's colour edges.

    Works at half resolution: only a +-band strip around the coarse boundary
    is allowed to change.  Returns a full-res float subject matte 0-1."""
    H, W = fused.shape[:2]
    h, w = sub_half.shape
    guide = cv2.resize(fused, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 65535.0
    p = sub_half.astype(np.float32)
    q = np.clip(guided_filter_color(guide, p, r, eps), 0, 1)
    d_in = cv2.distanceTransform(sub_half.astype(np.uint8), cv2.DIST_L2, 5)
    d_out = cv2.distanceTransform((~sub_half).astype(np.uint8), cv2.DIST_L2, 5)
    unknown = (d_in < band) & (d_out < band)
    matte = np.where(unknown, q, p).astype(np.float32)
    return cv2.resize(matte, (W, H), interpolation=cv2.INTER_LINEAR)


def edge_frame_map(sub_half, idx_half, inner=None, *, cancelled=None):
    """For every pixel, the in-focus frame of the nearest subject edge.

    Reads the argmax index just inside the subject (between inner[0] and
    inner[1] half-res px from its outline, where focus is reliable) after a
    median filter, then propagates it outward to the nearest such pixel."""
    inner = (_px(3), _px(20)) if inner is None else inner
    d_in = cv2.distanceTransform(sub_half.astype(np.uint8), cv2.DIST_L2, 5)
    ring = sub_half & (d_in >= inner[0]) & (d_in <= inner[1])
    if not ring.any():
        ring = sub_half
    if not ring.any():
        raise BackgroundFillError("no subject found to replace the background around")
    idx = _median_blur_index(idx_half, _ksize(5), cancelled=cancelled)
    src = np.where(ring, 0, 1).astype(np.uint8)
    _, labels = cv2.distanceTransformWithLabels(src, cv2.DIST_L2, 5,
                                                labelType=cv2.DIST_LABEL_PIXEL)
    vals = idx[ring]                       # raster order == label order
    return vals[labels - 1]


FIELD_STOP_CORE = 0.08     # x typical background: a field stop's near-black core
FIELD_STOP_DIM = 0.35      # ... and the dim rim around that core


def field_stop_mask(lum, ref, rim):
    """Pixels to treat as a microscope's field stop or its blurred rim.

    A field stop has a near-black core.  Only dim pixels within `rim` px of
    such a core count.  An ordinary dark background (a dark gap beside the
    subject, a third as bright as the lit ground next to it) has no such
    core and stays usable: dropping it filled the gap from the lit ground
    and the subject instead, which drew a pale smear and rings."""
    core = lum < FIELD_STOP_CORE * ref
    if not core.any():
        return np.zeros(lum.shape, bool)
    near = cv2.distanceTransform((~core).astype(np.uint8), cv2.DIST_L2, 5) < rim
    return near & (lum < FIELD_STOP_DIM * ref)


def _composite_rows(shape):
    height, width = shape
    rows = max(1, (128 << 10) // max(1, width))
    for y in range(0, height, rows):
        yield slice(y, y + rows)


def fill_halo_zone(bg, dist, sub, width, scale=4):
    """Rebuild the background within `width` px of the subject.

    Every single frame darkens (or tints) the out-of-focus background right
    next to a sharp edge: the foreground object blocks part of the lens's view
    of what is behind it.  No frame has a clean background there, so instead
    extend the smooth background from beyond the zone inward (normalized
    Gaussian convolution, widening until every pixel is reached), then add back
    the frame's own fine grain, clamped to its noise level so edge structure
    cannot ride along."""
    H, W = dist.shape
    h, w = H // scale, W // scale
    bs = cv2.resize(bg, (w, h), interpolation=cv2.INTER_AREA)
    ds = cv2.resize(dist, (w, h), interpolation=cv2.INTER_NEAREST)
    width = np.asarray(width, np.float32)
    ws = cv2.resize(width, (w, h), interpolation=cv2.INTER_LINEAR) if width.ndim else width
    lum_s = bs.mean(axis=2)
    if (ds > ws).any():
        ref = float(np.median(lum_s[ds > ws]))
        usable = ~field_stop_mask(lum_s, ref, max(4.0 * float(np.median(ws)), _px(32.0)))
    else:
        usable = np.ones_like(lum_s, bool)
    # Not the field stop, nor its blurred rim: the rim is above the darkness
    # cutoff but still far darker/bluer than the glass, and filled in from
    # there it drew light lines across the Marthamyces corner.
    if (~usable).any():
        rim = cv2.distanceTransform(usable.astype(np.uint8), cv2.DIST_L2, 5) < max(float(np.median(ws)), _px(8.0))
        usable &= ~rim
        del rim
    known = ((ds > ws) & usable).astype(np.float32)   # background beyond the zone
    del ds, ws, lum_s, usable
    r = float(np.median(width)) / scale if width.ndim else float(width) / scale
    est = normconv(bs, known, (r / 2, r, 2 * r, 4 * r, 8 * r, 16 * r))
    del bs, known
    est = cv2.resize(est, (W, H), interpolation=cv2.INTER_LINEAR)

    grain = _noise_high_pass(bg)
    width = np.broadcast_to(width, dist.shape) if width.ndim else width
    far = np.empty(dist.shape, bool)
    for rows in _composite_rows(dist.shape):
        wr = width[rows] if width.ndim else width
        np.greater(dist[rows], 2 * wr, out=far[rows])
    if not far.any():
        np.greater(dist, np.percentile(dist, 75), out=far)

    # Reduce one channel at a time. Its boolean selection is already an owned
    # one-dimensional buffer, so abs and median can both work in place.
    medians = []
    for c in range(grain.shape[2]):
        samples = grain[..., c][far]
        np.abs(samples, out=samples)
        medians.append(np.median(samples, overwrite_input=True))
        del samples
    del far
    lim = 3 * 1.4826 * np.asarray(medians)

    dtype = np.result_type(bg, est, grain, lim, np.float32)
    result = grain if grain.dtype == dtype else np.empty_like(bg, dtype=dtype)
    for rows in _composite_rows(dist.shape):
        wr = width[rows] if width.ndim else width
        t = np.clip((dist[rows] - 0.6 * wr) / (0.4 * wr), 0, 1).astype(np.float32)
        keep = (t * t * (3 - 2 * t))[..., None]                       # 0 near edge -> 1 at width
        clipped = np.clip(grain[rows], -lim, lim)
        result[rows] = bg[rows] * keep + (est[rows] + clipped) * (1 - keep)
    return result, est


def edge_width_map(fz, est, sub, dist, lo=None, hi=None):
    """Per-pixel blend width matching how soft the nearest subject edge is.

    A blurred edge ramps from subject to background over a width of about
    contrast / steepest slope.  Soft pegs fade over 10-15 px; cutting the
    blend at a fixed 6 px ended that fade abruptly against the rebuilt
    background and drew a light outline.  Sharp edges keep the minimum."""
    lo = _px(6.0) if lo is None else lo
    hi = _px(48.0) if hi is None else hi
    lum = lambda x: cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) / 257.0
    lf, le = lum(fz), lum(est)
    g = cv2.GaussianBlur(lf, (0, 0), 1.0)
    grad = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)) / 8.0
    d_in = cv2.distanceTransform(sub.astype(np.uint8), cv2.DIST_L2, 5)
    inner = (sub & (d_in > _px(3)) & (d_in < _px(15))).astype(np.float32)
    sg = _sigma(8)
    sub_lvl = cv2.GaussianBlur(lf * inner, (0, 0), sg) / np.maximum(cv2.GaussianBlur(inner, (0, 0), sg), 1e-3)
    band = (dist < _px(12)) & ((~sub) | (d_in < _px(6)))        # straddles the outline
    slope = cv2.dilate(np.where(band, grad, 0).astype(np.float32), np.ones((_ksize(13), _ksize(13)), np.uint8))
    contrast = np.abs(sub_lvl - le)
    width = np.clip(contrast / np.maximum(slope, 0.05), lo, hi)
    ring = sub & (d_in <= max(_px(2), 1.0))                    # read the width at the outline
    src = np.where(ring, 0, 1).astype(np.uint8)
    _, labels = cv2.distanceTransformWithLabels(src, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    vals = width[ring]
    wmap = vals[labels - 1].astype(np.float32)
    return cv2.GaussianBlur(wmap, (0, 0), _sigma(6))


class _DistanceBins:
    """Group selected pixels by distance while retaining raster order within each bin."""

    def __init__(self, distance, edges):
        # A left insertion index i names the interval (edges[i-1], edges[i]].
        self.labels = np.searchsorted(np.asarray(edges, distance.dtype), distance).astype(np.uint8).ravel()
        self.count = len(edges) - 1

    def select(self, selection):
        pixels = np.flatnonzero(selection)
        labels = self.labels[pixels]
        sizes = np.bincount(labels, minlength=self.count + 2)
        pixels = pixels[np.argsort(labels, kind="stable")]
        # Omit the two groups outside the measured distance range.
        return np.split(pixels, np.cumsum(sizes)[:-1])[1:-1]


def _bin_means(image, groups):
    # NumPy reduces each packed float32 vector in its original pixel order.
    flat = image.ravel()
    minimum = _area(200)
    return np.array([float(flat[group].mean()) if group.size > minimum else np.nan
                     for group in groups])


def occlusion_width(G, sub_half, k_edge, *, cancelled=None):
    """How far (full-res px) the background stays darkened/tinted beside an
    edge in the frame where that edge is sharp: the edge blocks part of the
    lens's view of the out-of-focus background.  Weighted median over edge
    depths; also returns the per-depth table."""
    d = cv2.distanceTransform((~sub_half).astype(np.uint8), cv2.DIST_L2, 5) * 2
    edges = [_px(e) for e in (0, 8, 16, 24, 32, 48, 64, 96, 128, 160, 320)]
    bins = _DistanceBins(d, edges)
    widths, weights, table = [], [], {}
    for k in np.unique(k_edge[~sub_half]):
        if cancelled is not None and cancelled():
            raise BackgroundFillCancelled()
        sel = (~sub_half) & (k_edge == k)
        if sel.sum() < _area(3000):
            continue
        lp = cv2.GaussianBlur(G[k], (0, 0), _sigma(2))
        prof = _bin_means(lp, bins.select(sel))
        base = prof[-1]
        if not (np.isfinite(base) and np.isfinite(prof[0])):
            continue
        dev = np.abs(prof - base)
        if dev[0] < 0.03 * base:                 # no measurable effect
            continue
        w = edges[1]
        for hi, v in zip(edges[1:-1], dev[:-1]):
            if not np.isfinite(v) or v <= 0.25 * dev[0]:
                break
            w = hi
        table[int(k)] = w
        widths.append(w)
        weights.append(int(sel.sum()))
    if not widths:
        return _px(32.0), table
    o = np.argsort(widths)
    cw = np.cumsum(np.array(weights)[o])
    return float(np.array(widths)[o][np.searchsorted(cw, cw[-1] / 2)]), table


def missing_data_map(sub, dist, k_edge_full, peak_half, peak_t, N, k_far, c_raw, w_occ, k_occ, size_cap=None,
                     *, cancelled=None):
    """Where no frame shows the scene cleanly (0 = observed, 1 = missing).

    Background: an edge sharp in frame k_e blurs over c*|k - k_e| px in frame
    k (its glow), and in frame k the background's own blur is cut off by the
    edge over c*|k - k_B|/2 px (the darkening), with k_B the background's
    focus position, fitted so the darkening measured in the edge's sharp frame
    (w_occ at k_occ) matches.  A background pixel d px from the edge is clean
    in frame k only beyond both; the best frame gives the clean distance W.
    Subject: pixels never sharp in any frame (peak focus below threshold)."""
    side = 1 if k_far >= N // 2 else -1
    k_B = k_occ + side * 2.0 * w_occ / max(c_raw, 1e-3)
    ks = np.arange(N, dtype=np.float32)
    W_by_ke = {}
    for ke in range(N):
        if cancelled is not None and cancelled():
            raise BackgroundFillCancelled()
        w = np.maximum(c_raw * np.abs(ks - ke), c_raw * np.abs(ks - k_B) / 2.0)
        W_by_ke[ke] = float(w.min())
    width_lookup = np.fromiter((W_by_ke[ke] for ke in range(N)), np.float32, count=N)
    W = width_lookup[k_edge_full]
    if size_cap is not None:
        W = np.minimum(W, size_cap)
    within = np.clip(1.0 - dist / np.maximum(W, 1.0), 0, 1)
    # How enclosed the background is: the share of the surrounding disc that
    # is subject.  ~0.5 beside a straight edge, more in a concave corner
    # (cap meets stem), most in a narrow gap; that is where the background
    # is hidden from the most directions of the lens aperture.
    sg = max(float(np.median(W[~sub])) if (~sub).any() else _px(32.0), _px(8.0)) / 2
    scale = 4
    sm = cv2.resize(sub.astype(np.float32), (sub.shape[1] // scale, sub.shape[0] // scale), interpolation=cv2.INTER_AREA)
    blocked = cv2.resize(blur(sm, sg / scale), (sub.shape[1], sub.shape[0]),
                         interpolation=cv2.INTER_LINEAR)
    enclosed = np.clip((blocked - 0.2) / 0.5, 0, 1)
    bg_missing = np.clip(within * (0.35 + 0.65 * enclosed) + 0.5 * enclosed * (dist < W), 0, 1) * (~sub)
    H, Wd = sub.shape
    soft = np.clip((peak_t - peak_half) / 0.5, 0, 1).astype(np.float32)
    soft = cv2.resize(soft, (Wd, H), interpolation=cv2.INTER_LINEAR) * sub
    return bg_missing.astype(np.float32), soft.astype(np.float32), W_by_ke, k_B, W


def natural_near_background(bgf, fz, sub, dist, reach, sigma=None, scale=4):
    """Near the subject keep the fused result's own brightness and colour
    (what the frames actually recorded there, including the natural
    darkening beside sharp edges) and take only fine grain from the
    background frame; hand over to the background frame gradually across
    `reach` px so no ring forms.  Replacing that zone with a smooth
    extrapolation looked cleaner on paper but read as a glow (a bright green
    band along the Panaeolus cap) and lost real detail (the dark gap between
    the caps, which every sharp frame shows)."""
    sigma = _px(6.0) if sigma is None else sigma
    H, W = dist.shape
    h, w = H // scale, W // scale
    bgmask = ((~sub) & (dist > _px(2))).astype(np.float32)
    ms = cv2.resize(bgmask, (w, h), interpolation=cv2.INTER_AREA)
    del bgmask
    sg = sigma / scale
    def lp_masked(img):
        im = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        out = normconv(im, ms, (sg, 3 * sg, 9 * sg, 27 * sg))
        return cv2.resize(out, (W, H), interpolation=cv2.INTER_LINEAR)
    shift = lp_masked(fz)
    np.subtract(shift, lp_masked(bgf), out=shift)
    reach = np.asarray(reach)
    reach = np.broadcast_to(reach, dist.shape) if reach.ndim else reach
    dtype = np.result_type(bgf, shift)
    result = shift if shift.dtype == dtype else np.empty_like(bgf, dtype=dtype)
    for rows in _composite_rows(dist.shape):
        rr = reach[rows] if reach.ndim else reach
        t = np.clip(dist[rows] / np.maximum(rr, 1.0), 0, 1).astype(np.float32)
        wnear = 1.0 - t * t * (3 - 2 * t)
        result[rows] = bgf[rows] + shift[rows] * wnear[..., None]
    return result


def blur(x, sigma):
    """Gaussian blur that stays cheap and smooth at large sigma.

    cv2.GaussianBlur with sigma in the thousands builds a kernel and a padded
    copy of the image to match (over 20 GB; systemd-oomd killed the
    terminal).  Shrinking hard and enlarging bilinearly instead left planar
    facets with creases, which showed as hard-edged polygons once two such
    blurs were divided.  So go through a Gaussian pyramid: pyrDown
    until the remaining sigma is small, blur there, pyrUp back (each pyrUp
    is a smooth Gaussian interpolation), then match the exact size."""
    h, w = x.shape[:2]
    sigma = float(min(sigma, 2 * max(h, w)))
    if sigma <= 12:
        return cv2.GaussianBlur(x, (0, 0), sigma)
    levels = 0
    cur = x
    shapes = []
    # Each pyrDown applies ~sigma 1 (at its own scale) and halves the size.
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
    """Seamless multi-scale normalized convolution.

    Every scale contributes, weighted eps**i, so the finest scale dominates
    where it has data and coarser ones take over smoothly where it has none.
    The earlier "first scale that reaches a pixel wins" fill left hard seams
    between scales: discs and wedges across the Marthamyces glass."""
    m = mask.astype(np.float32)
    num = np.zeros_like(img, dtype=np.float32)
    den = np.zeros(m.shape, np.float32)
    for i, s in enumerate(sigmas):
        wgt = eps ** i
        num += wgt * blur(img * m[..., None], s)
        den += wgt * blur(m, s)
    return num / np.maximum(den, 1e-12)[..., None]


def protect_visible_detail(sub_half, G, k_bg, fused_half=None, factor=4.0, ratio=3.0, spread=None,
                           keep_share=0.25, frame_medians=None, *, cancelled=None):
    """Never replace what the stacked image clearly shows.

    Fine detail well above the noise floor in the stacked image that the
    background frame lacks is real, in-focus content.  True background
    (bokeh) has almost none, so it stays replaceable; a smooth cap or broad
    straws missed by the focus measures in a ground-level scene (Psilocybe)
    are kept instead of being swapped for a blurred version."""
    spread = _px(6) if spread is None else spread
    smooth = _sigma(3)

    blurred = np.empty(sub_half.shape, np.float32)
    laplacian = np.empty(sub_half.shape, np.float32)
    scaled = np.empty(sub_half.shape, np.float32)
    e_buf = np.empty(sub_half.shape, np.float32)

    def energy(g, out=None):
        cv2.GaussianBlur(g, (0, 0), 0.8, dst=blurred)
        cv2.Laplacian(blurred, cv2.CV_32F, dst=laplacian, ksize=3)
        np.square(laplacian, out=laplacian)
        if out is None:
            return cv2.GaussianBlur(laplacian, (0, 0), smooth)
        cv2.GaussianBlur(laplacian, (0, 0), smooth, dst=out)
        return out
    # Measured on the frames, not the stacked result: fusion seams (OpenFocus
    # A's patchwork) are detail that exists in no frame, and counting them
    # protected 84% of the Dendrocollybia A image.
    medians = frame_medians
    if medians is None:
        medians = [np.median(g) for g in G]
    eb = energy(G[k_bg])
    ef = None
    for k in range(len(G)):
        if cancelled is not None and cancelled():
            raise BackgroundFillCancelled()
        if k == k_bg:
            continue
        gain = np.float32(medians[k_bg] / max(float(medians[k]), 1e-6))
        np.multiply(G[k], gain, out=scaled)
        if ef is None:
            ef = energy(scaled)
        else:
            energy(scaled, out=e_buf)
            np.maximum(ef, e_buf, out=ef)
    del scaled
    if ef is None:
        del blurred, laplacian, e_buf
        return sub_half, 0.0
    noise = np.percentile(ef, 1)
    keep = (ef > factor * noise) & (ef > ratio * eb)
    if fused_half is not None:
        # ...and the stacked image must have kept a fair share of it.  Dust
        # sharp in a single frame that the stack did not keep was protected as blobs of
        # stacked pixels on the empty Marthamyces glass (grey blotches, and
        # light lines along the midlines between them).  A share, not a
        # noise-floor test: a smooth cap's stacked surface is quieter than
        # any frame (the Psilocybe left cap was replaced again).  Seams in
        # the stack still do not count, since the frames must agree.
        e_f = energy(fused_half, out=e_buf)
        keep &= e_f > keep_share * ef
    del blurred, laplacian, e_buf
    keep = keep.astype(np.uint8)
    keep = cv2.morphologyEx(keep, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_ksize(9), _ksize(9)))) > 0
    # The energy is blurred (sigma 3) and closed, so around every sharp
    # subject edge it spreads ~6 half-res px into the background.  Unioned
    # as is, that ring undid the fine outline: a 10-12 px strip of the
    # stacked image's darker near-edge background stayed "subject" and read
    # as a dark halo beside the Panaeolus stem.  Only add pieces
    # that reach beyond that ring; within it, add just what connects such a
    # piece to the subject.
    ring = spread + _px(2)
    d_out = cv2.distanceTransform((~sub_half).astype(np.uint8), cv2.DIST_L2, 5)
    far = (keep & (d_out > ring)).astype(np.uint8)
    far = cv2.morphologyEx(far, cv2.MORPH_OPEN,
                           cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_ksize(5), _ksize(5))))
    reach = 4 * int(round(ring)) + 1
    bridge = cv2.dilate(far, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (reach, reach))) > 0
    keep = keep & ((far > 0) | bridge)
    sub = (sub_half | keep).astype(np.uint8)
    sub = _fill_enclosed(sub)            # enclosed gaps belong to the subject
    return sub.astype(bool), float(keep.mean())


# Share of the non-subject area the near foreground must cover before it is
# left out of the soft-frame choice.
NEAR_FOREGROUND_CURVE_SHARE = 0.05


def near_foreground(sub_half, G, near_end, far_end, frame_medians=None, ratio=4.0,
                    factor=4.0, min_area=1e-3, max_gap=1e-2, *, valid=None, cancelled=None):
    """Background regions in front of the stack's focus range.

    Moss or leaves between the lens and the subject are never sharp in any
    frame, so the focus measures leave them out of the subject, but they are
    least blurred in the nearest frame and the stack already took them from
    there.  A background frame focused near the subject or beyond blurs them
    further: the near foreground turns to haze.  Their mid-scale structure
    (band-pass sigma 1.5-4 half-size px at the reference size, with a
    one-sample minimum at the finer scale) is many times stronger in the
    near-end frame than in the far-end frame (`ratio`). The real background
    behind the subject is as strong or stronger at the far end. The
    structure must also stand above the noise floor (`factor` times the
    1st percentile over valid data) and form a sizeable connected area
    (`min_area` of the image). Smooth bokeh and the thin glow beside a
    defocused edge do not. Gaps in that area
    smaller than `max_gap` of the image are filled too, including gaps open
    to the image border or to the subject: smooth patches of a blurred leaf
    at the frame edge belong to the near foreground, and the background
    frame would show there as blotches.

    Needs the true focus direction (`near_end`, `far_end` from the caller's
    metadata): from the pixels alone, content blurred in front of the focus
    range and content blurred behind it look the same.  Returns a half-size
    bool mask. `valid` marks the half-size pixels recorded by both frames.
    """
    fine = max(1.0, _px(1.5))
    coarse = max(8.0 / 3.0, _px(4.0))
    eligible = ~sub_half
    medians = frame_medians
    if valid is not None:
        # The widest Gaussian runs twice (band-pass then energy smoothing).
        # Require fully valid support so the padding edge contributes no energy.
        radius = 2 * math.ceil(4 * coarse)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * radius + 1,) * 2)
        valid = cv2.erode(valid.view(np.uint8), kernel).view(bool)
        if not valid.any():
            return np.zeros_like(sub_half)
        eligible &= valid
        medians = {k: float(np.median(G[k][valid], overwrite_input=True))
                   for k in (near_end, far_end)}
    elif medians is None:
        medians = {k: float(np.median(G[k])) for k in (near_end, far_end)}
    ref = float(medians[far_end])

    def band(k):
        if cancelled is not None and cancelled():
            raise BackgroundFillCancelled()
        g = G[k] * np.float32(ref / max(float(medians[k]), 1e-6))
        d = cv2.GaussianBlur(g, (0, 0), fine)
        d -= cv2.GaussianBlur(g, (0, 0), coarse)
        np.square(d, out=d)
        return cv2.GaussianBlur(d, (0, 0), coarse)

    e_near = band(near_end)
    e_far = band(far_end)
    floor = np.percentile(e_near if valid is None else e_near[valid], 1)
    front = eligible & (e_near > ratio * e_far) & (e_near > factor * floor)
    del e_near, e_far
    small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_ksize(7), _ksize(7)))
    large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_ksize(21), _ksize(21)))
    front = cv2.morphologyEx(front.astype(np.uint8), cv2.MORPH_OPEN, small)
    front = cv2.morphologyEx(front, cv2.MORPH_CLOSE, large)
    front &= eligible
    count, labels, stats, _ = cv2.connectedComponentsWithStats(front, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= min_area * front.size
    keep[0] = False
    if not keep.any():
        return np.zeros(sub_half.shape, bool)
    front = keep[labels]
    del labels
    # Keep foreground holes and small gaps that directly touch foreground.
    # Subject and invalid pixels separate gaps from the measured foreground.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (eligible & ~front).astype(np.uint8), connectivity=4)
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    touching = np.zeros(count, bool)
    touching[labels[cv2.dilate(front.astype(np.uint8), cross) > 0]] = True
    height, width = front.shape
    x, y, w, h, area = stats.T
    enclosed = (x > 0) & (y > 0) & (x + w < width) & (y + h < height)
    enclosed[labels[cv2.dilate((~eligible).astype(np.uint8), cross) > 0]] = False
    keep_gap = touching & (enclosed | (area < max_gap * front.size))
    keep_gap[0] = False
    return front | keep_gap[labels]


def protect_focused_objects(sub_half, G, k_bg, fused_half, ratio=6.0, factor=4.0, keep_share=0.25,
                            ring=None, min_area=2e-4, frame_medians=None, *, cancelled=None):
    """Keep soft objects that some frame focused on and the stack kept.

    A peg's knob, a leaf or a twig just outside the depth of field is never
    sharp enough for the fine-detail test, yet the stack shows it far more
    clearly than the (blurriest) background frame, which turns it into a
    smear: half a knob replaced, the end of a peg blurred.  Mid-scale
    structure (band-pass sigma 1.5-4 half-res px) in its best frame many
    times above the background frame's, and kept by the stack, marks such an
    object; true bokeh and the subject's own glow stay within ~1.6x.

    Only pieces that reach more than `ring` px beyond the subject and are
    attached to it count, plus the strip joining them to it: the defocused
    edges of every peg also carry mid-scale structure, and pieces floating
    free are background, which the soft background is meant to soften.
    Whether an attached piece is subject or background nearly in focus is a
    matter of taste (kept moss behind debris looked worse on one stack,
    blurred peg knobs looked wrong on another), so callers make it an option."""
    ring = _px(22) if ring is None else ring
    medians = frame_medians
    if medians is None:
        medians = [np.median(g) for g in G]

    def focused(s1, s2, smooth):
        def band(g):
            d = cv2.GaussianBlur(g, (0, 0), s1) - cv2.GaussianBlur(g, (0, 0), s2)
            return cv2.GaussianBlur(d * d, (0, 0), smooth)
        ref = float(medians[k_bg])
        mb = band(G[k_bg])
        mx = None
        for k in range(len(G)):
            if cancelled is not None and cancelled():
                raise BackgroundFillCancelled()
            if k == k_bg:
                continue
            m = band(G[k] * (ref / max(float(medians[k]), 1e-6)))
            mx = m if mx is None else np.maximum(mx, m)
        if mx is None:
            return np.zeros(sub_half.shape, bool)
        return (mx > ratio * mb) & (mx > factor * np.percentile(mx, 1)) & (band(fused_half) > keep_share * mx)

    keep = focused(_sigma(1.5), _sigma(4.0), _sigma(4))
    keep = cv2.morphologyEx(keep.astype(np.uint8), cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_ksize(9), _ksize(9)))) > 0
    d_out = cv2.distanceTransform((~sub_half).astype(np.uint8), cv2.DIST_L2, 5)
    far = (keep & (d_out > ring)).astype(np.uint8)
    far = cv2.morphologyEx(far, cv2.MORPH_OPEN,
                           cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_ksize(7), _ksize(7))))
    n, lab, st, _ = cv2.connectedComponentsWithStats(far, 8)
    ok = np.zeros(n, bool)
    ok[1:] = st[1:, cv2.CC_STAT_AREA] >= min_area * far.size
    reach = 4 * int(round(ring)) + 1
    near_subject = cv2.dilate(sub_half.astype(np.uint8),
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (reach, reach))) > 0
    attached = np.zeros(n, bool)
    attached[np.unique(lab[near_subject & (far > 0)])] = True
    far = (ok & attached)[lab].astype(np.uint8)
    bridge = cv2.dilate(far, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (reach, reach))) > 0
    sub = (sub_half | (keep & ((far > 0) | bridge))).astype(np.uint8)
    sub = _fill_enclosed(sub)            # enclosed gaps belong to the subject
    return sub.astype(bool)


def object_size_cap(sub_half, shape, factor=6.0, floor=None):
    """Per-pixel cap (full-res px) on how far an object's glow/occlusion can
    matter: ~factor x the half-thickness of the nearest object.  A debris
    speck's defocus glow spreads wide but is negligibly faint; sizing its
    zone by the large-object glow radius left almost no usable background on
    the Marthamyces slide."""
    floor = _px(32.0) if floor is None else floor
    H, W = shape
    sub8 = sub_half.astype(np.uint8)
    d_in = cv2.distanceTransform(sub8, cv2.DIST_L2, 5) * 2          # full-res px
    n, lab = cv2.connectedComponents(sub8, connectivity=8)
    rad = np.zeros(n, np.float32)
    np.maximum.at(rad, lab.ravel(), d_in.ravel())
    _, near = cv2.distanceTransformWithLabels(1 - sub8, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    comp_of_subpix = lab[sub8 > 0]                                   # raster order == label order
    cap_half = np.maximum(factor * rad[comp_of_subpix[near - 1]], floor).astype(np.float32)
    # "Nearest object" switches along straight lines between objects; a small
    # fragment beside a big stem then cut hard-edged polygons into every
    # zone sized by this cap.  Smooth it, but only ever downward (local
    # minimum, then blur): letting large objects' caps spread onto nearby
    # specks brought back the Marthamyces blotches.
    cap_half = cv2.erode(cap_half, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_ksize(49), _ksize(49))))
    cap_half = blur(cap_half, _sigma(12.0))
    return cv2.resize(cap_half, (W, H), interpolation=cv2.INTER_LINEAR)


def lp_background(img, bgmask, sigma, scale=4):
    """Quarter-res low-pass of `img` over background pixels only (normalized
    convolution, widening until every pixel is reached)."""
    H, W = bgmask.shape
    h, w = H // scale, W // scale
    ms = cv2.resize(bgmask.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
    im = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    sg = sigma / scale
    out = normconv(im, ms, (sg, 3 * sg, 9 * sg, 27 * sg))
    return out


def _range_area(image, mask, size, gains=None, threads=1):
    """Apply the exposure gain and validity weights before area averaging."""
    # Fractional quarter-scale boxes have non-dyadic weights. OpenCV builds
    # can round their weighted sums differently, so use OpenCV for those boxes.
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
    # Fractional sizes, other layouts and older builds use the OpenCV path.
    if gains is not None:
        image = _apply_match_gains(image, gains)
    coverage = None
    if mask is not None:
        coverage = cv2.resize(mask.astype(np.float32), size, interpolation=cv2.INTER_AREA)
        image = (cv2.copyTo(image, mask.view(np.uint8)) if mask.dtype == np.bool_
                 else image * mask[..., None])
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA), coverage


def _background_threads(thread_count, resource_preference="balanced") -> int:
    """Resolve the thread allowance for work on one frame at a time."""
    if thread_count is None:
        return 1
    requested = max(0, int(thread_count))
    if requested == 1:
        return 1
    from core.resource_policy import native_thread_ceiling
    ceiling = native_thread_ceiling(preference=resource_preference, user_threads=requested)
    return ceiling if requested > 0 else min(max(1, cv2.getNumThreads()), ceiling)


def recorded_range(count, load_matched, shape, sigma=None, scale=4,
                   valid_masks=None, *, cancelled=None, progress=None, match_frame=None, threads=1,
                   resource_preference=None):
    """Per-pixel min and max (quarter res, low-passed, exposure-matched) over
    every frame: the span of what the camera actually recorded at each spot.
    Near an edge the frame where it is sharp records the darkened view and
    the defocused frames record the glow; the clean background lies between.
    With match_frame, the loader supplies source pixels and match_frame returns
    the integer pixels and channel gains to use during area reduction.
    When resource_preference is supplied, threads is a policy-limited request
    (zero selects automatic); otherwise it is passed to the reducer as given."""
    sigma = _px(6.0) if sigma is None else sigma
    if resource_preference is not None:
        threads = _background_threads(threads, resource_preference)
    H, W = shape
    size = (W // scale, H // scale)
    lo = hi = None
    seen = None
    for k in range(count):
        if cancelled is not None and cancelled():
            raise BackgroundFillCancelled()
        f, mask = load_matched(k)
        if valid_masks is not None:
            mask = valid_masks[k]
        gains = None
        if match_frame is not None:
            f, gains = match_frame(k, f, mask)
        small, m = _range_area(f, mask, size, gains, threads)
        del f
        q = cv2.GaussianBlur(small, (0, 0), sigma / scale)
        usable = None
        if m is not None:
            denominator = cv2.GaussianBlur(m, (0, 0), sigma / scale)
            usable = denominator > 1e-3
            np.maximum(denominator, 1e-12, out=denominator)
            q /= denominator[..., None]
        if lo is None:
            lo = np.full_like(q, np.inf)
            hi = np.full_like(q, -np.inf)
            seen = np.zeros(q.shape[:2], bool)
        if usable is None or usable.all():
            np.minimum(lo, q, out=lo)
            np.maximum(hi, q, out=hi)
            seen.fill(True)
        else:
            np.minimum(lo, q, out=lo, where=usable[..., None])
            np.maximum(hi, q, out=hi, where=usable[..., None])
            seen |= usable
        if progress is not None:
            progress((k + 1) / count)
    lo[~seen] = -np.inf
    hi[~seen] = np.inf
    return lo, hi


def contour_profile(D, sub_q, zone_q, seg=None, dbin=None):
    """The part of a deviation field that follows the subject outline.

    A stacking halo runs along an edge with the same profile for a long way;
    real background (a grass blade, the gap between two caps) crosses the
    edge instead.  For every background pixel in `zone_q`, find the nearest
    outline point; group by (stretch of outline, distance band) and take the
    median deviation; smooth along the outline.  Returns that profile, which
    is what gets removed.  Quarter-res arrays; seg and dbin in quarter px."""
    seg = max(4, int(round(_px(24)))) if seg is None else seg
    dbin = _px(2) if dbin is None else dbin
    h, w = sub_q.shape
    cs, _ = cv2.findContours(sub_q.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    seg_of = np.full((h, w), -1, np.int64)
    next_seg = 0
    neighbours = {}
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
    src = np.where(seg_of >= 0, 0, 1).astype(np.uint8)
    dq, labels = cv2.distanceTransformWithLabels(src, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    seg_vals = seg_of[seg_of >= 0]                          # raster order == label order
    pix_seg = seg_vals[labels - 1]
    sel = zone_q & (~sub_q)
    nb = int(np.ceil(dq[sel].max() / dbin)) + 1 if sel.any() else 1
    key = pix_seg[sel] * nb + (dq[sel] / dbin).astype(np.int64)
    vals = D[sel]
    uk, inv = np.unique(key, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    bounds = np.searchsorted(inv[order], np.arange(len(uk) + 1))
    med = {}
    for j, k_ in enumerate(uk):
        a_, b_ = bounds[j], bounds[j + 1]
        if b_ - a_ >= 4:
            med[int(k_)] = np.median(vals[order[a_:b_]], axis=0)
    # Profile relative to each stretch's outermost level: a halo is the part
    # of the deviation that differs from the background just beyond it.
    # (Fitting a trend line there instead invented halos on honestly curved
    # gradients; a monotone fit corrected nothing, since halos are shoulders.)
    # Distances: bins are dbin quarter px = 4*dbin full px.
    by_seg = {}
    for k_ in med:
        sg_, b = divmod(k_, nb)
        by_seg.setdefault(sg_, []).append(b)
    for sg_, bs in by_seg.items():
        bs = sorted(bs)
        vals_b = np.stack([med[sg_ * nb + b] for b in bs])            # (bins, channels)
        trend = np.broadcast_to(vals_b[-2:].mean(axis=0), vals_b.shape)
        resid = vals_b - trend
        for j, b in enumerate(bs):
            med[sg_ * nb + b] = resid[j]
    smooth = np.zeros((len(uk), D.shape[2]), np.float32)
    for j, k_ in enumerate(uk):               # average with the neighbouring stretches of outline
        sg_, b = divmod(int(k_), nb)
        acc, wsum = 0.0, 0.0
        for s2, wt in ((sg_, 2.0), *[(x, 1.0) for x in neighbours.get(sg_, [])]):
            v = med.get(s2 * nb + b)
            if v is not None:
                acc = acc + wt * v
                wsum += wt
        if wsum:
            smooth[j] = acc / wsum
    # Interpolate between distance bands (nearest-band lookup left a faint
    # line parallel to the edge at band boundaries).
    size = int(uk.max()) + 2 if len(uk) else 1
    table = np.zeros((size, D.shape[2]), np.float32)
    have = np.zeros(size, bool)
    table[uk] = smooth
    have[uk] = True
    pos = dq[sel] / dbin - 0.5
    b0 = np.clip(np.floor(pos).astype(np.int64), 0, nb - 1)
    frac = np.clip(pos - b0, 0, 1)[:, None]
    k0 = pix_seg[sel] * nb + b0
    k1 = pix_seg[sel] * nb + np.minimum(b0 + 1, nb - 1)
    k0 = np.clip(k0, 0, size - 1)
    k1 = np.clip(k1, 0, size - 1)
    v0 = table[k0]
    v1 = np.where(have[k1][:, None], table[k1], v0)
    prof = np.zeros_like(D)
    prof[sel] = v0 * (1 - frac) + v1 * frac
    # Smooth across changes of nearest outline stretch: in a concave corner
    # (stem meets cap) the nearest stretch flips along the corner's diagonal,
    # which drew a straight wedge.  Normalized over background pixels only.
    msk = sel.astype(np.float32)
    num = cv2.GaussianBlur(prof * msk[..., None], (0, 0), _sigma(3.0))
    den = cv2.GaussianBlur(msk, (0, 0), _sigma(3.0))
    return np.where(sel[..., None], num / np.maximum(den, 1e-3)[..., None], 0).astype(np.float32)


def halo_directions(prof, bg, img_q, sub_q, ring=None):
    """Keep only the part of an edge deviation a halo can physically cause.

    Beside an edge the background can be darkened (partial occlusion: every
    channel scaled down, direction -bg) or mixed with the subject's own
    blurred light (direction subject colour - bg).  Anything else is real
    background that happens to run along the outline, such as the green
    blade behind the left Panaeolus cap, which brightens toward the cap and
    was flattened into a bright line along the rim.  Per pixel,
    decompose the deviation onto those two directions with non-negative
    weights and return just that part.  Quarter-res arrays."""
    ring = _px(6) if ring is None else ring
    d_in = cv2.distanceTransform(sub_q.astype(np.uint8), cv2.DIST_L2, 5)
    inner = sub_q & (d_in <= ring)
    if not inner.any():
        return prof
    subc = normconv(img_q.astype(np.float32), inner, tuple(_sigma(v) for v in (3, 9, 27, 81)))
    u1 = subc - bg                                   # toward the subject colour
    u2 = -bg                                         # darkening
    a11 = (u1 * u1).sum(2); a22 = (u2 * u2).sum(2); a12 = (u1 * u2).sum(2)
    b1 = (u1 * prof).sum(2); b2 = (u2 * prof).sum(2)
    det = a11 * a22 - a12 * a12
    ok = np.abs(det) > 1e-6 * np.maximum(a11 * a22, 1e-12)
    c1 = np.where(ok, (b1 * a22 - b2 * a12) / np.where(ok, det, 1), 0)
    c2 = np.where(ok, (b2 * a11 - b1 * a12) / np.where(ok, det, 1), 0)
    both = (c1 >= 0) & (c2 >= 0)
    # Otherwise the best single direction with a non-negative weight.
    s1 = np.clip(b1 / np.maximum(a11, 1e-12), 0, None)
    s2 = np.clip(b2 / np.maximum(a22, 1e-12), 0, None)
    r1 = ((prof - s1[..., None] * u1) ** 2).sum(2)
    r2 = ((prof - s2[..., None] * u2) ** 2).sum(2)
    use1 = r1 <= r2
    c1 = np.where(both, c1, np.where(use1, s1, 0))
    c2 = np.where(both, c2, np.where(use1, 0, s2))
    return (c1[..., None] * u1 + c2[..., None] * u2).astype(np.float32)


def clean_edges(fz, est, sub, dist, Wmap, lo_q, hi_q, strength, scale=4):
    """'Clean' mode: remove the outline-following part of the fused image's
    near-edge deviation from the clean background estimate, never going
    outside what some frame recorded there. Returns the full-resolution
    shift, which fades out around the clean distance W. The compositor
    applies it to background pixels only.
    """
    H, W = dist.shape
    bgmask = (~sub) & (dist > _px(2))
    lpf = lp_background(fz, bgmask, _px(6.0), scale)
    del bgmask
    T = cv2.resize(est, (W // scale, H // scale), interpolation=cv2.INTER_AREA)
    D = lpf - T
    del T
    dq = cv2.resize(dist, (W // scale, H // scale), interpolation=cv2.INTER_NEAREST)
    Wq = cv2.resize(Wmap, (W // scale, H // scale), interpolation=cv2.INTER_LINEAR)
    sub_q = cv2.resize(sub.astype(np.uint8), (W // scale, H // scale), interpolation=cv2.INTER_NEAREST) > 0
    # Analyse a little beyond the clean distance, so each stretch's
    # outermost bins are background the halo no longer reaches.
    zone = (dq > 0) & (dq < 1.2 * Wq)
    prof = contour_profile(D, sub_q, zone)
    del D, zone
    prof = halo_directions(prof, lpf, cv2.resize(fz, (W // scale, H // scale), interpolation=cv2.INTER_AREA), sub_q)
    corrected = np.clip(lpf - prof, lo_q, hi_q)
    del prof
    cap = 0.12 * np.abs(lpf)                       # gentle means gentle, even if something is off
    corrected = np.clip(corrected, lpf - cap, lpf + cap)
    del cap
    t = np.clip(1.0 - dq / np.maximum(1.2 * Wq, 1.0), 0, 1)
    weight = (t * t * (3 - 2 * t)) * strength
    del dq, t
    # Leave alone whatever borders very dark regions (a microscope's field
    # stop, a black vignette): they are not part of the specimen, and the
    # correction there produced dark blotches on the Marthamyces slide.
    lum = cv2.cvtColor(cv2.resize(fz, (W // scale, H // scale), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    ref = np.median(lum[~sub_q]) if (~sub_q).any() else np.median(lum)
    # Dark background only: the dark brown of a stem or the lower Panaeolus
    # cap held the correction to 20-60% right beside the stem.
    dark = ((lum < 0.35 * ref) & ~sub_q).astype(np.uint8)
    if dark.any():
        near_dark = cv2.distanceTransform(1 - dark, cv2.DIST_L2, 5) < np.maximum(1.5 * Wq / scale, _px(8))
        weight = weight * (~near_dark)
        del near_dark
        weight = cv2.GaussianBlur(weight.astype(np.float32), (0, 0), _sigma(4))
    shift_q = (corrected - lpf) * weight[..., None] * (~sub_q)[..., None]
    del corrected, lpf, weight, Wq, lum, dark
    # Extend the correction a little into the subject before enlarging, then
    # cut it at the full-res outline: cutting at quarter res left a
    # stair-stepped edge that showed in the blend strip (Panaeolus stem).
    if (~sub_q).any():
        shift_q = normconv(shift_q, ~sub_q, tuple(_sigma(v) for v in (1.0, 2.0, 4.0)))
    del sub_q
    return cv2.resize(shift_q, (W, H), interpolation=cv2.INTER_LINEAR)


def classify_never_sharp(sub, peak_half, peak_t, idx_half, N, fused, dist, *, cancelled=None):
    """Split subject pixels no frame shows sharply into three causes:
    hidden (the camera never had a clear view: truly missing), out of range
    (sharpness still rising at the first or last frame: the stack did not
    reach that depth), featureless (too smooth/dark to measure sharpness at
    all).  Full-res float maps 0..1."""
    H, W = sub.shape
    h, w = peak_half.shape
    never = np.clip((peak_t - peak_half) / 0.5, 0, 1).astype(np.float32)
    ends = _median_blur_index(idx_half, _ksize(5), cancelled=cancelled)
    at_end = ((ends == 0) | (ends == N - 1)).astype(np.float32)
    g = cv2.resize(cv2.cvtColor(fused.astype(np.float32) / 257.0, cv2.COLOR_BGR2GRAY), (w, h),
                   interpolation=cv2.INTER_AREA)
    hp = g - cv2.GaussianBlur(g, (0, 0), 1.5)
    noise = 1.4826 * float(np.median(np.abs(hp))) + 1e-3
    sg = _sigma(3)
    local = np.sqrt(np.maximum(cv2.GaussianBlur(g * g, (0, 0), sg) - cv2.GaussianBlur(g, (0, 0), sg) ** 2, 0))
    flat = np.clip((4 * noise - local) / (2 * noise), 0, 1).astype(np.float32)
    # Hidden data sits where something blocks the view: next to the outline
    # or next to a depth step inside the subject (one cap in front of the
    # other).  Smooth, dark shadow there is hidden, not merely featureless.
    depth = _median_blur_index(idx_half, _ksize(5), cancelled=cancelled).astype(np.float32)
    gx = cv2.Sobel(depth, cv2.CV_32F, 1, 0, ksize=3) / 8
    gy = cv2.Sobel(depth, cv2.CV_32F, 0, 1, ksize=3) / 8
    sub_h = cv2.resize(sub.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    step = ((np.hypot(gx, gy) > 0.6) & (sub_h > 0)).astype(np.uint8)
    outline = cv2.morphologyEx(sub_h, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    blockers = np.maximum(step, outline)
    near_block = (cv2.distanceTransform((blockers == 0).astype(np.uint8), cv2.DIST_L2, 5)
                  < _px(30)).astype(np.float32)
    up = lambda x: cv2.resize(x, (W, H), interpolation=cv2.INTER_LINEAR) * sub
    out_of_range = never * at_end
    rest = never * (1 - at_end)
    hidden = rest * np.maximum(near_block, 1 - flat)
    featureless = rest * (1 - near_block) * flat
    return up(hidden), up(out_of_range), up(featureless)


def _noise_high_pass(img):
    high = cv2.GaussianBlur(img, (0, 0), 1.5)
    np.subtract(img, high, out=high)
    return high


def _masked_noise_median(high, mask, count):
    samples = np.empty((count, *high.shape[2:]), high.dtype)
    offset = 0
    # A 2D mask indexing BGR builds coordinate arrays. Bound them to a band
    # while collecting the same row-major samples for the joint median.
    for rows in _composite_rows(mask.shape):
        selected = high[rows][mask[rows]]
        end = offset + len(selected)
        samples[offset:end] = selected
        offset = end
        del selected
    np.abs(samples, out=samples)
    return np.median(samples.reshape(-1), overwrite_input=True)


def match_noise(bgf, fz, dist):
    """Scale the background frame's fine grain to the fused image's.

    A single frame is noisier than the fused result (StackMFF's soft blend
    averages frames), so a pasted-in background looked grainier than the
    subject beside it.  Measured on background well away from the subject."""
    far = dist > _px(150)
    count = int(far.sum())
    if count < _area(10000):
        return bgf, 1.0
    hb = _noise_high_pass(bgf)
    n_b = _masked_noise_median(hb, far, count)
    n_f = _masked_noise_median(_noise_high_pass(fz), far, count)
    del far
    ratio = float(np.clip(n_f / max(n_b, 1e-6), 0.3, 1.0))
    dtype = np.result_type(hb, 1 - ratio)
    result = hb if hb.dtype == dtype else np.empty_like(bgf, dtype=dtype)
    for rows in _composite_rows(dist.shape):
        result[rows] = bgf[rows] - hb[rows] * (1 - ratio)
    return result, ratio


def soft_object_mask(fz, est, dist, sub, width):
    """Objects the fused result clearly shows inside the rebuilt zone.

    A peg or stalk that is soft in every frame is missed by the focus
    measures; if it lies within `width` px of masked subject, rebuilding that
    zone from the clean background beyond wipes it out (dark slits where pegs
    cross, holes beside the stalk).  The edge darkening the rebuild exists to
    remove stays under ~30% of the background level, and patchy fusions
    (OpenFocus A) leave patches up to ~70% off it, so anything differing by
    more than the level itself (and at least 10 of 255) is an object: keep
    the fused pixels there.  Only ever adds protection."""
    lum = lambda x: cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) / 257.0
    lf, le = lum(fz), lum(est)
    obj = (dist > 0) & (dist < 1.5 * width) & (np.abs(lf - le) > np.maximum(1.0 * le, 10.0))
    obj = cv2.morphologyEx(obj.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    near = cv2.dilate(sub.astype(np.uint8), np.ones((_ksize(5), _ksize(5)), np.uint8))
    n, lab, _, _ = cv2.connectedComponentsWithStats(obj, 8)
    touch = np.zeros(n, bool)
    touch[np.unique(lab[(near > 0) & (obj > 0)])] = True
    touch[0] = False
    obj = cv2.dilate(touch[lab].astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
    return cv2.GaussianBlur(obj, (0, 0), 1.5)


def _spill_radius_results(G, sub_half, k_edge, k_fars, floor=None, map_targets=None, *, cancelled=None):
    """Measure spill radii for one or more background frames in one pass.

    The subject geometry, edge selections and low-pass image for each source
    frame are independent of the requested far frame.  Sharing them avoids
    repeating that work when replacement and missing-data mapping use
    different frames.  Only maps in ``map_targets`` are materialised; every
    requested frame still receives its per-step table.
    """
    floor = _px(16.0) if floor is None else floor
    targets = tuple(dict.fromkeys(int(k) for k in k_fars))
    wanted_maps = set(targets if map_targets is None else map(int, map_targets))
    background = ~sub_half
    d = cv2.distanceTransform(background.astype(np.uint8), cv2.DIST_L2, 5) * 2
    farzone = background & (d > _px(256))
    has_farzone = bool(farzone.any())

    def normalised(k):
        g = G[k]
        if not has_farzone:
            return g
        return g / max(float(np.median(g[farzone])), 1e-6)

    def lowpass(k):
        return cv2.GaussianBlur(normalised(k), (0, 0), _sigma(3))

    far_images = {k: lowpass(k) for k in targets}
    edges = [_px(e) for e in (0, 16, 32, 48, 64, 96, 128, 192, 256, 384)]
    bins = _DistanceBins(d, edges)
    ratios = {k: [] for k in targets}
    weights = {k: [] for k in targets}
    for frame in np.unique(k_edge[background]):
        if cancelled is not None and cancelled():
            raise BackgroundFillCancelled()
        frame = int(frame)
        sel = background & (k_edge == frame)
        weight = int(sel.sum())
        active = [k for k in targets if abs(k - frame) >= 2 and weight >= _area(2000)]
        if not active:
            continue
        near = far_images.get(frame)
        if near is None:
            near = lowpass(frame)
        groups = bins.select(sel)
        tail = sel & farzone
        tail_count = int(tail.sum())
        for k_far in active:
            dk = abs(k_far - frame)
            diff = np.abs(far_images[k_far] - near)
            prof = _bin_means(diff, groups)
            if not np.isfinite(prof[0]):
                continue
            base = min(float(np.median(diff[tail])) if tail_count > _area(500) else np.inf,
                       np.nanmin(prof))
            far_mean = np.nanmean(prof[6:]) if np.isfinite(prof[6:]).any() else base
            if prof[0] < 1.5 * far_mean:      # no decline: scene detail, not glow
                continue
            limit = base + 0.15 * (prof[0] - base)
            radius = edges[1]
            for hi, value in zip(edges[1:], prof):
                if not np.isfinite(value) or value <= limit:
                    break
                radius = hi
            ratios[k_far].append(radius / dk)
            weights[k_far].append(weight)

    results = {}
    for k_far in targets:
        target_ratios = ratios[k_far]
        if target_ratios:
            order = np.argsort(target_ratios)
            cw = np.cumsum(np.array(weights[k_far])[order])
            per_step = 1.5 * float(
                np.array(target_ratios)[order][np.searchsorted(cw, cw[-1] / 2)])
        else:
            per_step = _px(48.0) / max(len(G) // 2, 1)
        table = {dk: float(np.clip(per_step * dk, floor, _px(384))) for dk in range(len(G))}
        table["per_step_raw"] = per_step / 1.5
        rmap = None
        if k_far in wanted_maps:
            radius_lookup = np.fromiter(
                (table[abs(k_far - k)] for k in range(len(G))), np.float32, count=len(G))
            rmap = cv2.GaussianBlur(radius_lookup[k_edge], (0, 0), _sigma(8))
        results[k_far] = rmap, table
    return results


def spill_radius_map(G, sub_half, k_edge, k_far, floor=None):
    """Per-pixel distance (full-res px) over which the far frame still shows
    the subject's own defocus glow.

    Measured on the stack, not assumed: for the background beside edges that
    are sharp in frame k, compare the far frame with frame k (low-passed,
    exposure-normalised) by distance from the subject, and find where the
    difference falls back to its far-away baseline.  More defocus steps means
    a wider glow, so the radius is made non-decreasing in |k_far - k|.
    Returns the half-res radius map and the per-step table."""
    return _spill_radius_results(G, sub_half, k_edge, (k_far,), floor)[int(k_far)]


def background_curve(G, bgmask, *, cancelled=None):
    """Coarse-scale background detail per frame (rises toward the far end)."""
    h, w = G.shape[1:]
    m = cv2.resize(bgmask.astype(np.uint8), (w // 4, h // 4),
                   interpolation=cv2.INTER_NEAREST) > 0
    out = []
    for g in G:
        if cancelled is not None and cancelled():
            raise BackgroundFillCancelled()
        s = cv2.resize(g, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
        lap = cv2.Laplacian(s, cv2.CV_32F, ksize=3)
        out.append(float((lap[m] ** 2).mean()))
    return np.array(out)


def _u16(img: np.ndarray) -> np.ndarray:
    """Any project image -> uint16 BGR (8-bit x257, float 0-255 scaled)."""
    if img.ndim == 3 and img.shape[2] == 3:
        if img.dtype == np.uint16:
            # Callers treat this as read-only.  Preserve the old contiguous
            # result for cropped/non-contiguous render-context views.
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
        # calcHist returns float32 counts. Above its consecutive-integer
        # limit, or for a tiny sample, partition the selected values instead.
        if levels <= count <= 1 << 24:
            hist = cv2.calcHist([image], [c], sample.view(np.uint8), [levels], [0, levels])
            cumulative = hist.cumsum(dtype=np.int64)
            middle = cumulative.searchsorted(((count + 1) // 2, count // 2 + 1))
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
        # Scale each integer level before multiplying by the gain to retain
        # the original float32 rounding of (pixel * 257) * gain.
        return cv2.LUT(image, _U8_LEVELS_16F * gains)
    return cv2.multiply(image, tuple(map(float, gains)), dtype=cv2.CV_32F)


def replace_background(frames: Sequence[np.ndarray], fused: np.ndarray, **kwargs) -> BackgroundFillResult:
    """Replace the background of `fused` with one of `frames`; see
    `_replace_background` for the options.  Every distance is scaled to the
    image's size for the duration of the run (see REFERENCE_LONG_SIDE)."""
    scale = SCALE_OVERRIDE
    if scale is None:
        scale = max(fused.shape[:2]) / REFERENCE_LONG_SIDE if fused.ndim >= 2 else 1.0
    token = _SCALE.set(float(scale))
    from core.frame_storage import scratch_directory

    try:
        with scratch_directory():
            return _replace_background(frames, fused, **kwargs)
    finally:
        _SCALE.reset(token)


def _replace_background(frames: Sequence[np.ndarray], fused: np.ndarray, *,
                       preset: str = "auto", clean: bool = True,
                       background_frame: Optional[int] = None,
                       max_subject: float = MAX_SUBJECT_DEFAULT,
                       keep_soft_parts: bool = False,
                       near_end: Optional[int] = None,
                       valid_masks: Optional[Sequence[Optional[np.ndarray]]] = None,
                       aligned: bool | Sequence[bool] = False,
                       composite_onto: Optional[np.ndarray] = None,
                       use_gpu: bool = True, thread_count: int = 1,
                       resource_preference: str = "balanced",
                       progress: Optional[Callable[[float, str], None]] = None,
                       resource_notice: Optional[Callable[[str], None]] = None,
                       cancelled: Optional[Callable[[], bool]] = None) -> BackgroundFillResult:
    """Replace the background of `fused` with one of `frames`.

    `frames` are the aligned frames that produced `fused`, in stack order
    (either focus direction), each the same size as `fused`.  `preset`
    "soft" takes the frame with the blurriest background, "sharp" the
    far-focus frame, "auto" soft unless much of the background is detail
    the stack recorded in focus; `background_frame` forces a frame index.  `clean`
    removes the stack's outline-following edge flaws within what the frames
    recorded; False keeps them (Faithful).  `keep_soft_parts` also keeps
    soft objects attached to the subject that some frame focused on (peg
    knobs just past the depth of field), which can keep background objects
    near the subject in the stack's own rendering too.  `near_end` (0 or
    N-1), when the caller knows it from focus metadata, names the
    nearest-focus end of `frames`: it overrides the far end guessed from the
    pixels, and background in front of the focus range then stays as stacked
    and, once it is a sizeable share, no longer counts toward the blurriest
    (soft) frame.  When the subject covers more than `max_subject` of the frame (a ground-level scene) the image is left
    as stacked and only the missing-data maps are computed.  `valid_masks`
    optionally marks registration-valid pixels for each frame; invalid warp
    fill is excluded from matching and never composited into the result.
    `composite_onto` (same shape and dtype as `fused`) is the image the new
    background is laid onto; everything is still analysed from `fused`.  A
    retouched copy of the stacked result keeps its subject edits this way,
    while an earlier replacement in it is never analysed again.
    """
    if preset not in PRESETS:
        raise BackgroundFillError(f"unknown preset {preset!r}")
    N = len(frames)
    if N < 2:
        raise BackgroundFillError("background replacement needs at least two frames")
    if near_end is not None:
        if (not isinstance(near_end, (int, np.integer)) or isinstance(near_end, bool)
                or near_end not in (0, N - 1)):
            raise BackgroundFillError("near_end must be the first or the last frame")
        near_end = int(near_end)
    known_far = None if near_end is None else N - 1 - near_end
    H, W = fused.shape[:2]
    if composite_onto is not None and (composite_onto.shape != fused.shape
                                       or composite_onto.dtype != fused.dtype):
        raise BackgroundFillError("composite_onto must match the stacked image's shape and type")
    if H < 64 or W < 64:
        raise BackgroundFillError("image too small for background replacement")
    for f in frames:
        if f.shape[:2] != (H, W):
            raise BackgroundFillError("every frame must match the result's size")
    if not isinstance(aligned, bool) and len(aligned) != N:
        raise BackgroundFillError("aligned flags must match the frame count")
    if valid_masks is not None:
        if len(valid_masks) != N:
            raise BackgroundFillError("valid_masks must match the frame count")
        for mask in valid_masks:
            if mask is not None and np.shape(mask) != (H, W):
                raise BackgroundFillError("every validity mask must match the result's size")

    from core.frame_storage import ScratchSpaceError, create_frame
    from core.registration import deferred_ecc_warp_accelerator
    from core.render_context import _alignment_valid_mask
    from core.resource_policy import (Workload, plan_execution, probe_memory, probe_resources,
                                      ram_budget, require_memory)
    from core.source_frames import (frame_resolution_bytes, materialize_for_repeated_access,
                                    resolve_frame, resolve_frames_in_order, select_frame_scratch,
                                    source_tiff_workers, validate_frame_source,
                                    without_source_cache_growth)

    if cancelled is not None and cancelled():
        raise BackgroundFillCancelled()
    decode = max(frame_resolution_bytes(f, metadata_only=True) for f in frames)
    stack_bytes = _gray_stack_bytes(H, W, N)
    # Budget a full focus energy stack only when its GPU reduction has a
    # device to try. Otherwise focus analysis takes bounded CPU stripes.
    gpu_focus = use_gpu and stack_bytes >= _GPU_FOCUS_MIN_BYTES
    if gpu_focus:
        from ._background_focus_gpu import device_available
        gpu_focus = device_available()
    resident = background_working_set_bytes(H, W, N, use_gpu=gpu_focus, decode_bytes=decode)
    plan_preparation = decode > 0 and thread_count not in (None, 1)
    snapshot = probe_resources() if plan_preparation else probe_memory()
    disk_backed = resident > ram_budget(snapshot)
    required = (background_working_set_bytes(H, W, N, disk_backed=True,
                                             use_gpu=gpu_focus, decode_bytes=decode)
                if disk_backed else resident)
    prepare_workers = 1
    if plan_preparation and not disk_backed:
        plan = plan_execution(Workload(algorithm="decode", frames=N, outer_tasks=min(8, N),
                                       fixed_bytes=resident - decode, per_worker_bytes=decode),
                              snapshot=snapshot, preference=resource_preference,
                              user_threads=thread_count)
        prepare_workers = min(plan.workers, plan.max_in_flight)
        required = background_working_set_bytes(H, W, N, use_gpu=gpu_focus, decode_bytes=decode,
                                                prepare_workers=prepare_workers)
        require_memory(required, snapshot)
    else:
        require_memory(required)
    scratch_bytes = stack_bytes if disk_backed else 0
    if disk_backed and gpu_focus:
        scratch_bytes += stack_bytes
    log.info('Background working set: %d admitted RAM bytes, %d focus table scratch bytes, %d frames, up to %d preparation workers',
             required, scratch_bytes, N, prepare_workers)
    decode_threads = _background_threads(thread_count, resource_preference) if decode else 1

    def load_frame(index):
        with without_source_cache_growth(), source_tiff_workers(decode_threads):
            return resolve_frame(frames[index], should_cancel=cancelled)

    def load_mask(index, pixels):
        if valid_masks is not None:
            mask = valid_masks[index]
            return None if mask is None else np.asarray(mask, dtype=bool)
        needs_mask = aligned if isinstance(aligned, bool) else aligned[index]
        return _alignment_valid_mask(pixels, should_cancel=cancelled) if needs_mask else None

    stage_index = -1
    stage_name = ''
    stage_count = 12 + int(bool(clean))

    def advance(fraction):
        progress((stage_index + fraction) / stage_count, stage_name)

    def step(msg: str) -> None:
        nonlocal stage_index, stage_name
        if cancelled is not None and cancelled():
            raise BackgroundFillCancelled()
        stage_index += 1
        stage_name = msg
        if progress is not None:
            advance(0.)

    margin, feather, halo_fill = _px(2.0), _px(6.0), _px(32.0)
    min_island = 2e-5

    step("preparing source frames")
    if disk_backed or decode:
        preferred = scratch_bytes + (sum(f.nbytes for f in frames) if clean and decode else 0)
        select_frame_scratch(frames, preferred_size=preferred, should_cancel=cancelled)
    if clean and decode:
        # Let the preparation pool own concurrency, as in eager source decoding.
        with (without_source_cache_growth(), deferred_ecc_warp_accelerator(use_gpu),
              source_tiff_workers(1 if prepare_workers > 1 else decode_threads)):
            try:
                frames = materialize_for_repeated_access(
                    frames, cancelled, thread_count=prepare_workers, staging_bytes=scratch_bytes,
                    resource_preference=resource_preference, required=True,
                    parallel_processed=prepare_workers > 1,
                    progress_callback=None if progress is None else
                    lambda done, total: advance(0.5 * done / total))
            except ScratchSpaceError as exc:
                log.info('Background reading aligned sources on demand: %s', exc)
                if resource_notice is not None:
                    resource_notice('source_on_demand')
    shape = (N, H // 2, W // 2)
    G = create_frame(shape, np.float32) if disk_backed else np.empty(shape, np.float32)
    if disk_backed and resource_notice is not None:
        resource_notice('disk_focus')
    frame_medians = []
    valid_ends = None
    g = np.empty((H, W), np.float32)
    with contextlib.ExitStack() as reads:
        if prepare_workers > 1 and any(frame_resolution_bytes(f, metadata_only=True) for f in frames):
            # Sources still to decode (Faithful mode, or no room for snapshots):
            # decode ahead on the planned workers, then reduce in stack order.
            reads.enter_context(without_source_cache_growth())
            reads.enter_context(source_tiff_workers(1))
            loaded = reads.enter_context(contextlib.closing(resolve_frames_in_order(
                frames, prepare_workers, should_cancel=cancelled, thread_count=thread_count,
                resource_preference=resource_preference)))
        else:
            loaded = (load_frame(k) for k in range(N))
        # Release each image before advancing the resolver so the consumed
        # frame never occupies an extra slot outside the decode budget.
        for k in range(N):
            if cancelled is not None and cancelled():
                raise BackgroundFillCancelled()
            f = next(loaded)
            for y0 in range(0, H, 128):
                if y0 and cancelled is not None and cancelled():
                    raise BackgroundFillCancelled()
                y1 = min(H, y0 + 128)
                band_f32 = _u16(f[y0:y1]).astype(np.float32)
                band_f32 /= np.float32(65535.0)
                cv2.cvtColor(band_f32, cv2.COLOR_BGR2GRAY, dst=g[y0:y1])
            cv2.resize(g, (W // 2, H // 2), interpolation=cv2.INTER_AREA, dst=G[k])
            if k in (near_end, known_far):
                valid = load_mask(k, f)
                if valid is not None:
                    # A half-size cell is valid only when all its source pixels are.
                    np.logical_not(valid, out=g)
                    valid = cv2.resize(g, (W // 2, H // 2), interpolation=cv2.INTER_AREA) == 0
                    if valid_ends is None:
                        valid_ends = valid
                    else:
                        valid_ends &= valid
            frame_medians.append(np.median(G[k]))
            del f
            if progress is not None:
                advance(0.5 + 0.5 * (k + 1) / N)
    del g
    step("analysing focus")
    measures, idx = focus_measures(
        G, cancelled=cancelled, use_gpu=gpu_focus,
        progress=None if progress is None else advance, resource_notice=resource_notice)
    sub_half, thresh = subject_mask(measures, ["ratio", "peak"], None, min_island)
    peak = measures["peak"]
    del measures
    fused16 = _u16(fused)
    color_half = cv2.resize(fused16, (G.shape[2], G.shape[1]), interpolation=cv2.INTER_AREA).astype(np.float32) / 65535.0

    step("finding the subject's outline")
    sub_half = fine_outline(sub_half, G, color_half, cancelled=cancelled)
    # Skip the strip next to the subject: blurred subject edges there would
    # count as background detail and skew which end looks like the background.
    away = cv2.distanceTransform((~sub_half).astype(np.uint8), cv2.DIST_L2, 5) > _px(20)
    if away.sum() < _area(64):
        raise BackgroundFillError("no background found: the whole frame looks like subject")
    front_half = None
    if near_end is not None:
        front_half = near_foreground(sub_half, G, near_end, known_far, frame_medians,
                                     valid=valid_ends, cancelled=cancelled)
        del valid_ends
        # Judge the blurriest frame on the background behind the subject
        # only, once the near foreground is a real share of what is not
        # subject: a few small kept patches must not swing the choice where
        # every frame's background scores about the same.
        if front_half.sum() >= NEAR_FOREGROUND_CURVE_SHARE * max(int((~sub_half).sum()), 1):
            spare = away & ~front_half
            if spare.sum() >= _area(64):
                away = spare
    curve = background_curve(G, away, cancelled=cancelled)
    far_end = N - 1 if curve[-1] >= curve[0] else 0
    if near_end is not None:
        if far_end != known_far:
            log.info("focus metadata puts the far end at frame %d, not %d", known_far, far_end)
        far_end = known_far
    # Blurriest background: least coarse-scale detail away from the
    # subject.  Frames within 3% of that look equally blurry; of those take
    # the one closest in focus to the subject, which carries the least
    # subject glow.
    tied = np.flatnonzero(curve <= curve.min() * 1.03)
    k_subject = float(np.median(idx[sub_half])) if sub_half.any() else N / 2
    k_soft = int(tied[np.argmin(np.abs(tied - k_subject))])
    if background_frame is not None:
        if not 0 <= background_frame < N:
            raise BackgroundFillError("background frame index out of range")
        k_bg, used = int(background_frame), "forced"
    elif preset == "sharp":
        k_bg, used = far_end, "sharp"
    else:
        k_bg, used = k_soft, "soft"

    step("protecting smooth subject")
    sub_half, _t, _n, _pct = protect_missed_subject(
        sub_half, G, far_end, min_island * sub_half.size, cancelled=cancelled)
    gray_fused = cv2.cvtColor(color_half, cv2.COLOR_BGR2GRAY)
    gray_fused_median = np.median(gray_fused)

    def protect(k, gray, gray_median):
        fused_half = gray * (frame_medians[k] / max(float(gray_median), 1e-6))
        return protect_visible_detail(
            sub_half, G, k, fused_half, frame_medians=frame_medians, cancelled=cancelled)[0]

    protected = protect(k_bg, gray_fused, gray_fused_median)
    # Share of the background that is detail some frame recorded in focus
    # and the stack kept: scene rather than bokeh.  Blurring that away with
    # the soft frame looks worse than the stack; the far frame keeps it.
    free = max(1.0 - float(sub_half.mean()), 1e-6)
    recorded_share = float(protected.mean() - sub_half.mean()) / free
    if preset == "auto" and background_frame is None and recorded_share > AUTO_SHARP_SHARE \
            and far_end != k_soft:
        k_bg, used = far_end, "sharp"
        protected = protect(k_bg, gray_fused, gray_fused_median)
    fused_bg = gray_fused * (frame_medians[k_bg] / max(float(gray_fused_median), 1e-6))
    if keep_soft_parts:
        protected = protect_focused_objects(
            protected, G, k_bg, fused_bg, frame_medians=frame_medians, cancelled=cancelled)
    sub_half = protected
    del protected, gray_fused, fused_bg
    del color_half, away
    log.info("background frame %d (preset %s -> %s, far end %d, recorded detail %.1f%% of background)",
             k_bg, preset, used, far_end, recorded_share * 100)
    if front_half is not None:
        front_half &= ~sub_half
        if front_half.any():
            log.info("near foreground kept as stacked: %.1f%% of the background",
                     100 * float(front_half.mean()) / free)
    k_edge = edge_frame_map(sub_half, idx, cancelled=cancelled)
    spill_results = _spill_radius_results(
        G, sub_half, k_edge, (k_bg, far_end), map_targets=(k_bg,), cancelled=cancelled)
    rmap = spill_results[k_bg][0]
    c_raw = spill_results[far_end][1]["per_step_raw"]
    w_occ, _ = occlusion_width(G, sub_half, k_edge, cancelled=cancelled)
    del G, spill_results

    step("refining the outline")
    matte = refine_subject(sub_half, fused16, band=_px(6), r=max(1, int(round(_px(4)))))
    sub = matte > 0.5
    # Precise distances: the fast approximation has polygonal iso-lines,
    # and every band defined by distance inherited those straight edges.
    dist = cv2.distanceTransform((~sub).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    alpha = np.clip((dist - margin) / feather, 0, 1).astype(np.float32)
    alpha = alpha * alpha * (3 - 2 * alpha)
    # Never let the background cover soft subject detail the matte still sees.
    alpha = np.minimum(alpha, 1 - np.clip(matte, 0, 1))
    del matte

    fz = fused16.astype(np.float32)
    # Colour-match on background well clear of the subject: right next to it
    # every frame is darkened by partial occlusion, which biased the gain.
    band = (dist > max(_px(64), 2 * halo_fill)) & (dist < _px(600))
    lum_f = fz.mean(axis=2)
    if (~sub).any():
        ref = float(np.median(lum_f[~sub]))
        small = cv2.resize(lum_f, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
        stop = field_stop_mask(small, ref, max(_px(8.0), halo_fill))   # not a microscope's field stop
        band &= ~cv2.resize(stop.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
        del small, stop
    del lum_f
    if band.sum() < _area(10000):
        band = dist > margin + feather
    band_count = np.count_nonzero(band)
    target_pixels = fused if fused.dtype == np.uint8 else fused16
    band_target = None
    frame_gains = {}

    def matching_inputs(k, frame, mask):
        nonlocal band_target
        if frame.dtype not in (np.uint8, np.uint16):
            frame = _u16(frame)
        if k not in frame_gains:
            sample, count = band, band_count
            if mask is not None:
                sample = band & mask
                count = np.count_nonzero(sample)
                if count < _area(64):
                    sample = (~sub) & mask
                    count = np.count_nonzero(sample)
                elif count == band_count:
                    sample = band
            if not count:
                raise BackgroundFillError(f"frame {k + 1} has no valid background pixels")
            if sample is band:
                if band_target is None:
                    band_target = _match_medians(target_pixels, band, band_count)
                target = band_target
            else:
                target = _match_medians(target_pixels, sample, count)
            medians = _match_medians(frame, sample, count)
            frame_gains[k] = np.array([target[c] / max(medians[c], 1e-3)
                                       for c in range(3)], np.float32)
        return frame, frame_gains[k]

    step("checking aligned frames")
    selected = load_frame(k_bg)
    valid_bg = load_mask(k_bg, selected)
    step("matching the background frame")
    selected, gains = matching_inputs(k_bg, selected, valid_bg)
    bgf = _apply_match_gains(selected, gains)
    del selected
    # Rebuild the near-edge zone where no single source recorded a clean view.
    size_cap = object_size_cap(sub_half, (H, W))
    fill_width = np.maximum(np.float32(halo_fill),
                            np.minimum(1.25 * cv2.resize(rmap, (W, H), interpolation=cv2.INTER_LINEAR), size_cap))
    # The width follows the nearest edge's focus position, which switches
    # along straight lines (a concave corner's diagonal); smooth it so the
    # zone boundary cannot jump there and draw a wedge.
    fill_width = blur(fill_width.astype(np.float32), _sigma(48.0))
    del rmap
    bgf, _ratio = match_noise(bgf, fz, dist)

    step("rebuilding the background beside the subject")
    bgf, est = fill_halo_zone(bgf, dist, sub, fill_width)
    wmap = edge_width_map(fz, est, sub, dist, lo=feather)
    soft_a = np.clip((dist - margin) / wmap, 0, 1).astype(np.float32)
    soft_a = soft_a * soft_a * (3 - 2 * soft_a)
    alpha = np.minimum(alpha, soft_a)
    del wmap, soft_a

    step("matching the stack's shading")
    # Very-low-frequency shading (illumination, vignetting, exposure drift)
    # from the stacked image everywhere, so the background frame contributes
    # only its blur and grain; otherwise each object's hand-over zone shows
    # as a patch.
    big = 0.08 * float(np.hypot(H, W))
    bgm = (~sub) & (dist > _px(2))
    vlf = lp_background(fz, bgm, big) - lp_background(bgf, bgm, big)
    bgf = bgf + cv2.resize(blur(vlf, big / 16), (W, H), interpolation=cv2.INTER_LINEAR)
    del vlf, bgm
    reach = np.clip(2.5 * np.asarray(fill_width, np.float32), _px(48), _px(400))
    bgf = natural_near_background(bgf, fz, sub, dist, reach)
    del reach
    keep_obj = soft_object_mask(fz, est, dist, sub, fill_width)
    alpha = np.minimum(alpha, 1 - keep_obj)
    del keep_obj, fill_width

    step("mapping missing data")
    ks_sub = idx[sub_half]
    k_occ = int(np.median(ks_sub)) if ks_sub.size else N // 2
    k_edge_full = cv2.resize(k_edge, (W, H), interpolation=cv2.INTER_NEAREST)
    peak_t = thresh.get("peak", otsu_threshold(peak))
    bg_miss, soft, _, _, Wmap = missing_data_map(sub, dist, k_edge_full, peak, peak_t,
                                                         N, far_end, c_raw, w_occ, k_occ,
                                                         size_cap, cancelled=cancelled)
    del k_edge_full, size_cap, soft, k_edge, sub_half, ks_sub
    step("classifying unseen subject")
    hidden, out_range, featureless = classify_never_sharp(sub, peak, peak_t, idx, N, fused16, dist,
                                                          cancelled=cancelled)
    to8 = lambda m: (np.clip(m, 0, 1) * 255).astype(np.uint8)
    missing = MissingData(to8(bg_miss), to8(hidden), to8(out_range), to8(featureless))
    del bg_miss, hidden, out_range, featureless, peak, idx

    shift = None
    if clean:
        step("cleaning edge flaws")
        def load_for_range(k):
            frame = load_frame(k)
            mask = valid_bg if k == k_bg else load_mask(k, frame)
            return frame, mask

        lo_q, hi_q = recorded_range(N, load_for_range, (H, W), cancelled=cancelled,
                                    progress=advance if progress is not None else None,
                                    match_frame=matching_inputs, threads=thread_count,
                                    resource_preference=resource_preference)
        if cancelled is not None and cancelled():
            raise BackgroundFillCancelled()
        shift = clean_edges(fz, est, sub, dist, Wmap, lo_q, hi_q, 1.0)
        del lo_q, hi_q
    del est, Wmap

    step("compositing")
    if valid_bg is not None:
        np.copyto(alpha, np.float32(0), where=~valid_bg)
    keep_front = None
    if front_half is not None and front_half.any():
        # The near foreground stays as stacked; feather its edge so the
        # hand-over to the background frame does not draw a line.
        keep_front = cv2.GaussianBlur(front_half.astype(np.float32), (0, 0), _sigma(3.0))
        keep_front = cv2.resize(keep_front, (W, H), interpolation=cv2.INTER_LINEAR)
        np.subtract(np.float32(1), keep_front, out=keep_front)
        alpha *= keep_front
    del front_half
    subject_fraction = float(sub.mean())
    changed = subject_fraction <= max_subject
    if changed:
        original = fused if composite_onto is None else composite_onto
        image = np.empty_like(original)
        for y in range(0, H, 128):
            if cancelled is not None and cancelled():
                raise BackgroundFillCancelled()
            rows = slice(y, y + 128)
            base = fz[rows] if original is fused else _u16(original[rows]).astype(np.float32)
            opacity = alpha[rows]
            comp = base * (1 - opacity[..., None]) + bgf[rows] * opacity[..., None]
            if shift is not None:
                # Apply the same foreground feather to the correction and
                # the background blend, including where the subject feathers.
                region = ~sub[rows]
                if valid_bg is not None:
                    region &= valid_bg[rows]
                correction = shift[rows]
                correction *= region[..., None]
                if keep_front is not None:
                    correction *= keep_front[rows][..., None]
                comp += correction
            unchanged = np.all(comp == base, axis=2)
            if np.issubdtype(original.dtype, np.floating):
                output = _from16f(comp, original[rows])
            else:
                out16 = np.clip(comp, 0, 65535).astype(np.uint16)
                if original.dtype == np.uint16 and original.shape[2:] == (3,):
                    output = out16
                else:
                    output = _from16f(out16.astype(np.float32), original[rows])
            # Retain unchanged native values, including fractional floats.
            output[unchanged] = original[rows][unchanged]
            image[rows] = output
    else:
        # A ground-level scene: nearly everything is scene the stack
        # recorded, and the few percent left are far-range objects the
        # background frame would only blur.
        log.info("subject covers %.1f%% of the frame: background left as stacked", subject_fraction * 100)
        image = (fused if composite_onto is None else composite_onto).copy()
    for frame in frames:
        if cancelled is not None and cancelled():
            raise BackgroundFillCancelled()
        validate_frame_source(frame)
    step("done")
    return BackgroundFillResult(
        image=image, changed=changed, background_frame=k_bg, far_end=far_end,
        subject_fraction=subject_fraction, missing=missing, preset_used=used,
        recorded_share=recorded_share,
        stats={"gains": [float(g) for g in gains], "thresholds": {k: float(v) for k, v in thresh.items()}})


def missing_data_overlay(image: np.ndarray, missing: MissingData, dim: float = 0.55,
                         strength: float = 0.75) -> np.ndarray:
    """8-bit BGR preview: the image dimmed, each missing-data class tinted."""
    from_any = _to16f(image) / 257.0
    ov = from_any * dim
    for _name, m, colour in missing.layers():
        amt = (m.astype(np.float32) / 255.0 * strength)[..., None]
        ov = ov * (1 - amt) + np.array(colour, np.float32) * amt
    return np.clip(ov, 0, 255).astype(np.uint8)
