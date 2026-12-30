"""Confidence-aware depth regularization, despiking, and macro surface smoothing."""
from __future__ import annotations

from typing import Optional, Sequence

import cv2
import numpy as np


def _native_kernel(name: str):
    """Return a compiled C++17 kernel from the optional native extension."""
    try:
        from core._native import load_native
        module = load_native()
        if module is None:
            return None
        return getattr(module, name, None)
    except (ImportError, OSError, RuntimeError, AttributeError):
        return None


def _fill_invalid_for_filter(arr: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Temporarily fill non-finite pixels from nearby valid values for local filters."""
    if valid.all():
        return np.ascontiguousarray(arr, dtype=np.float32)
    h, w = arr.shape
    if (arr.dtype == np.float32 and arr.flags.c_contiguous
            and valid.dtype == np.bool_ and valid.flags.c_contiguous
            and valid.shape == arr.shape):
        max_invalid = max(256, valid.size // 32)
        if valid.size - int(np.count_nonzero(valid)) <= max_invalid:
            fill_sparse = _native_kernel("of_surface_sparse_fill_invalid_sigma2")
            if fill_sparse is not None:
                out = np.empty_like(arr, order="C")
                try:
                    if fill_sparse(arr, valid, out, max_invalid, 0) == 0:
                        return out
                except (ValueError, TypeError, RuntimeError):
                    pass
    num = np.where(valid, arr, np.float32(0.0)).astype(np.float32, copy=False)
    den = valid.astype(np.float32)
    filled = arr.astype(np.float32, copy=True)
    remaining = ~valid
    # Multi-scale normalized Gaussian fill so both small holes and large border masks fill cleanly.
    for sigma in (2.0, 6.0, max(12.0, 0.04 * max(h, w))):
        if not remaining.any():
            break
        blur_num = _fast_gaussian(num, sigma)
        blur_den = _fast_gaussian(den, sigma)
        ready = remaining & (blur_den > np.float32(1e-5))
        if ready.any():
            filled[ready] = blur_num[ready] / blur_den[ready]
            remaining[ready] = False
    if remaining.any():
        filled[remaining] = float(np.median(arr[valid]))
    return np.ascontiguousarray(filled, dtype=np.float32)


def _fast_gaussian(arr: np.ndarray, sigma: float) -> np.ndarray:
    """Fast O(H*W) Gaussian blur that stays fast even for large macro sigmas."""
    sigma = float(sigma)
    if sigma <= 0.0:
        return arr.copy()
    h, w = arr.shape
    if sigma <= 4.0 or min(h, w) <= 16:
        if arr.ndim == 2 and arr.dtype == np.float32 and arr.size > 0:
            native = _native_kernel("of_surface_separable_gaussian_f32")
            if native is not None:
                try:
                    src = np.ascontiguousarray(arr, dtype=np.float32)
                    dst = np.empty_like(src)
                    if native(src, dst, sigma, 0) == 0:
                        return dst
                except (ValueError, TypeError, RuntimeError):
                    pass
        return cv2.GaussianBlur(arr, (0, 0), sigmaX=sigma, sigmaY=sigma,
                                borderType=cv2.BORDER_REPLICATE)
    polish_sigma = 1.2
    core_sigma = float(np.sqrt(max(sigma * sigma - polish_sigma * polish_sigma, 1.0)))
    scale = min(1.0, 3.0 / core_sigma)
    sw = max(8, int(round(w * scale)))
    sh = max(8, int(round(h * scale)))
    sx = core_sigma * (sw / float(w))
    sy = core_sigma * (sh / float(h))
    small = cv2.resize(arr, (sw, sh), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigmaX=sx, sigmaY=sy,
                             borderType=cv2.BORDER_REPLICATE)
    up = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(up, (0, 0), sigmaX=polish_sigma, sigmaY=polish_sigma,
                            borderType=cv2.BORDER_REPLICATE)


def _normalized_gaussian(values: np.ndarray, weights: np.ndarray, sigma: float) -> np.ndarray:
    """Normalized Gaussian convolution: zero NaN or low-weight edge bleed."""
    num = _fast_gaussian(values * weights, sigma)
    den = _fast_gaussian(weights, sigma)
    return np.divide(num, den, out=np.full_like(values, np.nan), where=den > np.float32(1e-6))


def _resolve_native_despike_kernel():
    """Locate the optional native 5x5 despike kernel, or return None."""
    import sys

    try:
        import core._native as native
    except Exception:
        native = None
    if native is not None:
        fn = getattr(native, "of_surface_despike_5x5_f32", None)
        if callable(fn):
            return fn
        for attr in ("native", "NATIVE", "module", "_module", "get_native", "load_native"):
            holder = getattr(native, attr, None)
            if callable(holder) and attr.startswith(("get_", "load_")):
                try:
                    holder = holder()
                except Exception:
                    continue
            fn = getattr(holder, "of_surface_despike_5x5_f32", None)
            if callable(fn):
                return fn
    for module in list(sys.modules.values()):
        namespace = getattr(module, "__dict__", None)
        if namespace:
            fn = namespace.get("of_surface_despike_5x5_f32")
            if callable(fn):
                return fn
    return None


_NATIVE_DESPIKE_KERNEL = _resolve_native_despike_kernel()


def _despike_pass1_native(surface: np.ndarray, floor_scale, ceil_scale):
    """Run native Pass 1 when available; return None to use the OpenCV fallback."""
    fn = _NATIVE_DESPIKE_KERNEL
    if fn is None or surface.dtype != np.float32 or not surface.flags.c_contiguous:
        return None
    result = np.empty_like(surface)
    rc = fn(surface, result, float(floor_scale), float(ceil_scale), 0)
    return result if rc == 0 else None


def _despike_surface(z: np.ndarray, z_range: float) -> np.ndarray:
    """Remove isolated needle spikes and small outlier clusters while preserving step edges."""
    h, w = z.shape
    out = z.copy()
    floor_scale = np.float32(max(1e-4, 0.03 * z_range))
    ceil_scale = np.float32(max(1e-4, 0.12 * z_range))

    # Pass 1: 5x5 median + true local MAD (median of |z - med5|) catches 1-2px needle
    # spikes even in dense noise regions while keeping clean step edges exact.
    if min(h, w) >= 5:
        native = _despike_pass1_native(out, floor_scale, ceil_scale)
        if native is not None:
            out = native
        else:
            med5 = cv2.medianBlur(out, 5)
            residual = np.abs(out - med5)
            local_mad = cv2.medianBlur(residual, 5)
            thresh = np.clip(np.float32(2.5 * 1.4826) * local_mad, floor_scale, ceil_scale)
            spikes = residual > thresh
            if spikes.any():
                out[spikes] = med5[spikes]
            del med5, residual, local_mad, thresh, spikes

    # Pass 2: 2x nearest-downsampled 5x5 median (effective 10x10) catches 3-4px dark-gap /
    # border clusters without blurring clean step edges (INTER_NEAREST keeps steps sharp).
    if min(h, w) >= 12:
        sh, sw = max(5, h // 2), max(5, w // 2)
        small = cv2.resize(out, (sw, sh), interpolation=cv2.INTER_NEAREST)
        med_small = cv2.medianBlur(small, 5)
        med10 = cv2.resize(med_small, (w, h), interpolation=cv2.INTER_NEAREST)
        residual10 = np.abs(out - med10)
        local_mad10 = cv2.medianBlur(residual10, 5)
        thresh10 = np.clip(
            np.float32(3.5 * 1.4826) * local_mad10,
            np.float32(max(1e-4, 0.14 * z_range)),
            np.float32(max(1e-4, 0.20 * z_range)),
        )
        clusters = residual10 > thresh10
        if clusters.any():
            out[clusters] = med10[clusters]
        del small, med_small, med10, residual10, local_mad10, thresh10, clusters

    return out


def _prepare_confidence(confidence: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Validate and normalize an optional 2D confidence map to float32 in [0, 1]."""
    conf = np.asarray(confidence, dtype=np.float32)
    if conf.ndim != 2:
        raise ValueError("Confidence map must be 2D")
    if conf.shape != shape:
        conf = cv2.resize(conf, (shape[1], shape[0]), interpolation=cv2.INTER_AREA)
    conf = np.where(np.isfinite(conf), conf, np.float32(0.0))
    hi = float(conf.max()) if conf.size else 0.0
    if hi > 1.0:
        conf = conf / np.float32(hi)
    return np.clip(conf, np.float32(0.0), np.float32(1.0))


def _frame_focus_energy(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (hybrid Sobel+Laplacian energy, normalized luma) as float32."""
    arr = np.asarray(frame)
    if arr.ndim == 3 and arr.shape[2] >= 3:
        gray = cv2.cvtColor(np.ascontiguousarray(arr[:, :, :3]), cv2.COLOR_BGR2GRAY)
    elif arr.ndim == 2:
        gray = arr
    else:
        raise ValueError("Confidence source must be a 2D/3D image or frame sequence")
    gray_f = gray.astype(np.float32, copy=False)
    if gray.dtype == np.uint8:
        gray_f = gray_f * np.float32(1.0 / 255.0)
    elif gray.dtype == np.uint16:
        gray_f = gray_f * np.float32(1.0 / 65535.0)
    gx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
    energy = cv2.magnitude(gx, gy)
    lap = np.abs(cv2.Laplacian(gray_f, cv2.CV_32F, ksize=1))
    energy += np.float32(0.5) * lap
    return energy, gray_f


def estimate_focus_confidence(
    source: np.ndarray | Sequence[np.ndarray],
    index01: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Estimate per-pixel depth reliability in [0, 1] from an image or focus stack.

    Low-luminance shadow gaps and featureless flat regions receive low confidence
    so surface regularization can smoothly interpolate them from reliable neighbors.
    """
    if isinstance(source, np.ndarray):
        grad, luma_env = _frame_focus_energy(source)
    else:
        if not source:
            raise ValueError("Confidence source sequence must not be empty")
        grad = None
        luma_env = None
        for frame in source:
            mag, gray_f = _frame_focus_energy(frame)
            if grad is None:
                grad = mag
                luma_env = gray_f.copy()
            else:
                np.maximum(grad, mag, out=grad)
                np.maximum(luma_env, gray_f, out=luma_env)

    # Smooth local contrast energy and luminance envelope into [0, 1].
    local_energy = cv2.GaussianBlur(grad, (0, 0), sigmaX=3.0, borderType=cv2.BORDER_REPLICATE)
    local_luma = cv2.GaussianBlur(luma_env, (0, 0), sigmaX=2.0, borderType=cv2.BORDER_REPLICATE)
    scale = float(np.percentile(local_energy, 95)) if local_energy.size else 1.0
    contrast_conf = np.clip(local_energy / np.float32(max(scale, 1e-4)), 0.0, 1.0)
    luma_conf = np.clip((local_luma - np.float32(0.03)) / np.float32(0.12), 0.0, 1.0)
    conf = np.sqrt(contrast_conf * luma_conf).astype(np.float32, copy=False)

    if index01 is not None:
        idx = np.asarray(index01, dtype=np.float32)
        if idx.shape == conf.shape and min(idx.shape) >= 5:
            valid = np.isfinite(idx)
            filled = _fill_invalid_for_filter(idx, valid)
            med = cv2.medianBlur(filled, 5)
            coherence = np.exp(-np.square((filled - med) * np.float32(8.0)))
            conf *= coherence
            conf[~valid] = 0.0
    return np.clip(conf, np.float32(0.0), np.float32(1.0))


def smooth_height_field(
    height: np.ndarray,
    *,
    smoothing: float = 50.0,
    despike: bool = True,
    confidence: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Despike and macro-smooth a 2D height field while preserving NaN masks.

    Parameters
    ----------
    height:
        2D float height field (may contain NaNs for invalid/masked regions).
    smoothing:
        Surface smoothing level in ``[0.0, 100.0]``. ``0`` applies despiking
        only (no extra blur), ``50`` produces smooth rounded organic macro
        topography (~2.1% of grid dimension), and ``100`` produces an
        ultra-smooth macro surface (~6.0% of grid dimension).
    despike:
        When ``True``, removes isolated needle spikes and small outlier
        clusters using local median + MAD rejection while preserving step edges.
    confidence:
        Optional 2D reliability map in ``[0, 1]``; low-confidence regions
        smoothly interpolate from neighboring confident focus surfaces.
    """
    arr = np.asarray(height, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError("Height field must be a 2D array")
    if arr.size == 0:
        return arr.copy()

    smooth_val = float(np.clip(smoothing, 0.0, 100.0))
    valid = np.isfinite(arr)
    if not valid.any():
        return np.full_like(arr, np.nan)
    if not despike and smooth_val <= 0.0 and confidence is None:
        return arr.copy()

    h, w = arr.shape
    valid_vals = arr[valid]
    step = max(1, valid_vals.size // 65536)
    sample = valid_vals[::step]
    z_range = float(np.percentile(sample, 99) - np.percentile(sample, 1))
    if z_range <= 1e-6:
        z_range = float(sample.max() - sample.min())
    if z_range <= 1e-6:
        z_range = 1.0
    del valid_vals, sample

    conf_map = _prepare_confidence(confidence, (h, w)) if confidence is not None else None
    work = _fill_invalid_for_filter(arr, valid)

    # 1. Confidence-weighted diffusion: replace unreliable dark/low-contrast spikes
    #    with smooth interpolation from confident neighbors before despiking.
    if conf_map is not None:
        w_conf = np.where(valid, conf_map * conf_map + np.float32(1e-3), np.float32(0.0))
        sigma_diff = max(4.0, 0.025 * min(h, w))
        diffused = _normalized_gaussian(work, w_conf, sigma_diff)
        blended = None
        if (work.ndim == 2 and work.dtype == np.float32 and diffused.dtype == np.float32
                and conf_map.dtype == np.float32 and work.shape == diffused.shape == conf_map.shape):
            native = _native_kernel("of_surface_confidence_blend")
            if native is not None:
                try:
                    a_c = np.ascontiguousarray(work, dtype=np.float32)
                    b_c = np.ascontiguousarray(diffused, dtype=np.float32)
                    c_c = np.ascontiguousarray(conf_map, dtype=np.float32)
                    dst = np.empty_like(a_c)
                    if native(a_c, b_c, c_c, dst, 0.25, 0) == 0:
                        blended = dst
                except (ValueError, TypeError, RuntimeError):
                    blended = None
        if blended is not None:
            work = blended
        else:
            alpha = np.clip(conf_map / np.float32(0.25), np.float32(0.0), np.float32(1.0))
            work = np.where(np.isfinite(diffused), alpha * work + (np.float32(1.0) - alpha) * diffused, work)

    # 2. Robust outlier despiking (preserves real step edges & valid NaN mask).
    if despike:
        work = _despike_surface(work, z_range)

    # 3. Macro-scale organic surface smoothing via normalized convolution.
    if smooth_val > 0.0:
        t = smooth_val / 100.0
        ref_dim = float(max(h, w))
        sigma = min(0.25 * ref_dim, max(0.5, 0.06 * (t ** 1.5) * ref_dim))
        weights = valid.astype(np.float32)
        if conf_map is not None:
            weights = weights * (np.float32(0.15) + np.float32(0.85) * conf_map)
        work = _normalized_gaussian(work, weights, sigma)

    out = work.astype(np.float32, copy=False)
    out[~valid] = np.nan
    return out
