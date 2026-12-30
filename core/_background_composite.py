"""Native/Python compositing for core.background_fill replacement backgrounds."""
from __future__ import annotations

import numpy as np


def _native_background_composite():
    try:
        from core._native import load_native
        module = load_native()
        return None if module is None else getattr(module, "of_background_composite", None)
    except (ImportError, OSError, RuntimeError, AttributeError, ValueError, TypeError):
        return None


def _composite_background_image_native(original, bgf, alpha, sub, valid_bg, keep_front, shift, cancelled,
                                       check_cancel):
    kernel = _native_background_composite()
    if (kernel is None or original.ndim != 3 or original.shape[2] not in (3, 4)
            or original.dtype not in (np.uint8, np.uint16, np.float32, np.float64)
            or not original.flags.c_contiguous):
        return None
    shape = original.shape
    if (bgf.dtype != np.float32 or bgf.shape != (shape[0], shape[1], 3) or not bgf.flags.c_contiguous
            or alpha.dtype != np.float32 or alpha.shape != shape[:2] or not alpha.flags.c_contiguous
            or sub.dtype != np.bool_ or sub.shape != shape[:2] or not sub.flags.c_contiguous):
        return None
    if shift is not None and (shift.dtype != np.float32 or shift.shape != (shape[0], shape[1], 3)
                              or not shift.flags.c_contiguous):
        return None
    if valid_bg is not None and (valid_bg.dtype != np.bool_ or valid_bg.shape != shape[:2]
                                 or not valid_bg.flags.c_contiguous):
        return None
    if keep_front is not None and (keep_front.dtype != np.float32 or keep_front.shape != shape[:2]
                                   or not keep_front.flags.c_contiguous):
        return None
    image = np.empty_like(original)
    for y0 in range(0, shape[0], 128):
        check_cancel(cancelled)
        try:
            code = kernel(original, bgf, alpha, shift, sub, valid_bg, keep_front, image,
                          y0, min(y0 + 128, shape[0]))
        except (ImportError, OSError, RuntimeError, AttributeError, ValueError, TypeError):
            return None
        if code != 0:
            return None
    return image


def composite_background_image(fused, composite_onto, fz, bgf, alpha, sub, valid_bg, keep_front, shift, cancelled,
                               check_cancel, u16, from16f):
    H, original = fused.shape[0], (fused if composite_onto is None else composite_onto)
    native_image = _composite_background_image_native(
        original, bgf, alpha, sub, valid_bg, keep_front, shift, cancelled, check_cancel)
    if native_image is not None:
        return native_image
    image = np.empty_like(original)
    for y in range(0, H, 128):
        check_cancel(cancelled)
        rows = slice(y, y + 128)
        base, opacity = (fz[rows] if original is fused else u16(original[rows]).astype(np.float32)), alpha[rows][..., None]
        comp = base * (1 - opacity) + bgf[rows] * opacity
        if shift is not None:
            correction = shift[rows] * ((~sub[rows] if valid_bg is None else (~sub[rows]) & valid_bg[rows])[..., None])
            if keep_front is not None:
                correction *= keep_front[rows][..., None]
            comp += correction
        unchanged = np.all(comp == base, axis=2)
        if np.issubdtype(original.dtype, np.floating):
            output = from16f(comp, original[rows])
        else:
            out16 = np.clip(comp, 0, 65535).astype(np.uint16)
            output = out16 if original.dtype == np.uint16 and original.shape[2:] == (3,) else from16f(out16.astype(np.float32), original[rows])
        output[unchanged] = original[rows][unchanged]
        image[rows] = output
    return image


def blend_halo_zone(bg, est, grain, dist, width, lim, result, kernel, composite_rows, smoothstep):
    """Blend background halo zone with smoothstep falloff and clipped grain."""
    if (kernel is not None and result.dtype == np.float32 and result.ndim == 3
            and result.shape[2] == 3 and result.flags.c_contiguous
            and bg.dtype == est.dtype == grain.dtype == np.float32
            and bg.shape == est.shape == grain.shape == result.shape):
        w_map = np.ascontiguousarray(width, np.float32) if width.ndim else None
        w_scalar = 0.0 if width.ndim else float(width)
        code = kernel(
            np.ascontiguousarray(bg),
            np.ascontiguousarray(est),
            np.ascontiguousarray(grain),
            np.ascontiguousarray(dist, np.float32),
            w_map,
            w_scalar,
            np.ascontiguousarray(lim, np.float32),
            result,
            0,
        )
        if code == 0:
            return result
    for rows in composite_rows(dist.shape):
        wr = width[rows] if width.ndim else width
        keep = smoothstep(np.clip((dist[rows] - 0.6 * wr) / (0.4 * wr), 0, 1).astype(np.float32))[..., None]
        result[rows] = bg[rows] * keep + (est[rows] + np.clip(grain[rows], -lim, lim)) * (1 - keep)
    return result
