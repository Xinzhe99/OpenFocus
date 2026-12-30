"""Bounded, tile-only HDR preparation; no I/O or production integration."""
from dataclasses import dataclass
from typing import Callable, Optional, Sequence
import cv2
import numpy as np
from utils import sparse_solvers as sparse
from utils.sparse_solvers import LinearOperator, lsmr

Cancel = Optional[Callable[[], bool]]
_KNOTS = np.linspace(0.0, 1.0, 256)
_LUMA = np.array([0.0722, 0.7152, 0.2126], dtype=np.float64)


def _cancel(should_cancel: Cancel) -> None:
    if should_cancel is not None and should_cancel():
        raise InterruptedError("HDR operation cancelled")


def _times(values: Sequence[float]) -> tuple:
    result = tuple(float(value) for value in values)
    if any(not np.isfinite(value) or value <= 0 for value in result):
        raise ValueError("exposure_times must contain positive finite seconds")
    return result


def _logsumexp(a, axis=None, keepdims=False):
    """Numerically stable log-sum-exp over ``axis``; no SciPy dependency.

    Shifts each slice by its maximum before exponentiating, so large positive
    values never overflow and large negative values underflow to zero. Integer
    input is promoted to float64. All-``-inf`` slices return ``-inf`` (never
    NaN), ``+inf``/NaN inputs propagate, and empty reductions collapse to
    ``-inf`` -- all without floating-point warnings. Results match
    ``scipy.special.logsumexp`` for real inputs.
    """
    a = np.asarray(a)
    if a.dtype.kind in "iub":
        a = a.astype(np.float64)
    if axis is None:
        axes = tuple(range(a.ndim))
    elif isinstance(axis, (int, np.integer)):
        axes = (int(axis),)
    else:
        axes = tuple(axis)
    if a.size == 0:
        shape = list(a.shape)
        for ax in axes:
            shape[ax] = 1
        out = np.full(tuple(shape), -np.inf, dtype=a.dtype)
        out = out if keepdims else np.squeeze(out, axis=axes)
        return out[()] if out.ndim == 0 else out
    with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
        a_max = np.max(a, axis=axes, keepdims=True)
        at_max = a == a_max
        rest = np.where(at_max, -np.inf, a) - a_max
        total = np.sum(np.exp(rest), axis=axes, keepdims=True)
        peaks = np.sum(at_max, axis=axes, keepdims=True, dtype=a.dtype)
        total = np.where(total == 0, total, total / peaks)
        result = np.log1p(total) + np.log(peaks) + a_max
        # A slice of only -inf leaves NaN behind after the shift; its limit is -inf.
        result = np.where(a_max == -np.inf, -np.inf, result)
    result = result if keepdims else np.squeeze(result, axis=axes)
    return result[()] if result.ndim == 0 else result


@dataclass(frozen=True, slots=True)
class HDRSpec:
    """Mode parameters; fusion controls affect fusion, tone controls affect Debevec."""

    mode: str = "off"
    exposure_times: tuple = ()
    contrast_weight: float = 1.0
    saturation_weight: float = 1.0
    exposure_weight: float = 1.0
    exposure_sigma: float = 0.2
    exposure_target: float = 0.5
    levels: int = 5
    tone_key: float = 0.18
    tone_white: float = 4.0

    def __post_init__(self) -> None:
        if self.mode not in ("off", "exposure_fusion", "debevec"):
            raise ValueError("unsupported HDR mode")
        object.__setattr__(self, "exposure_times", _times(self.exposure_times))
        for name in ("contrast_weight", "saturation_weight", "exposure_weight"):
            val = float(getattr(self, name))
            if not np.isfinite(val) or val < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
            object.__setattr__(self, name, val)
        for name in ("exposure_sigma", "tone_key", "tone_white"):
            val = float(getattr(self, name))
            if not np.isfinite(val) or val <= 0:
                raise ValueError(f"{name} must be positive and finite")
            object.__setattr__(self, name, val)
        target = float(self.exposure_target)
        if not np.isfinite(target) or not 0 <= target <= 1:
            raise ValueError("exposure_target must be in [0, 1]")
        object.__setattr__(self, "exposure_target", target)
        if isinstance(self.levels, (bool, np.bool_)) or not isinstance(self.levels, (int, np.integer)) or self.levels < 1:
            raise ValueError("levels must be a positive integer")
        object.__setattr__(self, "levels", int(self.levels))


@dataclass(frozen=True, slots=True, eq=False)
class ResponseModel:
    """256 log-exposure knots per BGR channel, at z=k/255, stored on immutable bytes."""

    log_response: np.ndarray

    def __post_init__(self) -> None:
        values = np.asarray(self.log_response, dtype=np.float64)
        if values.shape != (256, 3) or not np.isfinite(values).all():
            raise ValueError("log_response must be finite with shape (256, 3)")
        object.__setattr__(self, "log_response",
                           np.frombuffer(values.tobytes(order="C"), dtype=np.float64).reshape(256, 3))


def _fit_channel(values: np.ndarray, times: np.ndarray, smoothness: float, should_cancel: Cancel) -> np.ndarray:
    weights = 1.0 - np.abs(2.0 * values - 1.0)
    informative = weights > 0
    keep = informative.any(axis=0)
    values, weights, informative = values[:, keep], weights[:, keep], informative[:, keep]
    if not values.shape[1]:
        raise ValueError("response calibration has no unclipped observations")
    low = np.min(np.where(informative, values, np.inf), axis=0)
    high = np.max(np.where(informative, values, -np.inf), axis=0)
    if not np.any(high - low > 1e-6):
        raise ValueError("response calibration is rank deficient: no matched exposure variation")
    rows, cols, data, rhs, row = [], [], [], [], 0
    for exposure in range(values.shape[0]):
        _cancel(should_cancel)
        log_t = np.log(times[exposure])
        for pixel in range(values.shape[1]):
            if (w := weights[exposure, pixel]) <= 0:
                continue
            pos = values[exposure, pixel] * 255.0
            knot = min(int(pos), 254)
            frac = pos - knot
            rows.extend((row, row, row))
            cols.extend((knot, knot + 1, 256 + pixel))
            data.extend((w * (1.0 - frac), w * frac, -w))
            rhs.append(w * log_t)
            row += 1
    for knot in range(1, 255):
        if knot % 32 == 0:
            _cancel(should_cancel)
        w = smoothness * (1.0 - abs(2.0 * knot / 255.0 - 1.0))
        rows.extend((row, row, row))
        cols.extend((knot - 1, knot, knot + 1))
        data.extend((w, -2.0 * w, w))
        rhs.append(0.0)
        row += 1
    rows.append(row)
    cols.append(128)
    data.append(1.0)
    rhs.append(0.0)
    matrix = sparse.coo_matrix((data, (rows, cols)), shape=(row + 1, 256 + values.shape[1])).tocsr()
    op = LinearOperator(matrix.shape, matvec=lambda v: (_cancel(should_cancel), matrix @ v)[1],
                        rmatvec=lambda v: (_cancel(should_cancel), matrix.T @ v)[1], dtype=np.float64)
    result = lsmr(op, np.asarray(rhs), atol=1e-10, btol=1e-10, conlim=1e12, maxiter=32 * matrix.shape[1])
    if result[1] not in (0, 1, 2, 4, 5) or not np.isfinite(result[0]).all():
        raise ValueError("response calibration sparse least squares did not converge")
    return result[0][:256] - result[0][128]


def fit_response(samples, exposure_times, *, smoothness: float = 20.0,
                 should_cancel: Cancel = None) -> ResponseModel:
    """Fit Debevec's weighted sparse log-response equations independently in BGR."""
    _cancel(should_cancel)
    values = np.asarray(samples)
    if values.ndim != 3 or values.shape[2] != 3 or values.shape[0] < 2 or values.shape[1] < 1:
        raise ValueError("samples must have shape (N>=2, M>=1, 3)")
    if values.dtype.kind not in "fiu":
        raise ValueError("samples must be numeric normalized encoded values")
    times = np.asarray(_times(exposure_times), dtype=np.float64)
    if len(times) != values.shape[0] or np.unique(times).size < 2:
        raise ValueError("calibration needs one time per exposure and distinct exposure times")
    smoothness = float(smoothness)
    if not np.isfinite(smoothness) or smoothness <= 0:
        raise ValueError("smoothness must be positive and finite")
    for exposure in range(values.shape[0]):
        for start in range(0, values.shape[1], 256):
            _cancel(should_cancel)
            chunk = values[exposure, start:start + 256]
            if not np.isfinite(chunk).all() or np.any(chunk < 0) or np.any(chunk > 1):
                raise ValueError("samples must be finite normalized encoded values in [0, 1]")
    indices = np.linspace(0, values.shape[1] - 1, min(256, values.shape[1]), dtype=np.int64)
    selected = np.array(values[:, indices, :], dtype=np.float64, copy=True)
    response = np.empty((256, 3), dtype=np.float64)
    for channel in range(3):
        _cancel(should_cancel)
        response[:, channel] = _fit_channel(selected[..., channel], times, smoothness, should_cancel)
    _cancel(should_cancel)
    return ResponseModel(response)


def _inputs(images, alpha, should_cancel: Cancel):
    source = tuple(images)
    if not source:
        raise ValueError("at least one image tile is required")
    masks = (None,) * len(source) if alpha is None else tuple(alpha)
    if len(masks) != len(source):
        raise ValueError("alpha must contain one opacity tile per image")
    normalized, opacities, shape = [], [], None
    for image, opacity in zip(source, masks):
        _cancel(should_cancel)
        val = np.asarray(image)
        if val.ndim != 3 or val.shape[2] != 3 or min(val.shape[:2]) < 1:
            raise ValueError("image tiles must have nonempty shape (H, W, 3)")
        if shape is None:
            shape = val.shape
        elif val.shape != shape:
            raise ValueError("image tiles must have the same shape")
        if val.dtype in (np.uint8, np.uint16):
            val = val.astype(np.float32) / np.float32(255.0 if val.dtype == np.uint8 else 65535.0)
        elif val.dtype.kind == "f":
            if not np.isfinite(val).all() or np.any(val < 0) or np.any(val > 1):
                raise ValueError("float images must be finite normalized values in [0, 1]")
            val = np.array(val, dtype=np.float32, copy=True)
        else:
            raise ValueError("image dtype must be uint8, uint16, or normalized float")
        if opacity is None:
            cov = np.ones(val.shape[:2], dtype=np.float32)
        else:
            cov = np.asarray(opacity)
            if cov.shape != val.shape[:2] or cov.dtype.kind not in "fiub":
                raise ValueError("opacity must be numeric with shape (H, W)")
            if not np.isfinite(cov).all() or np.any(cov < 0) or np.any(cov > 1):
                raise ValueError("opacity must be finite in [0, 1]")
            cov = np.array(cov, dtype=np.float32, copy=True)
        val[cov <= 0] = 0.0
        normalized.append(val)
        opacities.append(cov)
    return normalized, opacities


def _down(value):
    return cv2.pyrDown(value, borderType=cv2.BORDER_REFLECT_101)


def _up(value, shape):
    return cv2.pyrUp(value, dstsize=(shape[1], shape[0]), borderType=cv2.BORDER_DEFAULT)


def _hdr_exposure_weight_native():
    try:
        from . import _native as native
    except ImportError:
        try:
            from core import _native as native
        except ImportError:
            return None
    mod = native.load_native()
    return None if mod is None else getattr(mod, "of_mosaic_hdr_exposure_weight", None)


def _hdr_exposure_weight_numpy(image, cov, spec: HDRSpec):
    shape = image.shape[:2]
    cross = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=np.float32)
    gray = image @ _LUMA.astype(np.float32)
    n_sum = cv2.filter2D(gray * cov, -1, cross, borderType=cv2.BORDER_REFLECT_101)
    n_cov = cv2.filter2D(cov, -1, cross, borderType=cv2.BORDER_REFLECT_101)
    contrast = np.abs(np.divide(n_sum, n_cov, out=gray.copy(), where=n_cov > 0) - gray)
    saturation, log_q = np.std(image, axis=2, dtype=np.float64), np.zeros(shape, dtype=np.float64)
    with np.errstate(over="ignore", divide="ignore"):
        if spec.contrast_weight:
            log_q += spec.contrast_weight * np.log(np.maximum(contrast, 1e-30))
        if spec.saturation_weight:
            log_q += spec.saturation_weight * np.log(np.maximum(saturation, 1e-30))
        if spec.exposure_weight:
            dist = (image.astype(np.float64) - spec.exposure_target) / spec.exposure_sigma
            log_q -= spec.exposure_weight * np.sum(dist * dist, axis=2) / 2.0
    return np.exp(np.logaddexp(log_q, np.log(1e-12))) * cov


def _fusion(images, alpha, spec: HDRSpec, should_cancel: Cancel):
    shape = images[0].shape[:2]
    shapes = [shape]
    while len(shapes) < spec.levels and shapes[-1] != (1, 1):
        shapes.append(tuple((size + 1) // 2 for size in shapes[-1]))
    sums = [np.zeros((*size, 3), dtype=np.float32) for size in shapes]
    totals = [np.zeros(size, dtype=np.float32) for size in shapes]
    base_weights, base_total = [], np.zeros(shape, dtype=np.float64)
    native_weight = _hdr_exposure_weight_native()
    for image, cov in zip(images, alpha):
        _cancel(should_cancel)
        if native_weight is not None:
            image_bgr = np.ascontiguousarray(image, dtype=np.float32)
            cov32 = np.ascontiguousarray(cov, dtype=np.float32)
            w = np.empty(shape, dtype=np.float64)
            rc = native_weight(image_bgr, cov32, w, base_total,
                               spec.contrast_weight, spec.saturation_weight,
                               spec.exposure_weight, spec.exposure_sigma,
                               spec.exposure_target)
            if rc != 0:
                w = _hdr_exposure_weight_numpy(image, cov, spec)
                base_total += w
        else:
            w = _hdr_exposure_weight_numpy(image, cov, spec)
            base_total += w
        base_weights.append(w)
    for image, cov, raw_w in zip(images, alpha, base_weights):
        _cancel(should_cancel)
        colors, masks = [image], [cov]
        w_levels = [np.divide(raw_w, base_total, out=np.zeros(shape, dtype=np.float32), where=base_total > 0)]
        for _ in range(1, len(shapes)):
            _cancel(should_cancel)
            mask, pre = _down(masks[-1]), _down(colors[-1] * masks[-1][..., None])
            colors.append(np.divide(pre, mask[..., None], out=np.zeros_like(pre), where=mask[..., None] > 0))
            masks.append(mask)
            w_levels.append(_down(w_levels[-1]))
        for lvl in range(len(shapes)):
            _cancel(should_cancel)
            lap = colors[lvl] if lvl + 1 >= len(shapes) else colors[lvl] - _up(colors[lvl + 1], shapes[lvl])
            sums[lvl] += lap * w_levels[lvl][..., None]
            totals[lvl] += w_levels[lvl]
    blended = []
    for lvl in range(len(shapes)):
        _cancel(should_cancel)
        blended.append(np.divide(sums[lvl], totals[lvl][..., None],
                                 out=np.zeros_like(sums[lvl]), where=totals[lvl][..., None] > 0))
    result = blended[-1]
    for lvl in range(len(shapes) - 2, -1, -1):
        _cancel(should_cancel)
        result = _up(result, shapes[lvl]) + blended[lvl]
    return np.clip(result, 0.0, 1.0)


def _debevec(images, alpha, spec: HDRSpec, response: ResponseModel, should_cancel: Cancel):
    shape = images[0].shape
    weighted, weights = np.zeros(shape, dtype=np.float64), np.zeros(shape, dtype=np.float64)
    endpoint_sum, endpoint_weight = np.zeros(shape, dtype=np.float64), np.zeros(shape[:2], dtype=np.float64)
    for image, cov, t in zip(images, alpha, spec.exposure_times):
        _cancel(should_cancel)
        w = (1.0 - np.abs(2.0 * image.astype(np.float64) - 1.0)) * cov[..., None]
        log_exp, log_t = np.empty(shape, dtype=np.float64), np.log(t)
        for ch in range(3):
            _cancel(should_cancel)
            log_exp[..., ch] = np.interp(image[..., ch], _KNOTS, response.log_response[:, ch]) - log_t
        weighted += w * log_exp
        weights += w
        endpoint_sum += cov[..., None] * log_exp
        endpoint_weight += cov
    log_rad = np.divide(endpoint_sum, endpoint_weight[..., None],
                        out=np.zeros_like(endpoint_sum), where=endpoint_weight[..., None] > 0)
    np.divide(weighted, weights, out=log_rad, where=weights > 0)
    _cancel(should_cancel)
    log_key = np.log(spec.tone_key)
    scaled_lum = _logsumexp(log_rad + np.log(_LUMA), axis=2) + log_key
    log_scale = (log_key + np.logaddexp(0.0, scaled_lum - 2.0 * np.log(spec.tone_white))
                 - np.logaddexp(0.0, scaled_lum))
    linear = np.exp(np.minimum(log_rad + log_scale[..., None], 0.0))
    return np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * np.power(linear, 1.0 / 2.4) - 0.055).astype(np.float32)


def merge_hdr_tile(images, spec: HDRSpec, *, alpha=None, response=None, should_cancel: Cancel = None):
    """Return (straight normalized encoded BGR float32, union opacity float32)."""
    _cancel(should_cancel)
    if not isinstance(spec, HDRSpec):
        raise TypeError("spec must be HDRSpec")
    images, coverage = _inputs(images, alpha, should_cancel)
    if spec.exposure_times and len(spec.exposure_times) != len(images):
        raise ValueError("exposure_times must match the image count")
    if spec.mode == "debevec":
        if not spec.exposure_times or response is None:
            raise ValueError("Debevec requires exposure_times and a ResponseModel")
        if not isinstance(response, ResponseModel):
            raise TypeError("response must be ResponseModel")
    opacity = np.zeros(images[0].shape[:2], dtype=np.float32)
    for mask in coverage:
        _cancel(should_cancel)
        opacity += (1.0 - opacity) * mask
    if spec.mode == "off":
        total, result = np.zeros_like(opacity), np.zeros_like(images[0])
        for image, mask in zip(images, coverage):
            _cancel(should_cancel)
            result += image * mask[..., None]
            total += mask
        np.divide(result, total[..., None], out=result, where=total[..., None] > 0)
    elif spec.mode == "exposure_fusion":
        result = _fusion(images, coverage, spec, should_cancel)
    else:
        result = _debevec(images, coverage, spec, response, should_cancel)
    _cancel(should_cancel)
    result[opacity <= 0] = 0.0
    return np.asarray(result, dtype=np.float32), opacity
