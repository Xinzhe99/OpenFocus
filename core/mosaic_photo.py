"""Bounded photometric fitting and tile ICC conversion, independent of Qt."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
import math
from typing import Callable, Iterable, Sequence
import numpy as np
from utils import sparse_solvers as sparse
from utils.sparse_solvers import lsqr
from utils import image_utils

Cancel = Callable[[], bool] | None

def _cancel(should_cancel: Cancel) -> None:
    if should_cancel is not None and should_cancel():
        raise InterruptedError("Photometric operation cancelled")

def _immutable(array: np.ndarray, dtype=np.float64) -> np.ndarray:
    result = np.ascontiguousarray(array, dtype=dtype)
    return np.frombuffer(result.tobytes(), dtype=result.dtype).reshape(result.shape)

def _integer(value, name: str, minimum: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return int(value)

@dataclass(frozen=True)
class PhotometricSpec:
    """Photometric model parameters; gains (including manual) are clipped to [0.5, 2]."""
    mode: str = "off"
    reference_index: int = 0
    linear: bool = False
    regularization: float = 1e-4
    huber_delta: float = 0.08
    robust_iterations: int = 2
    max_samples_per_observation: int = 2048
    max_total_samples: int = 65536
    min_signal: float = 1e-4
    solver_tolerance: float = 1e-8
    solver_iterations: int = 1000
    vignette_coefficients: tuple[tuple[float, float, float], ...] = ()

    def __post_init__(self):
        if self.mode not in {"off", "exposure", "color", "gain_field"}:
            raise ValueError("Unknown photometric mode")
        object.__setattr__(self, "reference_index", _integer(self.reference_index, "reference_index", 0))
        if not isinstance(self.linear, (bool, np.bool_)):
            raise ValueError("linear must be boolean")
        for name, minimum in (("robust_iterations", 0), ("max_samples_per_observation", 1),
                              ("max_total_samples", 1), ("solver_iterations", 1)):
            object.__setattr__(self, name, _integer(getattr(self, name), name, minimum))
        for name in ("regularization", "huber_delta", "min_signal", "solver_tolerance"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0 or (name != "regularization" and value == 0):
                raise ValueError(f"Invalid {name}")
            object.__setattr__(self, name, value)
        if self.min_signal >= 1 or self.solver_tolerance >= 1:
            raise ValueError("min_signal and solver_tolerance must be below one")
        coefficients = tuple(tuple(float(k) for k in row) for row in self.vignette_coefficients)
        for row in coefficients:
            if len(row) != 3 or not all(math.isfinite(k) for k in row):
                raise ValueError("Vignetting requires finite (k1,k2,k3) triples")
            k1, k2, k3 = row
            critical = [0.0, 2.0]
            derivative = np.trim_zeros(np.array([3 * k3, 2 * k2, k1]), "f")
            if len(derivative) > 1:
                critical.extend(float(r.real) for r in np.roots(derivative) if abs(r.imag) < 1e-12 and 0 < r.real < 2)
            if any(1 + t * (k1 + t * (k2 + t * k3)) <= 0 for t in critical):
                raise ValueError("Vignetting attenuation must remain positive on the source")
        object.__setattr__(self, "vignette_coefficients", coefficients)

@dataclass(frozen=True, eq=False)
class PhotoObservation:
    """Owned immutable matched samples. Weights are optional nonnegative N-vectors."""
    frame_a: int
    frame_b: int
    uv_a: np.ndarray
    uv_b: np.ndarray
    colors_a: np.ndarray
    colors_b: np.ndarray
    weights: np.ndarray | None = None

    def __post_init__(self):
        object.__setattr__(self, "frame_a", _integer(self.frame_a, "frame_a", 0))
        object.__setattr__(self, "frame_b", _integer(self.frame_b, "frame_b", 0))
        if self.frame_a == self.frame_b:
            raise ValueError("An overlap must join distinct frames")
        n = None
        for name, channels, low in (("uv_a", 2, -1), ("uv_b", 2, -1), ("colors_a", 3, 0), ("colors_b", 3, 0)):
            array = np.asarray(getattr(self, name))
            if array.ndim != 2 or array.shape[1] != channels:
                raise ValueError(f"{name} must be Nx{channels}")
            n = len(array) if n is None else n
            if len(array) != n or not np.all(np.isfinite(array)) or np.any(array < low) or np.any(array > 1):
                raise ValueError(f"Invalid {name} sample values or count")
            object.__setattr__(self, name, _immutable(array))
        if self.weights is not None:
            weights = np.asarray(self.weights)
            if weights.shape != (n,) or not np.all(np.isfinite(weights)) or np.any(weights < 0):
                raise ValueError("weights must be a finite nonnegative N-vector")
            object.__setattr__(self, "weights", _immutable(weights))

def _native_mosaic_kernel(name: str):
    try:
        from . import _native
    except (ImportError, OSError, RuntimeError, AttributeError):
        try:
            from core import _native
        except (ImportError, OSError, RuntimeError, AttributeError):
            return None
    try:
        module = _native.load_native()
    except (ImportError, OSError, RuntimeError, AttributeError):
        return None
    if module is None:
        return None
    return getattr(module, name, None)

def _transfer(values, inverse: bool, preserve_alpha: bool) -> np.ndarray:
    source = np.asarray(values)
    if not np.issubdtype(source.dtype, np.number) or np.iscomplexobj(source):
        raise ValueError("Transfer input must be real numeric values")
    result = np.array(source, dtype=np.float64 if source.dtype == np.float64 else np.float32, copy=True)
    preserve_bgra = bool(preserve_alpha and result.ndim and result.shape[-1] == 4)
    color = result[..., :3] if preserve_bgra else result
    if not np.all(np.isfinite(color)):
        raise ValueError("Transfer colors must be finite")
    kernel = _native_mosaic_kernel("of_mosaic_srgb_transfer")
    if kernel is not None:
        channels = 4 if preserve_bgra else 1
        contiguous = result if result.flags.c_contiguous else np.ascontiguousarray(result)
        flat = contiguous.reshape(-1, channels)
        kernel(flat, flat, channels, preserve_bgra, bool(inverse))
        if contiguous is not result:
            result[...] = contiguous
        return result
    if inverse:
        mask = color <= 0.0031308
        color[mask] *= 12.92
        color[~mask] = 1.055 * np.power(color[~mask], 1 / 2.4) - 0.055
    else:
        mask = color <= 0.04045
        color[mask] /= 12.92
        color[~mask] = np.power((color[~mask] + 0.055) / 1.055, 2.4)
    return result

def srgb_to_linear(values, *, preserve_alpha: bool = True) -> np.ndarray:
    """Decode normalized sRGB; last-channel alpha in BGRA is unchanged."""
    return _transfer(values, False, preserve_alpha)

def linear_to_srgb(values, *, preserve_alpha: bool = True) -> np.ndarray:
    """Encode after linear blending; preserve BGRA alpha and do not quantize."""
    return _transfer(values, True, preserve_alpha)

@lru_cache(maxsize=2)
def srgb_eotf_lut(dtype) -> np.ndarray:
    """Immutable float32 decoding table for uint8 or uint16 pixel values."""
    dtype = np.dtype(dtype)
    if dtype not in (np.dtype("uint8"), np.dtype("uint16")):
        raise ValueError("sRGB LUT supports uint8 and uint16")
    maximum = np.iinfo(dtype).max
    return _immutable(srgb_to_linear(np.arange(maximum + 1, dtype=np.float64) / maximum,
                                     preserve_alpha=False), np.float32)

def _basis(uv: np.ndarray) -> np.ndarray:
    u, v = uv[:, 0], uv[:, 1]
    return np.column_stack((np.ones(len(uv)), u, v, u * u, u * v, v * v))

def _manual_gain(spec: PhotometricSpec, index: int, x, y):
    if not spec.vignette_coefficients:
        return 1.0
    k1, k2, k3 = spec.vignette_coefficients[index]
    r2 = x * x + y * y
    return 1.0 / (1.0 + r2 * (k1 + r2 * (k2 + r2 * k3)))

@dataclass(frozen=True, eq=False)
class PhotometricModel:
    spec: PhotometricSpec
    coefficients: np.ndarray
    anchors: tuple[int, ...]

    def __post_init__(self):
        if not isinstance(self.spec, PhotometricSpec):
            raise TypeError("spec must be PhotometricSpec")
        coefficients = np.asarray(self.coefficients)
        if coefficients.ndim != 3 or coefficients.shape[1:] != (3, 6) or not len(coefficients):
            raise ValueError("coefficients must be frame_count x 3 x 6")
        if not np.all(np.isfinite(coefficients)):
            raise ValueError("Nonfinite photometric model")
        _validate_spec_frames(self.spec, len(coefficients))
        anchors = tuple(_integer(i, "anchor", 0) for i in self.anchors)
        for cond, msg in (
            (not anchors or len(set(anchors)) != len(anchors) or any(i >= len(coefficients) for i in anchors),
             "Invalid model anchors"),
            (np.any(coefficients[list(anchors)] != 0), "Anchor coefficients must be exactly zero"),
            (self.spec.mode == "off" and np.any(coefficients != 0), "Off model cannot have fitted gains"),
            (self.spec.mode in {"exposure", "color"} and np.any(coefficients[:, :, 1:] != 0),
             "Constant gain mode cannot have field coefficients"),
            (self.spec.mode == "exposure" and not np.all(coefficients == coefficients[:, :1, :]),
             "Exposure gains must be channel independent"),
        ):
            if cond:
                raise ValueError(msg)
        object.__setattr__(self, "coefficients", _immutable(coefficients))
        object.__setattr__(self, "anchors", anchors)

    @property
    def frame_count(self) -> int:
        return len(self.coefficients)

def _validate_spec_frames(spec: PhotometricSpec, count: int):
    if spec.reference_index >= count:
        raise ValueError("reference_index is outside frame_count")
    if spec.vignette_coefficients and len(spec.vignette_coefficients) != count:
        raise ValueError("Provide one vignetting triple per frame")

def solve_photometric(observations: Iterable[PhotoObservation], frame_count: int,
                      spec: PhotometricSpec, should_cancel: Cancel = None) -> PhotometricModel:
    """Fit bounded log equations using sparse LSQR and Huber IRLS."""
    _cancel(should_cancel)
    count = _integer(frame_count, "frame_count", 1)
    if not isinstance(spec, PhotometricSpec):
        raise TypeError("spec must be PhotometricSpec")
    _validate_spec_frames(spec, count)
    coefficients = np.zeros((count, 3, 6), dtype=np.float64)
    if spec.mode == "off":
        return PhotometricModel(spec, coefficients, tuple(range(count)))
    parent = list(range(count))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    retained, used = [], 0
    for observation in observations:
        _cancel(should_cancel)
        if not isinstance(observation, PhotoObservation):
            raise TypeError("Expected PhotoObservation")
        a, b = observation.frame_a, observation.frame_b
        if max(a, b) >= count:
            raise ValueError("Observation frame index is outside frame_count")
        if (remaining := spec.max_total_samples - used) <= 0:
            break
        n = min(len(observation.colors_a), spec.max_samples_per_observation, remaining)
        if not n:
            continue
        indices = np.linspace(0, len(observation.colors_a) - 1, n, dtype=np.int64)
        ca, cb = observation.colors_a[indices], observation.colors_b[indices]
        ua, ub = observation.uv_a[indices], observation.uv_b[indices]
        if spec.linear:
            ca, cb = srgb_to_linear(ca), srgb_to_linear(cb)
        weight = np.ones(n) if observation.weights is None else observation.weights[indices]
        valid = (weight > 0) & np.all(ca > spec.min_signal, axis=1) & np.all(cb > spec.min_signal, axis=1)
        if not np.any(valid):
            continue
        ca, cb, ua, ub, weight = ca[valid], cb[valid], ua[valid], ub[valid], weight[valid]
        ca = ca * np.asarray(_manual_gain(spec, a, ua[:, 0], ua[:, 1]))[..., None]
        cb = cb * np.asarray(_manual_gain(spec, b, ub[:, 0], ub[:, 1]))[..., None]
        if spec.mode == "exposure":
            lum = np.array([0.0722, 0.7152, 0.2126])
            target = (np.log(cb @ lum) - np.log(ca @ lum))[:, None]
        else:
            target = np.log(cb) - np.log(ca)
        retained.append((a, b, _basis(ua), _basis(ub), target, weight))
        used += len(weight)
        parent[root(b)] = root(a)
    groups = {}
    for i in range(count):
        groups.setdefault(root(i), []).append(i)
    anchors = tuple(sorted(spec.reference_index if spec.reference_index in g else min(g) for g in groups.values()))
    if not retained:
        return PhotometricModel(spec, coefficients, anchors)
    terms, channels = (6 if spec.mode == "gain_field" else 1), (1 if spec.mode == "exposure" else 3)
    free = {i: k for k, i in enumerate(i for i in range(count) if i not in anchors)}
    rows, columns, data, targets, weights, offset = [], [], [], [], [], 0
    for a, b, ba, bb, target, weight in retained:
        _cancel(should_cancel)
        n = len(weight)
        sample_rows = np.arange(offset, offset + n)
        for index, basis, sign in ((a, ba, 1.0), (b, bb, -1.0)):
            if index in free:
                rows.append(np.repeat(sample_rows, terms))
                columns.append(np.tile(np.arange(free[index] * terms, (free[index] + 1) * terms), n))
                data.append((sign * basis[:, :terms]).ravel())
        targets.append(target)
        weights.append(weight)
        offset += n
    matrix = sparse.coo_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(columns))),
                               shape=(offset, len(free) * terms)).tocsr()
    target, base_weights = np.concatenate(targets), np.concatenate(weights)
    regularizer = (sparse.diags(np.sqrt(spec.regularization)
                                * np.tile(np.array([0, 1, 1, 1, 1, 1], dtype=np.float64), len(free)), format="csr")
                   if terms > 1 and spec.regularization else None)
    for channel in range(channels):
        robust, solution = np.ones(offset), np.zeros(matrix.shape[1])
        for iteration in range(spec.robust_iterations + 1):
            _cancel(should_cancel)
            row_scale = np.sqrt(base_weights * robust)
            system, rhs = matrix.multiply(row_scale[:, None]).tocsr(), target[:, channel] * row_scale
            if regularizer is not None:
                system = sparse.vstack((system, regularizer), format="csr")
                rhs = np.concatenate((rhs, np.zeros(matrix.shape[1])))
            solution, remaining = np.zeros(matrix.shape[1]), spec.solver_iterations
            while remaining:
                _cancel(should_cancel)
                chunk = min(32, remaining)
                result = lsqr(system, rhs - system @ solution, atol=spec.solver_tolerance,
                              btol=spec.solver_tolerance, iter_lim=chunk)
                solution += result[0]
                remaining -= chunk
                if result[1] in (0, 1, 2, 4, 5):
                    break
                if result[1] in (3, 6):
                    raise RuntimeError("Photometric solve is too ill-conditioned")
            else:
                raise RuntimeError("Photometric solve did not converge within solver_iterations")
            if iteration < spec.robust_iterations:
                residual = np.abs(matrix @ solution - target[:, channel])
                robust = np.minimum(1.0, spec.huber_delta / np.maximum(residual, np.finfo(float).tiny))
        if not np.all(np.isfinite(solution)):
            raise RuntimeError("Photometric solve produced nonfinite coefficients")
        for index, column in free.items():
            sl = slice(column * terms, (column + 1) * terms)
            coefficients[index, slice(None) if channels == 1 else channel, :terms] = solution[sl]
    _cancel(should_cancel)
    return PhotometricModel(spec, coefficients, anchors)

def apply_photometric_tile(colors, index: int, uv_x, uv_y, model: PhotometricModel) -> np.ndarray:
    """Return corrected tile; input is normalized floating BGR or BGRA."""
    index = _integer(index, "index", 0)
    if index >= model.frame_count:
        raise ValueError("Frame index outside model")
    source = np.asarray(colors)
    if source.ndim < 2 or source.shape[-1] not in (3, 4) or not np.issubdtype(source.dtype, np.floating):
        raise ValueError("Expected normalized floating BGR/BGRA tile")
    if not np.all(np.isfinite(source)) or np.any(source < 0) or np.any(source > 1):
        raise ValueError("Tile values must be finite and normalized")
    x = np.broadcast_to(np.asarray(uv_x, dtype=np.float64), source.shape[:-1])
    y = np.broadcast_to(np.asarray(uv_y, dtype=np.float64), source.shape[:-1])
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)) or np.any(np.abs(x) > 1) or np.any(np.abs(y) > 1):
        raise ValueError("Source coordinates must lie in [-1,1]")
    kernel = _native_mosaic_kernel("of_mosaic_apply_photometric_tile")
    if kernel is not None and (source.dtype == np.float32 or source.dtype == np.float64):
        channels = int(source.shape[-1])
        out_dtype = np.float64 if source.dtype == np.float64 else np.float32
        result = np.array(source, dtype=out_dtype, copy=True)
        if not result.flags.c_contiguous:
            result = np.ascontiguousarray(result)
        flat = result.reshape(-1, channels)
        x_flat = np.ascontiguousarray(x, dtype=np.float64).reshape(-1)
        y_flat = np.ascontiguousarray(y, dtype=np.float64).reshape(-1)
        coeffs = np.ascontiguousarray(model.coefficients[index], dtype=np.float64)
        has_vignette = bool(model.spec.vignette_coefficients)
        if has_vignette:
            k1, k2, k3 = model.spec.vignette_coefficients[index]
        else:
            k1 = k2 = k3 = 0.0
        kernel(flat, flat, x_flat, y_flat, coeffs, k1, k2, k3, has_vignette, bool(model.spec.linear))
        return result
    result = srgb_to_linear(source) if model.spec.linear else np.array(source, copy=True)
    log_gain = np.zeros(source.shape[:-1] + (3,), dtype=np.float64)
    c = model.coefficients[index]
    for k, basis in enumerate((1.0, x, y, x * x, x * y, y * y)):
        log_gain += np.asarray(basis)[..., None] * c[:, k]
    log_gain += np.log(np.asarray(_manual_gain(model.spec, index, x, y)))[..., None]
    result[..., :3] *= np.exp(np.clip(log_gain, math.log(0.5), math.log(2.0)))
    return result

class UnsupportedICCConversionError(ValueError):
    """Requested profile conversion cannot preserve the supplied tile layout."""

@dataclass(frozen=True)
class ICCPolicy:
    """Resolved output tag and per-source conversion decision."""
    source_profiles: tuple[bytes, ...]
    output_profile: bytes
    convert_frames: tuple[bool, ...]

    def __post_init__(self):
        profiles, conversions = tuple(bytes(p) for p in self.source_profiles), tuple(bool(v) for v in self.convert_frames)
        if not profiles or len(profiles) != len(conversions):
            raise ValueError("ICC policy requires matching source and conversion counts")
        output = bytes(self.output_profile)
        if any(conversions) and not output:
            raise ValueError("ICC conversion requires an output profile")
        object.__setattr__(self, "source_profiles", profiles)
        object.__setattr__(self, "output_profile", output)
        object.__setattr__(self, "convert_frames", conversions)

def resolve_icc_policy(profiles: Sequence[bytes | None], policy: str = "auto") -> ICCPolicy:
    """Resolve output ICC profile and per-frame conversion flags."""
    source = tuple(bytes(p) if p is not None else b"" for p in profiles)
    if not source:
        raise ValueError("At least one source profile is required")
    if policy not in {"auto", "srgb", "keep_first", "drop"}:
        raise ValueError("Unknown ICC policy")
    if policy == "drop":
        return ICCPolicy(source, b"", (False,) * len(source))
    if policy == "keep_first" or (policy == "auto" and all(p == source[0] for p in source)):
        return ICCPolicy(source, source[0], (False,) * len(source))
    output = image_utils.srgb_icc_profile()
    return ICCPolicy(source, output, tuple(bool(p) and p != output for p in source))

@lru_cache(maxsize=16)
def _icc_transform(source: bytes, output: bytes):
    from PIL import ImageCms
    try:
        return ImageCms.buildTransformFromOpenProfiles(
            ImageCms.ImageCmsProfile(BytesIO(source)), ImageCms.ImageCmsProfile(BytesIO(output)),
            "RGB", "RGB", renderingIntent=0)
    except Exception as error:
        raise UnsupportedICCConversionError(f"Cannot build RGB to RGB ICC transform: {error}") from error

def convert_icc_tile(tile, index: int, policy: ICCPolicy, *, layout: str = "BGR",
                     should_cancel: Cancel = None) -> np.ndarray:
    """Convert one uint8 tile via LittleCMS, preserving alpha exactly."""
    _cancel(should_cancel)
    index = _integer(index, "index", 0)
    if index >= len(policy.source_profiles):
        raise ValueError("ICC frame index outside policy")
    source, channels = np.asarray(tile), {"BGR": 3, "BGRA": 4, "RGB": 3, "RGBA": 4}
    if layout not in channels:
        raise UnsupportedICCConversionError("Unsupported ICC tile layout")
    if source.ndim != 3 or source.shape[-1] != channels[layout]:
        raise ValueError("Tile shape does not match ICC layout")
    if not policy.convert_frames[index]:
        return np.array(source, copy=True)
    if source.dtype != np.uint8:
        raise UnsupportedICCConversionError(
            "Pillow ICC conversion here supports uint8 tiles only; select keep_first or drop for uint16/float")
    from PIL import Image, ImageCms
    alpha = source[..., -1] if layout in {"BGRA", "RGBA"} else None
    pixels = source[..., :3][..., ::-1] if layout in {"BGR", "BGRA"} else source[..., :3]
    transform = _icc_transform(policy.source_profiles[index] or image_utils.srgb_icc_profile(), policy.output_profile)
    _cancel(should_cancel)
    try:
        converted = np.asarray(ImageCms.applyTransform(Image.fromarray(np.ascontiguousarray(pixels)), transform))
    except Exception as error:
        raise UnsupportedICCConversionError(f"ICC tile conversion failed: {error}") from error
    _cancel(should_cancel)
    if layout in {"BGR", "BGRA"}:
        converted = converted[..., ::-1]
    return np.concatenate((converted, alpha[..., None]), axis=-1) if alpha is not None else np.array(converted, copy=True)
