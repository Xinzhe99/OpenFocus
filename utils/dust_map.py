"""Flat-field (dust map) correction before registration for uint8/uint16/float frames."""
from typing import List, Sequence
import hashlib
import os

import cv2
import numpy as np

DEFAULT_SIGMA = 4.0
GAIN_MIN, GAIN_MAX = 0.5, 2.0


def _reference_header(path):
    """Inspect the first decoded page without allocating its pixels."""
    from PIL import Image
    try:
        encoded = os.path.getsize(path)
        if os.path.splitext(os.fspath(path))[1].lower() in ('.tif', '.tiff'):
            import tifffile
            with tifffile.TiffFile(path) as tif:
                page = tif.pages[0]
                return int(page.imagewidth), int(page.imagelength), int(page.dtype.itemsize), encoded
        with Image.open(path) as image:
            width, height = image.size
            sample_bytes = max(1, (int(image.info.get('bits', 8)) + 7) // 8)
            if image.mode.startswith('I') or image.mode == 'F':
                sample_bytes = max(sample_bytes, 4)
            return width, height, sample_bytes, encoded
    except Exception as exc:
        raise ValueError(f"Cannot decode flat-field reference: {path}") from exc


def load_flat_field_reference(path, expected_hash=None, scale=1.0):
    """Decode a white reference and optionally require its original contents."""
    from core.resource_policy import require_memory
    width, height, sample_bytes, encoded = _reference_header(path)
    require_memory(encoded + 2 * width * height * 3 * max(4, sample_bytes))
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except OSError as exc:
        raise ValueError(f"Cannot read flat-field reference: {path}") from exc
    digest = hashlib.sha256(memoryview(data)).hexdigest()
    if expected_hash is not None and digest != expected_hash:
        raise ValueError(f"Flat-field reference has changed: {path}")
    white = cv2.imdecode(data, cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR) if data.size else None
    if white is None:
        raise ValueError(f"Cannot decode flat-field reference: {path}")
    if scale != 1.0:
        width, height = int(white.shape[1] * scale), int(white.shape[0] * scale)
        if width < 1 or height < 1:
            raise ValueError(f"Flat-field reference is too small: {path}")
        require_memory(2 * width * height * white.shape[2] * white.dtype.itemsize)
        white = cv2.resize(white, (width, height), interpolation=cv2.INTER_AREA)
    return white, digest


def grouped_flat_field_gain(path, *, scale=1.0, should_cancel=None):
    """Admit reference decoding before allocating its encoded and pixel buffers."""
    from core.grouped_fusion import _header
    from core.registration import RegistrationCancelled
    if should_cancel and should_cancel():
        raise RegistrationCancelled()
    _header(path)
    if should_cancel and should_cancel():
        raise RegistrationCancelled()
    white, _ = load_flat_field_reference(path, scale=scale)
    if should_cancel and should_cancel():
        raise RegistrationCancelled()
    return compute_flat_field(white)


def compute_flat_field(white: np.ndarray, sigma: float = DEFAULT_SIGMA) -> np.ndarray:
    """Extract normalized float32 (h, w, 1) gain field from a defocused white shot."""
    f = np.asarray(white)
    if f.size == 0:
        raise ValueError("The white-field image is empty")
    if f.ndim == 2:
        f = f[:, :, None]
    elif f.ndim != 3 or f.shape[2] < 1:
        raise ValueError("The white-field image must be HxW or HxWxC")
    from core.resource_policy import require_memory
    require_memory(6 * f.size * np.dtype(np.float32).itemsize)
    low = cv2.GaussianBlur(f.astype(np.float32), (0, 0), float(sigma))
    if low.ndim == 2:
        low = low[:, :, None]
    mean = float(low.mean())
    if mean < 1.0:
        raise ValueError(
            "The white-field image is too dark to be a flat-field reference "
            f"(mean low-pass value {mean:.2f}); use a defocused shot of a blank/white area")
    return np.clip(low / mean, GAIN_MIN, GAIN_MAX).astype(np.float32)


def _native_flat_field():
    try:
        from core._native import load_native
        mod = load_native()
        return None if mod is None else getattr(mod, "of_apply_flat_field", None)
    except (ImportError, OSError, RuntimeError, AttributeError, ValueError, TypeError):
        return None


def apply_flat_field(frame: np.ndarray, gain: np.ndarray) -> np.ndarray:
    """Divide the gain field out of one frame, preserving dtype/domain."""
    f = np.asarray(frame)
    squeeze = f.ndim == 2
    if squeeze:
        f = f[:, :, None]
    if f.shape[:2] != gain.shape[:2]:
        raise ValueError(
            f"Flat-field shape {gain.shape[:2]} does not match the frame "
            f"{f.shape[:2]} — the white-field shot must share the stack's resolution")
    from core.resource_policy import require_memory
    pixels = f.shape[0] * f.shape[1]
    samples = pixels * (3 if f.shape[2] == 4 else f.shape[2])
    work_bytes = samples * np.result_type(np.float32, gain.dtype).itemsize
    output_bytes = samples * (f.dtype.itemsize if f.dtype in (np.uint8, np.uint16) else 4)
    extra = 0
    if f.shape[2] == 1 and gain.ndim == 3 and gain.shape[2] > 1:
        extra += pixels * np.result_type(
            gain.dtype, np.float64 if gain.dtype.kind in 'biu' else gain.dtype).itemsize
    if f.shape[2] == 4:
        extra += 2 * pixels * f.dtype.itemsize + output_bytes
    require_memory(max(samples * 4 + work_bytes, 3 * work_bytes, 2 * work_bytes + output_bytes) + extra)
    if (
        f.size > 0
        and f.dtype in (np.uint8, np.uint16, np.float32)
        and f.shape[2] in (1, 3, 4)
        and isinstance(gain, np.ndarray)
        and gain.dtype == np.float32
        and gain.ndim == 3
        and gain.shape[2] in (1, 3, 4)
        and not (f.shape[2] == 3 and gain.shape[2] == 4)
        and (native_fn := _native_flat_field()) is not None
    ):
        src_view = f[:, :, 0] if squeeze else f
        src_c = np.ascontiguousarray(src_view)
        gain_c = np.ascontiguousarray(gain)
        out = np.empty(src_c.shape, dtype=src_c.dtype)
        max_clamp = (255.0 if float(src_c.max()) <= 255.0 else 65535.0) if src_c.dtype == np.float32 else 65535.0
        try:
            if native_fn(src_c, out, gain_c, max_clamp, 0) == 0:
                return out
        except (ImportError, OSError, RuntimeError, AttributeError, ValueError, TypeError):
            pass
    if f.shape[2] == 1 and gain.ndim == 3 and gain.shape[2] > 1:
        gain = gain.mean(axis=2, keepdims=True)
    alpha = f[:, :, 3].copy() if f.shape[2] == 4 else None
    if alpha is not None and gain.ndim == 3 and gain.shape[2] == 4:
        gain = gain[:, :, :3]
    out = (f[:, :, :3] if alpha is not None else f).astype(np.float32) / gain
    if frame.dtype in (np.uint8, np.uint16):
        out = np.clip(np.rint(out), 0, 255 if frame.dtype == np.uint8 else 65535).astype(frame.dtype)
    else:
        out = np.clip(out, 0, 255.0 if float(f.max()) <= 255.0 else 65535.0).astype(np.float32)
    if alpha is not None:
        out = np.dstack((out, alpha))
    return out[:, :, 0] if squeeze else out


def apply_flat_field_stack(frames: Sequence[np.ndarray], gain: np.ndarray) -> List[np.ndarray]:
    """Apply to every frame (dust is static — one gain field for the stack)."""
    from core.frame_storage import store_frame
    from core.source_frames import resolve_frame
    return [store_frame(apply_flat_field(resolve_frame(frame), gain)) for frame in frames]
