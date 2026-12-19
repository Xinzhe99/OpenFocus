"""ICC color conversion for previews, with reusable source-to-display transforms."""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
import io
import os
import sys
import threading
from typing import Optional

import numpy as np

try:
    from PIL import Image, ImageCms
except ImportError:  # pragma: no cover
    Image = ImageCms = None

from utils.image_utils import srgb_icc_profile, to_display_uint8
from utils.logging_setup import get_logger

logger = get_logger(__name__)

_TRANSFORM_CACHE_MAX, _FAST_BYTES_CACHE_MAX, _FAST_BYTES_MAX_LEN = 16, 32, 512 * 1024
_TRANSFORM_CACHE: "OrderedDict[tuple[bytes, int], object]" = OrderedDict()
_FAST_BYTES_CACHE: "OrderedDict[tuple[bytes, int], object]" = OrderedDict()
_TRANSFORM_LOCK = threading.Lock()
_SRGB_PROFILE_BYTES: Optional[bytes] = None
_SRGB_PROFILE_DIGEST: Optional[bytes] = None
_SRGB_CMS_PROFILE = _ICC_AVAILABLE = _STRIP_POOL = None
_STRIP_PARALLEL_PIXELS, _STRIP_WORKERS = 512 * 512, max(1, min(8, os.cpu_count() or 4))
_STRIP_POOL_LOCK = threading.Lock()
_DISPLAY_BAND_BYTES, _DISPLAY_IDENTITY = 2 << 20, object()
INTENT_PERCEPTUAL, INTENT_RELATIVE_COLORIMETRIC, INTENT_SATURATION, INTENT_ABSOLUTE_COLORIMETRIC = 0, 1, 2, 3

def is_icc_management_available() -> bool:
    """Return True when Pillow's LittleCMS2 color management module is available."""
    global _ICC_AVAILABLE
    if _ICC_AVAILABLE is not None:
        return _ICC_AVAILABLE
    if ImageCms is None:
        _ICC_AVAILABLE = False
        return False
    try:
        from PIL import features
        _ICC_AVAILABLE = bool(features.check("littlecms2"))
    except Exception:
        _ICC_AVAILABLE = hasattr(ImageCms, "buildTransformFromOpenProfiles")
    return _ICC_AVAILABLE

def _srgb_profile_object():
    global _SRGB_CMS_PROFILE
    if _SRGB_CMS_PROFILE is None:
        _SRGB_CMS_PROFILE = ImageCms.createProfile("sRGB")
    return _SRGB_CMS_PROFILE

def _ensure_srgb_reference() -> tuple[bytes, bytes]:
    global _SRGB_PROFILE_BYTES, _SRGB_PROFILE_DIGEST
    if _SRGB_PROFILE_BYTES is None:
        try:
            ref = srgb_icc_profile()
            _SRGB_PROFILE_BYTES = ref if isinstance(ref, bytes) else bytes(ref)
            _SRGB_PROFILE_DIGEST = hashlib.sha256(_SRGB_PROFILE_BYTES).digest() if _SRGB_PROFILE_BYTES else b""
        except Exception:
            _SRGB_PROFILE_BYTES = _SRGB_PROFILE_DIGEST = b""
    return _SRGB_PROFILE_BYTES, _SRGB_PROFILE_DIGEST or b""

def _get_strip_pool() -> ThreadPoolExecutor:
    global _STRIP_POOL
    if _STRIP_POOL is None:
        with _STRIP_POOL_LOCK:
            if _STRIP_POOL is None:
                _STRIP_POOL = ThreadPoolExecutor(max_workers=_STRIP_WORKERS, thread_name_prefix="openfocus-icc")
    return _STRIP_POOL

def _resolve_intent(intent: int):
    if ImageCms is None or (enum_cls := getattr(ImageCms, "Intent", None)) is None:
        return intent
    return {
        INTENT_PERCEPTUAL: enum_cls.PERCEPTUAL, INTENT_RELATIVE_COLORIMETRIC: enum_cls.RELATIVE_COLORIMETRIC,
        INTENT_SATURATION: enum_cls.SATURATION, INTENT_ABSOLUTE_COLORIMETRIC: enum_cls.ABSOLUTE_COLORIMETRIC,
    }.get(intent, intent)

def _put_lru(cache: OrderedDict, key, value, max_size: int) -> None:
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > max_size:
        cache.popitem(last=False)

def get_srgb_transform(icc_profile: bytes, *, intent: int = INTENT_PERCEPTUAL):
    """Build or fetch an LRU-cached ``ImageCmsTransform`` from ``icc_profile`` to sRGB."""
    if not icc_profile:
        return None
    srgb_ref, srgb_digest = _ensure_srgb_reference()
    if icc_profile is srgb_ref:
        return None
    intent_int, is_bytes = int(intent), type(icc_profile) is bytes
    if is_bytes and (fast_hit := _FAST_BYTES_CACHE.get((icc_profile, intent_int))) is not None:
        return None if fast_hit is False else fast_hit
    if not isinstance(icc_profile, (bytes, bytearray)) or not is_icc_management_available():
        return None
    raw = icc_profile if is_bytes else bytes(icc_profile)
    if len(raw) < 128 or raw[36:40] != b"acsp":
        return None
    can_fast_cache = is_bytes and len(raw) <= _FAST_BYTES_MAX_LEN
    if raw == srgb_ref or (digest := hashlib.sha256(raw).digest()) == srgb_digest:
        if can_fast_cache:
            with _TRANSFORM_LOCK:
                _put_lru(_FAST_BYTES_CACHE, (raw, intent_int), False, _FAST_BYTES_CACHE_MAX)
        return None
    key = (digest, intent_int)
    with _TRANSFORM_LOCK:
        if (cached := _TRANSFORM_CACHE.get(key)) is not None:
            _TRANSFORM_CACHE.move_to_end(key)
            if can_fast_cache:
                _put_lru(_FAST_BYTES_CACHE, (raw, intent_int), cached, _FAST_BYTES_CACHE_MAX)
            return cached if cached is not False else None
    try:
        transform = ImageCms.buildTransformFromOpenProfiles(
            ImageCms.ImageCmsProfile(io.BytesIO(raw)), _srgb_profile_object(),
            "RGB", "RGB", renderingIntent=_resolve_intent(intent_int))
    except Exception:
        transform = False
    with _TRANSFORM_LOCK:
        _put_lru(_TRANSFORM_CACHE, key, transform, _TRANSFORM_CACHE_MAX)
        if can_fast_cache:
            _put_lru(_FAST_BYTES_CACHE, (raw, intent_int), transform, _FAST_BYTES_CACHE_MAX)
    return transform if transform is not False else None

def clear_transform_cache() -> None:
    """Clear cached ICC transforms (for tests and memory hygiene)."""
    with _TRANSFORM_LOCK:
        _TRANSFORM_CACHE.clear()
        _FAST_BYTES_CACHE.clear()
    _display_transform.cache_clear()

def transform_cache_size() -> int:
    """Number of cached ICC transforms currently resident."""
    with _TRANSFORM_LOCK:
        return len(_TRANSFORM_CACHE)

def describe_icc_profile(icc_profile: bytes) -> str:
    """Return a short human-readable description for an ICC profile, or ''."""
    if not icc_profile or not is_icc_management_available():
        return ""
    try:
        return str(ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(bytes(icc_profile)))) or "").strip()
    except Exception:
        logger.debug("ICC profile description unavailable", exc_info=True)
        return ""

def _apply_transform_strip(src_strip: np.ndarray, dst_strip: np.ndarray, transform, raw_mode: str) -> None:
    sh, sw = src_strip.shape[:2]
    im = Image.frombuffer("RGB", (sw, sh), src_strip, "raw", raw_mode, 0, 1)
    try:
        ImageCms.applyTransform(im, transform, inPlace=True)
        dst_strip[...] = np.frombuffer(im.tobytes("raw", raw_mode), dtype=np.uint8).reshape(src_strip.shape)
    finally:
        im.close()

def _transform_3ch_uint8(arr: np.ndarray, transform, raw_mode: str) -> np.ndarray:
    src = np.ascontiguousarray(arr, dtype=np.uint8)
    h, w = src.shape[:2]
    out = np.empty_like(src)
    if h * w >= _STRIP_PARALLEL_PIXELS and h >= 64 and _STRIP_WORKERS > 1:
        n = min(_STRIP_WORKERS, max(2, h // 64))
        step, pool = (h + n - 1) // n, _get_strip_pool()
        for fut in [pool.submit(_apply_transform_strip, src[y:y + step], out[y:y + step], transform, raw_mode)
                    for y in range(0, h, step)]:
            fut.result()
        return out
    _apply_transform_strip(src, out, transform, raw_mode)
    return out

def _transform_preserving_alpha(arr: np.ndarray, transform, raw_mode: str) -> np.ndarray:
    if arr.shape[2] != 4:
        return _transform_3ch_uint8(arr, transform, raw_mode)
    out = np.empty_like(arr)
    out[..., :3] = _transform_3ch_uint8(np.ascontiguousarray(arr[..., :3], dtype=np.uint8), transform, raw_mode)
    out[..., 3] = arr[..., 3]
    return out

def convert_bgr_to_srgb_preview(
    image: np.ndarray, icc_profile: bytes, *, enabled: bool = True, intent: int = INTENT_PERCEPTUAL,
) -> np.ndarray:
    """Convert a BGR/BGRA preview array from ``icc_profile`` to display sRGB."""
    if (not enabled or not icc_profile or image is None or not isinstance(image, np.ndarray)
            or image.size == 0 or image.ndim != 3 or image.shape[2] not in (3, 4)):
        return image
    if (transform := get_srgb_transform(icc_profile, intent=intent)) is None:
        return image
    return _transform_preserving_alpha(to_display_uint8(image), transform, "BGR")

@lru_cache(maxsize=_TRANSFORM_CACHE_MAX)
def _display_transform(source, target, use_qt):
    if use_qt:
        from PyQt6.QtGui import QColorSpace
        srgb = QColorSpace(QColorSpace.NamedColorSpace.SRgb)
        src = QColorSpace.fromIccProfile(source) if source else srgb
        dst = QColorSpace.fromIccProfile(target) if target else srgb
        rgb = QColorSpace.ColorModel.Rgb
        if src.isValid() and dst.isValidTarget() and src.colorModel() == dst.colorModel() == rgb:
            transform = src.transformationToColorSpace(dst)
            return _DISPLAY_IDENTITY if transform.isIdentity() else transform
    try:
        from imagecodecs import cms_transform
        srgb = srgb_icc_profile()
        cms_transform(np.zeros((1, 1, 3), np.uint8), source or srgb, target or srgb,
                      colorspace='bgr', outcolorspace='bgr')
    except (ImportError, OSError, RuntimeError, ValueError, AttributeError):
        return None
    return source or srgb, target or srgb

class _DisplayPixels:
    """Keep Qt-owned preview memory alive for NumPy and QPixmap."""

    def __init__(self, qimage, channels, dtype=np.uint8):
        self.qimage = qimage
        dtype = np.dtype(dtype)
        self.__array_interface__ = {
            'version': 3, 'shape': (qimage.height(), qimage.width(), channels),
            'typestr': dtype.str, 'strides': (qimage.bytesPerLine(), 4 * dtype.itemsize, dtype.itemsize),
            'data': (int(qimage.bits()), False),
        }

def _qimage_for_display_pixels(pixels):
    return pixels.base.qimage if isinstance(pixels.base, _DisplayPixels) else None

def _apply_qt_display_transform(image, transform):
    import cv2
    from PyQt6.QtGui import QImage

    height, width, channels = image.shape
    alpha, fmt = channels == 4, QImage.Format
    output_format = fmt.Format_ARGB32 if alpha else fmt.Format_RGB32
    destination = QImage(width, height, output_format)
    if destination.isNull():
        raise MemoryError('Cannot allocate display pixels')
    target = np.asarray(_DisplayPixels(destination, 4))
    if image.dtype == np.uint8:
        if alpha:
            target[:] = image
        else:
            rows = height if image.strides[1:] == (3, 1) and image.strides[0] > 0 else max(1, _DISPLAY_BAND_BYTES // (width * 3))
            for top in range(0, height, rows):
                cv2.cvtColor(image[top:top + rows], cv2.COLOR_BGR2BGRA, dst=target[top:top + rows])
        destination.applyColorTransform(transform)
    else:
        floating = image.dtype.kind == 'f'
        dtype, input_format = ((np.float32, fmt.Format_RGBA32FPx4 if alpha else fmt.Format_RGBX32FPx4) if floating
                               else (np.uint16, fmt.Format_RGBA64 if alpha else fmt.Format_RGBX64))
        rows = max(1, _DISPLAY_BAND_BYTES // (width * np.dtype(dtype).itemsize * 4))
        for top in range(0, height, rows):
            band = slice(top, top + rows)
            pixels = np.clip(image[band], 0.0, 1.0, out=np.empty(image[band].shape, dtype)) if floating else image[band]
            if (src := QImage(width, len(pixels), input_format)).isNull():
                raise MemoryError('Cannot allocate display band')
            cv2.cvtColor(pixels, cv2.COLOR_BGRA2RGBA if alpha else cv2.COLOR_BGR2RGBA,
                         dst=np.asarray(_DisplayPixels(src, 4, dtype)))
            src.applyColorTransform(transform)
            if (rendered := src.convertToFormat(output_format)).isNull():
                raise MemoryError('Cannot allocate converted display band')
            target[band] = np.asarray(_DisplayPixels(rendered, 4))
    return target if alpha else np.asarray(_DisplayPixels(destination, channels))

def _apply_cms_display_transform(image, source, target):
    from imagecodecs import CMS, cms_transform

    height, width, channels = image.shape
    layout, flags = ('bgra', CMS.FLAGS.COPY_ALPHA) if channels == 4 else ('bgr', 0)
    output, floating = np.empty(image.shape, np.uint8), image.dtype.kind == 'f'
    rows = height if image.flags.c_contiguous and not floating else max(
        1, _DISPLAY_BAND_BYTES // (width * channels * image.itemsize))
    try:
        for top in range(0, height, rows):
            raw = image[top:top + rows]
            pixels = np.clip(raw, 0.0, 1.0, out=np.empty(raw.shape, np.float32)) if floating else np.ascontiguousarray(raw)
            cms_transform(pixels, source, target, colorspace=layout, outcolorspace=layout,
                          outdtype=np.uint8, flags=flags, out=output[top:top + rows])
    except (RuntimeError, ValueError):
        return image
    return output

def convert_bgr_for_display(image, source_profile=b'', display_profile=b'', *, enabled=True):
    """Render BGR/BGRA directly in the destination ICC space, preserving alpha."""
    if (not enabled or source_profile == display_profile or not isinstance(image, np.ndarray)
            or not image.size or image.ndim != 3 or image.shape[2] not in (3, 4)):
        return image
    source, target, (srgb, _) = bytes(source_profile or b''), bytes(display_profile or b''), _ensure_srgb_reference()
    source, target = (b'' if source == srgb else source), (b'' if target == srgb else target)
    if source == target:
        return image
    qt = sys.modules.get('PyQt6.QtCore')
    use_qt = (sys.byteorder == 'little' and 'PyQt6.QtGui' in sys.modules
              and qt is not None and qt.QT_VERSION >= 0x060800)
    transform = _display_transform(source, target, use_qt)
    if transform is None and target and source:
        transform = _display_transform(source, b'', use_qt) or _display_transform(b'', target, use_qt)
    if transform is None:
        return convert_bgr_to_srgb_preview(image, source)
    if transform is _DISPLAY_IDENTITY:
        return image
    pixels = image if image.dtype.kind == 'f' or image.dtype == np.uint16 else to_display_uint8(image)
    return _apply_cms_display_transform(pixels, *transform) if isinstance(transform, tuple) else _apply_qt_display_transform(pixels, transform)

def convert_qimage_to_srgb(
    qimage, icc_profile: bytes, *, enabled: bool = True, intent: int = INTENT_PERCEPTUAL,
):
    """Convert a PyQt6 ``QImage`` from ``icc_profile`` to display sRGB."""
    if not enabled or not icc_profile or qimage is None or qimage.isNull():
        return qimage
    if (transform := get_srgb_transform(icc_profile, intent=intent)) is None:
        return qimage
    from PyQt6.QtGui import QImage

    has_alpha = qimage.hasAlphaChannel()
    fmt = QImage.Format.Format_RGBA8888 if has_alpha else QImage.Format.Format_RGB888
    src = qimage.convertToFormat(fmt)
    w, h, bpl, channels = src.width(), src.height(), src.bytesPerLine(), (4 if has_alpha else 3)
    ptr = src.bits()
    ptr.setsize(bpl * h)
    pixels = np.ascontiguousarray(np.frombuffer(ptr, dtype=np.uint8).reshape((h, bpl))[:, :w * channels].reshape((h, w, channels)))
    out = _transform_preserving_alpha(pixels, transform, "RGB")
    return QImage(out.data, w, h, w * channels, fmt).copy()
