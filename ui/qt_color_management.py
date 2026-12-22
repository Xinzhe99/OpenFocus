"""Qt 6.8+ QColorSpace/QImage color-management bridge for desktop display rendering."""
from __future__ import annotations

import sys

import numpy as np
from PyQt6.QtGui import QColorSpace, QImage

from core.color_management import (
    INTENT_PERCEPTUAL,
    _DISPLAY_BAND_BYTES,
    _DISPLAY_IDENTITY,
    _transform_preserving_alpha,
    get_srgb_transform,
    register_display_color_backend,
)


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


def _qt_display_available() -> bool:
    qt = sys.modules.get('PyQt6.QtCore')
    return (sys.byteorder == 'little' and 'PyQt6.QtGui' in sys.modules
            and qt is not None and qt.QT_VERSION >= 0x060800)


def _make_qt_display_transform(source: bytes, target: bytes):
    srgb = QColorSpace(QColorSpace.NamedColorSpace.SRgb)
    src = QColorSpace.fromIccProfile(source) if source else srgb
    dst = QColorSpace.fromIccProfile(target) if target else srgb
    rgb = QColorSpace.ColorModel.Rgb
    if src.isValid() and dst.isValidTarget() and src.colorModel() == dst.colorModel() == rgb:
        transform = src.transformationToColorSpace(dst)
        return _DISPLAY_IDENTITY if transform.isIdentity() else transform
    return None


def _apply_qt_display_transform(image: np.ndarray, transform):
    import cv2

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


def convert_qimage_to_srgb(
    qimage, icc_profile: bytes, *, enabled: bool = True, intent: int = INTENT_PERCEPTUAL,
):
    """Convert a PyQt6 ``QImage`` from ``icc_profile`` to display sRGB."""
    if not enabled or not icc_profile or qimage is None or qimage.isNull():
        return qimage
    if (transform := get_srgb_transform(icc_profile, intent=intent)) is None:
        return qimage

    has_alpha = qimage.hasAlphaChannel()
    fmt = QImage.Format.Format_RGBA8888 if has_alpha else QImage.Format.Format_RGB888
    src = qimage.convertToFormat(fmt)
    w, h, bpl, channels = src.width(), src.height(), src.bytesPerLine(), (4 if has_alpha else 3)
    ptr = src.bits()
    ptr.setsize(bpl * h)
    pixels = np.ascontiguousarray(np.frombuffer(ptr, dtype=np.uint8).reshape((h, bpl))[:, :w * channels].reshape((h, w, channels)))
    out = _transform_preserving_alpha(pixels, transform, "RGB")
    return QImage(out.data, w, h, w * channels, fmt).copy()


def register_qt_color_backend() -> None:
    register_display_color_backend(_qt_display_available, _make_qt_display_transform, _apply_qt_display_transform)


register_qt_color_backend()
