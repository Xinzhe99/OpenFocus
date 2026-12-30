"""Common TIFF format compatibility across loader, scanner, and previews."""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image as PILImage

TIFF_EXTENSIONS = ('.tif', '.tiff', '.btf', '.tf8', '.tf2')
_TIFF_CMYK_COMPRESSIONS = (1, 5, 8, 32946, 32773, 50000, 50001)
_TIFF_COMPAT_COMPRESSIONS = (34925, 50000, 50001, 32773)


def tiff_codec_available(compression):
    """Whether tifffile (plus an installed codec) can decode ``compression``."""
    if int(compression) == 1:
        return True
    try:
        import tifffile
        tifffile.TIFF.DECOMPRESSORS[int(compression)]
        return True
    except (KeyError, ImportError, ValueError):
        return False


def _page_photometric(page):
    value = getattr(page, 'photometric', 1)
    return 1 if value is None else int(value)


def _tag_value(page, name, default, code=None):
    tags = getattr(page, 'tags', None)
    if tags is None:
        return default
    tag = None
    for key in ((name,) if code is None else (name, code)):
        try:
            tag = tags.get(key)
        except (AttributeError, KeyError, TypeError, ValueError):
            tag = None
        if tag is not None:
            break
    return getattr(tag, 'value', default) if tag is not None else default


def tiff_cmyk_profile(page):
    value = _tag_value(page, 'InterColorProfile', b'', 34675)
    return value if isinstance(value, bytes) else b''


def _extra_samples(page):
    values = getattr(page, 'extrasamples', ()) or ()
    try:
        return tuple(int(value) for value in values)
    except (TypeError, ValueError):
        return ()


def _is_u8_or_u16(dtype):
    return dtype.kind == 'u' and dtype.itemsize in (1, 2)


def tiff_alpha_channels(page):
    """Extra-sample indices that carry real alpha and need opacity validation."""
    samples = int(getattr(page, 'samplesperpixel', 1) or 1)
    photometric = getattr(page, 'photometric', None)
    if photometric is None:
        photometric = 2 if samples >= 3 else 0
    photometric = int(photometric)
    extras = _extra_samples(page)
    if photometric == 2:
        if samples <= 3:
            return ()
        if samples == 4 and not extras:
            return (3,)
        return tuple(3 + offset for offset in range(samples - 3)
                     if (extras[offset] if offset < len(extras) else 0) in (1, 2))
    if photometric in (0, 1):
        if samples < 2:
            return ()
        if samples == 2:
            return (1,)
        return tuple(1 + offset for offset in range(samples - 1)
                     if (extras[offset] if offset < len(extras) else 0) in (1, 2))
    return ()


def tiff_channels_last(page, samples):
    """Return planar-separate ``(C, H, W)`` samples as channels-last."""
    arr = np.asarray(samples)
    if int(getattr(page, 'planarconfig', 1) or 1) != 2:
        return arr
    channels = int(getattr(page, 'samplesperpixel', 1) or 1)
    height = int(getattr(page, 'imagelength', 0) or 0)
    width = int(getattr(page, 'imagewidth', 0) or 0)
    if arr.ndim == 3 and arr.shape[0] == channels and (height, width) == arr.shape[1:]:
        return np.moveaxis(arr, 0, -1)
    if arr.ndim == 2 and channels == 1 and (height, width) == arr.shape:
        return arr[..., None]
    return arr


def rescale_packed_tiff(page, samples):
    """Expand 10/12/14-bit unsigned samples to the full uint16 display range."""
    bits = int(getattr(page, 'bitspersample', 0) or 0)
    if bits in (10, 12, 14) and samples.dtype.kind == 'u' and samples.dtype.itemsize == 2:
        maximum = (1 << bits) - 1
        scaled = (samples.astype(np.uint32) * 65535 + maximum // 2) // maximum
        return scaled.astype(np.uint16)
    return samples


def validate_tiff_page_compat(path, page):
    """Validate display TIFF metadata only; return whether samples are CMYK."""
    from core.image_loader import UnsupportedColorSpace, _cmyk_profiles, _validate_depth
    _validate_depth(path, page.dtype)
    photometric = int(page.photometric)
    if photometric == 3:
        cmap = page.tags.get('ColorMap')
        if (page.samplesperpixel != 1 or not 1 <= page.bitspersample <= 16 or cmap is None
                or cmap.count != 3 * (1 << page.bitspersample) or int(cmap.dtype) != 3):
            raise UnsupportedColorSpace(f"Invalid indexed TIFF color map or sample layout: {path}")
        return False
    dtype = np.dtype(page.dtype)
    bits = int(getattr(page, 'bitspersample', dtype.itemsize * 8) or 0)
    samples = int(getattr(page, 'samplesperpixel', 1) or 1)
    planar = int(getattr(page, 'planarconfig', 1) or 1)
    if photometric in (6, 8):
        if (not _is_u8_or_u16(dtype) or bits != dtype.itemsize * 8
                or samples != 3 or planar not in (1, 2)):
            name = 'YCbCr' if photometric == 6 else 'CIELab'
            raise UnsupportedColorSpace(
                f"Unsupported {name} TIFF layout: {path} (dtype={dtype}, bits={bits}, "
                f"samples={samples}, planar={planar}). Convert to 8-bit or 16-bit RGB TIFF.")
        return False
    if photometric != 5:
        return False
    if (dtype.kind != 'u' or dtype.itemsize not in (1, 2) or bits != dtype.itemsize * 8
            or samples != 4 or planar not in (1, 2) or getattr(page, 'extrasamples', ())
            or _tag_value(page, 'InkSet', 1, 332) != 1
            or _tag_value(page, 'NumberOfInks', 4, 334) != 4
            or int(getattr(page, 'predictor', 1) or 1) not in (1, 2)):
        raise UnsupportedColorSpace(
            f"Unsupported CMYK TIFF layout: {path} (dtype={page.dtype}, bits={bits}, "
            f"samples={samples}, planar={planar}). Convert to 8-bit or 16-bit RGB TIFF.")
    compression = int(page.compression)
    if compression not in _TIFF_CMYK_COMPRESSIONS or not tiff_codec_available(compression):
        raise UnsupportedColorSpace(
            f"Unsupported CMYK TIFF compression: {path} ({page.compression}). "
            "Convert to uncompressed RGB TIFF or install the required TIFF codec.")
    _cmyk_profiles(path, tiff_cmyk_profile(page))
    return True


def tiff_untagged_extra_channel(page) -> bool:
    """True for 4-channel RGB TIFFs omitting ExtraSamples (common in RGB32/RGB64 camera SDKs)."""
    return (_page_photometric(page) == 2
            and int(getattr(page, 'samplesperpixel', 1) or 1) == 4
            and not _extra_samples(page))


def tiff_untagged_mono_extra(page) -> bool:
    """True for 2-channel monochrome TIFFs omitting ExtraSamples."""
    return (_page_photometric(page) in (0, 1)
            and int(getattr(page, 'samplesperpixel', 1) or 1) == 2
            and not _extra_samples(page))


def tiff_page_needs_compat(page, tif=None):
    """Whether a page needs the compatibility decoder instead of classic paths."""
    photometric = _page_photometric(page)
    planar = int(getattr(page, 'planarconfig', 1) or 1)
    samples = int(getattr(page, 'samplesperpixel', 1) or 1)
    dtype = np.dtype(getattr(page, 'dtype', np.uint8))
    bits = int(getattr(page, 'bitspersample', dtype.itemsize * 8) or 0)
    compression = int(getattr(page, 'compression', 1) or 1)
    extras = _extra_samples(page)
    if not dtype.isnative or tiff_untagged_mono_extra(page):
        return True
    if bool(getattr(tif, 'is_bigtiff', False)
            or getattr(getattr(page, 'parent', None), 'is_bigtiff', False)):
        return True
    if photometric in (0, 6, 8):
        return True
    if photometric == 2:
        if planar == 2 or samples > 4:
            return True
        if samples == 4 and (not extras or extras[0] not in (1, 2)):
            return True
    elif photometric in (0, 1):
        if planar == 2 or samples > 2:
            return True
    if bits not in (8, 16) or compression in _TIFF_COMPAT_COMPRESSIONS:
        return True
    return photometric not in (0, 1, 2)


def _cielab_to_bgr(samples, path):
    from core.image_loader import UnsupportedColorSpace
    arr = np.ascontiguousarray(samples)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise UnsupportedColorSpace(f"Unexpected CIELab TIFF decoded layout: {path}: {arr.shape}/{arr.dtype}")
    base = np.ascontiguousarray(arr[..., :3])
    if base.dtype == np.uint8:
        lab = base.copy()
        lab[..., 1] = np.bitwise_xor(lab[..., 1], 0x80)
        lab[..., 2] = np.bitwise_xor(lab[..., 2], 0x80)
        return np.ascontiguousarray(cv2.cvtColor(lab, cv2.COLOR_Lab2BGR))
    if base.dtype == np.uint16:
        lightness = base[..., 0].astype(np.float32) * (100.0 / 65535.0)
        a_signed = np.ascontiguousarray(base[..., 1]).view(np.int16).astype(np.float32)
        b_signed = np.ascontiguousarray(base[..., 2]).view(np.int16).astype(np.float32)
        lab = np.dstack((lightness, a_signed / 256.0, b_signed / 256.0)).astype(np.float32)
        bgr = cv2.cvtColor(np.ascontiguousarray(lab), cv2.COLOR_Lab2BGR)
        return np.ascontiguousarray((np.clip(bgr, 0.0, 1.0) * 65535.0 + 0.5).astype(np.uint16))
    raise UnsupportedColorSpace(f"Unsupported CIELab TIFF sample type: {path} ({base.dtype})")


def normalize_tiff_samples(page, samples, *, path='', preserve_grayscale=False,
                           profile=None, already_channels_last=False):
    """Convert decoded TIFF samples into display BGR/gray with compatibility rules."""
    from core.image_loader import (UnsupportedColorSpace, UnsupportedTransparency,
                                   _normalize_bgr, cmyk_to_bgr, rgb_to_bgr)
    arr = np.asarray(samples)
    if not already_channels_last:
        arr = tiff_channels_last(page, arr)
    if arr.dtype.kind == 'u' and not arr.dtype.isnative:
        arr = np.ascontiguousarray(arr.astype(arr.dtype.newbyteorder('='), copy=False))
    photometric = _page_photometric(page)
    if photometric == 5:
        if arr.ndim == 2:
            arr = arr[..., None]
        if arr.ndim != 3 or arr.shape[2] < 4:
            raise UnsupportedColorSpace(f"Unexpected CMYK TIFF decoded layout: {path}: {arr.shape}/{arr.dtype}")
        ink = np.ascontiguousarray(arr[..., :4])
        original_dtype = ink.dtype
        if original_dtype == np.uint16:
            ink = (ink >> 8).astype(np.uint8)
        elif original_dtype != np.uint8:
            raise UnsupportedColorSpace(f"Unexpected CMYK TIFF decoded depth: {path}: {original_dtype}")
        embedded = tiff_cmyk_profile(page) if profile is None else profile
        bgr = cmyk_to_bgr(PILImage.fromarray(ink, 'CMYK'), path, embedded)
        if original_dtype == np.uint16:
            return np.ascontiguousarray((bgr.astype(np.uint16) * 257))
        return np.ascontiguousarray(bgr)
    if arr.ndim == 2 and (photometric == 2 or photometric in (6, 8)):
        raise UnsupportedColorSpace(f"Unexpected TIFF decoded layout: {path}: {arr.shape}/{arr.dtype}")
    alpha_channels = tiff_alpha_channels(page)
    if alpha_channels and arr.ndim == 3:
        maximum = np.iinfo(arr.dtype).max if arr.dtype.kind == 'u' else None
        if maximum is None:
            raise UnsupportedTransparency(f"Unsupported TIFF alpha sample type: {path}")
        untagged_rgb4 = tiff_untagged_extra_channel(page)
        untagged_mono2 = tiff_untagged_mono_extra(page)
        for alpha in alpha_channels:
            if alpha < arr.shape[2] and arr.shape[0] > 0 and arr.shape[1] > 0:
                plane = arr[..., alpha]
                if int(np.min(plane)) != maximum:
                    if (untagged_rgb4 and alpha == 3 and int(np.max(plane)) == 0
                            and int(np.max(arr[..., :3])) > 0):
                        continue
                    if (untagged_mono2 and alpha == 1 and int(np.max(plane)) == 0
                            and int(np.max(arr[..., 0])) > 0):
                        continue
                    raise UnsupportedTransparency(
                        f"Transparent TIFF pages are unsupported: {path}" if path else
                        "Transparent TIFF pages are unsupported")
    if photometric == 2:
        if arr.ndim != 3 or arr.shape[2] < 3:
            raise UnsupportedColorSpace(f"Unexpected RGB TIFF decoded layout: {path}: {arr.shape}/{arr.dtype}")
        base = rescale_packed_tiff(page, np.ascontiguousarray(arr[..., :3]))
        return np.ascontiguousarray(rgb_to_bgr(np.ascontiguousarray(base)))
    if photometric in (0, 1):
        gray = arr[..., 0] if arr.ndim == 3 else arr
        if gray.ndim != 2:
            raise UnsupportedColorSpace(f"Unexpected grayscale TIFF decoded layout: {path}: {arr.shape}/{arr.dtype}")
        gray = rescale_packed_tiff(page, gray)
        if photometric == 0:
            gray = np.iinfo(gray.dtype).max - gray
        if preserve_grayscale:
            return np.ascontiguousarray(gray)
        return np.ascontiguousarray(cv2.cvtColor(np.ascontiguousarray(gray), cv2.COLOR_GRAY2BGR))
    if photometric == 6:
        if arr.ndim != 3 or arr.shape[2] < 3:
            raise UnsupportedColorSpace(f"Unexpected YCbCr TIFF decoded layout: {path}: {arr.shape}/{arr.dtype}")
        base = np.ascontiguousarray(arr[..., :3])
        compression = int(getattr(page, 'compression', 1) or 1)
        if compression in (6, 7):
            return np.ascontiguousarray(cv2.cvtColor(base, cv2.COLOR_RGB2BGR))
        swapped = np.empty_like(base)
        swapped[..., 0] = base[..., 0]
        swapped[..., 1] = base[..., 2]
        swapped[..., 2] = base[..., 1]
        return np.ascontiguousarray(cv2.cvtColor(swapped, cv2.COLOR_YCrCb2BGR))
    if photometric == 8:
        return _cielab_to_bgr(arr, path)
    return _normalize_bgr(arr, src_rgb=(photometric == 2), preserve_grayscale=preserve_grayscale)


def cmyk_tiff_page_to_bgr(page, *, maxworkers=None, path=''):
    samples = page.asarray(maxworkers=maxworkers)
    arr = tiff_channels_last(page, samples)
    return normalize_tiff_samples(page, arr, path=path, already_channels_last=True)


def decode_tiff_page_compat(path, page, maxworkers=None, *, preserve_grayscale=False):
    """Decode a TIFF page with tifffile's full-resolution reader and normalize it."""
    samples = page.asarray(maxworkers=maxworkers)
    arr = tiff_channels_last(page, samples)
    profile = tiff_cmyk_profile(page) if _page_photometric(page) == 5 else None
    result = normalize_tiff_samples(page, arr, path=str(path), preserve_grayscale=preserve_grayscale,
                                    profile=profile, already_channels_last=True)
    from core.image_loader import _orient_tiff_pixels
    return _orient_tiff_pixels(page, result)
