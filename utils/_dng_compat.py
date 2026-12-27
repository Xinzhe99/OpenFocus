"""DNG 1.5-1.7 compatibility helpers for OpenFocus.

The helpers here cover auxiliary SubIFD filtering, flexible DNG profile tag
datatypes, direct LinearRaw page decoding, BigTIFF camera identity extraction,
and vectorized DNG opcode evaluators.  They intentionally depend only on
NumPy, the standard library, and an already-open ``tifffile`` page/tag object.
"""
from __future__ import annotations

import math
import struct
import unicodedata

import numpy as np

from utils._dng_direct import (
    DirectLinearDNGInfo,
    _DNG_TYPE_ASCII,
    _DNG_TYPE_BYTE,
    _DNG_TYPE_FLOAT,
    _DNG_TYPE_LONG,
    _DNG_TYPE_RATIONAL,
    _DNG_TYPE_SHORT,
    _DNG_TYPE_SRATIONAL,
    _page_int,
    _tag_count,
    _tag_raw_value,
    _tag_type,
    decode_direct_linear_rgb,
    extract_direct_linear_info,
)

__all__ = (
    'DirectLinearDNGInfo',
    'apply_fix_vignette_radial',
    'apply_scale_per_column',
    'apply_scale_per_row',
    'clamp_dng_backward_version',
    'decode_direct_linear_rgb',
    'decode_dng_rational_values',
    'extract_direct_linear_info',
    'is_auxiliary_dng_page',
    'normalize_dng_profile_tag',
    'profile_tag_for_write',
    'sanitize_ascii_tag_text',
    'select_primary_raw_pages',
    'tiff_camera_identity_fallback',
)


_STRING_PROFILE_TAGS = frozenset((50708, 50931, 50932, 50934, 50936, 50942))
_INTEGER_PROFILE_TAGS = frozenset((50778, 50779, 50879, 50937, 50941, 50981, 51107, 51108, 51110))
_SCALAR_INTEGER_PROFILE_TAGS = frozenset((50778, 50779, 50879, 50941, 51110))
_POSITIVE_RATIONAL_PROFILE_TAGS = frozenset((50727, 50728))
_MATRIX_PROFILE_TAGS = frozenset((50721, 50722, 50723, 50724, 50725, 50726, 50964, 50965))
_COLOR_RATIONAL_PROFILE_TAGS = frozenset((50727, 50728))
_DNG_VERSION_1_4 = (1, 4, 0, 0)


def _page_subfiletype(page) -> int:
    tags = getattr(page, 'tags', None) or {}
    tag = tags.get(254)
    if tag is not None:
        value = getattr(tag, 'value', tag)
        if isinstance(value, np.ndarray):
            value = value.reshape(-1)[0]
        if isinstance(value, (tuple, list)):
            value = value[0] if value else 0
        return int(value)
    value = getattr(page, 'subfiletype', 0)
    value = getattr(value, 'value', value)
    if isinstance(value, np.ndarray):
        value = value.reshape(-1)[0]
    if isinstance(value, (tuple, list)):
        value = value[0] if value else 0
    return int(value or 0)


def is_auxiliary_dng_page(page) -> bool:
    """Return True for reduced, mask, gain-map, depth, or other auxiliary IFDs."""
    if bool(getattr(page, 'is_mask', False)) or bool(getattr(page, 'is_reduced', False)):
        return True
    return _page_subfiletype(page) != 0


def select_primary_raw_pages(pages):
    """Select primary RAW pages while ignoring auxiliary DNG SubIFDs."""
    primary = [page for page in pages if not is_auxiliary_dng_page(page)]
    linear_or_cfa = []
    for page in primary:
        photometric = _page_int(page, 'photometric', 262)
        samples = _page_int(page, 'samplesperpixel', 277)
        if ((photometric == 34892 and samples in (1, 3))
                or (photometric == 32803 and samples == 1)):
            linear_or_cfa.append(page)
    if linear_or_cfa:
        return linear_or_cfa
    return [page for page in primary
            if _page_int(page, 'photometric', 262) == 1
            and _page_int(page, 'samplesperpixel', 277) == 1]


def _normalize_rational_pairs(pairs: np.ndarray, out_key: str, code: int) -> tuple:
    result = []
    if out_key == '2I':
        low, high = 0, 0xFFFFFFFF
    else:
        low, high = -0x80000000, 0x7FFFFFFF
    for numerator, denominator in pairs.tolist():
        numerator, denominator = int(numerator), int(denominator)
        if denominator < 0:
            numerator, denominator = -numerator, -denominator
        if denominator <= 0 or denominator > 0x7FFFFFFF:
            raise ValueError(f"Invalid DNG profile rational tag {code}")
        if numerator < low or numerator > high:
            raise ValueError(f"Invalid DNG profile rational tag {code}")
        if out_key == '2I' and numerator < 0:
            raise ValueError(f"Invalid DNG profile rational tag {code}")
        result.extend((numerator, denominator))
    return tuple(result)


def normalize_dng_profile_tag(code: int, canonical: str, tag):
    """Validate and normalize one DNG profile tag to a writable representation."""
    tag_type = _tag_type(tag)
    count = _tag_count(tag)
    value = getattr(tag, 'value', tag)

    if code in _STRING_PROFILE_TAGS or canonical == 's':
        if tag_type == _DNG_TYPE_ASCII:
            raw_text = value.decode('utf-8', errors='strict') if isinstance(value, (bytes, bytearray)) else str(value)
        elif tag_type == _DNG_TYPE_BYTE:
            if isinstance(value, bytes):
                raw = value
            elif isinstance(value, bytearray):
                raw = bytes(value)
            elif isinstance(value, np.ndarray):
                raw = value.tobytes()
            elif isinstance(value, (tuple, list)):
                raw = bytes(int(v) for v in value)
            else:
                raise ValueError(f"Unsupported DNG profile tag {code} datatype")
            try:
                raw_text = raw.decode('utf-8', errors='strict')
            except UnicodeDecodeError as exc:
                raise ValueError(f"Invalid DNG profile tag {code}") from exc
        else:
            raise ValueError(f"Unsupported DNG profile tag {code} datatype")
        raw_text = raw_text.rstrip('\x00')
        if '\x00' in raw_text:
            raise ValueError(f"Invalid DNG profile tag {code}")
        return 's', raw_text

    if (code in _INTEGER_PROFILE_TAGS or canonical in ('H', 'I')):
        if tag_type not in (_DNG_TYPE_SHORT, _DNG_TYPE_LONG):
            raise ValueError(f"Unsupported DNG profile tag {code} datatype")
        raw = _tag_raw_value(tag)
        if not raw or len(raw) != count:
            raise ValueError(f"Invalid DNG profile tag {code}")
        numbers = []
        for item in raw:
            if isinstance(item, (bool, np.bool_)):
                raise ValueError(f"Invalid DNG profile tag {code}")
            if isinstance(item, (float, np.floating)):
                if not math.isfinite(float(item)) or not float(item).is_integer():
                    raise ValueError(f"Invalid DNG profile tag {code}")
                item = int(item)
            if not isinstance(item, (int, np.integer)):
                raise ValueError(f"Invalid DNG profile tag {code}")
            number = int(item)
            if number < 0 or number > 0xFFFFFFFF:
                raise ValueError(f"Invalid DNG profile tag {code}")
            numbers.append(number)
        if code in _SCALAR_INTEGER_PROFILE_TAGS and count != 1:
            raise ValueError(f"Invalid DNG profile tag {code}")
        if canonical == 'H':
            if any(number > 0xFFFF for number in numbers):
                raise ValueError(f"Invalid DNG profile tag {code}")
            out_key = 'H'
        elif code == 51110 and tag_type == _DNG_TYPE_SHORT:
            out_key = 'H'
        else:
            out_key = 'I'
        out_value = numbers[0] if count == 1 else tuple(numbers)
        return out_key, out_value

    if canonical in ('2i', '2I'):
        if tag_type not in (_DNG_TYPE_RATIONAL, _DNG_TYPE_SRATIONAL):
            raise ValueError(f"Unsupported DNG profile tag {code} datatype")
        raw = np.asarray(_tag_raw_value(tag))
        if raw.ndim != 1 or raw.size != count * 2 or raw.dtype.kind not in ('i', 'u'):
            raise ValueError(f"Invalid DNG profile rational tag {code}")
        pairs = raw.reshape(-1, 2).astype(np.int64)
        if np.any(pairs[:, 1] == 0):
            raise ValueError(f"Invalid DNG profile rational tag {code}")
        values = pairs[:, 0].astype(np.float64) / pairs[:, 1].astype(np.float64)
        if not np.isfinite(values).all():
            raise ValueError(f"Invalid DNG profile rational tag {code}")
        if code in _POSITIVE_RATIONAL_PROFILE_TAGS and np.any(values <= 0.0):
            raise ValueError(f"Invalid DNG profile rational tag {code}")
        if code in _COLOR_RATIONAL_PROFILE_TAGS and count != 3:
            raise ValueError(f"Invalid DNG profile color tag {code}")
        if code in _MATRIX_PROFILE_TAGS and count != 9:
            raise ValueError(f"Invalid DNG profile matrix tag {code}")
        out_key = canonical
        normalized = _normalize_rational_pairs(pairs, out_key, code)
        return out_key, normalized

    if canonical == 'B':
        if tag_type != _DNG_TYPE_BYTE:
            raise ValueError(f"Unsupported DNG profile tag {code} datatype")
        raw = _tag_raw_value(tag)
        if len(raw) != count or any(not 0 <= int(v) <= 255 for v in raw):
            raise ValueError(f"Invalid DNG profile tag {code}")
        return 'B', tuple(int(v) for v in raw)

    if canonical == 'f':
        if tag_type != _DNG_TYPE_FLOAT:
            raise ValueError(f"Unsupported DNG profile tag {code} datatype")
        raw = _tag_raw_value(tag)
        values = np.asarray(raw, dtype=np.float64)
        if values.size != count or not np.isfinite(values).all():
            raise ValueError(f"Invalid DNG profile tag {code}")
        out_value = float(values[0]) if count == 1 else tuple(float(v) for v in values.reshape(-1))
        return 'f', out_value

    raise ValueError(f"Unsupported DNG profile tag {code} datatype")


def decode_dng_rational_values(tag, count: int, *, positive_required: bool = False) -> np.ndarray:
    """Decode RATIONAL or SRATIONAL tag values as finite float ratios."""
    if tag is None:
        raise ValueError("Missing DNG rational tag")
    if _tag_type(tag) not in (_DNG_TYPE_RATIONAL, _DNG_TYPE_SRATIONAL):
        raise ValueError("Invalid DNG rational tag datatype")
    raw = np.asarray(_tag_raw_value(tag))
    if raw.size != count * 2 or raw.dtype.kind not in ('i', 'u'):
        raise ValueError("Invalid DNG rational count")
    pairs = raw.reshape(-1, 2).astype(np.int64)
    numerator = pairs[:, 0].astype(np.float64)
    denominator = pairs[:, 1].astype(np.float64)
    if np.any(denominator == 0.0):
        raise ValueError("Invalid DNG rational denominator")
    values = numerator / denominator
    if not np.isfinite(values).all():
        raise ValueError("Invalid DNG rational value")
    if positive_required and np.any(values <= 0.0):
        raise ValueError("Invalid DNG rational value")
    return values


def clamp_dng_backward_version(value) -> tuple:
    """Clamp an exported DNGBackwardVersion to the written DNGVersion."""
    if isinstance(value, (bytes, bytearray)):
        version = tuple(int(v) for v in value)
    elif isinstance(value, np.ndarray):
        version = tuple(int(v) for v in value.reshape(-1))
    elif isinstance(value, (tuple, list)):
        version = tuple(int(v) for v in value)
    else:
        version = (1, 1, 0, 0)
    if len(version) != 4 or any(not 0 <= v <= 255 for v in version):
        raise ValueError("Invalid DNG backward version")
    return version if version <= _DNG_VERSION_1_4 else _DNG_VERSION_1_4


def profile_tag_for_write(code: int, dtype: str, count: int, value):
    """Convert a stored profile tag into a safe tifffile extratag tuple."""
    if code == 50707:
        return code, 'B', 4, clamp_dng_backward_version(value)
    if code in _STRING_PROFILE_TAGS or dtype == 's':
        if isinstance(value, (bytes, bytearray)):
            text = bytes(value).rstrip(b'\x00').decode('utf-8', errors='strict')
        else:
            text = str(value).rstrip('\x00')
        try:
            text.encode('ascii')
        except UnicodeEncodeError:
            raw = text.encode('utf-8')
            return code, 'B', len(raw), raw
        return code, 's', count, text
    return code, dtype, count, value


def sanitize_ascii_tag_text(value, fallback: str = 'OpenFocus') -> str:
    """Return a printable ASCII camera tag value without raising on Unicode."""
    text = str(value).replace('\x00', ' ').strip()
    folded = unicodedata.normalize('NFKD', text).encode('ascii', 'ignore').decode('ascii')
    cleaned = ''.join(ch for ch in folded if 32 <= ord(ch) <= 126).strip()
    if not cleaned:
        replaced = text.encode('ascii', 'replace').decode('ascii')
        cleaned = ''.join(ch for ch in replaced if 32 <= ord(ch) <= 126).strip()
    return cleaned or fallback


def tiff_camera_identity_fallback(path):
    """Read Make/Model through tifffile, including BigTIFF headers."""
    import tifffile

    try:
        with tifffile.TiffFile(path) as tif:
            if not tif.pages:
                return None
            tags = tif.pages[0].tags
            make = tags.get(271)
            model = tags.get(272)
            if make is None or model is None:
                return None
            values = []
            for tag in (make, model):
                value = tag.value
                if isinstance(value, (bytes, bytearray)):
                    value = value.rstrip(b'\x00').decode('ascii', errors='replace')
                values.append(str(value).rstrip('\x00').strip())
            return tuple(values)
    except (OSError, ValueError, TypeError, KeyError, struct.error, tifffile.TiffFileError):
        return None


def apply_fix_vignette_radial(image, params):
    """Apply DNG opcode 3 FixVignetteRadial to a 2D or 3D float array."""
    array = np.asarray(image)
    if array.ndim not in (2, 3) or array.shape[0] <= 0 or array.shape[1] <= 0:
        raise ValueError("FixVignetteRadial expects a nonempty 2D or 3D image")
    if not np.issubdtype(array.dtype, np.floating):
        raise ValueError("FixVignetteRadial expects a floating-point image")
    try:
        payload = bytes(params)
    except (TypeError, ValueError) as exc:
        raise ValueError("Invalid FixVignetteRadial payload") from exc
    if len(payload) != 56:
        raise ValueError("Invalid FixVignetteRadial payload length")
    values = struct.unpack('>7d', payload)
    if not all(math.isfinite(v) for v in values):
        raise ValueError("Invalid FixVignetteRadial coefficient")
    k0, k1, k2, k3, k4, cx, cy = values
    if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0):
        raise ValueError("Invalid FixVignetteRadial center")
    height, width = array.shape[:2]
    cx_px, cy_px = cx * width, cy * height
    x = np.arange(width, dtype=np.float64)
    y = np.arange(height, dtype=np.float64)
    dx = x[None, :] - cx_px
    dy = y[:, None] - cy_px
    corners = ((0.0, 0.0), (float(width), 0.0),
               (0.0, float(height)), (float(width), float(height)))
    max_dist = max(math.hypot(corner_x - cx_px, corner_y - cy_px)
                   for corner_x, corner_y in corners)
    if max_dist <= 0.0:
        gain = np.ones((height, width), dtype=np.float64)
    else:
        r2 = (dx * dx + dy * dy) / (max_dist * max_dist)
        r4 = r2 * r2
        r6 = r4 * r2
        r8 = r4 * r4
        r10 = r8 * r2
        gain = 1.0 + k0 * r2 + k1 * r4 + k2 * r6 + k3 * r8 + k4 * r10
        gain = np.maximum(gain, 0.0)
    if array.ndim == 3:
        gain = gain[:, :, None]
    result = array.astype(np.float64, copy=False) * gain
    if array.dtype == np.float32:
        return result.astype(np.float32)
    return result


def _parse_area_spec_payload(params, expected_count_label):
    try:
        payload = bytes(params)
    except (TypeError, ValueError) as exc:
        raise ValueError("Invalid scale opcode payload") from exc
    if len(payload) < 36:
        raise ValueError("Invalid scale opcode payload length")
    top, left, bottom, right, plane, planes, row_pitch, col_pitch = struct.unpack_from('>8I', payload, 0)
    count = struct.unpack_from('>I', payload, 32)[0]
    expected_length = 36 + count * 4
    if len(payload) != expected_length:
        raise ValueError("Invalid scale opcode payload length")
    if count == 0:
        raise ValueError("Invalid scale opcode factor count")
    factors = np.asarray(struct.unpack_from(f'>{count}f', payload, 36), dtype=np.float32)
    if not np.isfinite(factors).all():
        raise ValueError("Invalid scale opcode factor")
    if top >= bottom or left >= right or row_pitch == 0 or col_pitch == 0:
        raise ValueError("Invalid scale opcode area bounds")
    if planes == 0:
        raise ValueError("Invalid scale opcode plane extent")
    return payload, top, left, bottom, right, plane, planes, row_pitch, col_pitch, count, factors


def _scale_opcode(image, params, *, per_row: bool):
    array = np.asarray(image)
    if array.ndim not in (2, 3) or array.shape[0] <= 0 or array.shape[1] <= 0:
        raise ValueError("Scale opcode expects a nonempty 2D or 3D image")
    if not np.issubdtype(array.dtype, np.floating):
        raise ValueError("Scale opcode expects a floating-point image")
    (_payload, top, left, bottom, right, plane, planes,
     row_pitch, col_pitch, count, factors) = _parse_area_spec_payload(params, 'count')
    height, width = array.shape[:2]
    if bottom > height or right > width:
        raise ValueError("Scale opcode area exceeds image bounds")
    if array.ndim == 2:
        if plane != 0 or planes != 1:
            raise ValueError("Scale opcode plane bounds do not match a 2D image")
    elif plane + planes > array.shape[2]:
        raise ValueError("Scale opcode plane exceeds image bounds")
    row_count = (bottom - top + row_pitch - 1) // row_pitch
    col_count = (right - left + col_pitch - 1) // col_pitch
    expected = row_count if per_row else col_count
    if count != expected:
        raise ValueError("Scale opcode factor count does not match area")
    result = np.array(array, dtype=np.float32 if array.dtype == np.float32 else np.float64, copy=True)
    rows = slice(top, bottom, row_pitch)
    cols = slice(left, right, col_pitch)
    if array.ndim == 2:
        region = result[rows, cols]
        if per_row:
            region[...] = region * factors[:, None]
        else:
            region[...] = region * factors[None, :]
    else:
        region = result[rows, cols, slice(plane, plane + planes)]
        if per_row:
            region[...] = region * factors[:, None, None]
        else:
            region[...] = region * factors[None, :, None]
    return result


def apply_scale_per_row(image, params):
    """Apply DNG opcode 12 ScalePerRow to a 2D or 3D float array."""
    return _scale_opcode(image, params, per_row=True)


def apply_scale_per_column(image, params):
    """Apply DNG opcode 13 ScalePerColumn to a 2D or 3D float array."""
    return _scale_opcode(image, params, per_row=False)
