"""DNG LinearRaw direct-page metadata and pixel decoding helpers.

These helpers implement direct stripped/tiled LinearRaw decoding (with optional
BlackLevel/WhiteLevel arrays, black-level deltas, LinearizationTable, ActiveArea
and default crop) for DNG 1.5-1.7 pages that ``tifffile`` can decode.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import struct

import numpy as np


_DNG_TYPE_ASCII = 2
_DNG_TYPE_BYTE = 1
_DNG_TYPE_SHORT = 3
_DNG_TYPE_LONG = 4
_DNG_TYPE_RATIONAL = 5
_DNG_TYPE_SRATIONAL = 10
_DNG_TYPE_FLOAT = 11
_DIRECT_COMPRESSIONS = frozenset((1, 5, 7, 8, 32946, 34892, 52546))

@dataclass(frozen=True)
class DirectLinearDNGInfo:
    page_offset: int
    width: int
    height: int
    samplesperpixel: int
    compression: int
    orientation: int
    black: float
    white: float
    is_memmappable: bool
    dataoffsets: tuple
    byteorder: str
    page_width: int = 0
    page_height: int = 0
    black_levels: tuple = ()
    white_levels: tuple = ()
    black_repeat_dim: tuple = (1, 1)
    black_delta_h: tuple = ()
    black_delta_v: tuple = ()
    linearization_table: tuple = ()
    crop_box: tuple = (0, 0, 0, 0)
    source_dtype: str = 'uint16'

    @property
    def is_uniform_uint16(self) -> bool:
        """Whether this page matches the original fast LinearRaw path."""
        return (
            self.source_dtype == 'uint16'
            and self.compression in (1, 5, 8, 32946)
            and self.samplesperpixel in (1, 3)
            and self.crop_box[:2] == (0, 0)
            and self.crop_box[2:] == (self.page_height, self.page_width)
            and self.black_repeat_dim == (1, 1)
            and not self.linearization_table
            and not self.black_delta_h and not self.black_delta_v
            and all(math.isclose(v, self.black_levels[0], rel_tol=1e-9, abs_tol=1e-9)
                    for v in self.black_levels)
            and all(math.isclose(v, self.white_levels[0], rel_tol=1e-9, abs_tol=1e-9)
                    for v in self.white_levels)
        )



def _page_int(page, attr, tag_code=None):
    tags = getattr(page, 'tags', None) or {}
    if tag_code is not None:
        tag = tags.get(tag_code)
        if tag is not None:
            value = getattr(tag, 'value', tag)
            if isinstance(value, np.ndarray):
                value = value.reshape(-1)[0]
            if isinstance(value, (tuple, list)):
                value = value[0] if value else 0
            return int(value)
    value = getattr(page, attr, 0)
    value = getattr(value, 'value', value)
    if isinstance(value, np.ndarray):
        value = value.reshape(-1)[0]
    if isinstance(value, (tuple, list)):
        value = value[0] if value else 0
    return int(value)



def _tag_type(tag) -> int:
    return int(getattr(tag, 'dtype', 0))


def _tag_count(tag) -> int:
    return int(getattr(tag, 'count', 0) or 0)


def _tag_raw_value(tag):
    value = getattr(tag, 'value', tag)
    if isinstance(value, np.ndarray):
        return value.reshape(-1).tolist()
    if isinstance(value, (bytes, bytearray)):
        return list(value)
    if isinstance(value, (tuple, list)):
        return list(value)
    return [value]



def _tag_numbers(tag):
    if tag is None:
        return None
    tag_type = _tag_type(tag)
    raw = _tag_raw_value(tag)
    if tag_type in (_DNG_TYPE_RATIONAL, _DNG_TYPE_SRATIONAL):
        if len(raw) % 2:
            return None
        values = []
        for numerator, denominator in zip(raw[0::2], raw[1::2]):
            try:
                numerator, denominator = float(numerator), float(denominator)
            except (TypeError, ValueError, OverflowError):
                return None
            if denominator == 0.0 or not math.isfinite(numerator) or not math.isfinite(denominator):
                return None
            value = numerator / denominator
            if not math.isfinite(value):
                return None
            values.append(value)
        return values
    if tag_type not in (1, 3, 4, 6, 8, 9, 11, 12):
        return None
    values = []
    for item in raw:
        try:
            value = float(item)
        except (TypeError, ValueError, OverflowError):
            return None
        if not math.isfinite(value):
            return None
        values.append(value)
    return values


def _tag_lookup(raw_page, root_page, code):
    raw_tags = getattr(raw_page, 'tags', None) or {}
    root_tags = getattr(root_page, 'tags', None) or {}
    tag = raw_tags.get(code)
    return tag if tag is not None else root_tags.get(code)


def _matches_pair(tag, first, second, tol=1e-6):
    if tag is None:
        return True
    values = _tag_numbers(tag)
    return bool(values and len(values) == 2
                and math.isclose(values[0], first, abs_tol=tol)
                and math.isclose(values[1], second, abs_tol=tol))


def _dtype_descriptor(raw_page):
    dtype = np.dtype(raw_page.dtype)
    if dtype.kind == 'u' and dtype.itemsize == 1:
        return 'uint8', 255.0
    if dtype.kind == 'u' and dtype.itemsize == 2:
        return 'uint16', 65535.0
    if dtype.kind == 'f' and dtype.itemsize == 4:
        return 'float32', 1.0
    return None, None


def _parse_black_levels(raw_page, root_page, spp, repeat_dim, white_levels):
    repeat_h, repeat_w = repeat_dim
    total = repeat_h * repeat_w * spp
    tag = _tag_lookup(raw_page, root_page, 50714)
    if tag is None:
        return np.zeros(total, dtype=np.float64)
    values = _tag_numbers(tag)
    if not values:
        return None
    if len(values) == 1:
        flat = np.full(total, values[0], dtype=np.float64)
    elif len(values) == total:
        flat = np.asarray(values, dtype=np.float64)
    elif len(values) == spp and spp > 1:
        flat = np.tile(np.asarray(values, dtype=np.float64), repeat_h * repeat_w)
    else:
        return None
    if np.any(flat < 0.0) or not np.isfinite(flat).all():
        return None
    whites = np.tile(np.asarray(white_levels, dtype=np.float64), repeat_h * repeat_w)
    if np.any(flat >= whites):
        return None
    return flat


def _parse_white_levels(raw_page, root_page, spp, default_white, dtype_name):
    tag = _tag_lookup(raw_page, root_page, 50717)
    if tag is None:
        values = [float(default_white)] * spp
    else:
        raw = _tag_numbers(tag)
        if not raw or len(raw) not in (1, spp):
            return None
        values = [float(raw[0])] * spp if len(raw) == 1 else [float(v) for v in raw]
    if any(not math.isfinite(v) or v <= 0.0 for v in values):
        return None
    if dtype_name == 'uint16' and any(v > 65535.0 for v in values):
        return None
    if dtype_name == 'uint8' and any(v > 65535.0 for v in values):
        return None
    return values


def _parse_black_delta(raw_page, root_page, code, length, spp):
    tag = _tag_lookup(raw_page, root_page, code)
    if tag is None:
        return ()
    values = _tag_numbers(tag)
    if not values:
        return None
    if len(values) == 1:
        return (float(values[0]),)
    if len(values) == length:
        return tuple(float(v) for v in values)
    if len(values) == length * spp:
        return tuple(float(v) for v in values)
    return None


def _parse_linearization_table(raw_page, root_page, dtype_name):
    tag = _tag_lookup(raw_page, root_page, 50712)
    if tag is None:
        return ()
    if dtype_name == 'float32':
        return None
    if _tag_type(tag) not in (_DNG_TYPE_SHORT, _DNG_TYPE_LONG):
        return None
    raw = _tag_raw_value(tag)
    if not raw or len(raw) > 65536:
        return None
    values = []
    for item in raw:
        if isinstance(item, (float, np.floating)):
            if not float(item).is_integer():
                return None
            item = int(item)
        if not isinstance(item, (int, np.integer)):
            return None
        value = int(item)
        if value < 0 or value > 65535:
            return None
        values.append(value)
    return tuple(values)


def _parse_crop_box(raw_page, root_page, width, height):
    active_tag = _tag_lookup(raw_page, root_page, 50829)
    if active_tag is None:
        ay0, ax0, ay1, ax1 = 0, 0, height, width
    else:
        values = _tag_numbers(active_tag)
        if not values or len(values) != 4 or any(not float(v).is_integer() for v in values):
            return None
        ay0, ax0, ay1, ax1 = (int(v) for v in values)
        if not (0 <= ay0 < ay1 <= height and 0 <= ax0 < ax1 <= width):
            return None
    origin_tag = _tag_lookup(raw_page, root_page, 50719)
    origin_x = origin_y = 0
    if origin_tag is not None:
        values = _tag_numbers(origin_tag)
        if not values or len(values) != 2 or not all(math.isfinite(v) for v in values):
            return None
        origin_x, origin_y = int(round(values[0])), int(round(values[1]))
        if origin_x < 0 or origin_y < 0:
            return None
    size_tag = _tag_lookup(raw_page, root_page, 50720)
    if size_tag is not None:
        values = _tag_numbers(size_tag)
        if not values or len(values) != 2 or not all(math.isfinite(v) for v in values):
            return None
        crop_width, crop_height = int(round(values[0])), int(round(values[1]))
    else:
        crop_width, crop_height = (ax1 - ax0) - origin_x, (ay1 - ay0) - origin_y
    if crop_width <= 0 or crop_height <= 0:
        return None
    y0, x0 = ay0 + origin_y, ax0 + origin_x
    y1, x1 = y0 + crop_height, x0 + crop_width
    if not (ay0 <= y0 < y1 <= ay1 and ax0 <= x0 < x1 <= ax1):
        return None
    return y0, x0, y1, x1


def extract_direct_linear_info(tif, root_page, raw_page, *, relaxed: bool = False):
    """Return DirectLinearDNGInfo for a supported LinearRaw page, else None."""
    try:
        photometric = _page_int(raw_page, 'photometric', 262)
        spp = _page_int(raw_page, 'samplesperpixel', 277)
        if photometric != 34892 or spp not in (1, 3):
            return None
        dtype_name, default_white = _dtype_descriptor(raw_page)
        if dtype_name is None:
            return None
        compression = _page_int(raw_page, 'compression', 259)
        if compression not in _DIRECT_COMPRESSIONS:
            return None
        if spp == 3 and _page_int(raw_page, 'planarconfig', 284) != 1:
            return None
        if _tag_lookup(raw_page, root_page, 50830) is not None:
            return None
        if not relaxed and not _matches_pair(_tag_lookup(raw_page, root_page, 50718), 1.0, 1.0):
            return None
        width = int(raw_page.imagewidth)
        height = int(raw_page.imagelength)
        if width <= 0 or height <= 0:
            return None
        repeat_tag = _tag_lookup(raw_page, root_page, 50713)
        if repeat_tag is None:
            repeat_dim = (1, 1)
        else:
            repeat_values = _tag_numbers(repeat_tag)
            if (not repeat_values or len(repeat_values) != 2
                    or any(not float(v).is_integer() or int(v) <= 0 for v in repeat_values)):
                return None
            repeat_dim = (int(repeat_values[0]), int(repeat_values[1]))
        orientation_tag = _tag_lookup(raw_page, root_page, 274)
        if orientation_tag is None:
            orientation = 1
        else:
            orientation_values = _tag_numbers(orientation_tag)
            if not orientation_values or len(orientation_values) != 1:
                return None
            orientation = int(orientation_values[0])
            if orientation not in range(1, 9):
                return None
        white_levels = _parse_white_levels(raw_page, root_page, spp, default_white, dtype_name)
        if white_levels is None:
            return None
        black_levels = _parse_black_levels(raw_page, root_page, spp, repeat_dim, white_levels)
        if black_levels is None:
            return None
        delta_h = _parse_black_delta(raw_page, root_page, 50715, width, spp)
        delta_v = _parse_black_delta(raw_page, root_page, 50716, height, spp)
        if delta_h is None or delta_v is None:
            return None
        lut = _parse_linearization_table(raw_page, root_page, dtype_name)
        if lut is None:
            return None
        crop_box = _parse_crop_box(raw_page, root_page, width, height)
        if crop_box is None:
            return None
        y0, x0, y1, x1 = crop_box
        crop_resized = (y1 - y0, x1 - x0)
        uniform = (
            dtype_name == 'uint16'
            and repeat_dim == (1, 1)
            and not delta_h and not delta_v and not lut
            and crop_box == (0, 0, height, width)
            and len(black_levels) == spp and len(white_levels) == spp
            and all(math.isclose(v, black_levels[0], rel_tol=1e-9, abs_tol=1e-9) for v in black_levels)
            and all(math.isclose(v, white_levels[0], rel_tol=1e-9, abs_tol=1e-9) for v in white_levels)
        )
        is_memmappable = bool(
            uniform and compression == 1 and orientation == 1 and spp == 3
            and float(black_levels[0]) == 0.0 and float(white_levels[0]) == 65535.0
            and not raw_page.is_tiled and not raw_page.is_stk and not raw_page.is_lsm
            and sum(raw_page.databytecounts) == width * height * 6
            and getattr(raw_page, 'axes', '') == 'YXS'
            and np.dtype(np.uint16).newbyteorder(tif.byteorder).isnative
        )
        return DirectLinearDNGInfo(
            page_offset=int(raw_page.offset),
            width=crop_resized[1],
            height=crop_resized[0],
            samplesperpixel=spp,
            compression=compression,
            orientation=orientation,
            black=float(black_levels[0]) if uniform else float(black_levels[0]),
            white=float(white_levels[0]) if uniform else float(white_levels[0]),
            is_memmappable=is_memmappable,
            dataoffsets=tuple(int(o) for o in (getattr(raw_page, 'dataoffsets', ()) or ())),
            byteorder=str(tif.byteorder),
            page_width=width,
            page_height=height,
            black_levels=tuple(float(v) for v in black_levels),
            white_levels=tuple(float(v) for v in white_levels),
            black_repeat_dim=repeat_dim,
            black_delta_h=tuple(float(v) for v in delta_h),
            black_delta_v=tuple(float(v) for v in delta_v),
            linearization_table=tuple(int(v) for v in lut),
            crop_box=tuple(int(v) for v in crop_box),
            source_dtype=dtype_name,
        )
    except (AttributeError, KeyError, TypeError, ValueError, IndexError, struct.error, OverflowError):
        return None


def decode_direct_linear_rgb(raw_page, info: DirectLinearDNGInfo) -> np.ndarray:
    """Decode a supported LinearRaw page into cropped, normalized RGB uint16."""
    arr = raw_page.asarray()
    if not isinstance(arr, np.ndarray):
        raise ValueError("LinearRaw page did not decode to an array")
    spp = info.samplesperpixel
    if arr.ndim == 3 and arr.shape[2] == 1 and spp == 1:
        arr = arr[:, :, 0]
    if spp == 1:
        if arr.ndim != 2:
            raise ValueError("LinearRaw DNG has an unsupported mono layout")
    elif arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("LinearRaw DNG has an unsupported sample layout")
    if arr.shape[0] != info.page_height or arr.shape[1] != info.page_width:
        raise ValueError("LinearRaw DNG page dimensions do not match its header")
    y0, x0, y1, x1 = info.crop_box
    if (y0, x0, y1, x1) != (0, 0, info.page_height, info.page_width):
        arr = arr[y0:y1, x0:x1]
    if info.linearization_table:
        table = np.asarray(info.linearization_table, dtype=np.float64)
        indices = np.clip(np.asarray(arr), 0, table.size - 1)
        values = table[indices]
    else:
        values = np.asarray(arr, dtype=np.float64)
    if values.ndim == 2:
        values = values[:, :, None]
    else:
        values = values.astype(np.float64, copy=False)
    if spp == 1 and values.ndim == 3 and values.shape[2] != 1:
        raise ValueError("LinearRaw DNG has an unsupported mono layout")
    height, width = values.shape[:2]
    repeat_h, repeat_w = info.black_repeat_dim
    black_pattern = np.asarray(info.black_levels, dtype=np.float64).reshape(repeat_h, repeat_w, spp)
    if repeat_h == 1 and repeat_w == 1:
        black = black_pattern.reshape(1, 1, spp)
    else:
        ys = (np.arange(y0, y1) % repeat_h)
        xs = (np.arange(x0, x1) % repeat_w)
        black = black_pattern[ys[:, None], xs[None, :], :]
    if info.black_delta_h:
        delta_h = np.asarray(info.black_delta_h, dtype=np.float64)
        if delta_h.size == info.page_width * spp:
            delta_h = delta_h.reshape(info.page_width, spp)[x0:x1][None, :, :]
        elif delta_h.size == info.page_width:
            delta_h = delta_h[x0:x1].reshape(1, width, 1)
        elif delta_h.size == 1:
            delta_h = delta_h.reshape(1, 1, 1)
        else:
            raise ValueError("Invalid BlackLevelDeltaH length")
        black = black + delta_h
    if info.black_delta_v:
        delta_v = np.asarray(info.black_delta_v, dtype=np.float64)
        if delta_v.size == info.page_height * spp:
            delta_v = delta_v.reshape(info.page_height, spp)[y0:y1][:, None, :]
        elif delta_v.size == info.page_height:
            delta_v = delta_v[y0:y1].reshape(height, 1, 1)
        elif delta_v.size == 1:
            delta_v = delta_v.reshape(1, 1, 1)
        else:
            raise ValueError("Invalid BlackLevelDeltaV length")
        black = black + delta_v
    white = np.asarray(info.white_levels, dtype=np.float64).reshape(1, 1, spp)
    span = white - black
    if np.any(span <= 0.0):
        raise ValueError("Invalid LinearRaw black/white range")
    normalized = (values - black) * (65535.0 / span)
    np.clip(normalized, 0.0, 65535.0, out=normalized)
    np.rint(normalized, out=normalized)
    result = normalized.astype(np.uint16)
    return result[:, :, 0] if spp == 1 else result
