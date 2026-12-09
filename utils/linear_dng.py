"""Camera-linear RAW decoding, display rendering and LinearRaw DNG export.

The image API uses BGR uint16, with black removed and a common sensor white mapped to 65535.
DNG color metadata is always in camera RGB order.
"""
from dataclasses import dataclass
from fractions import Fraction
from io import BytesIO
import math
import os
import struct

import cv2
import numpy as np
from PIL import Image
import rawpy
import tifffile

from core.resource_policy import require_memory
from utils.file_modes import atomic_temp_write
from utils.logging_setup import get_logger

_logger = get_logger(__name__)

_DEVELOP_STRIP_ROWS = 128
_TIFF_SIGNATURES = (b'II*\x00', b'MM\x00*', b'II+\x00', b'MM\x00+')
_RGB_TO_XYZ = np.array([
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
], dtype=np.float64)
_DNG_PROFILE_TYPES = {
    50707: 'B', 50708: 's', 50721: '2i', 50722: '2i', 50723: '2i', 50724: '2i', 50725: '2i', 50726: '2i',
    50727: '2I', 50728: '2I', 50730: '2i', 50778: 'H', 50779: 'H', 50879: 'H', 50931: 's', 50932: 's',
    50934: 's', 50936: 's', 50937: 'I', 50938: 'f', 50939: 'f', 50940: 'f', 50941: 'I', 50942: 's',
    50964: '2i', 50965: '2i', 50981: 'I', 50982: 'f', 51107: 'I', 51108: 'I', 51109: '2i', 51110: 'H',
}
_DNG_TYPE_NUMBERS = {'B': 1, 's': 2, '2i': 10, '2I': 5, 'H': 3, 'I': 4, 'f': 11}
_DNG_ILLUMINANT_CCT = {
    1: 5500.0, 2: 4200.0, 3: 2850.0, 4: 5500.0, 9: 5500.0, 10: 6500.0, 11: 7500.0, 12: 6500.0,
    13: 5000.0, 14: 4200.0, 15: 3450.0, 17: 2850.0, 18: 3200.0, 19: 5500.0, 20: 5500.0, 21: 6500.0,
    22: 7500.0, 23: 5000.0, 24: 3200.0,
}


@dataclass(frozen=True)
class LinearDNGMetadata:
    color_matrix: tuple
    as_shot_neutral: tuple
    camera_make: str = "OpenFocus"
    camera_model: str = "Linear RAW"
    profile_tags: tuple = ()


@dataclass(frozen=True)
class _DirectLinearDNGInfo:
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


def _ensure(cond, msg):
    if not cond:
        raise ValueError(msg)


def _check_cancel(should_cancel, exc_factory):
    if should_cancel is not None and should_cancel():
        raise exc_factory()


def _valid_xtrans(pattern):
    values = np.asarray(pattern, dtype=np.uint8)
    if values.shape != (6, 6):
        return False
    standard = np.array([
        [1, 2, 1, 1, 0, 1], [0, 1, 0, 2, 1, 2], [1, 2, 1, 1, 0, 1],
        [1, 0, 1, 1, 2, 1], [2, 1, 2, 0, 1, 0], [1, 0, 1, 1, 2, 1],
    ], dtype=np.uint8)
    return any(
        np.array_equal(values, np.roll(cand, (y, x), axis=(0, 1)))
        for rot in range(4) for base in (np.rot90(standard, rot),)
        for cand in (base, base[:, ::-1]) for y in range(6) for x in range(6)
    )


def _validate_metadata(metadata):
    _ensure(isinstance(metadata, LinearDNGMetadata), "Expected LinearDNGMetadata")
    try:
        matrix = np.asarray(metadata.color_matrix, dtype=np.float64)
        neutral = np.asarray(metadata.as_shot_neutral, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("Invalid camera color metadata") from exc
    _ensure(matrix.shape == (3, 3) and np.isfinite(matrix).all() and abs(np.linalg.det(matrix)) >= 1e-10,
            "Invalid camera color matrix")
    _ensure(neutral.shape == (3,) and np.isfinite(neutral).all() and not np.any(neutral <= 0),
            "Invalid as-shot neutral")
    _ensure(not np.any(np.abs((matrix @ _RGB_TO_XYZ).sum(axis=1)) < 1e-10),
            "Invalid camera color matrix normalization")
    for value in (metadata.camera_make, metadata.camera_model):
        _ensure(isinstance(value, str) and value.strip() and '\x00' not in value, "Invalid camera identity")
        try:
            value.encode('ascii')
        except UnicodeEncodeError as exc:
            raise ValueError("Camera identity must be ASCII") from exc
    return matrix, neutral


def _validate_image(image):
    _ensure(isinstance(image, np.ndarray) and image.dtype == np.uint16 and image.ndim == 3
            and image.shape[2] == 3 and image.shape[0] > 0 and image.shape[1] > 0,
            "Expected a nonempty BGR uint16 image")


def _canon_cr3_identity(path):
    from utils.raw_exif import _CANON_CR3_UUID, _iter_iso_boxes
    with open(path, 'rb') as stream:
        stream.seek(0, os.SEEK_END)
        file_size = stream.tell()
        for kind, start, end in _iter_iso_boxes(stream, 0, file_size):
            if kind != b'moov':
                continue
            for child, child_start, child_end in _iter_iso_boxes(stream, start, end):
                if child != b'uuid' or child_start + 16 > child_end:
                    continue
                stream.seek(child_start)
                if stream.read(16) != _CANON_CR3_UUID:
                    continue
                for item, payload, item_end in _iter_iso_boxes(stream, child_start + 16, child_end):
                    size = item_end - payload
                    if item != b'CMT1' or not 8 <= size <= 1024 * 1024:
                        continue
                    stream.seek(payload)
                    data = stream.read(size)
                    if data[:4] not in (b'II*\x00', b'MM\x00*'):
                        return None
                    exif = Image.Exif()
                    exif.load(b'Exif\x00\x00' + data)
                    return exif.get(271), exif.get(272)
    return None


def _raf_preview_identity(path):
    with open(path, 'rb') as stream:
        header = stream.read(92)
        if len(header) != 92 or header[:16] != b'FUJIFILMCCD-RAW ':
            return None
        offset, length = int.from_bytes(header[84:88], 'big'), int.from_bytes(header[88:92], 'big')
        size = os.fstat(stream.fileno()).st_size
        if offset < 92 or not 4 <= length <= 16 * 1024 * 1024 or offset + length > size:
            return None
        require_memory(length * 3)
        stream.seek(offset)
        jpeg = stream.read(length)
        if len(jpeg) != length or not jpeg.startswith(b'\xff\xd8'):
            return None
    with Image.open(BytesIO(jpeg)) as preview:
        if preview.format != 'JPEG':
            return None
        exif = preview.getexif()
        return exif.get(271), exif.get(272)


def _raf_header_identity(path):
    from utils.raw_exif import _raf_header_make_model
    with open(path, 'rb') as stream:
        return _raf_header_make_model(stream.read(92))


def _tiff_camera_identity(path):
    from core.image_loader import _RAW_TIFF_MAGICS
    with open(path, 'rb') as stream:
        header = stream.read(8)
        if len(header) != 8 or header[:4] not in _RAW_TIFF_MAGICS:
            return None
        endian, size = '<' if header[:2] == b'II' else '>', os.fstat(stream.fileno()).st_size
        offset = struct.unpack(endian + 'I', header[4:])[0]
        if offset < 8 or offset + 2 > size:
            return None
        stream.seek(offset)
        count = struct.unpack(endian + 'H', stream.read(2))[0]
        if count > 4096 or offset + 2 + count * 12 > size:
            return None
        directory, values = stream.read(count * 12), {}
        for index in range(count):
            tag, field_type, length, data = struct.unpack_from(endian + 'HHI4s', directory, index * 12)
            if tag not in (271, 272) or field_type != 2 or not 0 < length <= 512:
                continue
            if length <= 4:
                value = data[:length]
            else:
                location = struct.unpack(endian + 'I', data)[0]
                if location > size or length > size - location:
                    continue
                stream.seek(location)
                value = stream.read(length)
            values[tag] = value.rstrip(b'\0').decode('ascii').strip()
        return values.get(271), values.get(272)


def _valid_identity(identity):
    if (identity and len(identity) == 2
            and all(isinstance(v, str) and v.strip() and v.isascii() and '\x00' not in v for v in identity)):
        return tuple(v.strip() for v in identity)
    return None


def _camera_identity(path, raw=None):
    def _pil_identity(p):
        with Image.open(p) as image:
            exif = image.getexif()
            return exif.get(271), exif.get(272)

    for probe, caught in (
        (_tiff_camera_identity, (OSError, UnicodeError, ValueError, struct.error)),
        (_pil_identity, (OSError, ValueError, SyntaxError)),
        (_canon_cr3_identity, (OSError, ValueError, SyntaxError, TypeError)),
        (_raf_preview_identity, (OSError, ValueError, SyntaxError, TypeError, struct.error, Image.DecompressionBombError)),
        (_raf_header_identity, (OSError,)),
    ):
        try:
            if valid := _valid_identity(probe(path)):
                return valid
        except caught:
            pass
    return "OpenFocus", "Linear RAW"


def _camera_raw_calibration(path, raw):
    num_colors = getattr(raw, 'num_colors', 3)
    matrix = np.asarray(raw.rgb_xyz_matrix, dtype=np.float64)[:3, :3]
    if num_colors == 1 and (matrix.shape != (3, 3) or not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) < 1e-10):
        matrix = np.linalg.inv(_RGB_TO_XYZ)
    wb = np.asarray(raw.camera_whitebalance, dtype=np.float64)[:3]
    invalid_wb = wb.shape != (3,) or not np.isfinite(wb).all() or np.any(wb <= 0)
    if invalid_wb:
        if num_colors != 1:
            raise ValueError("RAW has no valid camera white balance")
        neutral = (1.0, 1.0, 1.0)
    else:
        neutral = tuple(wb[1] / wb)
    make, model = _camera_identity(path, raw)
    metadata = LinearDNGMetadata(tuple(map(tuple, matrix)), neutral, make, model)
    _validate_metadata(metadata)
    return metadata


def _tag_numbers(tag):
    val = tag.value
    if isinstance(val, np.ndarray):
        val = val.reshape(-1).tolist()
    seq = list(val) if isinstance(val, (tuple, list)) else [val]
    if not seq:
        return []
    if int(tag.dtype) in (5, 10) and len(seq) % 2 == 0:
        nums, dens = seq[0::2], seq[1::2]
        if any(float(d) <= 0 for d in dens):
            return None
        return [float(n) / float(d) for n, d in zip(nums, dens)]
    return [float(v) for v in seq]


def _uniform_tag_scalar(tag, default=None):
    if tag is None:
        return default
    vals = _tag_numbers(tag)
    if vals == []:
        return default
    if not vals or not all(math.isfinite(v) for v in vals):
        return None
    first = vals[0]
    return None if any(not math.isclose(v, first, rel_tol=1e-9, abs_tol=1e-9) for v in vals[1:]) else first


def _tags_match_pair(tag, expected_a: float, expected_b: float) -> bool:
    if tag is None:
        return True
    vals = _tag_numbers(tag)
    return bool(vals and len(vals) == 2
                and math.isclose(vals[0], expected_a, abs_tol=1e-6)
                and math.isclose(vals[1], expected_b, abs_tol=1e-6))


def _extract_direct_linear_info(tif, root_page, raw_page):
    compression = int(raw_page.compression.value)
    if (raw_page.photometric.value != 34892 or raw_page.samplesperpixel not in (1, 3)
            or np.dtype(raw_page.dtype) != np.dtype(np.uint16) or raw_page.is_tiled
            or (raw_page.samplesperpixel == 3 and int(raw_page.planarconfig.value) != 1)
            or compression not in (1, 5, 8, 32946)):
        return None
    raw_tags, root_tags = raw_page.tags, root_page.tags
    if any(code in raw_tags or code in root_tags for code in (50712, 50715, 50716, 50830)):
        return None
    tag = lambda code: raw_tags.get(code) or root_tags.get(code)
    w, h = int(raw_page.imagewidth), int(raw_page.imagelength)
    active, repeat_dim = tag(50829), tag(50713)
    if (not _tags_match_pair(tag(50718), 1.0, 1.0)
            or (active is not None and tuple(active.value) != (0, 0, h, w))
            or not _tags_match_pair(tag(50719), 0.0, 0.0)
            or not _tags_match_pair(tag(50720), float(w), float(h))
            or (repeat_dim is not None and tuple(repeat_dim.value) != (1, 1))):
        return None
    black = _uniform_tag_scalar(tag(50714), 0.0)
    white = _uniform_tag_scalar(tag(50717), 65535.0)
    if black is None or white is None or not (0.0 <= black < white <= 65535.0):
        return None
    orient_tag = tag(274)
    orientation = int(orient_tag.value) if orient_tag is not None else 1
    if orientation not in range(1, 9):
        return None
    dataoffsets = tuple(int(o) for o in (getattr(raw_page, 'dataoffsets', ()) or ()))
    is_memmappable = bool(
        raw_page.is_memmappable and compression == 1 and orientation == 1 and raw_page.samplesperpixel == 3
        and float(black) == 0.0 and float(white) == 65535.0 and not raw_page.is_stk and not raw_page.is_lsm
        and sum(raw_page.databytecounts) == w * h * 6 and getattr(raw_page, 'axes', '') == 'YXS'
        and np.dtype(np.uint16).newbyteorder(tif.byteorder).isnative
    )
    return _DirectLinearDNGInfo(
        page_offset=int(raw_page.offset), width=w, height=h, samplesperpixel=int(raw_page.samplesperpixel),
        compression=compression, orientation=orientation, black=float(black), white=float(white),
        is_memmappable=is_memmappable, dataoffsets=dataoffsets, byteorder=str(tif.byteorder),
    )


def _read_linear_dng_header_from_tif(tif):
    """Read DNG calibration metadata and optional direct-read info from open TiffFile."""
    top_pages = list(tif.pages)
    _ensure(top_pages, "Empty DNG file")
    full_top = [p for p in top_pages if not getattr(p, 'is_reduced', False)]
    _ensure(not (len(top_pages) > 1 and len(full_top) != 1), "Unsupported DNG with multiple image directories")
    page = full_top[0] if (len(full_top) == 1 and 50706 in full_top[0].tags) else top_pages[0]
    tags = page.tags
    sub_pages = [c for top in top_pages if top.pages for c in top.pages]
    _ensure(not any(child.pages for child in sub_pages), "Unsupported DNG with nested SubIFDs")
    _ensure(not any(code in child.tags for child in sub_pages for code in _DNG_PROFILE_TYPES),
            "Unsupported DNG: color profile tags in SubIFDs")
    pages = top_pages + sub_pages
    candidate_raw = [
        p for p in pages
        if (p.photometric.value == 34892 and p.samplesperpixel in (1, 3))
        or (p.photometric.value in (32803, 1) and p.samplesperpixel == 1)
    ]
    raw_pages = [p for p in candidate_raw if not getattr(p, 'is_reduced', False)] or candidate_raw
    _ensure(len(raw_pages) == 1 and 50706 in tags, "Unsupported DNG: expected one LinearRaw or CFA image")
    raw_page = raw_pages[0]
    if raw_page.photometric.value == 32803:
        raw_tags = raw_page.tags
        dimensions, pattern = raw_tags.get(33421), raw_tags.get(33422)
        planes, layout = tags.get(50710) or raw_tags.get(50710), tags.get(50711) or raw_tags.get(50711)
        dims = tuple(dimensions.value) if dimensions is not None else ()
        values = tuple(pattern.value) if pattern is not None else ()
        mono_cfa = (dimensions is None and pattern is None) or (dims == (1, 1) and len(values) == 1)
        bayer = dims == (2, 2) and values in ((0, 1, 1, 2), (1, 0, 2, 1), (1, 2, 0, 1), (2, 1, 1, 0))
        xtrans = dims == (6, 6) and len(values) == 36 and _valid_xtrans(np.asarray(values).reshape(6, 6))
        _ensure((mono_cfa or bayer or xtrans)
                and (mono_cfa or planes is None or tuple(planes.value) == (0, 1, 2))
                and (layout is None or layout.value == 1),
                "Unsupported DNG CFA: expected RGB Bayer, X-Trans, or monochrome")
    version = tuple(tags[50706].value)
    _ensure(len(version) >= 2 and version >= (1, 0, 0, 0), "Invalid DNG version")
    unsupported = {
        50831: 'as-shot ICC profile', 50832: 'as-shot pre-profile matrix',
        50833: 'current ICC profile', 50834: 'current pre-profile matrix',
        51008: 'raw processing opcode list', 51009: 'raw processing opcode list', 51022: 'raw processing opcode list',
    }
    for directory in pages:
        for code, description in unsupported.items():
            _ensure(code not in directory.tags, f"Unsupported DNG: {description} (tag {code})")
        if (ref_tag := directory.tags.get(50879)) is not None:
            _ensure(int(ref_tag.dtype) == _DNG_TYPE_NUMBERS['H'] and ref_tag.count == 1 and int(ref_tag.value) == 0,
                    "Unsupported DNG: colorimetric reference (tag 50879)")
    _ensure(tags.get(50941) is None or tags[50941].value in (0, 1),
            "DNG profile embedding policy does not permit profile copying")
    profile = []
    for code, dtype in _DNG_PROFILE_TYPES.items():
        if (tag := tags.get(code)) is None:
            continue
        _ensure(int(tag.dtype) == _DNG_TYPE_NUMBERS[dtype], f"Unsupported DNG profile tag {code} datatype")
        value = tag.value
        if isinstance(value, np.ndarray):
            value = tuple(value.reshape(-1).tolist())
        elif isinstance(value, (list, tuple, bytes, bytearray)):
            value = tuple(value)
        _ensure(dtype != 'f' or np.isfinite(np.asarray(value)).all(), f"Invalid DNG profile tag {code}")
        if dtype in ('2i', '2I'):
            values = np.asarray(value).reshape(-1)
            _ensure(values.size == tag.count * 2 and not np.any(values[1::2] <= 0),
                    f"Invalid DNG profile rational tag {code}")
        _ensure(code not in (50721, 50722, 50723, 50724, 50725, 50726, 50964, 50965) or tag.count == 9,
                f"Invalid DNG profile matrix tag {code}")
        _ensure(code not in (50727, 50728) or tag.count == 3, f"Invalid DNG profile color tag {code}")
        profile.append((code, dtype, tag.count, value))
    _ensure((50722 in tags) == (50779 in tags), "Incomplete DNG second illuminant profile")
    for dims_code, data_codes in ((50937, (50938, 50939)), (50981, (50982,))):
        if dims_code in tags:
            dims = tuple(tags[dims_code].value)
            _ensure(len(dims) == 3 and all(d > 0 for d in dims),
                    f"Invalid DNG profile table dimensions (tag {dims_code})")
            expected = math.prod(dims) * 3
            _ensure(data_codes[0] in tags and not any(c in tags and tags[c].count != expected for c in data_codes),
                    f"Incomplete DNG profile table (tag {dims_code})")
        else:
            _ensure(not any(code in tags for code in data_codes),
                    f"Missing DNG profile table dimensions (tag {dims_code})")

    def rational_values(tag_number, count, dtype):
        tag = tags.get(tag_number)
        _ensure(tag is not None and int(tag.dtype) == dtype, f"Missing or invalid DNG calibration tag {tag_number}")
        values = np.asarray(tag.value).reshape(-1)
        _ensure(values.size == count * 2, f"Invalid DNG calibration rational count in tag {tag_number}")
        numerator, denominator = values[::2].astype(np.float64), values[1::2].astype(np.float64)
        _ensure(not np.any(denominator <= 0), f"Invalid DNG calibration denominator in tag {tag_number}")
        return numerator / denominator

    illuminant, second = tags.get(50778), tags.get(50779)
    if (illuminant is not None and illuminant.value == 21) or (50721 in tags and illuminant is None and 50722 not in tags):
        matrix = rational_values(50721, 9, 10).reshape(3, 3)
    elif second is not None and second.value == 21:
        matrix = rational_values(50722, 9, 10).reshape(3, 3)
    elif 50721 in tags and 50722 in tags:
        m1, m2 = rational_values(50721, 9, 10).reshape(3, 3), rational_values(50722, 9, 10).reshape(3, 3)
        t1 = _DNG_ILLUMINANT_CCT.get(int(illuminant.value) if illuminant is not None else 21, 5500.0)
        t2 = _DNG_ILLUMINANT_CCT.get(int(second.value) if second is not None else 21, 6500.0)
        if abs(t1 - t2) < 1e-6:
            matrix = m1
        else:
            inv1, inv2 = 1.0 / t1, 1.0 / t2
            weight = max(0.0, min(1.0, (1.0 / 6500.0 - inv1) / (inv2 - inv1)))
            matrix = (1.0 - weight) * m1 + weight * m2
    elif 50721 in tags:
        matrix = rational_values(50721, 9, 10).reshape(3, 3)
    elif raw_page.samplesperpixel == 1:
        matrix = np.linalg.inv(_RGB_TO_XYZ)
    else:
        raise ValueError("Unsupported DNG profile: a color matrix is required for preview")

    if 50728 in tags:
        neutral = rational_values(50728, 3, 5)
    elif 50729 in tags:
        dtype_code = int(tags[50729].dtype)
        wx, wy = rational_values(50729, 2, dtype_code if dtype_code in (5, 10) else 5)
        _ensure(wy > 0 and wx > 0 and wx + wy < 1.0, "Invalid DNG AsShotWhiteXY chromaticity (tag 50729)")
        neutral = matrix @ np.array([wx / wy, 1.0, (1.0 - wx - wy) / wy], dtype=np.float64)
        if neutral[1] > 0:
            neutral = neutral / neutral[1]
    elif raw_page.samplesperpixel == 1:
        neutral = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    else:
        raise ValueError("Missing DNG as-shot neutral calibration (tag 50728/50729)")

    make_tag, model_tag = tags.get(271) or raw_page.tags.get(271), tags.get(272) or raw_page.tags.get(272)
    unique_tag = tags.get(50708) or raw_page.tags.get(50708)
    make_val = make_tag.value if make_tag is not None else None
    model_val = model_tag.value if model_tag is not None else (unique_tag.value if unique_tag is not None else None)
    if not make_val and unique_tag is not None and isinstance(unique_tag.value, str) and unique_tag.value.strip():
        make_val = unique_tag.value.strip().split()[0]
    _ensure(make_val and model_val, "LinearRaw DNG is missing camera identity")
    unique_val = unique_tag.value if unique_tag is not None and unique_tag.value else model_val
    simple = (
        {code for code, _, _, _ in profile} <= {50707, 50708, 50721, 50728, 50778}
        and (50707 not in tags or tuple(tags[50707].value) == (1, 1, 0, 0))
        and unique_val == model_val and version <= (1, 4, 0, 0)
    )
    metadata = LinearDNGMetadata(tuple(map(tuple, matrix)), tuple(neutral), make_val, model_val, () if simple else tuple(profile))
    _validate_metadata(metadata)
    return metadata, _extract_direct_linear_info(tif, page, raw_page)


def _linear_dng_calibration(path):
    with tifffile.TiffFile(path) as tif:
        return _read_linear_dng_header_from_tif(tif)[0]


def is_dng_file(path):
    """Whether ``path`` is a DNG, judged from its TIFF header before invoking tifffile."""
    try:
        with open(path, 'rb') as stream:
            if stream.read(4) not in _TIFF_SIGNATURES:
                return False
        with tifffile.TiffFile(path) as tif:
            return bool(tif.is_dng)
    except (OSError, ValueError, struct.error, tifffile.TiffFileError):
        return False


def _build_linear_lut(black, white):
    span = max(1.0, float(white) - float(black))
    return np.minimum(np.rint(np.maximum(np.arange(65536, dtype=np.float64) - float(black), 0.0) * (65535.0 / span)), 65535).astype(np.uint16)


def _apply_lut_as_bgr(rgb, lut):
    if (isinstance(rgb, np.ndarray) and rgb.dtype == np.uint16 and rgb.ndim == 3 and rgb.shape[2] == 3
            and rgb.flags.c_contiguous and rgb.flags.writeable
            and isinstance(lut, np.ndarray) and lut.dtype == np.uint16 and lut.shape == (65536,) and lut.flags.c_contiguous):
        from core._native import load_native
        native = load_native()
        if (lut_fn := getattr(native, 'of_lut_swap_bgr_u16', None) if native is not None else None) is not None:
            lut_fn(rgb, rgb, lut, 0, -1, min(4, os.cpu_count() or 1))
            return True
    from utils.image_utils import _load_image_kernels
    kernels = _load_image_kernels()
    return False if kernels is None else (
        kernels.run_image_bands(rgb.shape[0], 128, kernels.apply_lut_exchange_red_blue_rows, rgb, lut, workers=1) is not None
    )


def _apply_lut_bands(arr, lut, is_bgr, should_cancel=None):
    from core.raw_develop import _check_develop_cancel
    if not arr.flags.writeable:
        return lut[arr], is_bgr
    if not is_bgr and arr.ndim == 3 and arr.flags.c_contiguous:
        is_bgr = _apply_lut_as_bgr(arr, lut)
    if not is_bgr:
        band_rows = max(1, (4 << 20) // max(1, arr.shape[1] * 6))
        for start in range(0, arr.shape[0], band_rows):
            _check_develop_cancel(should_cancel)
            stop = min(arr.shape[0], start + band_rows)
            arr[start:stop] = lut[arr[start:stop]]
    return arr, is_bgr


def _to_bgr_u16(arr):
    if arr.flags.c_contiguous and arr.flags.writeable:
        from core.image_loader import _exchange_red_blue
        _exchange_red_blue(arr)
        return arr
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def _load_linear_dng_direct(path, scale_factor, before_decode, should_cancel):
    from core.raw_develop import _check_develop_cancel
    _check_develop_cancel(should_cancel)
    try:
        with open(path, 'rb') as stream:
            if stream.read(4) not in _TIFF_SIGNATURES:
                return None, None, False
    except OSError:
        return None, None, False
    with tifffile.TiffFile(path) as tif:
        if not tif.is_dng:
            if os.path.splitext(os.fspath(path))[1].lower() == '.dng':
                raise ValueError("Invalid DNG: DNGVersion tag is missing or unreadable")
            return None, None, False
        dng_metadata, direct_info = _read_linear_dng_header_from_tif(tif)
        if direct_info is None:
            return dng_metadata, None, True
        from core.resource_policy import raw_decode_bytes
        if before_decode is not None:
            before_decode(direct_info.width, direct_info.height)
        output_width, output_height = direct_info.width, direct_info.height
        if direct_info.orientation in (5, 6, 7, 8):
            output_width, output_height = output_height, output_width
        target_size = (max(1, int(output_width * scale_factor)), max(1, int(output_height * scale_factor)))
        raw_bytes = direct_info.width * direct_info.height * direct_info.samplesperpixel * 2
        target_bytes = target_size[0] * target_size[1] * 6
        require_memory(max(
            raw_decode_bytes(direct_info.width, direct_info.height, target_bytes, os.path.getsize(path), linear_direct=True),
            raw_bytes + target_bytes,
        ))
        _check_develop_cancel(should_cancel)
        raw_page = next((p for p in (list(tif.pages) + [c for tp in tif.pages for c in (tp.pages or ())])
                         if int(p.offset) == direct_info.page_offset), None)
        if raw_page is None:
            return dng_metadata, None, True
        try:
            arr = raw_page.asarray()
        except (ImportError, OSError, ValueError, RuntimeError, tifffile.TiffFileError, struct.error):
            return dng_metadata, None, True
    _check_cancel(should_cancel, lambda: _check_develop_cancel(should_cancel))
    if arr.dtype != np.uint16 or not arr.dtype.isnative or not arr.flags.c_contiguous or not arr.flags.writeable:
        arr = np.ascontiguousarray(arr, dtype=np.uint16)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    elif arr.ndim != 2 and (arr.ndim != 3 or arr.shape[2] != 3):
        raise ValueError("LinearRaw DNG has an unsupported sample layout")
    is_bgr = False
    if direct_info.black != 0.0 or direct_info.white != 65535.0:
        arr, is_bgr = _apply_lut_bands(arr, _build_linear_lut(direct_info.black, direct_info.white), is_bgr)
    if arr.ndim == 2:
        arr, is_bgr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR), True
    if direct_info.orientation != 1:
        from core.image_loader import _apply_orientation_value
        arr = _apply_orientation_value(arr, direct_info.orientation)
    if scale_factor != 1 and (arr.shape[1], arr.shape[0]) != target_size:
        arr = cv2.resize(arr, target_size, interpolation=cv2.INTER_AREA)
    return dng_metadata, (arr if is_bgr else _to_bgr_u16(arr)), True


def load_linear_raw(path, scale_factor=1.0, *, before_decode=None, develop_settings=None,
                    should_cancel=None, use_implicit_default=False):
    """Decode an oriented RAW into black-corrected, camera-linear BGR."""
    _ensure(math.isfinite(scale_factor) and 0 < scale_factor <= 1, "scale_factor must be in (0, 1]")
    dng_metadata, direct_bgr, is_dng = _load_linear_dng_direct(path, scale_factor, before_decode, should_cancel)
    if direct_bgr is not None:
        return direct_bgr, dng_metadata
    _ensure(is_dng or os.path.splitext(os.fspath(path))[1].lower() != '.dng',
            "Invalid DNG: DNGVersion tag is missing or unreadable")
    from core.raw_develop import (
        RawDevelopSettings, _check_develop_cancel, build_linear_rawpy_postprocess_kwargs,
        load_raw_develop_settings, open_raw_with_dng_fallback,
    )
    fallback_cfg = (develop_settings.normalized() if isinstance(develop_settings, RawDevelopSettings)
                    else load_raw_develop_settings())
    try:
        with open_raw_with_dng_fallback(path, fallback_cfg, rawpy_module=rawpy, should_cancel=should_cancel) as (raw, opened_path):
            from core.resource_policy import raw_decode_bytes, raw_sensor_shape
            sizes = raw.sizes
            height, width = raw_sensor_shape(sizes)
            aspect = float(sizes.pixel_aspect)
            if before_decode is not None:
                before_decode(width, height)
            # RawPy sensor properties implicitly unpack, so admit before inspecting mosaic.
            require_memory(width * height * 8)
            _check_develop_cancel(should_cancel)
            raw.unpack()
            _check_develop_cancel(should_cancel)
            pattern = raw.raw_pattern if raw.raw_type == rawpy.RawType.Flat else None
            half_size = (scale_factor <= 0.5 and pattern is not None and np.shape(pattern) == (2, 2)
                         and sizes.width % 2 == 0 and sizes.height % 2 == 0)
            output_width, output_height = sizes.width, sizes.height
            if aspect < 1:
                output_height = round(output_height / aspect)
            elif aspect > 1:
                output_width = round(output_width * aspect)
            if sizes.flip in (4, 5, 6, 7):
                output_width, output_height = output_height, output_width
            target_size = (max(1, int(output_width * scale_factor)), max(1, int(output_height * scale_factor)))
            if half_size:
                require_memory(width * height * 4 + ((output_width + 1) // 2) * ((output_height + 1) // 2) * 6)
            else:
                full_output = max(1, int(output_width)) * max(1, int(output_height)) * 6
                decode_bytes = raw_decode_bytes(width, height, full_output, os.path.getsize(path))
                require_memory(decode_bytes)
            _ensure(raw.num_colors in (1, 3), "Only monochrome or three-color RAW files are supported")
            if dng_metadata is not None:
                _ensure(raw.raw_type in (rawpy.RawType.Stack, rawpy.RawType.Flat),
                        "Unsupported DNG: expected LinearRaw, monochrome, or Bayer CFA pixels")
                metadata = dng_metadata
            else:
                metadata = _camera_raw_calibration(opened_path, raw)
            black = np.asarray(raw.black_level_per_channel, dtype=np.float64)
            _ensure(black.size >= (1 if raw.num_colors == 1 else 3) and np.isfinite(black).all() and not np.any(black < 0),
                    "Invalid RAW black level")
            white = float(raw.white_level) - float((black[:1] if raw.num_colors == 1 else black).min())
            _ensure(math.isfinite(white) and 0 < white <= 65535, "Invalid RAW white level")
            effective_settings = (None if (use_implicit_default or not isinstance(develop_settings, RawDevelopSettings))
                                  and fallback_cfg.is_default() else fallback_cfg)
            post_kwargs = build_linear_rawpy_postprocess_kwargs(effective_settings, half_size=half_size, rawpy_module=rawpy)
            from core.raw_native_demosaic import develop_linear_ahd
            _check_develop_cancel(should_cancel)
            rgb = develop_linear_ahd(
                raw, opened_path, post_kwargs, lambda: raw.postprocess(**post_kwargs),
                camera=(metadata.camera_make, metadata.camera_model), is_dng=dng_metadata is not None,
                rawpy_module=rawpy, admit_check=lambda extra: require_memory((0 if half_size else decode_bytes) + extra),
            )
    except (rawpy.LibRawFileUnsupportedError, rawpy.LibRawDataError) as exc:
        if is_dng:
            raise ValueError(f"Unsupported compressed or unreadable DNG ({os.fspath(path)}): {exc}") from exc
        raise
    _check_develop_cancel(should_cancel)
    _ensure(rgb.dtype == np.uint16, "LibRaw returned an unsupported image")
    if rgb.ndim == 2 or (rgb.ndim == 3 and rgb.shape[2] == 1):
        rgb, mono_bgr = cv2.cvtColor(rgb if rgb.ndim == 2 else rgb[:, :, 0], cv2.COLOR_GRAY2BGR), True
    elif rgb.ndim == 3 and rgb.shape[2] == 3:
        mono_bgr = False
    else:
        raise ValueError("LibRaw returned an unsupported image")
    band_rows = max(1, (4 << 20) // max(1, rgb.shape[1] * 6))
    resize_width, resize_height = (target_size if half_size else
                                   (max(1, int(rgb.shape[1] * scale_factor)), max(1, int(rgb.shape[0] * scale_factor))))
    need_resize = scale_factor != 1 and (rgb.shape[1], rgb.shape[0]) != (resize_width, resize_height)
    resize_bytes = resize_width * resize_height * 6 if need_resize else 0
    post_scratch = min(rgb.shape[0], band_rows) * rgb.shape[1] * 6 + 65536 * 10 + resize_bytes
    if not (rgb.flags.c_contiguous and rgb.flags.writeable):
        post_scratch = max(post_scratch, rgb.nbytes + resize_bytes + 65536 * 10)
    require_memory(post_scratch)
    is_bgr = mono_bgr
    if white != 65535:
        rgb, is_bgr = _apply_lut_bands(rgb, _build_linear_lut(0.0, white), is_bgr, should_cancel)
    _check_develop_cancel(should_cancel)
    if need_resize:
        rgb = cv2.resize(rgb, (resize_width, resize_height), interpolation=cv2.INTER_AREA)
    return (rgb if is_bgr else _to_bgr_u16(rgb)), metadata


def develop_linear(linear_bgr, metadata, *, develop_settings=None,
                   workers=min(8, os.cpu_count() or 1), should_cancel=None):
    """Render camera-linear pixels. A caller may lend workers within RAM admission."""
    cancel = lambda: _check_cancel(should_cancel, lambda: InterruptedError('RAW development cancelled'))
    cancel()
    _validate_image(linear_bgr)
    matrix, neutral = _validate_metadata(metadata)
    conversion = matrix @ _RGB_TO_XYZ
    conversion = np.linalg.inv(conversion / conversion.sum(axis=1)[:, None])
    wb = 1.0 / neutral
    wb /= wb.min()
    gain = 1.0
    if develop_settings is not None:
        from core.raw_develop import RawDevelopSettings, compute_custom_wb_multipliers
        cfg = (develop_settings.normalized() if isinstance(develop_settings, RawDevelopSettings)
               else RawDevelopSettings.from_dict(develop_settings))
        if cfg.wb_mode == "custom":
            wb = wb * np.asarray(compute_custom_wb_multipliers(cfg.wb_temp_shift, cfg.wb_tint_shift)[:3], dtype=np.float64)
            wb /= wb.min()
        if abs(cfg.exposure_ev) > 1e-6:
            gain = float(2.0 ** cfg.exposure_ev)
    height = linear_bgr.shape[0]
    scale = (wb * (gain / 65535.0)).astype(np.float32)
    conversion_f32 = np.ascontiguousarray(conversion, dtype=np.float32)
    strip_bytes = min(_DEVELOP_STRIP_ROWS, height) * linear_bgr.shape[1] * 80
    budget = require_memory(linear_bgr.nbytes + strip_bytes)

    from core._native import load_native
    native = load_native()
    if (native_develop := getattr(native, 'of_develop_linear_u16', None) if native is not None else None) is not None:
        eff_workers = (1 if height <= _DEVELOP_STRIP_ROWS else
                       min(max(1, int(workers or 1)), max(1, (budget - linear_bgr.nbytes) // max(1, strip_bytes))))
        result = np.empty(linear_bgr.shape, dtype=np.uint16)
        chunk_rows = height if should_cancel is None else max(256, (height + 7) // 8)
        for start in range(0, height, chunk_rows):
            cancel()
            native_develop(linear_bgr, result, scale, conversion_f32, start, min(height, start + chunk_rows), True, True, eff_workers)
        cancel()
        return result

    strips = range(0, height, _DEVELOP_STRIP_ROWS)
    workers = min(max(1, workers), 8, len(strips), max(1, (budget - linear_bgr.nbytes) // strip_bytes))
    if len(strips) < 4 or (height * linear_bgr.shape[1]) <= 8192:
        workers = 1
    result = np.empty_like(linear_bgr)

    def develop_strip(start):
        rgb = linear_bgr[start:min(start + _DEVELOP_STRIP_ROWS, height), :, ::-1].astype(np.float32)
        rgb *= scale
        rgb = cv2.transform(rgb, conversion_f32)
        np.maximum(rgb, 0, out=rgb)
        low = rgb <= 0.0031308
        linear_part = 12.92 * rgb[low]
        np.power(rgb, 1.0 / 2.4, out=rgb)
        rgb *= 1.055
        rgb -= 0.055
        rgb[low] = linear_part
        np.clip(rgb, 0, 1, out=rgb)
        rgb *= 65535
        np.rint(rgb, out=rgb)
        result[start:min(start + _DEVELOP_STRIP_ROWS, height)] = rgb[:, :, ::-1]

    if workers == 1:
        for start in strips:
            cancel()
            develop_strip(start)
    else:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix='openfocus-develop') as pool:
            for first in range(0, len(strips), workers):
                cancel()
                for _ in pool.map(develop_strip, strips[first:first + workers]):
                    pass
    cancel()
    return result


def _rationals(values, signed=False):
    result, limit = [], 2147483647 if signed else 4294967295
    for value in values:
        fraction = Fraction(float(value)).limit_denominator(1000000)
        if abs(fraction.numerator) > limit or fraction.denominator > limit:
            raise ValueError("Color metadata is outside DNG rational range")
        result.extend((fraction.numerator, fraction.denominator))
    return tuple(result)


# IFD0 identity/resolution/Software tags always come from the DNG writer
# itself; the same tags in source EXIF would duplicate or contradict them.
_DNG_EXIF_IFD0_DROP = frozenset((271, 272, 274, 282, 283, 296, 305))
_DNG_EXIF_MAX_BYTES = 4 * 1024 * 1024
_DNG_EXIF_TYPES = {
    1: ("B", "<u1"), 3: ("H", "<u2"), 4: ("I", "<u4"), 5: ("2I", "<u4"),
    6: ("b", "<i1"), 7: ("B", "<u1"), 8: ("h", "<i2"), 9: ("i", "<i4"),
    10: ("2i", "<i4"), 11: ("f", "<f4"), 12: ("d", "<f8"), 13: ("I", "<u4"),
}
_DNG_EXIF_TYPE_SIZES = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8,
                        11: 4, 12: 8, 13: 4, 16: 8, 17: 8, 18: 8}


def _dng_exif_flat_tag(code, typ, count, raw):
    """One sanitized IFD0 EXIF entry as a tifffile extratag, or None."""
    if not count or len(raw) != _DNG_EXIF_TYPE_SIZES.get(typ, -1) * count:
        return None
    if typ == 2:
        try:
            return (code, "s", 0, raw.split(b"\0", 1)[0].decode("ascii"), False)
        except UnicodeDecodeError:
            return None
    spec = _DNG_EXIF_TYPES.get(typ)
    if spec is None:
        return None
    dtype, fmt = spec
    values = np.frombuffer(raw, dtype=np.dtype(fmt)).tolist()
    if typ not in (5, 10) and count == 1:
        values = values[0]
    else:
        values = tuple(values)
    return (code, dtype, count, values, False)


def _dng_exif_parts(exif):
    """Split sanitized source EXIF into flat IFD0 tags and nested IFD entries.

    Export pixels are re-oriented and resampled, so only the export-safe
    subset shared with TIFF/PNG exports is carried: capture date/time,
    exposure, lens and GPS. Unparsable metadata yields no tags instead of
    failing a pixel export.
    """
    if not exif or len(exif) > 16 * 1024 * 1024:
        return [], {}
    try:
        from utils.image_utils import _exif_tiff_entries, export_exif

        meta = export_exif(exif)
        if meta is None:
            return [], {}
        entries = _exif_tiff_entries(meta)
        flat, nested, total = [], {}, 0
        for code, (typ, count, value) in sorted(entries.items()):
            if code in _DNG_EXIF_IFD0_DROP:
                continue
            if isinstance(value, dict):
                nested[code] = value
                total += sum(len(item[2]) for item in value.values() if isinstance(item[2], bytes))
            elif (tag := _dng_exif_flat_tag(code, typ, count, value)) is not None:
                flat.append(tag)
                total += len(value)
    except (ImportError, EOFError, IndexError, KeyError, OverflowError, OSError,
            struct.error, SyntaxError, TypeError, ValueError):
        _logger.debug("DNG export skipped unparsable source EXIF", exc_info=True)
        return [], {}
    return ([], {}) if total > _DNG_EXIF_MAX_BYTES else (flat, nested)


def _attach_dng_exif_ifds(path, nested):
    """Append a replacement first IFD carrying EXIF/GPS pointers.

    tifffile refuses to write the 34665/34853 pointer tags it cannot
    synthesize, so the finished file gains a new first IFD whose entries
    copy the originals plus those pointers; pixel strips never move and
    the header is repointed. Best effort: an unexpected layout leaves the
    plain DNG intact instead of failing the export.
    """
    if not nested:
        return False
    try:
        from utils.image_utils import _pack_tiff_directory

        with open(path, "r+b") as fh:
            header = fh.read(16)
            if header[:2] != b"II":
                return False
            big = header[:4] == b"II+\0"
            first = struct.unpack_from("<Q" if big else "<I", header, 8 if big else 4)[0]
            count_size, entry_size = (8, 20) if big else (2, 12)
            fh.seek(first)
            count = struct.unpack("<Q" if big else "<H", fh.read(count_size))[0]
            if not 0 < count <= 1024:
                return False
            entries = {}
            for index in range(count):
                fh.seek(first + count_size + index * entry_size)
                record = fh.read(entry_size)
                if len(record) != entry_size:
                    return False
                if big:
                    tag, typ, n = struct.unpack_from("<HHQ", record)
                    field = record[12:]
                else:
                    tag, typ, n = struct.unpack_from("<HHI", record)
                    field = record[8:]
                size = _DNG_EXIF_TYPE_SIZES.get(typ, -1) * n
                if size < 0:
                    return False
                if size > len(field):
                    fh.seek(struct.unpack("<Q" if big else "<I", field)[0])
                    value = fh.read(size)
                    if len(value) != size:
                        return False
                else:
                    value = field[:size]
                entries[tag] = (typ, n, value)
            for code, sub in nested.items():
                entries[code] = (4, 1, sub)
            size = os.fstat(fh.fileno()).st_size
            padding = (-size) % 8
            packed, _next = _pack_tiff_directory(entries, size + padding, big)
            if not big and size + padding + len(packed) >= 2**32:
                return False
            fh.seek(size)
            fh.write(b"\0" * padding)
            fh.write(packed)
            fh.seek(8 if big else 4)
            fh.write(struct.pack("<Q" if big else "<I", size + padding))
        return True
    except (ImportError, IndexError, KeyError, OverflowError, OSError,
            struct.error, TypeError, ValueError):
        _logger.debug("DNG EXIF IFD attach failed; keeping the plain DNG", exc_info=True)
        return False


def _source_exif_bytes(source):
    """Sanitized EXIF of one source frame, read without decoding pixels."""
    try:
        from core.image_loader import _read_exif_bytes

        return _read_exif_bytes(os.fspath(source)) or b""
    except (ImportError, OSError, TypeError, ValueError):
        _logger.debug("DNG conversion could not read source EXIF", exc_info=True)
        return b""


def _normalize_dng_compression(compression):
    if compression is None or compression in (1, "1"):
        return None
    if isinstance(compression, str) and compression.strip().lower() in ("", "none", "uncompressed"):
        return None
    raise ValueError(
        f"Unsupported 16-bit Linear DNG compression: {compression!r}; "
        "DNG requires uncompressed (Compression=1) for 16-bit integer images"
    )


def _write_linear_dng_atomic(path, linear_bgr, metadata, *, should_cancel=None,
                             px_size_um=None, display_preview=None, compression=None, exif=b""):
    """Write the DNG payload and replace the destination atomically."""
    _normalize_dng_compression(compression)
    _validate_image(linear_bgr)
    matrix, neutral = _validate_metadata(metadata)
    matrix_values, neutral_values = _rationals(matrix.flat, signed=True), _rationals(neutral)
    if any(neutral_values[i] == 0 for i in range(0, 6, 2)):
        raise ValueError("As-shot neutral cannot be represented in DNG")
    resolution = None
    if px_size_um is not None:
        try:
            px_size_um = float(px_size_um)
        except (TypeError, ValueError) as exc:
            raise ValueError("Invalid physical pixel size") from exc
        if not math.isfinite(px_size_um) or not 1e-4 <= px_size_um <= 1e3:
            raise ValueError("Physical pixel size is outside the DNG calibration range")
        pixels_per_cm = 1e4 / px_size_um
        resolution = (pixels_per_cm, pixels_per_cm)
    tags = [
        (271, 's', 0, metadata.camera_make, False), (272, 's', 0, metadata.camera_model, False),
        (274, 'H', 1, 1, False), (50706, 'B', 4, (1, 4, 0, 0), False), (50707, 'B', 4, (1, 1, 0, 0), False),
        (50708, 's', 0, metadata.camera_model, False), (50713, 'H', 2, (1, 1), False),
        (50714, '2I', 3, (0, 1, 0, 1, 0, 1), False), (50717, 'I', 3, (65535, 65535, 65535), False),
        (50721, '2i', 9, matrix_values, False), (50728, '2I', 3, neutral_values, False), (50778, 'H', 1, 21, False),
    ]
    if metadata.profile_tags:
        tags = [tag for tag in tags if tag[0] not in _DNG_PROFILE_TYPES]
        tags.extend((code, dtype, count, value, False) for code, dtype, count, value in metadata.profile_tags)
        profile_codes = {code for code, _, _, _ in metadata.profile_tags}
        if 50721 not in profile_codes and 50722 not in profile_codes:
            tags.append((50721, '2i', 9, matrix_values, False))
            if 50778 not in profile_codes:
                tags.append((50778, 'H', 1, 21, False))
        if not any(code in (50728, 50729) for code in profile_codes):
            tags.append((50728, '2I', 3, neutral_values, False))
    flat_exif_tags, nested_exif = _dng_exif_parts(exif)
    tags.extend(flat_exif_tags)
    rows_per_strip = min(128, linear_bgr.shape[0])
    require_memory(rows_per_strip * linear_bgr.shape[1] * 12)
    from core.registration import RegistrationCancelled
    cancel = lambda: _check_cancel(should_cancel, RegistrationCancelled)
    cancel()

    def strips():
        for start in range(0, linear_bgr.shape[0], rows_per_strip):
            cancel()
            yield np.ascontiguousarray(linear_bgr[start:start + rows_per_strip, :, ::-1], dtype='<u2').tobytes()

    def write_dng(temporary):
        with tifffile.TiffWriter(temporary, byteorder='<') as writer:
            writer.write(
                strips(), shape=linear_bgr.shape, dtype='<u2', rowsperstrip=rows_per_strip,
                compression=None, predictor=None, planarconfig='contig', photometric=34892, subfiletype=0,
                metadata=None, resolution=resolution, resolutionunit=3 if resolution is not None else None,
                subifds=1 if display_preview is not None else None, extratags=tags, software='OpenFocus',
                description=None,
            )
            if display_preview is not None:
                cancel()
                _write_display_ifd(writer, display_preview)
        cancel()
        _attach_dng_exif_ifds(temporary, nested_exif)

    atomic_temp_write(path, write_dng, prefix='.openfocus-', suffix='.dng',
                      should_cancel=should_cancel, cancel_error=RegistrationCancelled)


def write_linear_dng(path, linear_bgr, metadata, *, should_cancel=None, px_size_um=None, compression=None, exif=None):
    """Atomically write a 16-bit, three-channel camera-linear DNG."""
    from utils.image_utils import imwrite_auto
    if os.path.splitext(os.fspath(path))[1].lower() != '.dng':
        raise ValueError("Linear DNG output requires a .dng extension")
    _normalize_dng_compression(compression)
    if not imwrite_auto(path, linear_bgr, exif=exif, linear_dng_metadata=metadata, should_cancel=should_cancel,
                        linear_dng_px_size_um=px_size_um):
        raise OSError(f"Could not write linear DNG: {path}")


def _cfa_metadata(raw, source):
    sizes = raw.sizes
    _ensure(raw.raw_type == rawpy.RawType.Flat and raw.num_colors == 3,
            'Unsupported RAW sensor: expected a three-color flat CFA')
    pattern = raw.raw_pattern
    _ensure(pattern is not None and pattern.shape in ((2, 2), (6, 6)),
            'Unsupported RAW CFA layout (expected Bayer or X-Trans)')
    _ensure(math.isclose(float(sizes.pixel_aspect), 1.0, abs_tol=1e-6),
            'Unsupported non-square or diagonal RAW sensor layout')
    repeat = pattern.shape
    indices = np.array([[raw.raw_color(y + sizes.top_margin, x + sizes.left_margin) for x in range(repeat[1])]
                        for y in range(repeat[0])], dtype=np.uint8)
    description = raw.color_desc.decode('ascii').rstrip('\x00')
    try:
        colors = np.array([{'R': 0, 'G': 1, 'B': 2}[description[i]] for i in indices.flat], dtype=np.uint8).reshape(repeat)
    except (KeyError, IndexError) as exc:
        raise ValueError('Unsupported RAW CFA color planes') from exc
    _ensure(not (repeat == (2, 2) and tuple(colors.flat) not in ((0, 1, 1, 2), (1, 0, 2, 1), (1, 2, 0, 1), (2, 1, 1, 0))
                 or repeat == (6, 6) and not _valid_xtrans(colors)), 'Unsupported RAW CFA arrangement')
    top, left = int(sizes.top_margin), int(sizes.left_margin)
    _ensure(0 <= top < top + int(sizes.height) <= sizes.raw_height
            and 0 <= left < left + int(sizes.width) <= sizes.raw_width, 'Unsupported RAW active sensor bounds')
    _ensure(sizes.flip in range(8), 'Unsupported RAW orientation')
    matrix = np.asarray(raw.rgb_xyz_matrix, dtype=np.float64)[:3, :3]
    wb = np.asarray(raw.camera_whitebalance, dtype=np.float64)[:3]
    _ensure(wb.shape == (3,) and np.isfinite(wb).all() and not np.any(wb <= 0), 'RAW is missing valid as-shot white balance')
    make, model = _camera_identity(source, raw)
    _ensure((make, model) != ('OpenFocus', 'Linear RAW'), 'Cannot identify the RAW camera for DNG calibration')
    metadata = LinearDNGMetadata(tuple(map(tuple, matrix)), tuple(wb[1] / wb), make, model)
    _validate_metadata(metadata)
    black = np.asarray(raw.black_level_per_channel, dtype=np.float64)
    _ensure(black.size > int(indices.max()) and np.isfinite(black).all() and not np.any(black < 0),
            'Invalid RAW per-channel black levels')
    white = int(raw.white_level)
    if (channel_white := raw.camera_white_level_per_channel) is not None:
        used = np.asarray(channel_white)[np.unique(indices)]
        used = used[used > 0]
        _ensure(not (used.size and np.any(used != white)),
                'Unsupported unequal channel saturation levels; CFA samples cannot be preserved exactly')
    _ensure(0 < white <= 65535 and not np.any(black[indices] >= white), 'Invalid RAW black/white level range')
    crop_origin, crop_size = (0, 0), (sizes.width, sizes.height)
    inset_width, inset_height = getattr(sizes, 'crop_width', 0), getattr(sizes, 'crop_height', 0)
    if inset_width > 0 and inset_height > 0:
        crop_x, crop_y = int(getattr(sizes, 'crop_left_margin', left)) - left, int(getattr(sizes, 'crop_top_margin', top)) - top
        _ensure(0 <= crop_x < sizes.width and 0 <= crop_y < sizes.height
                and crop_x + inset_width <= sizes.width and crop_y + inset_height <= sizes.height,
                'Unsupported RAW default crop bounds')
        crop_origin, crop_size = (crop_x, crop_y), (inset_width, inset_height)
    return [
        (271, 's', 0, make, False), (272, 's', 0, model, False),
        (274, 'H', 1, (1, 2, 4, 3, 5, 8, 6, 7)[sizes.flip], False),
        (33421, 'H', 2, repeat, False), (33422, 'B', colors.size, tuple(colors.flat), False),
        (50706, 'B', 4, (1, 4, 0, 0), False),
        (50707, 'B', 4, (1, 3, 0, 0) if repeat == (6, 6) else (1, 1, 0, 0), False),
        (50708, 's', 0, model, False), (50710, 'B', 3, (0, 1, 2), False), (50711, 'H', 1, 1, False),
        (50713, 'H', 2, repeat, False), (50714, '2I', colors.size, _rationals(black[indices].flat), False),
        (50717, 'I', 1, white, False), (50719, 'I', 2, crop_origin, False), (50720, 'I', 2, crop_size, False),
        (50721, '2i', 9, _rationals(matrix.flat, signed=True), False),
        (50728, '2I', 3, _rationals(metadata.as_shot_neutral), False),
        (50778, 'H', 1, 21, False), (50829, 'I', 4, (0, 0, sizes.height, sizes.width), False),
    ]


def _conversion_display_preview(raw, source, should_cancel):
    from core.source_frames import PREVIEW_EDGE, _UnavailablePreview, _raw_preview, _small
    try:
        orientation = 1 if raw.raw_type == rawpy.RawType.Flat else (1, 2, 4, 3, 5, 8, 6, 7)[raw.sizes.flip]
        preview = _raw_preview(raw, orientation, source, should_cancel)
    except InterruptedError:
        raise
    except (rawpy.LibRawError, OSError, ValueError, MemoryError):
        _check_cancel(should_cancel, lambda: InterruptedError('DNG conversion cancelled'))
        return None
    if isinstance(preview, _UnavailablePreview):
        return None
    _check_cancel(should_cancel, lambda: InterruptedError('DNG conversion cancelled'))
    preview = _small(preview, edge=min(PREVIEW_EDGE, max(raw.sizes.width, raw.sizes.height)))
    if preview.dtype == np.uint16:
        preview = (preview >> 8).astype(np.uint8)
    return np.ascontiguousarray(preview[:, :, ::-1])


def _write_display_ifd(writer, rgb, *, orientation=1):
    writer.write(rgb, photometric='rgb', planarconfig='contig', subfiletype=1, metadata=None,
                 description=None, software='OpenFocus', extratags=[(274, 'H', 1, orientation, False), (50970, 'I', 1, 2, False)])


def convert_raw_to_dng(path, source, *, should_cancel=None):
    """Export CFA samples losslessly, or preserve an existing DNG verbatim."""
    from core.registration import RegistrationCancelled
    from utils.logging_setup import log_action, log_operation
    if os.path.exists(path) and os.path.samefile(path, source):
        raise ValueError('DNG destination must differ from its source')
    st = os.stat(source)
    source_stamp = (st.st_size, st.st_mtime_ns)

    def check_source():
        cur = os.stat(source)
        if (cur.st_size, cur.st_mtime_ns) != source_stamp:
            raise OSError(f'Source changed during DNG conversion: {source}')

    cancel = lambda: _check_cancel(should_cancel, lambda: InterruptedError('DNG conversion cancelled'))

    with log_operation('converter.dng', source=os.fspath(source), output=os.fspath(path)) as operation:
        try:
            cancel()
            try:
                with tifffile.TiffFile(source) as tif:
                    existing_dng = bool(tif.is_dng)
            except (OSError, ValueError, tifffile.TiffFileError):
                existing_dng = False
            if existing_dng:
                with rawpy.RawPy() as raw:
                    raw.open_file(os.fspath(source))
                    if raw.sizes.raw_width <= 0 or raw.sizes.raw_height <= 0:
                        raise ValueError('Invalid DNG dimensions')
                with open(source, 'rb') as incoming, open(path, 'wb') as outgoing:
                    while chunk := incoming.read(1024 * 1024):
                        cancel()
                        outgoing.write(chunk)
                log_action('converter.dng.format', format='original DNG (unchanged)')
                cancel()
                check_source()
                return
            source_exif = _source_exif_bytes(source)
            cancel()
            check_source()
            with rawpy.RawPy() as raw:
                raw.open_file(os.fspath(source))
                cancel()
                display_preview = _conversion_display_preview(raw, source, should_cancel)
                cancel()
                check_source()
                linear_sensor = raw.raw_type != rawpy.RawType.Flat
                if not linear_sensor:
                    cancel()
                    flat_exif_tags, nested_exif = _dng_exif_parts(source_exif)
                    tags = [*_cfa_metadata(raw, source), *flat_exif_tags]
                    pixels = raw.raw_image_visible
                    if pixels.dtype != np.uint16 or pixels.ndim != 2 or pixels.shape != (raw.sizes.height, raw.sizes.width):
                        raise ValueError('Unsupported RAW sample representation')
                    if pixels.nbytes > 2**32 - 1024 * 1024:
                        raise ValueError('CFA DNG exceeds the standard TIFF 4 GiB limit')
                    rows = min(128, pixels.shape[0])

                    def strips():
                        for start in range(0, pixels.shape[0], rows):
                            cancel()
                            yield pixels[start:start + rows].astype('<u2', copy=False).tobytes()

                    with tifffile.TiffWriter(path, byteorder='<', bigtiff=False) as writer:
                        writer.write(strips(), shape=pixels.shape, dtype='<u2', rowsperstrip=rows, photometric=32803,
                                     subfiletype=0, metadata=None, description=None, software='OpenFocus',
                                     subifds=1 if display_preview is not None else None, extratags=tags)
                        if display_preview is not None:
                            cancel()
                            _write_display_ifd(writer, display_preview, orientation=(1, 2, 4, 3, 5, 8, 6, 7)[raw.sizes.flip])
                    cancel()
                    _attach_dng_exif_ifds(path, nested_exif)
                    log_action('converter.dng.format', format='CFA', repeat=raw.raw_pattern.shape,
                               width=pixels.shape[1], height=pixels.shape[0], storage_bits=16, white_level=raw.white_level)
            if linear_sensor:
                cancel()
                pixels, metadata = load_linear_raw(source)
                check_source()
                _write_linear_dng_atomic(path, pixels, metadata, should_cancel=should_cancel, display_preview=display_preview, exif=source_exif)
                log_action('converter.dng.format', format='LinearRaw (camera-linear RGB)')
            cancel()
            check_source()
        except (InterruptedError, RegistrationCancelled):
            operation.cancel()
            raise
