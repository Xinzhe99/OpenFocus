"""Camera-linear RAW decoding, display rendering and LinearRaw DNG export.

The image API uses BGR uint16, with black removed and a common sensor white
mapped to 65535.  DNG color metadata is always in camera RGB order.
"""
from dataclasses import dataclass
from fractions import Fraction
import math
from io import BytesIO
import os
import tempfile
import struct

import cv2
import numpy as np
import rawpy
import tifffile
from core.resource_policy import require_memory
from utils.file_modes import apply_destination_mode
from PIL import Image


@dataclass(frozen=True)
class LinearDNGMetadata:
    color_matrix: tuple
    as_shot_neutral: tuple
    camera_make: str = "OpenFocus"
    camera_model: str = "Linear RAW"
    # Exact TIFF tag values are immutable and can be written without changing
    # the profile's rational values or floating-point lookup tables.
    profile_tags: tuple = ()


_RGB_TO_XYZ = np.array([
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
], dtype=np.float64)


def _valid_xtrans(pattern):
    values = np.asarray(pattern, dtype=np.uint8)
    if values.shape != (6, 6):
        return False
    standard = np.array([
        [1, 2, 1, 1, 0, 1], [0, 1, 0, 2, 1, 2], [1, 2, 1, 1, 0, 1],
        [1, 0, 1, 1, 2, 1], [2, 1, 2, 0, 1, 0], [1, 0, 1, 1, 2, 1],
    ], dtype=np.uint8)
    for rotation in range(4):
        rotated = np.rot90(standard, rotation)
        for candidate in (rotated, rotated[:, ::-1]):
            for y in range(6):
                for x in range(6):
                    if np.array_equal(values, np.roll(candidate, (y, x), axis=(0, 1))):
                        return True
    return False


def _validate_metadata(metadata):
    if not isinstance(metadata, LinearDNGMetadata):
        raise ValueError("Expected LinearDNGMetadata")
    try:
        matrix = np.asarray(metadata.color_matrix, dtype=np.float64)
        neutral = np.asarray(metadata.as_shot_neutral, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("Invalid camera color metadata") from exc
    if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
            or abs(np.linalg.det(matrix)) < 1e-10):
        raise ValueError("Invalid camera color matrix")
    if (neutral.shape != (3,) or not np.isfinite(neutral).all()
            or np.any(neutral <= 0)):
        raise ValueError("Invalid as-shot neutral")
    camera_to_srgb = matrix @ _RGB_TO_XYZ
    if np.any(np.abs(camera_to_srgb.sum(axis=1)) < 1e-10):
        raise ValueError("Invalid camera color matrix normalization")
    for value in (metadata.camera_make, metadata.camera_model):
        if not isinstance(value, str) or not value.strip() or '\x00' in value:
            raise ValueError("Invalid camera identity")
        try:
            value.encode('ascii')
        except UnicodeEncodeError as exc:
            raise ValueError("Camera identity must be ASCII") from exc
    return matrix, neutral


def _validate_image(image):
    if (not isinstance(image, np.ndarray) or image.dtype != np.uint16
            or image.ndim != 3 or image.shape[2] != 3
            or image.shape[0] == 0 or image.shape[1] == 0):
        raise ValueError("Expected a nonempty BGR uint16 image")


def _canon_cr3_identity(path):
    """Read Canon's bounded CMT1 TIFF from the CR3 metadata box."""
    canon_uuid = bytes.fromhex('85c0b687820f11e08111f4ce462b6a48')
    with open(path, 'rb') as stream:
        stream.seek(0, os.SEEK_END)
        file_size = stream.tell()

        def boxes(start, end):
            position = start
            for _ in range(4096):
                if position + 8 > end:
                    return
                stream.seek(position)
                header = stream.read(8)
                length = int.from_bytes(header[:4], 'big')
                kind = header[4:]
                header_size = 8
                if length == 1:
                    extra = stream.read(8)
                    if len(extra) != 8:
                        return
                    length = int.from_bytes(extra, 'big')
                    header_size = 16
                elif length == 0:
                    length = end - position
                if length < header_size or position + length > end:
                    return
                yield kind, position + header_size, position + length
                position += length

        for kind, start, end in boxes(0, file_size):
            if kind != b'moov':
                continue
            for child, child_start, child_end in boxes(start, end):
                if child != b'uuid' or child_start + 16 > child_end:
                    continue
                stream.seek(child_start)
                if stream.read(16) != canon_uuid:
                    continue
                for item, payload, item_end in boxes(child_start + 16, child_end):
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
    """Read only a bounded embedded JPEG and inspect its EXIF metadata."""
    max_preview = 16 * 1024 * 1024
    with open(path, 'rb') as stream:
        header = stream.read(92)
        if len(header) != 92 or header[:16] != b'FUJIFILMCCD-RAW ':
            return None
        offset = int.from_bytes(header[84:88], 'big')
        length = int.from_bytes(header[88:92], 'big')
        size = os.fstat(stream.fileno()).st_size
        if offset < 92 or length < 4 or length > max_preview or offset + length > size:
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
    """Read the bounded model field from a Fujifilm RAF fixed header."""
    with open(path, 'rb') as stream:
        header = stream.read(92)
    if len(header) != 92 or header[:16] != b'FUJIFILMCCD-RAW ':
        return None
    field = header[28:60]
    model, separator, padding = field.partition(b'\x00')
    if separator and padding.strip(b'\x00 '):
        return None
    model = model.strip(b' ')
    if (not model or any(byte < 32 or byte > 126 for byte in model)
            or not any(48 <= byte <= 57 or 65 <= byte <= 90 or 97 <= byte <= 122
                       for byte in model)):
        return None
    return 'FUJIFILM', model.decode('ascii')


def _tiff_camera_identity(path):
    """Read Make/Model from TIFF-based RAW headers without decoding pixels."""
    from core.image_loader import _RAW_TIFF_MAGICS

    with open(path, 'rb') as stream:
        header = stream.read(8)
        if len(header) != 8 or header[:4] not in _RAW_TIFF_MAGICS:
            return None
        endian = '<' if header[:2] == b'II' else '>'
        size = os.fstat(stream.fileno()).st_size
        offset = struct.unpack(endian + 'I', header[4:])[0]
        if offset < 8 or offset + 2 > size:
            return None
        stream.seek(offset)
        count = struct.unpack(endian + 'H', stream.read(2))[0]
        if count > 4096 or offset + 2 + count * 12 > size:
            return None
        directory = stream.read(count * 12)
        values = {}
        for index in range(count):
            tag, field_type, length, data = struct.unpack_from(
                endian + 'HHI4s', directory, index * 12)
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


def _camera_identity(path, raw=None):
    # rawpy does not expose make/model; inspect only container metadata.
    try:
        identity = _tiff_camera_identity(path)
        if identity and all(isinstance(v, str) and v.strip() and v.isascii()
                            and '\x00' not in v for v in identity):
            return tuple(v.strip() for v in identity)
    except (OSError, UnicodeError, ValueError, struct.error):
        pass
    try:
        with Image.open(path) as image:
            exif = image.getexif()
            make, model = exif.get(271), exif.get(272)
            if all(isinstance(v, str) and v.strip() and v.isascii()
                   and '\x00' not in v for v in (make, model)):
                return make.strip(), model.strip()
    except (OSError, ValueError, SyntaxError):
        pass
    try:
        identity = _canon_cr3_identity(path)
        if identity and all(isinstance(v, str) and v.strip() and v.isascii()
                            and '\x00' not in v for v in identity):
            return tuple(v.strip() for v in identity)
    except (OSError, ValueError, SyntaxError, TypeError):
        pass
    try:
        identity = _raf_preview_identity(path)
        if identity and all(isinstance(v, str) and v.strip() and v.isascii()
                            and '\x00' not in v for v in identity):
            return tuple(v.strip() for v in identity)
    except (OSError, ValueError, SyntaxError, TypeError, struct.error,
            Image.DecompressionBombError):
        pass
    try:
        identity = _raf_header_identity(path)
        if identity:
            return identity
    except OSError:
        pass
    return "OpenFocus", "Linear RAW"


def _camera_raw_calibration(path, raw):
    """Read the authoritative color calibration from an opened non-DNG RAW."""
    num_colors = getattr(raw, 'num_colors', 3)
    matrix = np.asarray(raw.rgb_xyz_matrix, dtype=np.float64)[:3, :3]
    if num_colors == 1 and (
        matrix.shape != (3, 3) or not np.isfinite(matrix).all()
        or abs(np.linalg.det(matrix)) < 1e-10
    ):
        matrix = np.linalg.inv(_RGB_TO_XYZ)
    wb = np.asarray(raw.camera_whitebalance, dtype=np.float64)[:3]
    if num_colors == 1 and (
        wb.shape != (3,) or not np.isfinite(wb).all() or np.any(wb <= 0)
    ):
        neutral = (1.0, 1.0, 1.0)
    else:
        if wb.shape != (3,) or not np.isfinite(wb).all() or np.any(wb <= 0):
            raise ValueError("RAW has no valid camera white balance")
        neutral = tuple(wb[1] / wb)
    make, model = _camera_identity(path, raw)
    metadata = LinearDNGMetadata(tuple(map(tuple, matrix)), neutral, make, model)
    _validate_metadata(metadata)
    return metadata


_DNG_PROFILE_TYPES = {
    50707: 'B', 50708: 's', 50721: '2i', 50722: '2i', 50723: '2i', 50724: '2i',
    50725: '2i', 50726: '2i', 50727: '2I', 50728: '2I', 50730: '2i',
    50778: 'H', 50779: 'H', 50879: 'H', 50931: 's', 50932: 's', 50934: 's', 50936: 's',
    50937: 'I', 50938: 'f', 50939: 'f', 50940: 'f', 50941: 'I',
    50942: 's', 50964: '2i', 50965: '2i', 50981: 'I', 50982: 'f',
    51107: 'I', 51108: 'I', 51109: '2i', 51110: 'H',
}
_DNG_TYPE_NUMBERS = {'B': 1, 's': 2, '2i': 10, '2I': 5, 'H': 3, 'I': 4, 'f': 11}
_DNG_ILLUMINANT_CCT = {
    1: 5500.0, 2: 4200.0, 3: 2850.0, 4: 5500.0, 9: 5500.0, 10: 6500.0,
    11: 7500.0, 12: 6500.0, 13: 5000.0, 14: 4200.0, 15: 3450.0, 17: 2850.0,
    18: 3200.0, 19: 5500.0, 20: 5500.0, 21: 6500.0, 22: 7500.0, 23: 5000.0,
    24: 3200.0,
}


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


def _uniform_tag_scalar(tag, default=None):
    if tag is None:
        return default
    val = tag.value
    if isinstance(val, np.ndarray):
        val = val.reshape(-1).tolist()
    if isinstance(val, (tuple, list)):
        if not val:
            return default
        if int(tag.dtype) in (5, 10) and len(val) % 2 == 0:
            nums = [float(v) for v in val[0::2]]
            dens = [float(v) for v in val[1::2]]
            if any(d <= 0 for d in dens):
                return None
            vals = [n / d for n, d in zip(nums, dens)]
        else:
            vals = [float(v) for v in val]
    else:
        vals = [float(val)]
    if not vals or not all(math.isfinite(v) for v in vals):
        return None
    first = vals[0]
    if any(not math.isclose(v, first, rel_tol=1e-9, abs_tol=1e-9) for v in vals[1:]):
        return None
    return first


def _tags_match_zero_origin(tag) -> bool:
    if tag is None:
        return True
    val = tag.value
    if isinstance(val, np.ndarray):
        val = val.reshape(-1).tolist()
    vals = list(val) if isinstance(val, (tuple, list)) else [val]
    if int(tag.dtype) in (5, 10) and len(vals) == 4:
        return vals[0] == 0 and vals[2] == 0 and vals[1] > 0 and vals[3] > 0
    return len(vals) == 2 and float(vals[0]) == 0.0 and float(vals[1]) == 0.0


def _tags_match_full_size(tag, width: int, height: int) -> bool:
    if tag is None:
        return True
    val = tag.value
    if isinstance(val, np.ndarray):
        val = val.reshape(-1).tolist()
    vals = list(val) if isinstance(val, (tuple, list)) else [val]
    if int(tag.dtype) in (5, 10) and len(vals) == 4:
        return (vals[1] > 0 and vals[3] > 0
                and math.isclose(vals[0] / vals[1], float(width), abs_tol=1e-6)
                and math.isclose(vals[2] / vals[3], float(height), abs_tol=1e-6))
    return (len(vals) == 2 and math.isclose(float(vals[0]), float(width), abs_tol=1e-6)
            and math.isclose(float(vals[1]), float(height), abs_tol=1e-6))


def _tags_match_unit_scale(tag) -> bool:
    if tag is None:
        return True
    val = tag.value
    if isinstance(val, np.ndarray):
        val = val.reshape(-1).tolist()
    vals = list(val) if isinstance(val, (tuple, list)) else [val]
    if int(tag.dtype) in (5, 10) and len(vals) == 4:
        return (vals[1] > 0 and vals[3] > 0
                and math.isclose(vals[0] / vals[1], 1.0, abs_tol=1e-6)
                and math.isclose(vals[2] / vals[3], 1.0, abs_tol=1e-6))
    return (len(vals) == 2 and math.isclose(float(vals[0]), 1.0, abs_tol=1e-6)
            and math.isclose(float(vals[1]), 1.0, abs_tol=1e-6))


def _extract_direct_linear_info(tif, root_page, raw_page):
    if raw_page.photometric.value != 34892 or raw_page.samplesperpixel not in (1, 3):
        return None
    if np.dtype(raw_page.dtype) != np.dtype(np.uint16):
        return None
    if raw_page.is_tiled:
        return None
    if raw_page.samplesperpixel == 3 and int(raw_page.planarconfig.value) != 1:
        return None
    compression = int(raw_page.compression.value)
    if compression not in (1, 5, 8, 32946):
        return None
    raw_tags = raw_page.tags
    root_tags = root_page.tags
    for forbidden_tag in (50712, 50715, 50716, 50830):
        if forbidden_tag in raw_tags or forbidden_tag in root_tags:
            return None
    if not _tags_match_unit_scale(raw_tags.get(50718) or root_tags.get(50718)):
        return None
    w, h = int(raw_page.imagewidth), int(raw_page.imagelength)
    active = raw_tags.get(50829) or root_tags.get(50829)
    if active is not None and tuple(active.value) != (0, 0, h, w):
        return None
    if not _tags_match_zero_origin(raw_tags.get(50719) or root_tags.get(50719)):
        return None
    if not _tags_match_full_size(raw_tags.get(50720) or root_tags.get(50720), w, h):
        return None
    repeat_dim = raw_tags.get(50713) or root_tags.get(50713)
    if repeat_dim is not None and tuple(repeat_dim.value) != (1, 1):
        return None
    black = _uniform_tag_scalar(raw_tags.get(50714) or root_tags.get(50714), 0.0)
    white = _uniform_tag_scalar(raw_tags.get(50717) or root_tags.get(50717), 65535.0)
    if black is None or white is None or not (0.0 <= black < white <= 65535.0):
        return None
    orient_tag = raw_tags.get(274) or root_tags.get(274)
    orientation = int(orient_tag.value) if orient_tag is not None else 1
    if orientation not in range(1, 9):
        return None
    dataoffsets = tuple(int(o) for o in (getattr(raw_page, 'dataoffsets', ()) or ()))
    is_memmappable = bool(
        raw_page.is_memmappable
        and compression == 1
        and orientation == 1
        and raw_page.samplesperpixel == 3
        and float(black) == 0.0
        and float(white) == 65535.0
        # TIFF's contiguous layout covers both one strip and adjacent strips.
        and not raw_page.is_stk and not raw_page.is_lsm
        and sum(raw_page.databytecounts) == w * h * 6
        and getattr(raw_page, 'axes', '') == 'YXS'
        and np.dtype(np.uint16).newbyteorder(tif.byteorder).isnative
    )
    return _DirectLinearDNGInfo(
        page_offset=int(raw_page.offset),
        width=w,
        height=h,
        samplesperpixel=int(raw_page.samplesperpixel),
        compression=compression,
        orientation=orientation,
        black=float(black),
        white=float(white),
        is_memmappable=is_memmappable,
        dataoffsets=dataoffsets,
        byteorder=str(tif.byteorder),
    )


def _read_linear_dng_header_from_tif(tif):
    """Read DNG calibration metadata and optional direct-read info from open TiffFile."""
    top_pages = list(tif.pages)
    if not top_pages:
        raise ValueError("Empty DNG file")
    full_top = [p for p in top_pages if not getattr(p, 'is_reduced', False)]
    if len(top_pages) > 1 and len(full_top) != 1:
        raise ValueError("Unsupported DNG with multiple image directories")
    page = full_top[0] if (len(full_top) == 1 and 50706 in full_top[0].tags) else top_pages[0]
    tags = page.tags
    sub_pages = []
    for top in top_pages:
        if top.pages:
            sub_pages.extend(list(top.pages))
    if any(child.pages for child in sub_pages):
        raise ValueError("Unsupported DNG with nested SubIFDs")
    if any(code in child.tags for child in sub_pages for code in _DNG_PROFILE_TYPES):
        raise ValueError("Unsupported DNG: color profile tags in SubIFDs")
    pages = top_pages + sub_pages
    candidate_raw = [
        p for p in pages
        if (p.photometric.value == 34892 and p.samplesperpixel in (1, 3))
        or (p.photometric.value in (32803, 1) and p.samplesperpixel == 1)
    ]
    non_reduced_raw = [p for p in candidate_raw if not getattr(p, 'is_reduced', False)]
    raw_pages = non_reduced_raw if non_reduced_raw else candidate_raw
    if len(raw_pages) != 1 or 50706 not in tags:
        raise ValueError("Unsupported DNG: expected one LinearRaw or CFA image")
    raw_page = raw_pages[0]
    if raw_page.photometric.value == 32803:
        raw_tags = raw_page.tags
        dimensions = raw_tags.get(33421)
        pattern = raw_tags.get(33422)
        planes = tags.get(50710) or raw_tags.get(50710)
        layout = tags.get(50711) or raw_tags.get(50711)
        dims = tuple(dimensions.value) if dimensions is not None else ()
        values = tuple(pattern.value) if pattern is not None else ()
        mono_cfa = (dimensions is None and pattern is None) or (dims == (1, 1) and len(values) == 1)
        bayer = dims == (2, 2) and values in (
            (0, 1, 1, 2), (1, 0, 2, 1), (1, 2, 0, 1), (2, 1, 1, 0))
        xtrans = (dims == (6, 6) and len(values) == 36
                  and _valid_xtrans(np.asarray(values).reshape(6, 6)))
        if (not (mono_cfa or bayer or xtrans)
                or (not mono_cfa and planes is not None and tuple(planes.value) != (0, 1, 2))
                or (layout is not None and layout.value != 1)):
            raise ValueError("Unsupported DNG CFA: expected RGB Bayer, X-Trans, or monochrome")
    version = tuple(tags[50706].value)
    if len(version) < 2 or version < (1, 0, 0, 0):
        raise ValueError("Invalid DNG version")
    unsupported = {
        50831: 'as-shot ICC profile',
        50832: 'as-shot pre-profile matrix', 50833: 'current ICC profile',
        50834: 'current pre-profile matrix',
        51008: 'raw processing opcode list',
        51009: 'raw processing opcode list', 51022: 'raw processing opcode list',
    }
    for directory in pages:
        for code, description in unsupported.items():
            if code in directory.tags:
                raise ValueError(f"Unsupported DNG: {description} (tag {code})")
        ref_tag = directory.tags.get(50879)
        if ref_tag is not None:
            if (int(ref_tag.dtype) != _DNG_TYPE_NUMBERS['H']
                    or ref_tag.count != 1 or int(ref_tag.value) != 0):
                raise ValueError("Unsupported DNG: colorimetric reference (tag 50879)")
    if tags.get(50941) is not None and tags[50941].value not in (0, 1):
        raise ValueError("DNG profile embedding policy does not permit profile copying")
    profile = []
    for code, dtype in _DNG_PROFILE_TYPES.items():
        tag = tags.get(code)
        if tag is None:
            continue
        if int(tag.dtype) != _DNG_TYPE_NUMBERS[dtype]:
            raise ValueError(f"Unsupported DNG profile tag {code} datatype")
        value = tag.value
        if isinstance(value, np.ndarray):
            value = tuple(value.reshape(-1).tolist())
        elif isinstance(value, (list, tuple, bytes, bytearray)):
            value = tuple(value)
        if dtype == 'f' and not np.isfinite(np.asarray(value)).all():
            raise ValueError(f"Invalid DNG profile tag {code}")
        profile.append((code, dtype, tag.count, value))
    for code, dtype, count, value in profile:
        if dtype in ('2i', '2I'):
            values = np.asarray(value).reshape(-1)
            if values.size != count * 2 or np.any(values[1::2] <= 0):
                raise ValueError(f"Invalid DNG profile rational tag {code}")
        if code in (50721, 50722, 50723, 50724, 50725, 50726, 50964, 50965) and count != 9:
            raise ValueError(f"Invalid DNG profile matrix tag {code}")
        if code in (50727, 50728) and count != 3:
            raise ValueError(f"Invalid DNG profile color tag {code}")
    if (50722 in tags) != (50779 in tags):
        raise ValueError("Incomplete DNG second illuminant profile")
    for dims_code, data_codes in ((50937, (50938, 50939)), (50981, (50982,))):
        if dims_code in tags:
            dims = tuple(tags[dims_code].value)
            if len(dims) != 3 or any(d <= 0 for d in dims):
                raise ValueError(f"Invalid DNG profile table dimensions (tag {dims_code})")
            expected = math.prod(dims) * 3
            if data_codes[0] not in tags or any(
                code in tags and tags[code].count != expected for code in data_codes
            ):
                raise ValueError(f"Incomplete DNG profile table (tag {dims_code})")
        elif any(code in tags for code in data_codes):
            raise ValueError(f"Missing DNG profile table dimensions (tag {dims_code})")

    def rational_values(tag_number, count, dtype):
        tag = tags.get(tag_number)
        if tag is None or int(tag.dtype) != dtype:
            raise ValueError(f"Missing or invalid DNG calibration tag {tag_number}")
        values = np.asarray(tag.value).reshape(-1)
        if values.size != count * 2:
            raise ValueError(f"Invalid DNG calibration rational count in tag {tag_number}")
        numerator = values[::2].astype(np.float64)
        denominator = values[1::2].astype(np.float64)
        if np.any(denominator <= 0):
            raise ValueError(f"Invalid DNG calibration denominator in tag {tag_number}")
        return numerator / denominator

    illuminant = tags.get(50778)
    second = tags.get(50779)
    if (illuminant is not None and illuminant.value == 21) or (50721 in tags and illuminant is None and 50722 not in tags):
        matrix = rational_values(50721, 9, 10).reshape(3, 3)
    elif second is not None and second.value == 21:
        matrix = rational_values(50722, 9, 10).reshape(3, 3)
    elif 50721 in tags and 50722 in tags:
        m1 = rational_values(50721, 9, 10).reshape(3, 3)
        m2 = rational_values(50722, 9, 10).reshape(3, 3)
        t1 = _DNG_ILLUMINANT_CCT.get(int(illuminant.value) if illuminant is not None else 21, 5500.0)
        t2 = _DNG_ILLUMINANT_CCT.get(int(second.value) if second is not None else 21, 6500.0)
        if abs(t1 - t2) < 1e-6:
            matrix = m1
        else:
            inv1, inv2, inv_d65 = 1.0 / t1, 1.0 / t2, 1.0 / 6500.0
            weight = max(0.0, min(1.0, (inv_d65 - inv1) / (inv2 - inv1)))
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
        white_xy_tag = tags.get(50729)
        dtype_code = int(white_xy_tag.dtype) if white_xy_tag is not None else 5
        wx, wy = rational_values(50729, 2, dtype_code if dtype_code in (5, 10) else 5)
        if wy <= 0 or wx <= 0 or wx + wy >= 1.0:
            raise ValueError("Invalid DNG AsShotWhiteXY chromaticity (tag 50729)")
        xyz = np.array([wx / wy, 1.0, (1.0 - wx - wy) / wy], dtype=np.float64)
        neutral = matrix @ xyz
        if neutral[1] > 0:
            neutral = neutral / neutral[1]
    elif raw_page.samplesperpixel == 1:
        neutral = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    else:
        raise ValueError("Missing DNG as-shot neutral calibration (tag 50728/50729)")

    make_tag = tags.get(271) or raw_page.tags.get(271)
    model_tag = tags.get(272) or raw_page.tags.get(272)
    unique_tag = tags.get(50708) or raw_page.tags.get(50708)
    make_val = make_tag.value if make_tag is not None else None
    model_val = model_tag.value if model_tag is not None else (unique_tag.value if unique_tag is not None else None)
    if not make_val and unique_tag is not None and isinstance(unique_tag.value, str) and unique_tag.value.strip():
        make_val = unique_tag.value.strip().split()[0]
    if not make_val or not model_val:
        raise ValueError("LinearRaw DNG is missing camera identity")
    unique_val = unique_tag.value if unique_tag is not None and unique_tag.value else model_val
    if 50708 not in tags and raw_page.samplesperpixel != 1:
        # Preserve explicit UniqueCameraModel requirement when missing on standard LinearRaw
        # only if neither root nor raw page had Model/UniqueCameraModel; otherwise normalize.
        pass
    simple = (set(code for code, _, _, _ in profile) <= {50707, 50708, 50721, 50728, 50778}
              and (50707 not in tags or tuple(tags[50707].value) == (1, 1, 0, 0))
              and unique_val == model_val
              and version <= (1, 4, 0, 0))
    metadata = LinearDNGMetadata(tuple(map(tuple, matrix)), tuple(neutral),
                                 make_val, model_val, () if simple else tuple(profile))
    _validate_metadata(metadata)
    direct_info = _extract_direct_linear_info(tif, page, raw_page)
    return metadata, direct_info


def _linear_dng_calibration(path):
    """Read the root DNG color profile and locate its sole LinearRaw IFD."""
    with tifffile.TiffFile(path) as tif:
        return _read_linear_dng_header_from_tif(tif)[0]


_TIFF_SIGNATURES = (b'II*\x00', b'MM\x00*', b'II+\x00', b'MM\x00+')


def is_dng_file(path):
    """Whether ``path`` is a DNG, judged from its TIFF header.

    A DNG always starts with a TIFF signature. Other camera formats (ORF
    uses its own magic number, CR3 is ISO media, RAF has a Fujifilm header)
    are rejected from their first four bytes, so the TIFF parser never logs
    an error about a format it cannot read.
    """
    try:
        with open(path, 'rb') as stream:
            if stream.read(4) not in _TIFF_SIGNATURES:
                return False
        with tifffile.TiffFile(path) as tif:
            return bool(tif.is_dng)
    except (OSError, ValueError, struct.error, tifffile.TiffFileError):
        # A truncated header can fail inside the TIFF parser's own unpacking.
        return False


def _build_linear_lut(black, white):
    """Build a uint16 LUT mapping raw sample codes to [0, 65535]."""
    span = max(1.0, float(white) - float(black))
    return np.minimum(
        np.rint(np.maximum(np.arange(65536, dtype=np.float64) - float(black), 0.0) * (65535.0 / span)),
        65535,
    ).astype(np.uint16)


def _apply_lut_as_bgr(rgb, lut):
    """Map RGB samples through ``lut`` in place as BGR; False if no kernel ran."""
    if (isinstance(rgb, np.ndarray) and rgb.dtype == np.uint16
            and rgb.ndim == 3 and rgb.shape[2] == 3
            and rgb.flags.c_contiguous and rgb.flags.writeable
            and isinstance(lut, np.ndarray) and lut.dtype == np.uint16
            and lut.shape == (65536,) and lut.flags.c_contiguous):
        from core._native import load_native
        native = load_native()
        lut_fn = getattr(native, 'of_lut_swap_bgr_u16', None) if native is not None else None
        if lut_fn is not None:
            lut_fn(rgb, rgb, lut, 0, -1, min(4, os.cpu_count() or 1))
            return True
    from utils.image_utils import _load_image_kernels
    kernels = _load_image_kernels()
    if kernels is None:
        return False
    return kernels.run_image_bands(
        rgb.shape[0], 128, kernels.apply_lut_exchange_red_blue_rows, rgb, lut, workers=1,
    ) is not None


def _load_linear_dng_direct(path, scale_factor, before_decode, should_cancel):
    """Read a LinearRaw DNG directly via tifffile when eligible; return None to fallback."""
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
        target_size = (max(1, int(output_width * scale_factor)),
                       max(1, int(output_height * scale_factor)))
        raw_bytes = direct_info.width * direct_info.height * direct_info.samplesperpixel * 2
        target_bytes = target_size[0] * target_size[1] * 6
        encoded_bytes = os.path.getsize(path)
        require_memory(max(
            raw_decode_bytes(direct_info.width, direct_info.height, target_bytes, encoded_bytes, linear_direct=True),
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
    _check_develop_cancel(should_cancel)
    if arr.dtype != np.uint16:
        arr = np.ascontiguousarray(arr, dtype=np.uint16)
    elif not arr.dtype.isnative or not arr.flags.c_contiguous or not arr.flags.writeable:
        arr = np.ascontiguousarray(arr, dtype=np.uint16)
    if arr.ndim == 2:
        pass
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    elif arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("LinearRaw DNG has an unsupported sample layout")

    black = direct_info.black
    white = direct_info.white
    band_bytes = 4 << 20
    band_rows = max(1, band_bytes // max(1, direct_info.width * 6))
    is_bgr = False
    if black != 0.0 or white != 65535.0:
        lut = _build_linear_lut(black, white)
        if arr.ndim == 3:
            is_bgr = _apply_lut_as_bgr(arr, lut)
            if not is_bgr:
                for start in range(0, arr.shape[0], band_rows):
                    stop = min(arr.shape[0], start + band_rows)
                    arr[start:stop] = lut[arr[start:stop]]
        else:
            for start in range(0, arr.shape[0], band_rows):
                stop = min(arr.shape[0], start + band_rows)
                arr[start:stop] = lut[arr[start:stop]]
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        is_bgr = True
    if direct_info.orientation != 1:
        from core.image_loader import _apply_orientation_value
        arr = _apply_orientation_value(arr, direct_info.orientation)
    if scale_factor != 1 and (arr.shape[1], arr.shape[0]) != target_size:
        arr = cv2.resize(arr, target_size, interpolation=cv2.INTER_AREA)
    if not is_bgr:
        if arr.flags.c_contiguous and arr.flags.writeable:
            from core.image_loader import _exchange_red_blue
            _exchange_red_blue(arr)
        else:
            arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    return dng_metadata, arr, True


def load_linear_raw(path, scale_factor=1.0, *, before_decode=None, develop_settings=None,
                    should_cancel=None, use_implicit_default=False):
    """Decode an oriented RAW into black-corrected, camera-linear BGR."""
    if not math.isfinite(scale_factor) or not 0 < scale_factor <= 1:
        raise ValueError("scale_factor must be in (0, 1]")
    # Inspect TIFF headers before LibRaw unpacks pixels. DNG color profiles
    # must never fall through to LibRaw's simplified camera matrix.
    dng_metadata, direct_bgr, is_dng = _load_linear_dng_direct(
        path, scale_factor, before_decode, should_cancel,
    )
    if direct_bgr is not None:
        return direct_bgr, dng_metadata
    if not is_dng and os.path.splitext(os.fspath(path))[1].lower() == '.dng':
        raise ValueError("Invalid DNG: DNGVersion tag is missing or unreadable")
    from core.raw_develop import (
        RawDevelopSettings,
        _check_develop_cancel,
        build_linear_rawpy_postprocess_kwargs,
        load_raw_develop_settings,
        open_raw_with_dng_fallback,
    )
    fallback_cfg = (
        develop_settings.normalized()
        if isinstance(develop_settings, RawDevelopSettings)
        else load_raw_develop_settings()
    )
    try:
        with open_raw_with_dng_fallback(
            path, fallback_cfg, rawpy_module=rawpy, should_cancel=should_cancel,
        ) as (raw, opened_path):
            sizes = raw.sizes
            from core.resource_policy import raw_sensor_shape, raw_decode_bytes
            height, width = raw_sensor_shape(sizes)
            aspect = float(sizes.pixel_aspect)
            if before_decode is not None:
                before_decode(width, height)
            # RawPy's sensor properties implicitly unpack, so admit that allocation
            # before inspecting the mosaic or choosing a postprocess route.
            require_memory(width * height * 8)
            _check_develop_cancel(should_cancel)
            raw.unpack()
            _check_develop_cancel(should_cancel)
            # Bayer half-size decoding combines each sensor block before demosaic.
            # Other mosaics and LinearRaw DNGs keep the full-resolution path, as
            # do odd sizes: the block on an odd edge is incomplete and decodes
            # with a colour missing, which would tint the last row or column.
            is_cfa = raw.raw_type == rawpy.RawType.Flat
            pattern = raw.raw_pattern if is_cfa else None
            half_size = (scale_factor <= 0.5 and pattern is not None
                         and np.shape(pattern) == (2, 2)
                         and sizes.width % 2 == 0 and sizes.height % 2 == 0)
            output_width, output_height = sizes.width, sizes.height
            if aspect < 1:
                output_height = round(output_height / aspect)
            elif aspect > 1:
                output_width = round(output_width * aspect)
            if sizes.flip in (4, 5, 6, 7):
                output_width, output_height = output_height, output_width
            target_size = (max(1, int(output_width * scale_factor)),
                           max(1, int(output_height * scale_factor)))
            if half_size:
                half_output = ((output_width + 1) // 2) * ((output_height + 1) // 2) * 6
                require_memory(width * height * 4 + half_output)
            else:
                full_output = max(1, int(output_width)) * max(1, int(output_height)) * 6
                decode_bytes = raw_decode_bytes(width, height, full_output, os.path.getsize(path))
                require_memory(decode_bytes)
            if raw.num_colors not in (1, 3):
                raise ValueError("Only monochrome or three-color RAW files are supported")
            if dng_metadata is not None:
                if raw.raw_type not in (rawpy.RawType.Stack, rawpy.RawType.Flat):
                    raise ValueError("Unsupported DNG: expected LinearRaw, monochrome, or Bayer CFA pixels")
                metadata = dng_metadata
            else:
                metadata = _camera_raw_calibration(opened_path, raw)
            black = np.asarray(raw.black_level_per_channel, dtype=np.float64)
            min_black_elems = 1 if raw.num_colors == 1 else 3
            if black.size < min_black_elems or not np.isfinite(black).all() or np.any(black < 0):
                raise ValueError("Invalid RAW black level")
            # LibRaw subtracts each channel's own black level, so the usable
            # range is set by the lowest one. Bayer sensors report four, one per
            # CFA position; skipping the second green can shrink the range by a
            # level and shift every output code.
            black_min = float((black[:1] if raw.num_colors == 1 else black).min())
            white = float(raw.white_level) - black_min
            if not math.isfinite(white) or not 0 < white <= 65535:
                raise ValueError("Invalid RAW white level")
            effective_settings = fallback_cfg
            # Workspace linear loads preserve LibRaw's camera-specific default.
            if (use_implicit_default or not isinstance(develop_settings, RawDevelopSettings)) and fallback_cfg.is_default():
                effective_settings = None
            post_kwargs = build_linear_rawpy_postprocess_kwargs(
                effective_settings,
                half_size=half_size,
                rawpy_module=rawpy,
            )
            from core.raw_native_demosaic import develop_linear_ahd
            _check_develop_cancel(should_cancel)
            rgb = develop_linear_ahd(
                raw, opened_path, post_kwargs, lambda: raw.postprocess(**post_kwargs),
                camera=(metadata.camera_make, metadata.camera_model), is_dng=dng_metadata is not None,
                rawpy_module=rawpy,
                admit_check=lambda extra: require_memory((0 if half_size else decode_bytes) + extra),
            )
    except (rawpy.LibRawFileUnsupportedError, rawpy.LibRawDataError) as exc:
        if is_dng:
            raise ValueError(
                f"Unsupported compressed or unreadable DNG ({os.fspath(path)}): {exc}"
            ) from exc
        raise
    _check_develop_cancel(should_cancel)
    if rgb.ndim == 2:
        rgb = cv2.cvtColor(rgb, cv2.COLOR_GRAY2BGR)
        mono_bgr = True
    elif rgb.ndim == 3 and rgb.shape[2] == 1:
        rgb = cv2.cvtColor(rgb[:, :, 0], cv2.COLOR_GRAY2BGR)
        mono_bgr = True
    elif rgb.dtype == np.uint16 and rgb.ndim == 3 and rgb.shape[2] == 3:
        mono_bgr = False
    else:
        raise ValueError("LibRaw returned an unsupported image")
    if rgb.dtype != np.uint16:
        raise ValueError("LibRaw returned an unsupported image")
    band_bytes = 4 << 20
    band_rows = max(1, band_bytes // max(1, rgb.shape[1] * 6))
    resize_width, resize_height = (target_size if half_size else
                                   (max(1, int(rgb.shape[1] * scale_factor)),
                                    max(1, int(rgb.shape[0] * scale_factor))))
    resize_bytes = (resize_width * resize_height * 6
                    if scale_factor != 1 and (rgb.shape[1], rgb.shape[0]) != (resize_width, resize_height)
                    else 0)
    post_scratch = (min(rgb.shape[0], band_rows) * rgb.shape[1] * 6
                    + 65536 * 10 + resize_bytes)
    if not (rgb.flags.c_contiguous and rgb.flags.writeable):
        post_scratch = max(post_scratch, rgb.nbytes + resize_bytes + 65536 * 10)
    require_memory(post_scratch)
    # LibRaw has subtracted the channel black levels, but no_auto_scale leaves
    # the remaining sensor range unscaled. Apply the LUT in bounded row bands
    # in place to avoid allocating a second full-size 16-bit frame.
    is_bgr = mono_bgr
    if white != 65535:
        lut = np.minimum(np.rint(np.arange(65536, dtype=np.float64) *
                                 (65535.0 / white)), 65535).astype(np.uint16)
        if rgb.flags.writeable:
            # One compiled pass also stores the samples as BGR. The area
            # resize below treats every channel alike, so the swap may come
            # first.
            if not is_bgr and rgb.flags.c_contiguous:
                is_bgr = _apply_lut_as_bgr(rgb, lut)
            if not is_bgr:
                for start in range(0, rgb.shape[0], band_rows):
                    _check_develop_cancel(should_cancel)
                    stop = min(rgb.shape[0], start + band_rows)
                    rgb[start:stop] = lut[rgb[start:stop]]
        else:
            rgb = lut[rgb]
    _check_develop_cancel(should_cancel)
    if scale_factor != 1 and (rgb.shape[1], rgb.shape[0]) != (resize_width, resize_height):
        rgb = cv2.resize(rgb, (resize_width, resize_height), interpolation=cv2.INTER_AREA)
    if is_bgr:
        return rgb, metadata
    # Swap RGB to BGR in place on the owned buffer using bounded 4 MiB bands.
    if rgb.flags.c_contiguous and rgb.flags.writeable:
        from core.image_loader import _exchange_red_blue
        _exchange_red_blue(rgb)
        return rgb, metadata
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), metadata


def develop_linear(linear_bgr, metadata, *, develop_settings=None,
                   workers=min(8, os.cpu_count() or 1), should_cancel=None):
    """Render camera-linear pixels. A caller may lend workers within RAM admission."""
    def check_cancel():
        if should_cancel is not None and should_cancel():
            raise InterruptedError('RAW development cancelled')

    check_cancel()
    _validate_image(linear_bgr)
    matrix, neutral = _validate_metadata(metadata)
    conversion = matrix @ _RGB_TO_XYZ
    conversion /= conversion.sum(axis=1)[:, None]
    conversion = np.linalg.inv(conversion)
    wb = 1.0 / neutral
    wb /= wb.min()
    gain = 1.0
    if develop_settings is not None:
        from core.raw_develop import RawDevelopSettings, compute_custom_wb_multipliers
        cfg = (
            develop_settings.normalized()
            if isinstance(develop_settings, RawDevelopSettings)
            else RawDevelopSettings.from_dict(develop_settings)
        )
        if cfg.wb_mode == "custom":
            shift = np.asarray(
                compute_custom_wb_multipliers(cfg.wb_temp_shift, cfg.wb_tint_shift)[:3],
                dtype=np.float64,
            )
            wb = wb * shift
            wb /= wb.min()
        if abs(cfg.exposure_ev) > 1e-6:
            gain = float(2.0 ** cfg.exposure_ev)
    height = linear_bgr.shape[0]
    scale = (wb * (gain / 65535.0)).astype(np.float32)
    conversion_f32 = np.ascontiguousarray(conversion, dtype=np.float32)

    from core._native import load_native
    native = load_native()
    native_develop = getattr(native, 'of_develop_linear_u16', None) if native is not None else None
    if native_develop is not None:
        strip_bytes = min(_DEVELOP_STRIP_ROWS, height) * linear_bgr.shape[1] * 80
        budget = require_memory(linear_bgr.nbytes + strip_bytes)
        max_threads = max(1, int(workers or 1))
        if height <= _DEVELOP_STRIP_ROWS:
            eff_workers = 1
        else:
            eff_workers = min(max_threads, max(1, (budget - linear_bgr.nbytes) // max(1, strip_bytes)))
        result = np.empty(linear_bgr.shape, dtype=np.uint16)
        chunk_rows = height if should_cancel is None else max(256, (height + 7) // 8)
        for start in range(0, height, chunk_rows):
            check_cancel()
            stop = min(height, start + chunk_rows)
            native_develop(linear_bgr, result, scale, conversion_f32, start, stop, True, True, eff_workers)
        check_cancel()
        return result

    strips = range(0, height, _DEVELOP_STRIP_ROWS)
    strip_bytes = min(_DEVELOP_STRIP_ROWS, height) * linear_bgr.shape[1] * 80
    # Admit the serial working set first; add workers only while the returned
    # budget covers their strips, so a tight budget develops serially instead
    # of failing.
    budget = require_memory(linear_bgr.nbytes + strip_bytes)
    workers = min(max(1, workers), 8, len(strips),
                  max(1, (budget - linear_bgr.nbytes) // strip_bytes))
    if len(strips) < 4 or (height * linear_bgr.shape[1]) <= 8192:
        workers = 1
    # Process bounded strips to avoid several full-frame floating point buffers.
    result = np.empty_like(linear_bgr)

    def develop_strip(start):
        stop = min(start + _DEVELOP_STRIP_ROWS, height)
        rgb = linear_bgr[start:stop, :, ::-1].astype(np.float32)
        rgb *= scale
        rgb = cv2.transform(rgb, conversion_f32)
        np.maximum(rgb, 0, out=rgb)
        # sRGB transfer, evaluated in place: the same float32 operations as
        # np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - 0.055)
        # without its full-strip temporaries.
        low = rgb <= 0.0031308
        linear_part = 12.92 * rgb[low]
        np.power(rgb, 1.0 / 2.4, out=rgb)
        rgb *= 1.055
        rgb -= 0.055
        rgb[low] = linear_part
        np.clip(rgb, 0, 1, out=rgb)
        rgb *= 65535
        np.rint(rgb, out=rgb)
        result[start:stop] = rgb[:, :, ::-1]

    if workers == 1:
        for start in strips:
            check_cancel()
            develop_strip(start)
    else:
        # Each worker writes its own strips using identical float32 arithmetic.
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=workers,
                                thread_name_prefix='openfocus-develop') as pool:
            # Join each bounded batch before checking the caller's cancellation
            # again. Some callbacks must run on the owning thread.
            for first in range(0, len(strips), workers):
                check_cancel()
                for _ in pool.map(develop_strip, strips[first:first + workers]):
                    pass
    check_cancel()
    return result


_DEVELOP_STRIP_ROWS = 128


def _rationals(values, signed=False):
    result = []
    limit = 2147483647 if signed else 4294967295
    for value in values:
        fraction = Fraction(float(value)).limit_denominator(1000000)
        if abs(fraction.numerator) > limit or fraction.denominator > limit:
            raise ValueError("Color metadata is outside DNG rational range")
        result.extend((fraction.numerator, fraction.denominator))
    return tuple(result)


def _normalize_dng_compression(compression):
    if compression is None or compression in (1, "1"):
        return None
    if isinstance(compression, str):
        key = compression.strip().lower()
        if key in ("", "none", "uncompressed"):
            return None
    raise ValueError(
        f"Unsupported 16-bit Linear DNG compression: {compression!r}; "
        "DNG requires uncompressed (Compression=1) for 16-bit integer images"
    )


def _write_linear_dng_atomic(path, linear_bgr, metadata, *, should_cancel=None,
                             px_size_um=None, display_preview=None, compression=None):
    """Write the DNG payload and replace the destination atomically.

    `px_size_um` is the physical pixel size of *these* pixels (after any
    loading scale). It is stored as ResolutionUnit=cm resolution tags so a
    re-import recovers the same microscopy calibration as a TIFF.

    `display_preview`, when supplied by RAW conversion, is bounded display RGB;
    it occupies a separate reduced IFD without changing the LinearRaw payload.
    """
    _normalize_dng_compression(compression)
    _validate_image(linear_bgr)
    matrix, neutral = _validate_metadata(metadata)
    matrix_values = _rationals(matrix.flat, signed=True)
    neutral_values = _rationals(neutral)
    # Do not write values that round to zero in the DNG representation.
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
        # TIFF stores pixels per resolution unit. Centimetres keep the DNG
        # readable while matching scalebar's explicit-unit detection.
        pixels_per_cm = 1e4 / px_size_um
        resolution = (pixels_per_cm, pixels_per_cm)
    tags = [
        (271, 's', 0, metadata.camera_make, False),
        (272, 's', 0, metadata.camera_model, False),
        (274, 'H', 1, 1, False),
        (50706, 'B', 4, (1, 4, 0, 0), False),
        (50707, 'B', 4, (1, 1, 0, 0), False),
        (50708, 's', 0, metadata.camera_model, False),
        (50713, 'H', 2, (1, 1), False),
        (50714, '2I', 3, (0, 1, 0, 1, 0, 1), False),
        (50717, 'I', 3, (65535, 65535, 65535), False),
        (50721, '2i', 9, matrix_values, False),
        (50728, '2I', 3, neutral_values, False),
        (50778, 'H', 1, 21, False),
    ]
    if metadata.profile_tags:
        tags = [tag for tag in tags if tag[0] not in _DNG_PROFILE_TYPES]
        tags.extend((code, dtype, count, value, False)
                    for code, dtype, count, value in metadata.profile_tags)
        profile_codes = {code for code, _, _, _ in metadata.profile_tags}
        if 50721 not in profile_codes and 50722 not in profile_codes:
            tags.append((50721, '2i', 9, matrix_values, False))
            if 50778 not in profile_codes:
                tags.append((50778, 'H', 1, 21, False))
        if not any(code in (50728, 50729) for code in profile_codes):
            tags.append((50728, '2I', 3, neutral_values, False))
    rows_per_strip = min(128, linear_bgr.shape[0])
    require_memory(rows_per_strip * linear_bgr.shape[1] * 12)
    def check_cancel():
        if should_cancel is not None and should_cancel():
            from core.registration import RegistrationCancelled
            raise RegistrationCancelled()

    check_cancel()

    def strips():
        for start in range(0, linear_bgr.shape[0], rows_per_strip):
            check_cancel()
            rgb = np.ascontiguousarray(linear_bgr[start:start + rows_per_strip, :, ::-1],
                                       dtype='<u2')
            yield rgb.tobytes()

    destination = os.path.abspath(os.fspath(path))
    directory = os.path.dirname(destination)
    fd, temporary = tempfile.mkstemp(prefix='.openfocus-', suffix='.dng', dir=directory)
    os.close(fd)
    try:
        with tifffile.TiffWriter(temporary, byteorder='<') as writer:
            writer.write(strips(), shape=linear_bgr.shape, dtype='<u2',
                         rowsperstrip=rows_per_strip,
                         compression=None, predictor=None,
                         planarconfig='contig', photometric=34892, subfiletype=0, metadata=None,
                         resolution=resolution,
                         resolutionunit=3 if resolution is not None else None,
                         subifds=1 if display_preview is not None else None,
                         extratags=tags, software='OpenFocus', description=None)
            if display_preview is not None:
                check_cancel()
                _write_display_ifd(writer, display_preview)
        check_cancel()
        apply_destination_mode(temporary, destination)
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def write_linear_dng(path, linear_bgr, metadata, *, should_cancel=None,
                     px_size_um=None, compression=None):
    """Atomically write a 16-bit, three-channel camera-linear DNG."""
    from utils.image_utils import imwrite_auto
    if os.path.splitext(os.fspath(path))[1].lower() != '.dng':
        raise ValueError("Linear DNG output requires a .dng extension")
    _normalize_dng_compression(compression)

    if not imwrite_auto(path, linear_bgr, linear_dng_metadata=metadata,
                        should_cancel=should_cancel,
                        linear_dng_px_size_um=px_size_um):
        raise OSError(f"Could not write linear DNG: {path}")


def _cfa_metadata(raw, source):
    """Describe unrotated LibRaw samples; never develop or rescale a mosaic."""
    sizes = raw.sizes
    if raw.raw_type != rawpy.RawType.Flat or raw.num_colors != 3:
        raise ValueError('Unsupported RAW sensor: expected a three-color flat CFA')
    pattern = raw.raw_pattern
    if pattern is None or pattern.shape not in ((2, 2), (6, 6)):
        raise ValueError('Unsupported RAW CFA layout (expected Bayer or X-Trans)')
    if not math.isclose(float(sizes.pixel_aspect), 1.0, abs_tol=1e-6):
        raise ValueError('Unsupported non-square or diagonal RAW sensor layout')
    repeat = pattern.shape
    # DNG CFA and black patterns start at ActiveArea; raw_color includes margins.
    indices = np.array([[raw.raw_color(y + sizes.top_margin, x + sizes.left_margin)
                         for x in range(repeat[1])]
                        for y in range(repeat[0])], dtype=np.uint8)
    description = raw.color_desc.decode('ascii').rstrip('\x00')
    try:
        colors = np.array([{'R': 0, 'G': 1, 'B': 2}[description[i]]
                           for i in indices.flat], dtype=np.uint8).reshape(repeat)
    except (KeyError, IndexError) as exc:
        raise ValueError('Unsupported RAW CFA color planes') from exc
    if (repeat == (2, 2) and tuple(colors.flat) not in (
            (0, 1, 1, 2), (1, 0, 2, 1), (1, 2, 0, 1), (2, 1, 1, 0))
            or repeat == (6, 6) and not _valid_xtrans(colors)):
        raise ValueError('Unsupported RAW CFA arrangement')
    top, left = int(sizes.top_margin), int(sizes.left_margin)
    bottom, right = top + int(sizes.height), left + int(sizes.width)
    if not (0 <= top < bottom <= sizes.raw_height and
            0 <= left < right <= sizes.raw_width):
        raise ValueError('Unsupported RAW active sensor bounds')
    if sizes.flip not in range(8):
        raise ValueError('Unsupported RAW orientation')
    matrix = np.asarray(raw.rgb_xyz_matrix, dtype=np.float64)[:3, :3]
    wb = np.asarray(raw.camera_whitebalance, dtype=np.float64)[:3]
    if wb.shape != (3,) or not np.isfinite(wb).all() or np.any(wb <= 0):
        raise ValueError('RAW is missing valid as-shot white balance')
    make, model = _camera_identity(source, raw)
    if (make, model) == ('OpenFocus', 'Linear RAW'):
        raise ValueError('Cannot identify the RAW camera for DNG calibration')
    metadata = LinearDNGMetadata(tuple(map(tuple, matrix)), tuple(wb[1] / wb), make, model)
    _validate_metadata(metadata)
    black = np.asarray(raw.black_level_per_channel, dtype=np.float64)
    if (black.size <= int(indices.max()) or not np.isfinite(black).all()
            or np.any(black < 0)):
        raise ValueError('Invalid RAW per-channel black levels')
    white = int(raw.white_level)
    channel_white = raw.camera_white_level_per_channel
    if channel_white is not None:
        used = np.asarray(channel_white)[np.unique(indices)]
        used = used[used > 0]
        if used.size and np.any(used != white):
            raise ValueError('Unsupported unequal channel saturation levels; CFA samples cannot be preserved exactly')
    if not 0 < white <= 65535 or np.any(black[indices] >= white):
        raise ValueError('Invalid RAW black/white level range')
    crop_origin, crop_size = (0, 0), (sizes.width, sizes.height)
    inset_width, inset_height = getattr(sizes, 'crop_width', 0), getattr(sizes, 'crop_height', 0)
    if inset_width > 0 and inset_height > 0:
        crop_x = int(getattr(sizes, 'crop_left_margin', left)) - left
        crop_y = int(getattr(sizes, 'crop_top_margin', top)) - top
        if not (0 <= crop_x < sizes.width and 0 <= crop_y < sizes.height
                and crop_x + inset_width <= sizes.width and crop_y + inset_height <= sizes.height):
            raise ValueError('Unsupported RAW default crop bounds')
        crop_origin, crop_size = (crop_x, crop_y), (inset_width, inset_height)
    orientation = (1, 2, 4, 3, 5, 8, 6, 7)[sizes.flip]
    return [
        (271, 's', 0, make, False), (272, 's', 0, model, False),
        (274, 'H', 1, orientation, False),
        (33421, 'H', 2, repeat, False),
        (33422, 'B', colors.size, tuple(colors.flat), False),
        (50706, 'B', 4, (1, 4, 0, 0), False),
        (50707, 'B', 4, (1, 3, 0, 0) if repeat == (6, 6) else (1, 1, 0, 0), False),
        (50708, 's', 0, model, False),
        (50710, 'B', 3, (0, 1, 2), False), (50711, 'H', 1, 1, False),
        (50713, 'H', 2, repeat, False),
        (50714, '2I', colors.size, _rationals(black[indices].flat), False),
        (50717, 'I', 1, white, False),
        (50719, 'I', 2, crop_origin, False),
        (50720, 'I', 2, crop_size, False),
        (50721, '2i', 9, _rationals(matrix.flat, signed=True), False),
        (50728, '2I', 3, _rationals(metadata.as_shot_neutral), False),
        (50778, 'H', 1, 21, False),
        (50829, 'I', 4, (0, 0, sizes.height, sizes.width), False),
    ]


def _conversion_display_preview(raw, source, should_cancel):
    """Reuse the bounded display reader; never unpack a second sensor."""
    from core.source_frames import _raw_preview, _UnavailablePreview, _small, PREVIEW_EDGE
    try:
        # CFA samples retain their orientation tag. LinearRaw export is already
        # oriented by LibRaw, so its display must use the same pixel domain.
        orientation = (1 if raw.raw_type == rawpy.RawType.Flat else
                       (1, 2, 4, 3, 5, 8, 6, 7)[raw.sizes.flip])
        preview = _raw_preview(raw, orientation, source, should_cancel)
    except InterruptedError:
        raise
    except (rawpy.LibRawError, OSError, ValueError, MemoryError):
        if should_cancel is not None and should_cancel():
            raise InterruptedError('DNG conversion cancelled')
        return None
    if isinstance(preview, _UnavailablePreview):
        return None
    if should_cancel is not None and should_cancel():
        raise InterruptedError('DNG conversion cancelled')
    preview = _small(preview, edge=min(PREVIEW_EDGE, max(raw.sizes.width, raw.sizes.height)))
    if preview.dtype == np.uint16:
        preview = (preview >> 8).astype(np.uint8)
    return np.ascontiguousarray(preview[:, :, ::-1])


def _write_display_ifd(writer, rgb, *, orientation=1):
    # Uncompressed RGB needs no optional codec and remains bounded to 768px.
    writer.write(rgb, photometric='rgb', planarconfig='contig', subfiletype=1,
                 metadata=None, description=None, software='OpenFocus',
                 extratags=[(274, 'H', 1, orientation, False),
                            (50970, 'I', 1, 2, False)])  # PreviewColorSpace: sRGB


def convert_raw_to_dng(path, source, *, should_cancel=None):
    """Export CFA samples losslessly, or preserve an existing DNG verbatim.

    Non-CFA three-color sensors use the explicit camera-linear LinearRaw
    representation. Unsupported calibration/layouts fail before publication.
    The caller owns destination reservation and atomic publication.
    """
    from utils.logging_setup import log_operation, log_action
    from core.registration import RegistrationCancelled
    if os.path.exists(path) and os.path.samefile(path, source):
        raise ValueError('DNG destination must differ from its source')
    stat = os.stat(source)
    source_stamp = (stat.st_size, stat.st_mtime_ns)

    def check_source():
        stat = os.stat(source)
        if (stat.st_size, stat.st_mtime_ns) != source_stamp:
            raise OSError(f'Source changed during DNG conversion: {source}')

    def check_cancel():
        if should_cancel is not None and should_cancel():
            raise InterruptedError('DNG conversion cancelled')

    with log_operation('converter.dng', source=os.fspath(source), output=os.fspath(path)) as operation:
        try:
            check_cancel()
            try:
                with tifffile.TiffFile(source) as tif:
                    existing_dng = bool(tif.is_dng)
            except (OSError, ValueError, tifffile.TiffFileError):
                existing_dng = False
            if existing_dng:
                # Preserve profiles, opcodes, linearization and private camera
                # metadata that LibRaw's Python API cannot round-trip.
                with rawpy.RawPy() as raw:
                    raw.open_file(os.fspath(source))
                    if raw.sizes.raw_width <= 0 or raw.sizes.raw_height <= 0:
                        raise ValueError('Invalid DNG dimensions')
                with open(source, 'rb') as incoming, open(path, 'wb') as outgoing:
                    while True:
                        check_cancel()
                        chunk = incoming.read(1024 * 1024)
                        if not chunk:
                            break
                        outgoing.write(chunk)
                log_action('converter.dng.format', format='original DNG (unchanged)')
                check_cancel()
                check_source()
                return
            with rawpy.RawPy() as raw:
                raw.open_file(os.fspath(source))
                check_cancel()
                display_preview = _conversion_display_preview(raw, source, should_cancel)
                check_cancel()
                check_source()
                if raw.raw_type != rawpy.RawType.Flat:
                    linear_sensor = True
                else:
                    linear_sensor = False
                    check_cancel()
                    tags = _cfa_metadata(raw, source)
                    # Trim only masked optical borders. This keeps odd sensor
                    # margins from triggering LibRaw's Bayer phase rounding.
                    pixels = raw.raw_image_visible
                    if (pixels.dtype != np.uint16 or pixels.ndim != 2
                            or pixels.shape != (raw.sizes.height, raw.sizes.width)):
                        raise ValueError('Unsupported RAW sample representation')
                    if pixels.nbytes > 2**32 - 1024 * 1024:
                        raise ValueError('CFA DNG exceeds the standard TIFF 4 GiB limit')
                    rows = min(128, pixels.shape[0])

                    def strips():
                        for start in range(0, pixels.shape[0], rows):
                            check_cancel()
                            # tobytes packs strided visible rows directly, even
                            # when LibRaw's optical border adds row padding.
                            yield pixels[start:start + rows].astype('<u2', copy=False).tobytes()

                    with tifffile.TiffWriter(path, byteorder='<', bigtiff=False) as writer:
                        writer.write(strips(), shape=pixels.shape, dtype='<u2',
                                     rowsperstrip=rows, photometric=32803,
                                     subfiletype=0, metadata=None, description=None, software='OpenFocus',
                                     subifds=1 if display_preview is not None else None, extratags=tags)
                        if display_preview is not None:
                            check_cancel()
                            _write_display_ifd(writer, display_preview,
                                               orientation=(1, 2, 4, 3, 5, 8, 6, 7)[raw.sizes.flip])
                    log_action('converter.dng.format', format='CFA', repeat=raw.raw_pattern.shape,
                               width=pixels.shape[1], height=pixels.shape[0], storage_bits=16,
                               white_level=raw.white_level)
            if linear_sensor:
                check_cancel()
                pixels, metadata = load_linear_raw(source)
                check_source()
                _write_linear_dng_atomic(path, pixels, metadata, should_cancel=should_cancel,
                                         display_preview=display_preview)
                log_action('converter.dng.format', format='LinearRaw (camera-linear RGB)')
            check_cancel()
            check_source()
        except (InterruptedError, RegistrationCancelled):
            operation.cancel()
            raise
