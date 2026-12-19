"""Bounded EXIF extraction for camera RAW containers without decoding pixels.

Supports:
- TIFF-structured RAWs (DNG, CR2, NEF, ARW, ORF, RW2, PEF, SRW, BigTIFF)
- Panasonic RW2 embedded JPEG APP1 fallback (tag 0x002E / JpgFromRaw)
- Canon CR3 ISOBMFF containers (moov -> Canon UUID -> CMT1/CMT2/CMT4)
- Fujifilm RAF containers (bounded embedded JPEG APP1 scan + header fallback)
- Resilient per-tag sanitization so one exotic vendor tag never drops
  standard camera, lens, exposure, date, or GPS metadata on export.
"""
from __future__ import annotations

import io
import math
import numbers
import os
import struct
from typing import Optional

from PIL import Image as PILImage

from utils.image_utils import (
    _EXIF_IFD,
    _EXPORT_EXIF_DROP,
    _EXPORT_IFD0_TAGS,
    _GPS_IFD,
    _register_exif_tag_types,
    _sanitize_exif,
)
from utils.logging_setup import get_logger

_logger = get_logger(__name__)

RAW_TIFF_MAGICS = frozenset({
    b"II*\x00", b"MM\x00*", b"IIRO", b"IIRS", b"MMOR", b"IIU\x00", b"II+\x00", b"MM\x00+",
})

_CANON_CR3_UUID = bytes.fromhex("85c0b687820f11e08111f4ce462b6a48")
_RAF_MAGIC = b"FUJIFILMCCD-RAW "
_MAX_EXIF_BYTES = 16 * 1024 * 1024
_MAX_CR3_BOX_BYTES = 1024 * 1024
_MAX_JPEG_HEADER_SCAN = 512 * 1024
_MAX_IFD_ENTRIES = 4096
_DNG_UNIQUE_CAMERA_MODEL_TAG = 50708
_RW2_JPG_FROM_RAW_TAG = 0x002E
_TIFF_JPEG_OFFSET_TAG = 513
_TIFF_JPEG_LENGTH_TAG = 514
_TIFF_TYPE_SIZES = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8, 13: 4, 16: 8, 17: 8, 18: 8}


class _ExifReadLimit(Exception):
    """Stop Pillow's IFD parser immediately (Pillow catches OSError per tag)."""

    def __init__(self, size: int):
        self.size = int(size)
        super().__init__(f"Bounded RAW EXIF read limit exceeded ({self.size} bytes)")


class _BoundedReader:
    """Bound total bytes read while Pillow or IFD parsers walk metadata."""

    def __init__(self, stream, limit: int = _MAX_EXIF_BYTES):
        self.stream, self.limit, self.remaining = stream, int(limit), int(limit)

    def read(self, size: int = -1) -> bytes:
        if size < 0:
            raise _ExifReadLimit(self.limit - self.remaining)
        if size > self.remaining:
            raise _ExifReadLimit(self.limit - self.remaining + size)
        data = self.stream.read(size)
        self.remaining -= len(data)
        return data

    def seek(self, *args):
        return self.stream.seek(*args)

    def tell(self):
        return self.stream.tell()


def _is_blank_value(value) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip("\x00 ")
    if isinstance(value, numbers.Real):
        try:
            return not math.isfinite(float(value))
        except (TypeError, ValueError, ZeroDivisionError, OverflowError):
            return True
    if isinstance(value, (tuple, list)):
        return not value or all(_is_blank_value(item) for item in value)
    return False


def _try_serialize_exif(exif_obj: PILImage.Exif) -> bytes:
    if len(exif_obj) <= 1:
        return b""
    try:
        return exif_obj.tobytes()
    except Exception:
        _logger.debug("EXIF serialization failed", exc_info=True)
        return b""


def _get_sub_ifd(src: PILImage.Exif, tag: int) -> dict:
    if isinstance(raw := src.get(tag), dict):
        return dict(raw)
    try:
        return dict(src.get_ifd(tag))
    except Exception:
        _logger.debug("EXIF sub-IFD %d unreadable", tag, exc_info=True)
        return {}


def _collect_sanitized_tags(items, *, drop=(), probe_fn=None) -> dict:
    out = {}
    for k, v in items:
        if k in drop or _is_blank_value(v):
            continue
        if isinstance(v, tuple):
            cleaned = []
            for item in v:
                if isinstance(item, numbers.Real):
                    try:
                        if not math.isfinite(float(item)):
                            cleaned = None
                            break
                    except (TypeError, ValueError, ZeroDivisionError, OverflowError):
                        cleaned = None
                        break
                cleaned.append(item)
            val = None if cleaned is None else tuple(cleaned)
        else:
            val = v
        if val is not None and (probe_fn is None or probe_fn(k, val)):
            out[k] = val
    return out


def _build_sanitized_exif(src, raw_exif_ifd, raw_gps_ifd, *, probe_fn=None) -> PILImage.Exif:
    out = PILImage.Exif()
    out.endian = "<"
    out[274] = 1
    ifd0_items = []
    for tag in sorted(_EXPORT_IFD0_TAGS):
        if tag in src:
            try:
                ifd0_items.append((tag, src[tag]))
            except Exception:
                _logger.debug("EXIF tag %d skipped", tag, exc_info=True)
    for tag, val in _collect_sanitized_tags(
        ifd0_items, probe_fn=(lambda k, v: probe_fn(k, v)) if probe_fn else None
    ).items():
        out[tag] = val
    for sub_ifd, raw_sub, drop, require_lat_lon in (
        (_EXIF_IFD, raw_exif_ifd, _EXPORT_EXIF_DROP | {0xA005}, False),
        (_GPS_IFD, raw_gps_ifd, (), True),
    ):
        kept = _collect_sanitized_tags(
            raw_sub.items(), drop=drop,
            probe_fn=(lambda k, v, s=sub_ifd: probe_fn(k, v, sub_ifd=s)) if probe_fn else None,
        )
        if kept and (not require_lat_lon or (2 in kept and 4 in kept)):
            out[sub_ifd] = kept
    return out


def sanitize_exif_resilient(src: PILImage.Exif) -> bytes:
    """Sanitize a parsed Pillow Exif object into export-safe EXIF bytes."""
    _register_exif_tag_types()
    try:
        if 272 not in src and _DNG_UNIQUE_CAMERA_MODEL_TAG in src:
            if isinstance(u := src[_DNG_UNIQUE_CAMERA_MODEL_TAG], str) and u.strip("\x00 "):
                src[272] = u.strip("\x00 ")
    except Exception:
        _logger.debug("DNG model tag fixup skipped", exc_info=True)
    if not (isinstance(src.get(_EXIF_IFD), dict) or isinstance(src.get(_GPS_IFD), dict)):
        try:
            if (sanitized := _sanitize_exif(src)) is not None and (encoded := sanitized.tobytes()):
                return encoded
        except Exception:
            _logger.debug("EXIF sanitize attempt failed", exc_info=True)
    raw_exif_ifd, raw_gps_ifd = _get_sub_ifd(src, _EXIF_IFD), _get_sub_ifd(src, _GPS_IFD)
    if encoded := _try_serialize_exif(_build_sanitized_exif(src, raw_exif_ifd, raw_gps_ifd)):
        return encoded

    def _test_probe(tag, value, sub_ifd=None) -> bool:
        probe = PILImage.Exif()
        probe.endian = "<"
        probe[274] = 1
        try:
            if sub_ifd is None:
                probe[tag] = value
            else:
                probe[sub_ifd] = {tag: value}
            probe.tobytes()
            return True
        except Exception:
            _logger.debug("EXIF tag probe failed", exc_info=True)
            return False

    return _try_serialize_exif(_build_sanitized_exif(src, raw_exif_ifd, raw_gps_ifd, probe_fn=_test_probe))


def extract_jpeg_app1_exif(stream, *, start_offset: int = 0, max_length: Optional[int] = None,
                           max_scan_bytes: int = _MAX_JPEG_HEADER_SCAN) -> bytes:
    """Scan only JPEG header markers for an APP1 ``Exif\\x00\\x00`` segment."""
    limit = max_scan_bytes if max_length is None else min(max_scan_bytes, max_length)
    if limit < 2:
        return b""
    try:
        stream.seek(start_offset)
        if stream.read(2) != b"\xff\xd8":
            return b""
    except OSError:
        return b""
    scanned = 2
    while scanned < limit:
        if stream.read(1) != b"\xff" or (scanned := scanned + 1) >= limit:
            return b""
        marker = stream.read(1)
        while marker == b"\xff":
            scanned += 1
            if scanned >= limit:
                return b""
            marker = stream.read(1)
        if not marker:
            return b""
        scanned += 1
        code = marker[0]
        if code in (0xD9, 0xDA):
            return b""
        if 0xD0 <= code <= 0xD7 or code == 0x01:
            continue
        if limit - scanned < 2 or len(len_bytes := stream.read(2)) != 2:
            return b""
        scanned += 2
        seg_len = int.from_bytes(len_bytes, "big")
        if seg_len < 2 or (payload_len := seg_len - 2) > limit - scanned:
            return b""
        if code == 0xE1 and payload_len >= 6:
            if len(prefix := stream.read(6)) != 6:
                return b""
            payload_len -= 6
            scanned += 6
            if prefix == b"Exif\x00\x00":
                rest = stream.read(payload_len)
                return prefix + rest if len(rest) == payload_len else b""
        stream.seek(payload_len, os.SEEK_CUR)
        scanned += payload_len
    return b""


def _scan_classic_ifd0_minimal(stream, endian: str, ifd_offset: int, file_size: int):
    """Read classic IFD0 directory entries without eagerly loading large blobs."""
    if ifd_offset < 8 or ifd_offset + 2 > file_size:
        return {}, None, None, None
    stream.seek(ifd_offset)
    if len(raw_count := stream.read(2)) != 2:
        return {}, None, None, None
    count = struct.unpack(endian + "H", raw_count)[0]
    if count == 0 or count > _MAX_IFD_ENTRIES or ifd_offset + 2 + count * 12 > file_size:
        return {}, None, None, None
    if len(directory := stream.read(count * 12)) != count * 12:
        return {}, None, None, None

    scalars, wanted = {}, _EXPORT_IFD0_TAGS | {274, _DNG_UNIQUE_CAMERA_MODEL_TAG}
    exif_offset = gps_offset = rw2_jpeg = jpeg_off = jpeg_len = None
    for index in range(count):
        tag, field_type, length, data = struct.unpack_from(endian + "HHI4s", directory, index * 12)
        if tag in (_EXIF_IFD, _GPS_IFD, _TIFF_JPEG_OFFSET_TAG, _TIFF_JPEG_LENGTH_TAG) and length == 1:
            val = struct.unpack(endian + "I", data)[0]
            if tag == _EXIF_IFD:
                exif_offset = val
            elif tag == _GPS_IFD:
                gps_offset = val
            elif tag == _TIFF_JPEG_OFFSET_TAG:
                jpeg_off = val
            else:
                jpeg_len = val
            continue
        if tag == _RW2_JPG_FROM_RAW_TAG and field_type in (1, 7) and length > 16:
            if 8 <= (off := struct.unpack(endian + "I", data)[0]) < file_size:
                rw2_jpeg = (off, min(length, file_size - off))
            continue
        if tag not in wanted or field_type not in _TIFF_TYPE_SIZES:
            continue
        byte_len = _TIFF_TYPE_SIZES[field_type] * length
        if not 0 < byte_len <= 65536:
            continue
        if byte_len <= 4:
            raw_val = data[:byte_len]
        else:
            val_offset = struct.unpack(endian + "I", data)[0]
            if val_offset < 8 or val_offset + byte_len > file_size:
                continue
            stream.seek(val_offset)
            if len(raw_val := stream.read(byte_len)) != byte_len:
                continue
        if field_type == 2:
            if text := raw_val.split(b"\x00", 1)[0].decode("utf-8", errors="replace").strip():
                scalars[tag] = text
        elif field_type == 3 and length == 1:
            scalars[tag] = struct.unpack(endian + "H", raw_val)[0]
        elif field_type == 4 and length == 1:
            scalars[tag] = struct.unpack(endian + "I", raw_val)[0]
        elif field_type == 5 and length == 1:
            num, den = struct.unpack(endian + "II", raw_val)
            if den:
                scalars[tag] = num / den
    embedded_jpeg = rw2_jpeg
    if embedded_jpeg is None and jpeg_off is not None and jpeg_len is not None and 8 <= jpeg_off < file_size and jpeg_len > 16:
        embedded_jpeg = (jpeg_off, min(jpeg_len, file_size - jpeg_off))
    return scalars, exif_offset, gps_offset, embedded_jpeg


def _stream_size(stream) -> int:
    pos = stream.tell()
    try:
        stream.seek(0, os.SEEK_END)
        return stream.tell()
    finally:
        stream.seek(pos)


def read_tiff_raw_exif_from_stream(stream, magic: bytes) -> bytes:
    """Read sanitized EXIF from an open TIFF-based RAW stream positioned at byte 4."""
    if magic not in RAW_TIFF_MAGICS:
        return b""
    stream = _BoundedReader(stream)
    endian = "<" if magic[:2] == b"II" else ">"
    if magic in (b"II+\x00", b"MM\x00+"):
        if len(rest := stream.read(12)) != 12:
            return b""
        offset_size, zero = struct.unpack(endian + "HH", rest[:4])
        if offset_size != 8 or zero != 0:
            return b""
        try:
            src = PILImage.Exif()
            src.endian, src.bigtiff = endian, True
            src.load_from_fp(stream, struct.unpack(endian + "Q", rest[4:12])[0])
            return sanitize_exif_resilient(src)
        except Exception:
            _logger.debug("BigTIFF EXIF load failed", exc_info=True)
            return b""

    if len(offset_bytes := stream.read(4)) != 4:
        return b""
    ifd_offset = int.from_bytes(offset_bytes, "little" if endian == "<" else "big")
    src = PILImage.Exif()
    src.endian = endian
    loaded_ok = False
    # Skip Pillow's eager IFD0 load on RW2 so JpgFromRaw isn't pulled in upfront.
    if magic != b"IIU\x00":
        try:
            src.load_from_fp(stream, ifd_offset)
            loaded_ok = bool(len(src))
        except Exception:
            _logger.debug("EXIF IFD0 load skipped", exc_info=True)
    has_exif_ifd = False
    if loaded_ok:
        try:
            has_exif_ifd = bool(src.get_ifd(_EXIF_IFD))
        except Exception:
            has_exif_ifd = False
    if not loaded_ok or not has_exif_ifd:
        try:
            file_size = _stream_size(stream)
            scalars, exif_off, gps_off, embedded_jpeg = _scan_classic_ifd0_minimal(stream, endian, ifd_offset, file_size)
            if not loaded_ok:
                src = PILImage.Exif()
                src.endian = endian
                for tag, val in scalars.items():
                    if tag in _EXPORT_IFD0_TAGS or tag == _DNG_UNIQUE_CAMERA_MODEL_TAG:
                        src[tag] = val
                for sub_tag, sub_off in ((_EXIF_IFD, exif_off), (_GPS_IFD, gps_off)):
                    if sub_off and 8 <= sub_off < file_size:
                        sub = PILImage.Exif()
                        sub.endian = endian
                        try:
                            sub.load_from_fp(stream, sub_off)
                            if len(sub):
                                src[sub_tag] = dict(sub.items())
                                if sub_tag == _EXIF_IFD:
                                    has_exif_ifd = True
                        except Exception:
                            _logger.debug("EXIF sub-IFD load skipped", exc_info=True)
            if not has_exif_ifd and embedded_jpeg is not None:
                if app1 := extract_jpeg_app1_exif(stream, start_offset=embedded_jpeg[0], max_length=embedded_jpeg[1]):
                    donor = PILImage.Exif()
                    donor.load(app1)
                    for tag in _EXPORT_IFD0_TAGS:
                        if tag not in src and tag in donor and not _is_blank_value(donor[tag]):
                            src[tag] = donor[tag]
                    for sub_tag in (_EXIF_IFD, _GPS_IFD):
                        if extra := _get_sub_ifd(donor, sub_tag):
                            if merged := {**extra, **_get_sub_ifd(src, sub_tag)}:
                                src[sub_tag] = merged
        except Exception:
            _logger.debug("Embedded JPEG EXIF merge skipped", exc_info=True)
    return sanitize_exif_resilient(src) if len(src) else b""


def _iter_iso_boxes(stream, start: int, end: int):
    """Yield ``(kind, payload_start, box_end)`` within an ISOBMFF container."""
    position = start
    for _ in range(_MAX_IFD_ENTRIES):
        if position + 8 > end:
            return
        stream.seek(position)
        if len(header := stream.read(8)) != 8:
            return
        length, kind, header_size = int.from_bytes(header[:4], "big"), header[4:], 8
        if length == 1:
            if len(extra := stream.read(8)) != 8:
                return
            length, header_size = int.from_bytes(extra, "big"), 16
        elif length == 0:
            length = end - position
        if length < header_size or position + length > end:
            return
        yield kind, position + header_size, position + length
        position += length


def read_cr3_exif_from_stream(stream) -> bytes:
    """Extract sanitized EXIF from a Canon CR3 ISOBMFF stream (CMT1/CMT2/CMT4)."""
    try:
        file_size = _stream_size(stream)
    except OSError:
        return b""
    if file_size < 16:
        return b""
    is_cr3 = False
    for kind, start, end in _iter_iso_boxes(stream, 0, min(file_size, 4096)):
        if kind == b"ftyp":
            stream.seek(start)
            is_cr3 = b"crx " in stream.read(min(end - start, 256))
            break
    if not is_cr3:
        return b""
    cmt_blobs = {}
    for kind, start, end in _iter_iso_boxes(stream, 0, file_size):
        if kind != b"moov":
            continue
        for child, c_start, c_end in _iter_iso_boxes(stream, start, end):
            if child != b"uuid" or c_start + 16 > c_end:
                continue
            stream.seek(c_start)
            if stream.read(16) != _CANON_CR3_UUID:
                continue
            for item, payload_start, item_end in _iter_iso_boxes(stream, c_start + 16, c_end):
                size = item_end - payload_start
                if item in (b"CMT1", b"CMT2", b"CMT4") and 8 <= size <= _MAX_CR3_BOX_BYTES:
                    stream.seek(payload_start)
                    data = stream.read(size)
                    if len(data) == size and data[:4] in (b"II*\x00", b"MM\x00*"):
                        cmt_blobs[item] = data
            if cmt_blobs:
                break
        if cmt_blobs:
            break
    if not cmt_blobs:
        return b""
    combined = PILImage.Exif()
    combined.endian = "<"
    if b"CMT1" in cmt_blobs:
        try:
            ifd0 = PILImage.Exif()
            ifd0.load(b"Exif\x00\x00" + cmt_blobs[b"CMT1"])
            for tag, val in ifd0.items():
                combined[tag] = val
            for sub in (_EXIF_IFD, _GPS_IFD):
                if sub_dict := dict(ifd0.get_ifd(sub)):
                    combined[sub] = sub_dict
        except Exception:
            _logger.debug("CR3 CMT1 EXIF parse skipped", exc_info=True)
    for box_name, sub_ifd in ((b"CMT2", _EXIF_IFD), (b"CMT4", _GPS_IFD)):
        if box_name in cmt_blobs:
            try:
                box_exif = PILImage.Exif()
                box_exif.load(b"Exif\x00\x00" + cmt_blobs[box_name])
                if tags := dict(box_exif.items()):
                    combined[sub_ifd] = {**_get_sub_ifd(combined, sub_ifd), **tags}
            except Exception:
                _logger.debug("CR3 CMT box EXIF parse skipped", exc_info=True)
    return sanitize_exif_resilient(combined) if len(combined) else b""


def _raf_header_make_model(header: bytes) -> Optional[tuple[str, str]]:
    if len(header) < 92 or header[:16] != _RAF_MAGIC:
        return None
    model, separator, padding = header[28:60].partition(b"\x00")
    if separator and padding.strip(b"\x00 "):
        return None
    model = model.strip(b" ")
    if (not model or any(b < 32 or b > 126 for b in model)
            or not any(48 <= b <= 57 or 65 <= b <= 90 or 97 <= b <= 122 for b in model)):
        return None
    return "FUJIFILM", model.decode("ascii")


def read_raf_exif_from_stream(stream) -> bytes:
    """Extract sanitized EXIF from a Fujifilm RAF stream without reading pixels."""
    try:
        file_size = _stream_size(stream)
        stream.seek(0)
        header = stream.read(92)
    except OSError:
        return b""
    if len(header) != 92 or header[:16] != _RAF_MAGIC:
        return b""
    jpeg_offset = int.from_bytes(header[84:88], "big")
    jpeg_length = int.from_bytes(header[88:92], "big")
    if 92 <= jpeg_offset < file_size and 4 <= jpeg_length <= file_size - jpeg_offset:
        if app1 := extract_jpeg_app1_exif(stream, start_offset=jpeg_offset, max_length=jpeg_length):
            try:
                src = PILImage.Exif()
                src.load(app1)
                if encoded := sanitize_exif_resilient(src):
                    return encoded
            except Exception:
                _logger.debug("RAF embedded JPEG EXIF skipped", exc_info=True)
    if (identity := _raf_header_make_model(header)) is not None:
        fallback = PILImage.Exif()
        fallback.endian, fallback[271], fallback[272], fallback[274] = "<", identity[0], identity[1], 1
        return sanitize_exif_resilient(fallback)
    return b""


def read_container_raw_exif(path: str | os.PathLike, magic: bytes = b"") -> bytes:
    """Read EXIF from non-TIFF RAW containers (Fujifilm RAF, Canon CR3)."""
    try:
        with open(path, "rb") as stream:
            head = magic if len(magic) == 4 else stream.read(4)
            if head == b"FUJI":
                return read_raf_exif_from_stream(stream)
            stream.seek(4)
            if stream.read(4) == b"ftyp":
                return read_cr3_exif_from_stream(stream)
    except Exception:
        _logger.debug("Container RAW EXIF read failed", exc_info=True)
        return b""
    return b""


def read_raw_exif_bytes(path_or_bytes) -> bytes:
    """Read export-safe EXIF bytes from any supported RAW file path or buffer."""
    if isinstance(path_or_bytes, (bytes, bytearray, memoryview)):
        return _read_raw_exif_from_stream(io.BytesIO(bytes(path_or_bytes)))
    try:
        with open(os.fspath(path_or_bytes), "rb") as file_stream:
            return _read_raw_exif_from_stream(file_stream)
    except OSError:
        return b""


def _read_raw_exif_from_stream(stream) -> bytes:
    if len(magic := stream.read(4)) != 4:
        return b""
    if magic in RAW_TIFF_MAGICS:
        return read_tiff_raw_exif_from_stream(stream, magic)
    if magic == b"FUJI":
        return read_raf_exif_from_stream(stream)
    return read_cr3_exif_from_stream(stream) if stream.read(4) == b"ftyp" else b""


def read_raw_timestamp(path_or_bytes) -> Optional[float]:
    """Extract capture timestamp from RAW EXIF."""
    from datetime import datetime
    if not (raw_bytes := read_raw_exif_bytes(path_or_bytes)):
        return None
    try:
        exif = PILImage.Exif()
        exif.load(raw_bytes)
    except Exception:
        _logger.debug("RAW EXIF timestamp parse failed", exc_info=True)
        return None
    exif_ifd = _get_sub_ifd(exif, _EXIF_IFD)
    for raw_val in (exif_ifd.get(36867), exif.get(36867), exif_ifd.get(36868), exif.get(36868), exif.get(306)):
        if isinstance(raw_val, bytes):
            raw_val = raw_val.decode("ascii", errors="ignore")
        if not isinstance(raw_val, str) or not (text := raw_val.strip("\x00 ").strip()):
            continue
        for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y:%m:%d %H:%M:%S.%f"):
            try:
                return datetime.strptime(text, fmt).timestamp()
            except ValueError:
                continue
    return None
