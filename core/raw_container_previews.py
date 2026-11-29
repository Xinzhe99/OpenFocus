"""Locate embedded preview JPEGs in RAW containers that tifffile cannot open.

Olympus/OM System ORF uses a TIFF layout with its own magic number, and
Canon CR3 uses ISO base media boxes. Both carry a camera-rendered JPEG next to
the sensor data. These parsers read only small, bounds-checked header fields
and return candidate ``(offset, length)`` ranges, largest preview first. The
caller validates each range (size cap, memory admission, JPEG start marker)
before reading it. An unknown or malformed layout returns no ranges; it never
raises, except for cancellation.
"""

import struct

ORF_MAGIC = {b'IIRO', b'IIRS', b'MMOR'}
# Box ids from the public CR3 format description.
CR3_PREVIEW_UUID = bytes.fromhex('eaf42b5e1c984b88b9fbb7dc406e4d16')
CR3_METADATA_UUID = bytes.fromhex('85c0b687820f11e08111f4ce462b6a48')

_MAX_IFD_ENTRIES = 512
_MAX_BOXES = 64


class _Malformed(Exception):
    pass


class _Reader:
    """Bounded reads from an open binary stream of known size."""

    def __init__(self, stream, size, should_cancel):
        self.stream, self.size, self.should_cancel = stream, size, should_cancel

    def read(self, offset, length):
        if self.should_cancel is not None and self.should_cancel():
            raise InterruptedError('Source preview cancelled')
        if offset < 0 or length < 0 or offset + length > self.size:
            raise _Malformed
        self.stream.seek(offset)
        data = self.stream.read(length)
        if len(data) != length:
            raise _Malformed
        return data

    def ifd(self, offset, bo):
        """Return {tag: (type, count, raw 4-byte value field)} for one IFD."""
        count, = struct.unpack(bo + 'H', self.read(offset, 2))
        if count > _MAX_IFD_ENTRIES:
            raise _Malformed
        data = self.read(offset + 2, 12 * count)
        entries = {}
        for index in range(count):
            tag, kind, items = struct.unpack_from(bo + 'HHI', data, 12 * index)
            entries.setdefault(tag, (kind, items, data[12 * index + 8:12 * index + 12]))
        return entries


def _scalar(entry, bo):
    """One SHORT/LONG/IFD value stored inline in the entry, else None."""
    if entry is None:
        return None
    kind, count, field = entry
    if count != 1:
        return None
    if kind == 3:
        return struct.unpack(bo + 'H', field[:2])[0]
    if kind in (4, 13):
        return struct.unpack(bo + 'I', field)[0]
    return None


def _undefined_range(entry, bo):
    """Offset and length of an out-of-line UNDEFINED/BYTE value."""
    if entry is None or entry[0] not in (1, 7) or entry[1] <= 4:
        return None
    return struct.unpack(bo + 'I', entry[2])[0], entry[1]


def orf_jpeg_ranges(stream, size, should_cancel=None):
    """Preview ranges from the Olympus MakerNote of an ORF file.

    Layout: IFD0 -> Exif IFD (0x8769) -> MakerNote (0x927C). The MakerNote
    starts with ``OLYMPUS\\0`` + byte order (IFD at +12) or
    ``OM SYSTEM\\0\\0\\0`` + byte order (IFD at +16); its offsets are relative
    to the MakerNote start. CameraSettings (0x2020) holds PreviewImageValid
    (0x0100), PreviewImageStart (0x0101) and PreviewImageLength (0x0102). The
    MakerNote's own small ThumbnailImage (0x0100) follows as a fallback.
    Older MakerNote layouts yield nothing.
    """
    reader = _Reader(stream, size, should_cancel)
    ranges = []
    try:
        header = reader.read(0, 8)
        if header[:4] not in ORF_MAGIC:
            return ranges
        bo = '<' if header[:2] == b'II' else '>'
        ifd0 = reader.ifd(struct.unpack(bo + 'I', header[4:8])[0], bo)
        exif_offset = _scalar(ifd0.get(0x8769), bo)
        if exif_offset is None:
            return ranges
        makernote = _undefined_range(reader.ifd(exif_offset, bo).get(0x927C), bo)
        if makernote is None or makernote[1] < 16:
            return ranges
        base = makernote[0]
        prefix = reader.read(base, 16)
        if prefix.startswith(b'OLYMPUS\x00'):
            order, ifd_at = prefix[8:10], 12
        elif prefix.startswith(b'OM SYSTEM\x00\x00\x00'):
            order, ifd_at = prefix[12:14], 16
        else:
            return ranges
        if order not in (b'II', b'MM'):
            return ranges
        mbo = '<' if order == b'II' else '>'
        entries = reader.ifd(base + ifd_at, mbo)
        settings_offset = _scalar(entries.get(0x2020), mbo)
        if settings_offset is not None and entries[0x2020][0] in (4, 13):
            settings = reader.ifd(base + settings_offset, mbo)
            valid = _scalar(settings.get(0x0100), mbo)
            start = _scalar(settings.get(0x0101), mbo)
            length = _scalar(settings.get(0x0102), mbo)
            # Range checks against the file happen when the caller reads it.
            if valid in (None, 1) and start and length:
                ranges.append((base + start, length))
        thumbnail = _undefined_range(entries.get(0x0100), mbo)
        if thumbnail is not None:
            ranges.append((base + thumbnail[0], thumbnail[1]))
    except (_Malformed, struct.error):
        pass
    return ranges


def _boxes(reader, start, end):
    """Yield (type, payload start, box end) for ISO boxes in [start, end)."""
    position = start
    for _ in range(_MAX_BOXES):
        if position + 8 > end:
            return
        size, kind = struct.unpack('>I4s', reader.read(position, 8))
        payload = position + 8
        if size == 1:
            size, = struct.unpack('>Q', reader.read(payload, 8))
            payload += 8
        elif size == 0:
            size = end - position
        box_end = position + size
        if box_end < payload or box_end > end:
            raise _Malformed
        yield kind, payload, box_end
        position = box_end


def _child(reader, start, end, kind):
    for child, payload, box_end in _boxes(reader, start, end):
        if child == kind:
            return payload, box_end
    return None


def cr3_jpeg_ranges(stream, size, should_cancel=None):
    """Preview ranges from a Canon CR3 box tree, reading box headers only.

    The top-level preview uuid box holds a PRVW box (about 1620x1080): a
    16-byte field block, a big-endian JPEG length at +20 and the JPEG at +24.
    The moov metadata uuid box holds a small THMB box (about 160x120) whose
    JPEG length sits at +16 and whose JPEG also starts at +24.
    """
    reader = _Reader(stream, size, should_cancel)
    ranges = []
    thumbnails = []
    try:
        if reader.read(4, 8) != b'ftypcrx ':
            return ranges
        for kind, payload, box_end in _boxes(reader, 0, size):
            if kind == b'uuid' and payload + 16 <= box_end and reader.read(payload, 16) == CR3_PREVIEW_UUID:
                # An 8-byte field block precedes PRVW in camera files; accept
                # PRVW directly after the id as well.
                for gap in (8, 0):
                    found = _child_at(reader, payload + 16 + gap, box_end, b'PRVW')
                    if found is not None:
                        ranges.extend(_jpeg_after_fields(reader, *found, length_at=12))
                        break
            elif kind == b'moov':
                for child, child_payload, child_end in _boxes(reader, payload, box_end):
                    if (child == b'uuid' and child_payload + 16 <= child_end
                            and reader.read(child_payload, 16) == CR3_METADATA_UUID):
                        found = _child(reader, child_payload + 16, child_end, b'THMB')
                        if found is not None:
                            thumbnails.extend(_jpeg_after_fields(reader, *found, length_at=8))
    except (_Malformed, struct.error):
        pass
    return ranges + thumbnails


def _child_at(reader, position, end, kind):
    """The box starting exactly at ``position`` when it has type ``kind``."""
    if position + 8 > end:
        return None
    size, child = struct.unpack('>I4s', reader.read(position, 8))
    if child != kind or size < 8 or position + size > end:
        return None
    return position + 8, position + size


def _jpeg_after_fields(reader, payload, box_end, length_at):
    """JPEG data follows a 16-byte field block; PRVW stores its length at
    +12 of the payload, THMB at +8."""
    if payload + 16 > box_end:
        return []
    length, = struct.unpack('>I', reader.read(payload + length_at, 4))
    start = payload + 16
    return [(start, length)] if 0 < length <= box_end - start else []
