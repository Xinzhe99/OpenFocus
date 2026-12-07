"""Locate embedded preview JPEGs in RAW containers that tifffile cannot open."""
import struct

ORF_MAGIC = {b'IIRO', b'IIRS', b'MMOR'}
RW2_MAGIC = b'IIU\x00'
CR3_PREVIEW_UUID = bytes.fromhex('eaf42b5e1c984b88b9fbb7dc406e4d16')
CR3_METADATA_UUID = bytes.fromhex('85c0b687820f11e08111f4ce462b6a48')
_MAX_IFD_ENTRIES, _MAX_BOXES, _RW2_JPG_FROM_RAW_TAG = 512, 64, 0x002E

class _Malformed(Exception):
    pass

class _Reader:
    def __init__(self, stream, size, should_cancel):
        self.stream, self.size, self.should_cancel = stream, size, should_cancel

    def read(self, offset, length):
        if self.should_cancel is not None and self.should_cancel():
            raise InterruptedError('Source preview cancelled')
        if offset < 0 or length < 0 or offset + length > self.size:
            raise _Malformed
        self.stream.seek(offset)
        if len(data := self.stream.read(length)) != length:
            raise _Malformed
        return data

    def ifd(self, offset, bo):
        count, = struct.unpack(bo + 'H', self.read(offset, 2))
        if count > _MAX_IFD_ENTRIES:
            raise _Malformed
        data, entries = self.read(offset + 2, 12 * count), {}
        for index in range(count):
            tag, kind, items = struct.unpack_from(bo + 'HHI', data, 12 * index)
            entries.setdefault(tag, (kind, items, data[12 * index + 8:12 * index + 12]))
        return entries

def _scalar(entry, bo):
    if entry is None or entry[1] != 1:
        return None
    kind, _, field = entry
    if kind == 3:
        return struct.unpack(bo + 'H', field[:2])[0]
    return struct.unpack(bo + 'I', field)[0] if kind in (4, 13) else None

def _undefined_range(entry, bo):
    return (struct.unpack(bo + 'I', entry[2])[0], entry[1]) if entry is not None and entry[0] in (1, 7) and entry[1] > 4 else None

def orf_jpeg_ranges(stream, size, should_cancel=None):
    """Preview ranges from the Olympus MakerNote of an ORF file."""
    reader, ranges = _Reader(stream, size, should_cancel), []
    try:
        header = reader.read(0, 8)
        if header[:4] not in ORF_MAGIC:
            return ranges
        bo = '<' if header[:2] == b'II' else '>'
        ifd0 = reader.ifd(struct.unpack(bo + 'I', header[4:8])[0], bo)
        if (exif_offset := _scalar(ifd0.get(0x8769), bo)) is None:
            return ranges
        makernote = _undefined_range(reader.ifd(exif_offset, bo).get(0x927C), bo)
        if makernote is None or makernote[1] < 16:
            return ranges
        base, prefix = makernote[0], reader.read(makernote[0], 16)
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
        if (settings_offset := _scalar(entries.get(0x2020), mbo)) is not None and entries[0x2020][0] in (4, 13):
            try:
                settings = reader.ifd(base + settings_offset, mbo)
            except (_Malformed, struct.error):
                settings = {}
            valid, start, length = (_scalar(settings.get(tag), mbo) for tag in (0x0100, 0x0101, 0x0102))
            if valid in (None, 1) and start and length:
                ranges.append((base + start, length))
        if (thumbnail := _undefined_range(entries.get(0x0100), mbo)) is not None:
            ranges.append((base + thumbnail[0], thumbnail[1]))
    except (_Malformed, struct.error):
        pass
    return ranges

def _boxes(reader, start, end):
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
        if (box_end := position + size) < payload or box_end > end:
            raise _Malformed
        yield kind, payload, box_end
        position = box_end

def _child(reader, start, end, kind):
    return next(((p, e) for child, p, e in _boxes(reader, start, end) if child == kind), None)

def _child_at(reader, position, end, kind):
    try:
        box = next(_boxes(reader, position, end), None)
    except _Malformed:
        return None
    return None if box is None or box[0] != kind else box[1:]

def _jpeg_after_fields(reader, payload, box_end, length_at):
    if payload + 16 > box_end:
        return []
    length, = struct.unpack('>I', reader.read(payload + length_at, 4))
    start = payload + 16
    return [(start, length)] if 0 < length <= box_end - start else []

def cr3_jpeg_ranges(stream, size, should_cancel=None):
    """Preview ranges from a Canon CR3 box tree, reading box headers only."""
    reader, ranges, thumbnails = _Reader(stream, size, should_cancel), [], []
    try:
        if reader.read(4, 8) != b'ftypcrx ':
            return ranges
        for kind, payload, box_end in _boxes(reader, 0, size):
            if kind == b'uuid' and payload + 16 <= box_end and reader.read(payload, 16) == CR3_PREVIEW_UUID:
                for gap in (8, 0):
                    if (found := _child_at(reader, payload + 16 + gap, box_end, b'PRVW')) is not None:
                        ranges.extend(_jpeg_after_fields(reader, found[0], found[1], length_at=12))
                        break
            elif kind == b'moov':
                for child, cp, ce in _boxes(reader, payload, box_end):
                    if child == b'uuid' and cp + 16 <= ce and reader.read(cp, 16) == CR3_METADATA_UUID:
                        if (found := _child(reader, cp + 16, ce, b'THMB')) is not None:
                            thumbnails.extend(_jpeg_after_fields(reader, found[0], found[1], length_at=8))
    except (_Malformed, struct.error):
        pass
    return ranges + thumbnails

def rw2_jpeg_ranges(stream, size, should_cancel=None):
    """Preview ranges from a Panasonic RW2 container (IFD0 tag 0x002E or 513/514)."""
    reader, ranges = _Reader(stream, size, should_cancel), []
    try:
        header = reader.read(0, 8)
        if header[:4] != RW2_MAGIC or not 8 <= (ifd0_offset := struct.unpack('<I', header[4:8])[0]) < size:
            return ranges
        ifd0 = reader.ifd(ifd0_offset, '<')
        candidates = [_undefined_range(ifd0.get(_RW2_JPG_FROM_RAW_TAG), '<')]
        if (jpeg_off := _scalar(ifd0.get(513), '<')) is not None and (jpeg_len := _scalar(ifd0.get(514), '<')) is not None:
            candidates.append((jpeg_off, jpeg_len))
        for item in candidates:
            if item is not None and 8 <= item[0] < size and 16 < item[1] <= size - item[0] and item not in ranges:
                ranges.append(item)
    except (_Malformed, struct.error):
        pass
    return ranges
