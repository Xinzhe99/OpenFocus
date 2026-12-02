"""Bounded embedded previews for ORF, NEF and CR3 containers.

The files here are synthetic: a minimal container around tiny JPEGs, built
to the documented layouts. None of them holds sensor data, so any attempt
to unpack a sensor fails the test.
"""

import struct
from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from core import batch_converter
from core import raw_container_previews as containers
from core import source_frames as sources


def _jpeg(color=(200, 40, 30), size=(32, 24)):
    out = BytesIO()
    Image.new('RGB', size, color).save(out, 'JPEG', quality=95)
    return out.getvalue()


def _ifd(bo, entries, next_offset=0):
    """Serialize one IFD; ``entries`` are (tag, type, count, inline value)."""
    data = struct.pack(bo + 'H', len(entries))
    for tag, kind, count, value in sorted(entries):
        if kind == 3 and count == 1:
            field = struct.pack(bo + 'HH', value, 0)
        else:
            field = struct.pack(bo + 'I', value)
        data += struct.pack(bo + 'HHI', tag, kind, count) + field
    return data + struct.pack(bo + 'I', next_offset)


def _orf(preview, thumbnail=None, *, bo='<', header='om', valid=1,
         start_delta=0, length_delta=0, cs_type=13, cs_offset_delta=0):
    """IFD0 -> Exif IFD -> Olympus MakerNote -> CameraSettings preview."""
    magic = (b'IIRO' if bo == '<' else b'MMOR') + struct.pack(bo + 'I', 8)
    ifd0_at, exif_at = 8, 64
    makernote_at = 128
    mbo = bo
    if header == 'om':
        mn_header = b'OM SYSTEM\x00\x00\x00' + (b'II' if mbo == '<' else b'MM') + struct.pack(mbo + 'H', 4)
    elif header == 'olympus':
        mn_header = b'OLYMPUS\x00' + (b'II' if mbo == '<' else b'MM') + struct.pack(mbo + 'H', 3)
    else:
        mn_header = header
    mn_ifd_rel = len(mn_header)
    cs_rel = mn_ifd_rel + 2 + 12 * 2 + 4 + 8
    thumb_rel = cs_rel + 2 + 12 * 3 + 4 + 8
    preview_rel = thumb_rel + len(thumbnail or b'') + 8
    mn_entries = [(0x2020, cs_type, 1, cs_rel + cs_offset_delta)]
    if thumbnail is not None:
        mn_entries.append((0x0100, 7, len(thumbnail), thumb_rel))
    else:
        mn_entries.append((0x0200, 4, 1, 0))
    makernote = bytearray(mn_header + _ifd(mbo, mn_entries))
    makernote += bytes(cs_rel - len(makernote))
    makernote += _ifd(mbo, [(0x0100, 4, 1, valid),
                            (0x0101, 4, 1, preview_rel + start_delta),
                            (0x0102, 4, 1, len(preview) + length_delta)])
    makernote += bytes(thumb_rel - len(makernote))
    makernote += thumbnail or b''
    makernote += bytes(preview_rel - len(makernote))
    makernote += preview
    ifd0 = _ifd(bo, [(0x0100, 4, 1, 5220), (0x0101, 4, 1, 3912), (0x8769, 4, 1, exif_at)])
    exif = _ifd(bo, [(0x927C, 7, len(makernote), makernote_at)])
    data = bytearray(magic)
    data += ifd0 + bytes(exif_at - len(data) - len(ifd0))
    data += exif + bytes(makernote_at - len(data) - len(exif))
    data += makernote
    return bytes(data)


def _box(kind, payload, *, extended=False):
    if extended:
        return struct.pack('>I4sQ', 1, kind, 16 + len(payload)) + payload
    return struct.pack('>I', 8 + len(payload)) + kind + payload


def _cr3(preview, thumbnail=None, *, prvw_uuid=containers.CR3_PREVIEW_UUID, jpeg_size_delta=0,
         prvw_gap=b'\x00\x00\x00\x00\x00\x00\x00\x01', extended_prvw=False):
    ftyp = _box(b'ftyp', b'crx \x00\x00\x00\x01crx isom')
    moov_children = b''
    if thumbnail is not None:
        thmb = _box(b'THMB', b'\x00\x00\x00\x00' + struct.pack('>HHIHH', 160, 120, len(thumbnail), 1, 0)
                    + thumbnail)
        moov_children += _box(b'uuid', containers.CR3_METADATA_UUID + _box(b'CNCV', b'CanonCR3_001/00.09.00/00.00.00') + thmb)
    moov = _box(b'moov', moov_children + _box(b'trak', b''))
    fields = struct.pack('>IHHHHI', 0, 1, 1620, 1080, 1, len(preview) + jpeg_size_delta)
    prvw = _box(b'PRVW', fields + preview, extended=extended_prvw)
    preview_box = _box(b'uuid', prvw_uuid + prvw_gap + prvw)
    mdat = _box(b'mdat', b'\x00' * 64)
    return ftyp + moov + preview_box + mdat


def _nef_subifd(preview):
    """NEF-like: small IFD0 thumbnail with a SubIFD holding the JPEG preview."""
    bo = '<'
    ifd0_at = 8
    ifd0_len = 2 + 12 * 7 + 4
    sub_at = ifd0_at + ifd0_len
    sub_len = 2 + 12 * 4 + 4
    jpeg_at = sub_at + sub_len
    thumb_at = jpeg_at + len(preview)
    ifd0 = _ifd(bo, [(254, 4, 1, 1), (256, 4, 1, 4), (257, 4, 1, 4), (259, 3, 1, 1), (262, 3, 1, 2),
                     (273, 4, 1, thumb_at), (330, 4, 1, sub_at)])
    sub = _ifd(bo, [(254, 4, 1, 1), (259, 3, 1, 6), (513, 4, 1, jpeg_at), (514, 4, 1, len(preview))])
    return b'II*\x00' + struct.pack('<I', ifd0_at) + ifd0 + sub + preview + bytes(4 * 4 * 3)


def _write(tmp_path, name, data):
    path = tmp_path / name
    path.write_bytes(data)
    return str(path)


class _NoSensorRaw:
    """Header-only RawPy stand-in: every sensor or thumbnail access fails."""
    sizes = SimpleNamespace(width=5220, height=3912, raw_width=5240, raw_height=3912,
                            pixel_aspect=1.0, flip=0)

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        pass

    def open_file(self, _path):
        pass

    def extract_thumb(self):
        import rawpy
        raise rawpy.LibRawNoThumbnailError('no embedded thumbnail')

    def __getattr__(self, name):
        raise AssertionError(f'sensor access through rawpy: {name}')


def _bgr(encoded):
    with Image.open(BytesIO(encoded)) as image:
        return np.asarray(image.convert('RGB'))[:, :, ::-1]


def _assert_unavailable(preview):
    assert isinstance(preview, sources._UnavailablePreview)


def test_nef_subifd_preview_is_read_from_tiff_container(tmp_path):
    preview = _jpeg()
    path = _write(tmp_path, 'frame.nef', _nef_subifd(preview))
    assert list(batch_converter._embedded_raw_jpegs(path)) == [preview]


def test_nef_subifd_preview_decodes_without_sensor(tmp_path):
    preview = _jpeg((20, 160, 90))
    path = _write(tmp_path, 'frame.nef', _nef_subifd(preview))
    np.testing.assert_array_equal(sources._raw_preview(_NoSensorRaw(), 1, path), _bgr(preview))


# ORF ---------------------------------------------------------------------

@pytest.mark.parametrize('bo', ['<', '>'])
@pytest.mark.parametrize('header', ['om', 'olympus'])
def test_orf_makernote_preview_comes_before_thumbnail(tmp_path, bo, header):
    preview, thumbnail = _jpeg((200, 40, 30), (48, 36)), _jpeg((10, 10, 220), (16, 12))
    path = _write(tmp_path, 'frame.orf', _orf(preview, thumbnail, bo=bo, header=header))
    assert list(batch_converter._embedded_raw_jpegs(path)) == [preview, thumbnail]


def test_orf_camera_settings_as_long_offset(tmp_path):
    preview = _jpeg()
    path = _write(tmp_path, 'frame.orf', _orf(preview, cs_type=4))
    assert list(batch_converter._embedded_raw_jpegs(path)) == [preview]


def _quadrant_jpeg():
    """Distinct colour per quadrant, so a wrong rotation or mirror shows."""
    image = Image.new('RGB', (64, 48))
    for (x, y), color in {(0, 0): (255, 0, 0), (32, 0): (0, 255, 0),
                          (0, 24): (0, 0, 255), (32, 24): (255, 255, 0)}.items():
        image.paste(color, (x, y, x + 32, y + 24))
    out = BytesIO()
    image.save(out, 'JPEG', quality=100)
    return out.getvalue()


@pytest.mark.parametrize('orientation,top_left', [
    (1, (0, 0, 255)),      # red stays top-left (BGR)
    (3, (0, 255, 255)),    # 180 degrees: yellow
    (6, (255, 0, 0)),      # 90 clockwise: blue from bottom-left
    (8, (0, 255, 0)),      # 90 counter-clockwise: green from top-right
])
def test_orf_raw_preview_is_oriented_and_needs_no_sensor(tmp_path, orientation, top_left):
    preview = _quadrant_jpeg()
    path = _write(tmp_path, 'frame.orf', _orf(preview))
    result = sources._raw_preview(_NoSensorRaw(), orientation, path)
    assert result.shape[:2] == ((48, 64) if orientation in (1, 3) else (64, 48))
    np.testing.assert_allclose(result[2, 2], top_left, atol=12)


@pytest.mark.parametrize('cs_offset_delta', [0, 10 ** 6])
def test_orf_scan_source_publishes_display_preview_without_sensor(tmp_path, monkeypatch, cs_offset_delta):
    rawpy = pytest.importorskip('rawpy')
    preview = _jpeg((200, 40, 30), (48, 36))
    thumbnail = _jpeg((10, 10, 220), (16, 12))
    path = _write(tmp_path, 'frame.orf', _orf(preview, thumbnail, cs_offset_delta=cs_offset_delta))
    monkeypatch.setattr(rawpy, 'RawPy', _NoSensorRaw)
    frame = sources.scan_source(path, 1.0)[0]
    assert frame.preview_is_available and frame.preview_is_display
    expected = thumbnail if cs_offset_delta else preview
    np.testing.assert_array_equal(sources.ensure_preview(frame), _bgr(expected))


@pytest.mark.parametrize('variant', [
    dict(length_delta=10 ** 6),        # length runs past the MakerNote
    dict(start_delta=10 ** 7),         # start beyond the file
    dict(start_delta=1),               # no JPEG start marker at the offset
    dict(valid=0),                     # camera marked the preview invalid
    dict(header=b'OLYMP\x00\x01\x00II\x03\x00\x00\x00\x00\x00'),  # older layout
    dict(header=b'SOMETHING ELSE..'),
    dict(cs_type=7),                   # CameraSettings not an IFD/offset
])
def test_orf_bad_preview_falls_back(tmp_path, variant):
    thumbnail = _jpeg((10, 10, 220), (16, 12))
    data = _orf(_jpeg(), thumbnail, **variant)
    path = _write(tmp_path, 'frame.orf', data)
    found = list(batch_converter._embedded_raw_jpegs(path))
    assert found in ([thumbnail], [])
    if 'header' in variant:
        assert found == []
        _assert_unavailable(sources._raw_preview(_NoSensorRaw(), 1, path))


@pytest.mark.parametrize('cut', [6, 12, 40, 70, 140, 200])
def test_truncated_orf_never_raises(tmp_path, cut):
    path = _write(tmp_path, 'frame.orf', _orf(_jpeg(), _jpeg((1, 2, 3), (16, 12)))[:cut])
    assert list(batch_converter._embedded_raw_jpegs(path)) == []
    _assert_unavailable(sources._raw_preview(_NoSensorRaw(), 1, path))


def test_truncated_orf_preview_payload_falls_back(tmp_path):
    preview = _jpeg((200, 40, 30), (48, 36))
    data = _orf(preview)
    path = _write(tmp_path, 'frame.orf', data[:-len(preview) // 2])
    assert list(batch_converter._embedded_raw_jpegs(path)) == []


def test_orf_ifd_entry_count_is_bounded(tmp_path):
    data = bytearray(_orf(_jpeg()))
    data[8:10] = struct.pack('<H', 60000)
    path = _write(tmp_path, 'frame.orf', bytes(data))
    assert list(batch_converter._embedded_raw_jpegs(path)) == []


# CR3 ---------------------------------------------------------------------

@pytest.mark.parametrize('extended_prvw', [False, True])
def test_cr3_prvw_comes_before_thmb(tmp_path, extended_prvw):
    preview, thumbnail = _jpeg((30, 200, 40), (48, 32)), _jpeg((10, 10, 220), (16, 12))
    path = _write(tmp_path, 'frame.cr3', _cr3(preview, thumbnail, extended_prvw=extended_prvw))
    assert list(batch_converter._embedded_raw_jpegs(path)) == [preview, thumbnail]


@pytest.mark.parametrize('extended_prvw', [False, True])
def test_cr3_prvw_directly_after_uuid(tmp_path, extended_prvw):
    preview = _jpeg()
    path = _write(tmp_path, 'frame.cr3', _cr3(preview, prvw_gap=b'', extended_prvw=extended_prvw))
    assert list(batch_converter._embedded_raw_jpegs(path)) == [preview]


@pytest.mark.parametrize('preview_over_limit', [False, True])
def test_cr3_scan_source_publishes_display_preview_without_sensor(tmp_path, monkeypatch, preview_over_limit):
    rawpy = pytest.importorskip('rawpy')
    preview = _jpeg((30, 200, 40), (48, 32))
    thumbnail = _jpeg((1, 2, 3), (16, 12))
    path = _write(tmp_path, 'frame.cr3', _cr3(preview, thumbnail))
    if preview_over_limit:
        monkeypatch.setattr(Image, 'MAX_IMAGE_PIXELS', 256)
    monkeypatch.setattr(rawpy, 'RawPy', _NoSensorRaw)
    frame = sources.scan_source(path, 1.0)[0]
    assert frame.preview_is_available and frame.preview_is_display
    expected = thumbnail if preview_over_limit else preview
    np.testing.assert_array_equal(sources.ensure_preview(frame), _bgr(expected))


@pytest.mark.parametrize('variant', [
    dict(prvw_uuid=bytes(16)),         # unknown uuid: not the preview box
    dict(jpeg_size_delta=10 ** 6),     # JPEG length runs past its box
    dict(prvw_gap=b'\x00' * 4),        # PRVW not where the layout puts it
])
def test_cr3_bad_preview_falls_back_to_thumbnail(tmp_path, variant):
    thumbnail = _jpeg((10, 10, 220), (16, 12))
    path = _write(tmp_path, 'frame.cr3', _cr3(_jpeg(), thumbnail, **variant))
    assert list(batch_converter._embedded_raw_jpegs(path)) == [thumbnail]


@pytest.mark.parametrize('cut', [10, 20, 60, 120, 300])
def test_truncated_cr3_never_raises(tmp_path, cut):
    path = _write(tmp_path, 'frame.cr3', _cr3(_jpeg(), _jpeg((1, 2, 3), (16, 12)))[:cut])
    list(batch_converter._embedded_raw_jpegs(path))
    sources._raw_preview(_NoSensorRaw(), 1, path)


def test_cr3_oversized_box_stops_walk(tmp_path):
    data = bytearray(_cr3(_jpeg()))
    ftyp_size = struct.unpack('>I', data[:4])[0]
    data[ftyp_size:ftyp_size + 4] = struct.pack('>I', 0xFFFFFFF0)
    path = _write(tmp_path, 'frame.cr3', bytes(data))
    assert list(batch_converter._embedded_raw_jpegs(path)) == []


def test_cr3_largesize_box_header(tmp_path):
    preview = _jpeg()
    data = _cr3(preview)
    ftyp_size = struct.unpack('>I', data[:4])[0]
    moov_size = struct.unpack('>I', data[ftyp_size:ftyp_size + 4])[0]
    moov = data[ftyp_size:ftyp_size + moov_size]
    wide = struct.pack('>I4sQ', 1, b'moov', moov_size + 8) + moov[8:]
    path = _write(tmp_path, 'frame.cr3', data[:ftyp_size] + wide + data[ftyp_size + moov_size:])
    assert list(batch_converter._embedded_raw_jpegs(path)) == [preview]


# Shared guards -----------------------------------------------------------

@pytest.mark.parametrize('name,builder', [
    ('frame.orf', lambda: _orf(_jpeg(), _jpeg((1, 2, 3), (16, 12)))),
    ('frame.cr3', lambda: _cr3(_jpeg(), _jpeg((1, 2, 3), (16, 12)))),
])
def test_cancellation_interrupts_container_previews(tmp_path, name, builder):
    path = _write(tmp_path, name, builder())
    with pytest.raises(InterruptedError):
        list(batch_converter._embedded_raw_jpegs(path, should_cancel=lambda: True))
    calls = []

    def cancel_after_header():
        calls.append(1)
        return len(calls) > 3
    with pytest.raises(InterruptedError):
        sources._raw_preview(_NoSensorRaw(), 1, path, should_cancel=cancel_after_header)


@pytest.mark.parametrize('name,builder', [
    ('frame.orf', lambda: _orf(_jpeg())),
    ('frame.cr3', lambda: _cr3(_jpeg())),
])
def test_container_previews_respect_memory_admission(tmp_path, monkeypatch, name, builder):
    from core import resource_policy
    path = _write(tmp_path, name, builder())

    def refuse(_bytes):
        raise MemoryError('refused')
    monkeypatch.setattr(resource_policy, 'require_memory', refuse)
    assert list(batch_converter._embedded_raw_jpegs(path)) == []


def test_container_preview_size_cap(tmp_path, monkeypatch):
    preview = _jpeg()
    path = _write(tmp_path, 'frame.orf', _orf(preview))
    ranges = []
    original = containers.orf_jpeg_ranges

    def oversized(*args):
        found = original(*args)
        ranges.extend(found)
        return [(offset, 32 * 1024 * 1024 + 1) for offset, _ in found]
    monkeypatch.setattr(containers, 'orf_jpeg_ranges', oversized)
    assert list(batch_converter._embedded_raw_jpegs(path)) == []
    assert ranges


def test_tiff_magic_files_still_use_tiff_path(tmp_path, monkeypatch):
    monkeypatch.setattr(containers, 'orf_jpeg_ranges', lambda *_a: pytest.fail('ORF parser on TIFF'))
    monkeypatch.setattr(containers, 'cr3_jpeg_ranges', lambda *_a: pytest.fail('CR3 parser on TIFF'))
    preview = _jpeg()
    path = _write(tmp_path, 'frame.orf', _nef_subifd(preview))  # TIFF magic despite the suffix
    assert list(batch_converter._embedded_raw_jpegs(path)) == [preview]


def test_container_preview_read_error_falls_back(tmp_path, monkeypatch):
    path = _write(tmp_path, 'frame.orf', _orf(_jpeg()))
    real_getsize = batch_converter.os.path.getsize

    def vanished(name):
        if str(name) == path:
            raise FileNotFoundError(name)
        return real_getsize(name)
    monkeypatch.setattr(batch_converter.os.path, 'getsize', vanished)
    assert list(batch_converter._embedded_raw_jpegs(path)) == []
    _assert_unavailable(sources._raw_preview(_NoSensorRaw(), 1, path))
