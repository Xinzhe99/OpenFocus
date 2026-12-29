"""TIFF page reads: stored samples, strip layouts and the parallel strip decoder."""
import struct
import threading
import time

import cv2
import numpy as np
import pytest
import tifffile

from core import image_loader
from core.image_loader import decode_tiff_page
from core.source_frames import frame_resolution_bytes, scan_source


def _samples(shape, dtype, seed):
    return np.random.default_rng(seed).integers(0, np.iinfo(dtype).max + 1, shape, dtype=dtype)


def _opencv_page(path, index=0):
    """What the bundled libtiff returns for the page, before any OpenFocus conversion."""
    success, pages = cv2.imdecodemulti(np.memmap(str(path), np.uint8, mode='r'),
                                       flags=cv2.IMREAD_UNCHANGED, range=(index, index + 1))
    assert success and len(pages) == 1
    return pages[0]


class _LoaderCv2:
    """cv2 as the loader sees it: real attributes, with libtiff decodes counted."""

    def __init__(self, calls):
        self.calls = calls

    def __getattr__(self, name):
        return getattr(cv2, name)

    def imdecodemulti(self, *args, **kwargs):
        self.calls.append(kwargs.get('range'))
        return cv2.imdecodemulti(*args, **kwargs)


@pytest.fixture
def libtiff_decodes(monkeypatch):
    """Count the libtiff decodes that decode_tiff_page falls back to."""
    calls = []
    # Only the loader sees the counting; tests compare against the real decoder.
    monkeypatch.setattr(image_loader, 'cv2', _LoaderCv2(calls))
    return calls


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
@pytest.mark.parametrize('rowsperstrip', [None, 1, 7])
def test_plain_rgb_page_is_read_as_opencv_decodes_it(tmp_path, libtiff_decodes, dtype, rowsperstrip):
    rgb = _samples((37, 23, 3), dtype, 1)
    path = tmp_path / 'rgb.tif'
    tifffile.imwrite(path, rgb, photometric='rgb', rowsperstrip=rowsperstrip)
    decoded = decode_tiff_page(str(path))
    np.testing.assert_array_equal(decoded, _opencv_page(path))
    np.testing.assert_array_equal(decoded, rgb[..., ::-1])
    assert decoded.dtype == np.dtype(dtype) and decoded.flags.c_contiguous and decoded.flags.writeable
    assert libtiff_decodes == []


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
def test_plain_gray_page_is_read_as_opencv_decodes_it(tmp_path, libtiff_decodes, dtype):
    gray = _samples((37, 23), dtype, 2)
    path = tmp_path / 'gray.tif'
    tifffile.imwrite(path, gray, photometric='minisblack')
    np.testing.assert_array_equal(decode_tiff_page(str(path), preserve_grayscale=True), gray)
    np.testing.assert_array_equal(decode_tiff_page(str(path)), cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
    assert libtiff_decodes == []


def test_big_endian_page_matches_opencv(tmp_path, libtiff_decodes):
    rgb = _samples((9, 37, 3), np.uint16, 3)
    path = tmp_path / 'big-endian.tif'
    with tifffile.TiffWriter(path, byteorder='>') as tif:
        tif.write(rgb, photometric='rgb', rowsperstrip=4)
    decoded = decode_tiff_page(str(path))
    np.testing.assert_array_equal(decoded, _opencv_page(path))
    np.testing.assert_array_equal(decoded, rgb[..., ::-1])
    assert decoded.dtype == np.dtype(np.uint16)
    assert libtiff_decodes == []


def test_each_page_of_a_multipage_file_is_read_independently(tmp_path, libtiff_decodes):
    pages = [_samples((9, 7, 3), np.uint16, 4), _samples((11, 5), np.uint8, 5)]
    path = tmp_path / 'two-pages.tif'
    with tifffile.TiffWriter(path) as tif:
        tif.write(pages[0], photometric='rgb')
        tif.write(pages[1], photometric='minisblack')
    np.testing.assert_array_equal(decode_tiff_page(str(path), 0), _opencv_page(path, 0))
    np.testing.assert_array_equal(decode_tiff_page(str(path), 1, preserve_grayscale=True),
                                  _opencv_page(path, 1))
    assert libtiff_decodes == []


def test_strips_out_of_order_go_through_libtiff(tmp_path, libtiff_decodes):
    rgb = _samples((24, 9, 3), np.uint16, 6)
    path = tmp_path / 'shuffled-strips.tif'
    tifffile.imwrite(path, rgb, photometric='rgb', rowsperstrip=4)
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        offsets = [int(value) for value in page.dataoffsets]
        counts = [int(value) for value in page.databytecounts]
        offsets_at = page.tags['StripOffsets'].valueoffset
        order = tif.byteorder
    with open(path, 'rb') as stream:
        content = bytearray(stream.read())
    strips = [bytes(content[offset:offset + count]) for offset, count in zip(offsets, counts)]
    # Put the last strip where the first was, and so on; every strip is the same size.
    for index, offset in enumerate(reversed(offsets)):
        content[offset:offset + counts[index]] = strips[index]
    content[offsets_at:offsets_at + 4 * len(offsets)] = struct.pack(
        order + '%di' % len(offsets), *reversed(offsets))
    path.write_bytes(content)
    np.testing.assert_array_equal(decode_tiff_page(str(path)), rgb[..., ::-1])
    assert len(libtiff_decodes) == 1


@pytest.mark.parametrize('short_offsets', [False, True])
def test_incomplete_strip_table_uses_decoder(tmp_path, libtiff_decodes, short_offsets):
    pixels = _samples((12, 8), np.uint8, 11)
    path = tmp_path / 'missing-strip.tif'
    with tifffile.TiffWriter(path) as tif:
        tif.write(pixels, photometric='minisblack', rowsperstrip=4)
        tif.write(pixels, photometric='minisblack')
    with tifffile.TiffFile(path) as tif:
        order = tif.byteorder
        counts = tif.pages[0].tags['StripByteCounts']
        offsets = tif.pages[0].tags['StripOffsets']
    data = bytearray(path.read_bytes())
    struct.pack_into(order + 'I', data, counts.offset + 4, 2)
    if int(counts.dtype) == 3:
        # Two SHORT values fit inside the IFD entry's four-byte value field.
        struct.pack_into(order + 'HH', data, counts.offset + 8, *counts.value[:2])
    if short_offsets:
        struct.pack_into(order + 'I', data, offsets.offset + 4, 2)
    path.write_bytes(data)

    success, original = cv2.imdecodemulti(np.frombuffer(data, np.uint8),
                                          flags=cv2.IMREAD_UNCHANGED, range=(0, 1))
    if success:
        np.testing.assert_array_equal(decode_tiff_page(path, 0, preserve_grayscale=True), original[0])
    else:
        with pytest.raises(ValueError, match='Could not decode TIFF page 1'):
            decode_tiff_page(path, 0)
    assert libtiff_decodes == [(0, 1)]


def test_tiff_width_limit_is_still_enforced(tmp_path, libtiff_decodes):
    path = tmp_path / 'wide.tif'
    tifffile.imwrite(path, np.zeros((1, (1 << 20) + 1), np.uint8), photometric='minisblack')
    with pytest.raises(cv2.error, match='CV_IO_MAX_IMAGE_WIDTH'):
        decode_tiff_page(path)
    assert libtiff_decodes == [(0, 1)]


def test_negative_page_index_keeps_decoder_error(tmp_path, libtiff_decodes):
    path = tmp_path / 'negative-index.tif'
    tifffile.imwrite(path, np.zeros((12, 8), np.uint8), photometric='minisblack')
    with pytest.raises(cv2.error):
        decode_tiff_page(path, -1)
    assert libtiff_decodes == [(-1, 0)]


@pytest.mark.parametrize('compression,shape', [(None, (23, 9, 3)), ('deflate', (1025, 1001, 3))])
def test_truncated_page_is_reported_by_the_decoder(tmp_path, libtiff_decodes, compression, shape):
    path = tmp_path / 'truncated.tif'
    tifffile.imwrite(path, _samples(shape, np.uint16, 7), photometric='rgb',
                     compression=compression, rowsperstrip=128)
    with path.open('r+b') as stream:
        stream.seek(-30, 2)
        stream.truncate()
    with pytest.raises(ValueError, match='Could not decode TIFF page'):
        decode_tiff_page(str(path))
    assert len(libtiff_decodes) == 1


@pytest.mark.parametrize('orientation', [2, 3, 6])
def test_oriented_page_keeps_its_transform(tmp_path, libtiff_decodes, orientation):
    path = tmp_path / 'oriented.tif'
    rgb = _samples((23, 9, 3), np.uint16, 8)
    with tifffile.TiffWriter(path) as tif:
        tif.write(rgb, photometric='rgb',
                  extratags=[(274, 'H', 1, orientation, False)])
    expected = image_loader._apply_orientation_value(rgb[..., ::-1], orientation)
    np.testing.assert_array_equal(decode_tiff_page(str(path)), expected)
    assert len(libtiff_decodes) == 1


def test_oriented_page_uses_runtime_opencv_orientation_capability(tmp_path, monkeypatch):
    from core import _source_frame_tiff

    path = tmp_path / 'orientation-2.tif'
    rgb = _samples((12, 20, 3), np.uint16, 33)
    tifffile.imwrite(path, rgb, photometric='rgb', extratags=[(274, 'H', 1, 2, False)])
    raw = np.ascontiguousarray(rgb[..., ::-1])
    expected = image_loader._apply_orientation_value(raw, 2)
    monkeypatch.setattr(cv2, '__version__', '4.12.0')
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        monkeypatch.setattr(_source_frame_tiff, '_OPENCV_TIFF_ORIENTS', True)
        np.testing.assert_array_equal(_source_frame_tiff._orient_opencv_tiff(page, expected), expected)
        monkeypatch.setattr(_source_frame_tiff, '_OPENCV_TIFF_ORIENTS', False)
        np.testing.assert_array_equal(_source_frame_tiff._orient_opencv_tiff(page, raw), expected)


@pytest.mark.parametrize('reader_orients', [False, True])
def test_uncompressed_oriented_page_applies_orientation_once(tmp_path, monkeypatch, reader_orients):
    rgb = _samples((12, 20, 3), np.uint16, 21)
    path = tmp_path / 'orientation-6.tif'
    tifffile.imwrite(path, rgb, photometric='rgb', extratags=[(274, 'H', 1, 6, False)])
    raw = np.ascontiguousarray(rgb[..., ::-1])
    expected = image_loader._apply_orientation_value(raw, 6)
    monkeypatch.setattr(image_loader.cv2, 'imdecodemulti',
                        lambda *_a, **_k: (True, [expected if reader_orients else raw]))
    decoded = decode_tiff_page(str(path))
    assert decoded.shape == expected.shape == (20, 12, 3)
    np.testing.assert_array_equal(decoded, expected)


@pytest.mark.parametrize('options', [
    {'compression': 'lzw'}, {'compression': 'deflate', 'predictor': True}, {'tile': (16, 16)},
])
def test_compressed_and_tiled_pages_go_through_libtiff(tmp_path, libtiff_decodes, options):
    rgb = _samples((23, 37, 3), np.uint16, 9)
    path = tmp_path / 'other-layout.tif'
    tifffile.imwrite(path, rgb, photometric='rgb', **options)
    np.testing.assert_array_equal(decode_tiff_page(str(path)), rgb[..., ::-1])
    assert len(libtiff_decodes) == 1


def test_page_with_opaque_alpha_drops_it_as_before(tmp_path, libtiff_decodes):
    rgba = _samples((23, 9, 4), np.uint16, 10)
    rgba[..., 3] = 65535
    path = tmp_path / 'alpha.tif'
    tifffile.imwrite(path, rgba, photometric='rgb')
    np.testing.assert_array_equal(decode_tiff_page(str(path)),
                                  cv2.cvtColor(_opencv_page(path), cv2.COLOR_BGRA2BGR))
    assert len(libtiff_decodes) == 1


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
@pytest.mark.parametrize('channels', [1, 3])
@pytest.mark.parametrize('compression', ['lzw', 'deflate', 'zstd', 'packbits'])
@pytest.mark.parametrize('predictor', [1, 2])
@pytest.mark.parametrize('rowsperstrip', [1, 7, 64])
def test_parallel_strip_decode_matches_tifffile(tmp_path, dtype, channels, compression,
                                                predictor, rowsperstrip):
    samples = _samples((131, 97) if channels == 1 else (131, 97, 3), dtype, 5)
    path = tmp_path / 'strips.tif'
    tifffile.imwrite(path, samples, compression=compression, predictor=predictor,
                     rowsperstrip=rowsperstrip,
                     photometric='minisblack' if channels == 1 else 'rgb')
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        assert len(page.dataoffsets) >= 2
        expected = page.asarray()
        actual = image_loader._decode_strips_parallel(page, 4)
    assert actual is not None and actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)


def test_parallel_strip_decode_reads_the_stored_byte_order(tmp_path):
    rgb = _samples((37, 23, 3), np.uint16, 6)
    path = tmp_path / 'big-endian-lzw.tif'
    with tifffile.TiffWriter(path, byteorder='>') as tif:
        tif.write(rgb, photometric='rgb', compression='lzw', predictor=2, rowsperstrip=1)
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        np.testing.assert_array_equal(image_loader._decode_strips_parallel(page, 4), page.asarray())


def test_contiguous_strip_runs_follow_strip_order_and_the_size_limit():
    class Handle:
        size = 1000

    offsets, counts = [10, 20, 45, 75], [10, 25, 30, 5]
    assert image_loader._contiguous_strip_runs(Handle, offsets, counts, 64) == [
        (0, 3, 10, 65), (3, 4, 75, 5)]
    assert image_loader._contiguous_strip_runs(Handle, offsets, counts, 1 << 20) == [(0, 4, 10, 70)]
    assert image_loader._contiguous_strip_runs(
        Handle, np.array(offsets), np.array(counts), 64) == [(0, 3, 10, 65), (3, 4, 75, 5)]
    # Stored out of strip order, overlapping the previous strip, or past the
    # end of the file keep tifffile's reader.
    assert image_loader._contiguous_strip_runs(Handle, [10, 40, 20, 75], counts, 64) is None
    assert image_loader._contiguous_strip_runs(Handle, [10, 15, 45, 75], counts, 64) is None
    assert image_loader._contiguous_strip_runs(Handle, [10, 20, 45, 996], counts, 64) is None


def test_parallel_strip_decode_keeps_each_seek_with_its_read(tmp_path):
    # tifffile leaves its file handle unlocked. A worker reading its own run
    # of strips must not interleave another worker's seek and read.
    rgb = _samples((1101, 1003, 3), np.uint16, 13)
    path = tmp_path / 'many-strips.tif'
    tifffile.imwrite(path, rgb, photometric='rgb', compression='lzw', predictor=2, rowsperstrip=1)

    class GuardedFile:
        def __init__(self, stream):
            self._stream = stream
            self._local = threading.local()
            self.interleaved = 0

        def seek(self, *args):
            result = self._stream.seek(*args)
            self._local.position = self._stream.tell()
            time.sleep(0.001)  # Another worker gets in unless the pair is exclusive.
            return result

        def read(self, size=-1):
            if getattr(self._local, 'position', None) != self._stream.tell():
                self.interleaved += 1
            return self._stream.read(size)

        def __getattr__(self, name):
            return getattr(self._stream, name)

    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        expected = page.asarray()
        handle = page.parent.filehandle
        guarded = GuardedFile(handle._fh)
        handle._fh = guarded
        actual = image_loader._decode_strips_parallel(page, 8)
    assert actual is not None
    np.testing.assert_array_equal(actual, expected)
    assert guarded.interleaved == 0


def test_parallel_strip_decode_keeps_strips_stored_out_of_strip_order(tmp_path):
    # tifffile's reader returns segments in file order beside their strip
    # indices. A page whose strips are stored in reverse keeps its rows.
    rgb = _samples((1101, 1003, 3), np.uint16, 17)
    path = tmp_path / 'reverse-strips.tif'
    tifffile.imwrite(path, rgb, photometric='rgb', compression='lzw', predictor=2, rowsperstrip=1)
    data = bytearray(path.read_bytes())
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        offsets = [int(offset) for offset in page.dataoffsets]
        counts = [int(count) for count in page.databytecounts]
        tag = page.tags[273]
    width = {3: 2, 4: 4, 16: 8}[tag.dtype]
    assert tag.count == len(offsets) and tag.count * width > 4
    strips = [bytes(data[offset:offset + count]) for offset, count in zip(offsets, counts)]
    position, stored = min(offsets), [0] * len(strips)
    for index in reversed(range(len(strips))):
        data[position:position + len(strips[index])] = strips[index]
        stored[index] = position
        position += len(strips[index])
    at = tag.valueoffset
    for offset in stored:
        data[at:at + width] = offset.to_bytes(width, 'little')
        at += width
    path.write_bytes(data)
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        assert page.dataoffsets[0] > page.dataoffsets[1]
        np.testing.assert_array_equal(page.asarray(), rgb)
        np.testing.assert_array_equal(image_loader._decode_strips_parallel(page, 4), rgb)
    np.testing.assert_array_equal(decode_tiff_page(str(path), maxworkers=4), rgb[..., ::-1])


def test_strip_page_decode_bound_follows_the_header(tmp_path):
    rgb = _samples((1101, 1003, 3), np.uint16, 14)
    path = tmp_path / 'strip-bound.tif'
    tifffile.imwrite(path, rgb, photometric='rgb', compression='lzw', predictor=2, rowsperstrip=1)
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        compressed = sum(int(count) for count in page.databytecounts)
        assert image_loader.strip_tiff_page_bytes(page, tif.filehandle.size) == compressed
    frame, = scan_source(path)
    bound = 2 * frame.nbytes + compressed + image_loader.TIFF_STRIP_DECODE_MARGIN_BYTES
    assert bound < 2 * frame.nbytes + path.stat().st_size * 3
    # Preflight estimates from the descriptor alone.
    path.rename(tmp_path / 'moved.tif')
    assert frame_resolution_bytes(frame) == bound
    assert frame_resolution_bytes(frame, metadata_only=True) == bound


@pytest.mark.parametrize('options', [
    {'tile': (64, 64)}, {'extratags': [(274, 'H', 1, 2, False)]},
])
def test_strip_page_decode_bound_stays_generic_without_the_parallel_decoder(tmp_path, options):
    rgb = _samples((1101, 1003, 3), np.uint16, 15)
    path = tmp_path / 'other-layout.tif'
    tifffile.imwrite(path, rgb, photometric='rgb', compression='lzw', predictor=2, rowsperstrip=1,
                     **options)
    with tifffile.TiffFile(path) as tif:
        assert image_loader.strip_tiff_page_bytes(tif.pages[0], tif.filehandle.size) == 0
    frame, = scan_source(path)
    assert frame._tiff_strip_bytes == 0
    assert frame_resolution_bytes(frame) == (
        1101 * 1003 * 3 * 2 * 4 + frame.nbytes + path.stat().st_size * 2)


def test_reduced_source_keeps_the_generic_decode_bound(tmp_path):
    rgb = _samples((1101, 1003, 3), np.uint16, 16)
    path = tmp_path / 'half.tif'
    tifffile.imwrite(path, rgb, photometric='rgb', compression='lzw', predictor=2, rowsperstrip=1)
    frame, = scan_source(path, scale=0.5)
    assert frame._tiff_strip_bytes == 0
    assert frame_resolution_bytes(frame) == (
        1101 * 1003 * 3 * 2 * 4 + frame.nbytes + path.stat().st_size * 2)


def test_many_strip_lzw_page_decodes_in_parallel_via_libtiff(tmp_path, libtiff_decodes):
    rgb = _samples((1101, 1003, 3), np.uint16, 11)
    path = tmp_path / 'lzw.tif'
    tifffile.imwrite(path, rgb, photometric='rgb', compression='lzw', predictor=2, rowsperstrip=1)
    decoded = decode_tiff_page(str(path), maxworkers=4)
    np.testing.assert_array_equal(decoded, _opencv_page(path))
    np.testing.assert_array_equal(decoded, rgb[..., ::-1])
    assert decoded.flags.c_contiguous and decoded.flags.writeable
    # A parallel strip decode request now lets OpenCV's GIL-releasing reader win.
    assert libtiff_decodes == [(0, 1)]


def test_lzw_page_decodes_without_cv2_imdecodemulti(tmp_path, monkeypatch):
    rgb = _samples((1101, 1003, 3), np.uint16, 18)
    path = tmp_path / 'lzw-no-imdecodemulti.tif'
    tifffile.imwrite(path, rgb, photometric='rgb', compression='lzw', predictor=2, rowsperstrip=1)
    monkeypatch.delattr(cv2, 'imdecodemulti', raising=False)
    decoded = decode_tiff_page(str(path), 0, maxworkers=2)
    np.testing.assert_array_equal(decoded, rgb[..., ::-1])


def test_damaged_strip_keeps_the_decoders_verdict(tmp_path, libtiff_decodes):
    rgb = _samples((1101, 1003, 3), np.uint16, 12)
    path = tmp_path / 'damaged.tif'
    tifffile.imwrite(path, rgb, photometric='rgb', compression='lzw', predictor=2, rowsperstrip=1)
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        offset, count = int(page.dataoffsets[500]), int(page.databytecounts[500])
    data = bytearray(path.read_bytes())
    data[offset:offset + count] = b'\xff' * count
    path.write_bytes(data)
    with tifffile.TiffFile(path) as tif:
        try:
            reference = tif.pages[0].asarray()
        except Exception:  # the codec's own verdict decides what is expected
            reference = None
    if reference is None:
        with pytest.raises(ValueError, match='Could not decode TIFF page'):
            decode_tiff_page(str(path))
        assert len(libtiff_decodes) == 1
    else:
        np.testing.assert_array_equal(decode_tiff_page(str(path)), reference[..., ::-1])
        assert libtiff_decodes == []
