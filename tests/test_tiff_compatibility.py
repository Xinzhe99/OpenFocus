"""Common TIFF compatibility: planar, extra samples, color spaces, codecs and BigTIFF."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import tifffile
from PIL import Image

from core import image_loader
from core import source_frames as sources
from core._tiff_compat import (
    TIFF_EXTENSIONS, decode_tiff_page_compat, tiff_codec_available, validate_tiff_page_compat,
)
from core.image_loader import (
    ImageStackLoader, UnsupportedColorSpace, UnsupportedTransparency, decode_image,
    decode_tiff_page,
)


def _rgb(shape=(24, 32), dtype=np.uint8):
    maximum = np.iinfo(dtype).max
    y, x = np.indices(shape, dtype=np.uint32)
    pixels = np.stack(((x * 7 + y * 3) % 251,
                       (y * 5 + x * 11) % 239,
                       (x + y * 13) % 241), axis=-1)
    if dtype == np.uint16:
        pixels = pixels * 257
    else:
        pixels = pixels.astype(np.uint8)
    return pixels.astype(dtype)


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
@pytest.mark.parametrize('opaque_alpha', [False, True])
def test_planar_separate_rgb_and_opaque_rgba(tmp_path, dtype, opaque_alpha):
    pixels = _rgb(dtype=dtype)
    if opaque_alpha:
        alpha = np.full(pixels.shape[:2] + (1,), np.iinfo(dtype).max, dtype=dtype)
        source = np.concatenate((pixels, alpha), axis=-1)
        options = {'extrasamples': 'unassalpha'}
    else:
        source = pixels
        options = {}
    path = tmp_path / f'planar-{np.dtype(dtype).name}-{opaque_alpha}.tif'
    tifffile.imwrite(path, np.moveaxis(source, -1, 0), photometric='rgb',
                     planarconfig='separate', **options)
    expected = pixels[..., ::-1].copy()
    frame, = sources.scan_source(path)
    assert frame.preview_is_available
    np.testing.assert_array_equal(sources.display_image(frame), expected)
    np.testing.assert_array_equal(decode_tiff_page(str(path)), expected)
    np.testing.assert_array_equal(sources.resolve_frame(frame), expected)
    ok, message, frames, _ = ImageStackLoader().load_from_filepaths([str(path)])
    assert ok, message
    np.testing.assert_array_equal(sources.resolve_frame(frames[0]), expected)


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
@pytest.mark.parametrize('compression', [None, 'deflate'])
def test_planar_transparent_rgba_is_rejected(tmp_path, dtype, compression):
    pixels = _rgb(dtype=dtype)
    alpha = np.full(pixels.shape[:2] + (1,), np.iinfo(dtype).max, dtype=dtype)
    alpha[3, 4, 0] = 0
    rgba = np.concatenate((pixels, alpha), axis=-1)
    path = tmp_path / f'planar-alpha-{np.dtype(dtype).name}-{compression}.tif'
    tifffile.imwrite(path, np.moveaxis(rgba, -1, 0), photometric='rgb',
                     planarconfig='separate', extrasamples='unassalpha',
                     compression=compression)
    with pytest.raises(UnsupportedTransparency):
        sources.scan_source(path, header_only=True)
    with pytest.raises(UnsupportedTransparency):
        decode_tiff_page(str(path))


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
def test_miniswhite_grayscale_is_inverted(tmp_path, dtype):
    maximum = np.iinfo(dtype).max
    gray = np.linspace(0, maximum, 12 * 16, dtype=dtype).reshape(12, 16)
    path = tmp_path / f'miniswhite-{np.dtype(dtype).name}.tif'
    tifffile.imwrite(path, gray, photometric='miniswhite')
    expected_gray = maximum - gray
    expected = cv2.cvtColor(expected_gray, cv2.COLOR_GRAY2BGR)
    frame, = sources.scan_source(path)
    assert frame.preview_is_available
    np.testing.assert_array_equal(sources.display_image(frame), expected)
    np.testing.assert_array_equal(decode_tiff_page(str(path)), expected)
    np.testing.assert_array_equal(decode_tiff_page(str(path), preserve_grayscale=True),
                                  expected_gray)
    np.testing.assert_array_equal(sources.resolve_frame(frame), expected)


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
@pytest.mark.parametrize('options', [
    {'tile': (32, 32)},
    {'compression': 'lzw', 'tile': (32, 32)},
    {'compression': 'deflate', 'predictor': True, 'tile': (16, 16)},
])
def test_tiled_tiffs_decode_exactly(tmp_path, dtype, options):
    pixels = _rgb(shape=(67, 53), dtype=dtype)
    path = tmp_path / f'tiled-{np.dtype(dtype).name}-{options.get("compression", "raw")}.tif'
    tifffile.imwrite(path, pixels, photometric='rgb', **options)
    expected = pixels[..., ::-1].copy()
    np.testing.assert_array_equal(decode_tiff_page(str(path)), expected)
    frame, = sources.scan_source(path)
    np.testing.assert_array_equal(sources.display_image(frame), expected)
    np.testing.assert_array_equal(sources.resolve_frame(frame), expected)


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
@pytest.mark.parametrize('compression', ['deflate', 'packbits', 'lzw', 'zstd'])
def test_compressed_tiffs_decode_exactly(tmp_path, dtype, compression):
    if compression == 'zstd' and not tiff_codec_available(50000):
        pytest.skip('ZSTD TIFF codec unavailable')
    pixels = _rgb(shape=(31, 41), dtype=dtype)
    path = tmp_path / f'{compression}-{np.dtype(dtype).name}.tif'
    tifffile.imwrite(path, pixels, photometric='rgb', compression=compression)
    expected = pixels[..., ::-1].copy()
    np.testing.assert_array_equal(decode_tiff_page(str(path)), expected)
    frame, = sources.scan_source(path)
    assert frame.preview_is_available
    np.testing.assert_array_equal(sources.display_image(frame), expected)


@pytest.mark.parametrize('extension', ['.btf', '.tf8', '.tf2'])
def test_bigtiff_extensions_open_through_all_loader_paths(tmp_path, extension):
    assert extension in TIFF_EXTENSIONS
    folder = tmp_path / 'bigtiff'
    folder.mkdir()
    pixels = _rgb(shape=(18, 26), dtype=np.uint16)
    path = folder / f'camera{extension}'
    tifffile.imwrite(path, pixels, photometric='rgb', bigtiff=True)
    expected = pixels[..., ::-1].copy()
    np.testing.assert_array_equal(decode_tiff_page(str(path)), expected)
    frame, = sources.scan_source(path)
    assert frame.preview_is_available
    np.testing.assert_array_equal(sources.display_image(frame), expected)
    loader = ImageStackLoader()
    ok, message, frames, names = loader.load_from_folder(str(folder))
    assert ok, message
    assert names == [path.name]
    np.testing.assert_array_equal(sources.resolve_frame(frames[0]), expected)
    ok, message, frames, names = loader.load_from_filepaths([str(path)])
    assert ok, message
    assert names == [path.name]
    np.testing.assert_array_equal(sources.resolve_frame(frames[0]), expected)


@pytest.mark.parametrize('photometric', ['ycbcr', 'cielab'])
def test_ycbcr_and_cielab_tiff_colors_decode_to_bgr(tmp_path, photometric):
    rgb = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255], [128, 128, 128]]], np.uint8)
    expected = rgb[0, :, ::-1].copy()
    if photometric == 'ycbcr':
        ycrcb = cv2.cvtColor(rgb[0:1, :, ::-1].copy(), cv2.COLOR_BGR2YCrCb)
        raw = np.dstack((ycrcb[..., 0], ycrcb[..., 2], ycrcb[..., 1]))
    else:
        lab = cv2.cvtColor(rgb[0:1].copy(), cv2.COLOR_RGB2Lab)
        raw = lab.copy()
        raw[..., 1] ^= 0x80
        raw[..., 2] ^= 0x80
    path = tmp_path / f'{photometric}.tif'
    tifffile.imwrite(path, raw, photometric=photometric)
    actual = decode_tiff_page(str(path))
    np.testing.assert_allclose(actual[0], expected, atol=10)
    frame, = sources.scan_source(path)
    assert frame.preview_is_available
    np.testing.assert_allclose(sources.display_image(frame)[0], expected, atol=10)
    np.testing.assert_allclose(sources.resolve_frame(frame)[0], expected, atol=10)


def test_cielab_uint16_decodes_to_uint16_bgr(tmp_path):
    rgb = np.array([[[65535, 0, 0], [0, 65535, 0], [0, 0, 65535], [32768, 32768, 32768]]],
                   np.uint16)
    lab = cv2.cvtColor((rgb[0:1].astype(np.float32) / 65535.0), cv2.COLOR_RGB2Lab)
    raw = np.zeros((1, 4, 3), np.uint16)
    raw[..., 0] = np.round(lab[..., 0] * 65535.0 / 100.0).astype(np.uint16)
    raw[..., 1] = np.round(lab[..., 1] * 256.0).astype(np.int16).view(np.uint16)
    raw[..., 2] = np.round(lab[..., 2] * 256.0).astype(np.int16).view(np.uint16)
    path = tmp_path / 'lab16.tif'
    tifffile.imwrite(path, raw, photometric='cielab')
    actual = decode_tiff_page(str(path))
    assert actual.dtype == np.uint16
    np.testing.assert_allclose(actual[0].astype(np.int64),
                               rgb[0, :, ::-1].astype(np.int64), atol=500)


@pytest.mark.parametrize('planar', [False, True])
def test_cmyk_uint16_and_planar_decode_cleanly(tmp_path, planar):
    pixels = np.zeros((9, 13, 4), np.uint8)
    pixels[:, :4] = (255, 0, 0, 0)
    pixels[:, 4:8] = (0, 255, 0, 0)
    pixels[:, 8:] = (0, 0, 255, 170)
    pixels16 = pixels.astype(np.uint16) * 257
    data = np.moveaxis(pixels16, -1, 0) if planar else pixels16
    options = {'planarconfig': 'separate'} if planar else {}
    path = tmp_path / f'cmyk16-{planar}.tif'
    tifffile.imwrite(path, data, photometric='separated', **options)
    expected8 = np.asarray(Image.fromarray(pixels, 'CMYK').convert('RGB'))[:, :, ::-1]
    expected16 = expected8.astype(np.uint16) * 257
    actual = decode_tiff_page(str(path))
    assert actual.dtype == np.uint16
    np.testing.assert_array_equal(actual, expected16)
    frame, = sources.scan_source(path)
    assert frame.dtype == np.uint16 and frame.preview_is_available
    np.testing.assert_array_equal(sources.display_image(frame), expected16)
    np.testing.assert_array_equal(sources.resolve_frame(frame), expected16)


def test_invalid_cmyk_icc_profile_is_still_rejected(tmp_path):
    from utils.image_utils import srgb_icc_profile
    profile = srgb_icc_profile()
    path = tmp_path / 'bad-cmyk-profile.tif'
    pixels = np.zeros((4, 5, 4), np.uint16)
    pixels[..., 0] = 65535
    tifffile.imwrite(path, pixels, photometric='separated',
                     extratags=[(34675, 'B', len(profile), profile, False)])
    for read in (lambda: sources.scan_source(path, header_only=True),
                 lambda: decode_image(str(path))):
        with pytest.raises(UnsupportedColorSpace, match='CMYK ICC'):
            read()


def test_packed_12bit_tiff_rescales_to_uint16(tmp_path, monkeypatch):
    import imagecodecs

    original = imagecodecs.packints_encode

    def _pack(data, bitspersample, axis=None, **kwargs):
        return original(np.ascontiguousarray(data).reshape(-1), bitspersample, **kwargs)

    monkeypatch.setattr(imagecodecs, 'packints_encode', _pack)
    values = np.array([[0, 1, 2, 4095], [100, 200, 300, 400]], np.uint16)
    path = tmp_path / 'packed12.tif'
    tifffile.imwrite(path, values, bitspersample=12, photometric='minisblack')
    monkeypatch.setattr(imagecodecs, 'packints_encode', original)
    expected = ((values.astype(np.uint32) * 65535 + 2047) // 4095).astype(np.uint16)
    np.testing.assert_array_equal(decode_tiff_page(str(path), preserve_grayscale=True), expected)
    frame, = sources.scan_source(path)
    np.testing.assert_array_equal(sources.resolve_frame(frame)[..., 0], expected)
    np.testing.assert_array_equal(sources.display_image(frame)[..., 0], expected)


def test_packed_12bit_rgb_synthetic_page_rescales_each_channel():
    raw = np.array([[[0, 2048, 4095], [1024, 3072, 1]]], np.uint16)
    page = SimpleNamespace(dtype=np.dtype(np.uint16), photometric=2, samplesperpixel=3,
                           planarconfig=1, bitspersample=12, tags={},
                           extrasamples=(), compression=1,
                           asarray=lambda **kwargs: raw.copy())
    validate_tiff_page_compat('synthetic-12bit.tif', page)
    actual = decode_tiff_page_compat('synthetic-12bit.tif', page)
    expected_rgb = ((raw.astype(np.uint32) * 65535 + 2047) // 4095).astype(np.uint16)
    np.testing.assert_array_equal(actual, expected_rgb[..., ::-1])


@pytest.mark.parametrize('extras', [(0, 0), (2, 0)])
@pytest.mark.parametrize('planar', [False, True])
def test_rgb_extra_samples_drop_spot_and_opaque_alpha(tmp_path, extras, planar):
    pixels = np.zeros((7, 9, 5), np.uint16)
    pixels[..., 0] = 100 * 257
    pixels[..., 1] = 200 * 257
    pixels[..., 2] = 50 * 257
    pixels[..., 3] = 65535
    pixels[..., 4] = 12345
    data = np.moveaxis(pixels, -1, 0) if planar else pixels
    options = {'planarconfig': 'separate'} if planar else {'planarconfig': 'contig'}
    path = tmp_path / f'extra-{extras[0]}-{extras[1]}-{planar}.tif'
    tifffile.imwrite(path, data, photometric='rgb', extrasamples=list(extras), **options)
    expected = pixels[..., :3][..., ::-1].copy()
    np.testing.assert_array_equal(decode_tiff_page(str(path)), expected)
    frame, = sources.scan_source(path)
    assert frame.preview_is_available
    np.testing.assert_array_equal(sources.display_image(frame), expected)
    np.testing.assert_array_equal(sources.resolve_frame(frame), expected)


def test_non_opaque_alpha_with_spot_channel_is_rejected(tmp_path):
    pixels = np.zeros((7, 9, 5), np.uint16)
    pixels[..., 3] = 65535
    pixels[0, 0, 3] = 0
    path = tmp_path / 'extra-transparent.tif'
    tifffile.imwrite(path, pixels, photometric='rgb', planarconfig='contig',
                     extrasamples=[2, 0])
    with pytest.raises(UnsupportedTransparency):
        sources.scan_source(path, header_only=True)
    with pytest.raises(UnsupportedTransparency):
        sources.scan_source(path)
    with pytest.raises(UnsupportedTransparency):
        decode_tiff_page(str(path))


def test_gray_extra_unspecified_channels_extract_primary(tmp_path):
    pixels = np.zeros((6, 8, 3), np.uint16)
    pixels[..., 0] = np.arange(48, dtype=np.uint16).reshape(6, 8) * 1000
    pixels[..., 1] = 111
    pixels[..., 2] = 222
    path = tmp_path / 'gray-extra.tif'
    tifffile.imwrite(path, pixels, photometric='minisblack', extrasamples=[0, 0])
    expected = cv2.cvtColor(pixels[..., 0], cv2.COLOR_GRAY2BGR)
    np.testing.assert_array_equal(decode_tiff_page(str(path)), expected)
    frame, = sources.scan_source(path)
    assert frame.preview_is_available
    np.testing.assert_array_equal(sources.display_image(frame), expected)
    np.testing.assert_array_equal(sources.resolve_frame(frame), expected)


def test_large_compressed_single_strip_tiff_preview_and_budget(tmp_path, monkeypatch):
    pixels = np.empty((1600, 2400, 3), np.uint16)
    pixels[..., 0] = np.arange(2400, dtype=np.uint16)[None, :] * 20
    pixels[..., 1] = 60000
    pixels[..., 2] = 30000
    path = tmp_path / 'large-single-strip.tif'
    tifffile.imwrite(path, pixels, photometric='rgb', compression='deflate')
    frame, = sources.scan_source(path)
    assert frame.preview_is_available
    preview = sources.display_image(frame)
    assert not isinstance(preview, sources._UnavailablePreview)
    assert max(preview.shape[:2]) <= sources.PREVIEW_EDGE
    assert float(preview.std()) > 10.0
    monkeypatch.setattr(sources, 'PREVIEW_DECODE_BUDGET', 1 << 20)
    frame, = sources.scan_source(path)
    assert not frame.preview_is_available
    with tifffile.TiffFile(path) as tif:
        assert isinstance(sources._tiff_preview(tif.pages[0]), sources._UnavailablePreview)


def _strip_tiff_extrasamples_tag(path):
    """Remove TIFF tag 338 (ExtraSamples) from a single-IFD TIFF to match camera SDK output."""
    import struct
    raw = bytearray(path.read_bytes())
    header = bytes(raw[:4])
    endian = '<' if header == b'II*\x00' else '>' if header == b'MM\x00*' else None
    assert endian is not None
    ifd_off = struct.unpack_from(endian + 'I', raw, 4)[0]
    count = struct.unpack_from(endian + 'H', raw, ifd_off)[0]
    entries = [bytes(raw[ifd_off + 2 + i * 12:ifd_off + 2 + (i + 1) * 12]) for i in range(count)]
    kept = [e for e in entries if struct.unpack_from(endian + 'H', e, 0)[0] != 338]
    next_ifd = bytes(raw[ifd_off + 2 + count * 12:ifd_off + 6 + count * 12])
    struct.pack_into(endian + 'H', raw, ifd_off, len(kept))
    pos = ifd_off + 2
    for e in kept:
        raw[pos:pos + 12] = e
        pos += 12
    raw[pos:pos + 4] = next_ifd
    path.write_bytes(bytes(raw))


def test_large_single_strip_lzw_16bit_rgba_without_extrasamples_loads_and_rejects_transparency(tmp_path):
    """Single-strip 16-bit LZW 4-channel RGB TIFFs (omitting ExtraSamples) validate opacity safely."""
    h, w = 1500, 2048  # single strip > 24 MiB raw, segment budget > 32 MiB PREVIEW_DECODE_BUDGET
    pixels = np.empty((h, w, 4), np.uint16)
    pixels[..., 0] = np.arange(w, dtype=np.uint16)[None, :] * 25
    pixels[..., 1] = 32000
    pixels[..., 2] = 12000
    pixels[..., 3] = 65535
    opaque_path = tmp_path / 'camera_rgb64_lzw.tiff'
    tifffile.imwrite(opaque_path, pixels, photometric='rgb', compression='lzw', rowsperstrip=h)
    _strip_tiff_extrasamples_tag(opaque_path)
    with tifffile.TiffFile(opaque_path) as tif:
        assert tif.pages[0].extrasamples == ()
        assert len(tif.pages[0].dataoffsets) == 1

    ok, msg, frames, _ = ImageStackLoader().load_from_filepaths([str(opaque_path)])
    assert ok, msg
    assert len(frames) == 1
    assert frames[0].shape == (h, w, 3) and frames[0].dtype == np.uint16
    assert frames[0].preview_is_available
    preview = sources.display_image(frames[0])
    assert not isinstance(preview, sources._UnavailablePreview) and float(preview.std()) > 5.0
    np.testing.assert_array_equal(sources.resolve_frame(frames[0]), pixels[..., 2::-1])

    # A single genuinely transparent pixel must still be rejected.
    pixels[h - 1, w - 1, 3] = 65534
    transparent_path = tmp_path / 'camera_rgb64_lzw_transparent.tiff'
    tifffile.imwrite(transparent_path, pixels, photometric='rgb', compression='lzw', rowsperstrip=h)
    _strip_tiff_extrasamples_tag(transparent_path)
    with pytest.raises(UnsupportedTransparency):
        sources.scan_source(transparent_path, header_only=True)
    with pytest.raises(UnsupportedTransparency):
        decode_tiff_page(str(transparent_path))


@pytest.mark.parametrize('compression', [None, 'lzw'])
def test_untagged_rgb32_all_zero_padding_channel_is_accepted_while_mixed_rejected(tmp_path, compression):
    pixels = np.zeros((32, 48, 4), np.uint8)
    pixels[..., 0] = 40
    pixels[..., 1] = 120
    pixels[..., 2] = 200
    path = tmp_path / f'rgb32_zero_pad_{compression}.tiff'
    tifffile.imwrite(path, pixels, photometric='rgb', compression=compression)
    _strip_tiff_extrasamples_tag(path)
    expected = pixels[..., 2::-1].copy()
    np.testing.assert_array_equal(decode_tiff_page(str(path)), expected)
    frame, = sources.scan_source(path)
    np.testing.assert_array_equal(sources.resolve_frame(frame), expected)

    # All-zero RGB + all-zero alpha stays rejected (no valid image signal).
    blank = np.zeros((16, 16, 4), np.uint8)
    blank_path = tmp_path / f'rgb32_blank_{compression}.tiff'
    tifffile.imwrite(blank_path, blank, photometric='rgb', compression=compression)
    _strip_tiff_extrasamples_tag(blank_path)
    with pytest.raises(UnsupportedTransparency):
        sources.scan_source(blank_path, header_only=True)

    # Varying 4th channel without ExtraSamples still raises UnsupportedTransparency.
    pixels[0, 0, 3] = 128
    mixed_path = tmp_path / f'rgb32_mixed_{compression}.tiff'
    tifffile.imwrite(mixed_path, pixels, photometric='rgb', compression=compression)
    _strip_tiff_extrasamples_tag(mixed_path)
    with pytest.raises(UnsupportedTransparency):
        sources.scan_source(mixed_path, header_only=True)
    with pytest.raises(UnsupportedTransparency):
        decode_tiff_page(str(mixed_path))


def test_big_endian_16bit_lzw_rgb_loads_and_normalizes(tmp_path):
    pixels = np.empty((24, 32, 3), np.uint16)
    pixels[..., 0] = np.arange(32, dtype=np.uint16)[None, :] * 100
    pixels[..., 1] = 40000
    pixels[..., 2] = 12000
    path = tmp_path / 'be_rgb64_lzw.tiff'
    tifffile.imwrite(path, pixels, photometric='rgb', compression='lzw', byteorder='>')
    with tifffile.TiffFile(path) as tif:
        assert tif.byteorder == '>'
    expected = pixels[..., 2::-1].copy()
    np.testing.assert_array_equal(decode_tiff_page(str(path)), expected)
    frame, = sources.scan_source(path)
    np.testing.assert_array_equal(sources.resolve_frame(frame), expected)


def test_big_endian_16bit_grayscale_loads(tmp_path):
    gray = (np.arange(24 * 32, dtype=np.uint16).reshape(24, 32) * 50)
    path = tmp_path / 'be_gray16.tiff'
    tifffile.imwrite(path, gray, photometric='minisblack', byteorder='>')
    with tifffile.TiffFile(path) as tif:
        assert tif.byteorder == '>'

    gray_bgr = np.repeat(gray[..., None], 3, axis=2)

    def check(actual):
        np.testing.assert_array_equal(actual, gray if actual.ndim == 2 else gray_bgr)

    check(decode_tiff_page(str(path)))
    frame, = sources.scan_source(path)
    check(sources.resolve_frame(frame))


def test_big_endian_16bit_untagged_rgb64_loads(tmp_path):
    pixels = np.zeros((16, 24, 4), np.uint16)
    pixels[..., 0] = 1000
    pixels[..., 1] = 2000
    pixels[..., 2] = 3000
    pixels[..., 3] = 65535
    path = tmp_path / 'be_rgb64_untagged.tiff'
    tifffile.imwrite(path, pixels, photometric='rgb', compression='lzw', byteorder='>')
    _strip_tiff_extrasamples_tag(path)
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        assert page.extrasamples == ()
        assert tif.byteorder == '>'
    expected = pixels[..., 2::-1].copy()
    np.testing.assert_array_equal(decode_tiff_page(str(path)), expected)
    frame, = sources.scan_source(path)
    np.testing.assert_array_equal(sources.resolve_frame(frame), expected)


@pytest.mark.parametrize('compression', [None, 'lzw'])
def test_untagged_mono2_opaque_dummy_blank_and_mixed(tmp_path, compression):
    h, w = 20, 28
    gray = np.arange(h * w, dtype=np.uint16).reshape(h, w) * 100
    pixels = np.empty((h, w, 2), np.uint16)
    pixels[..., 0] = gray
    pixels[..., 1] = 65535

    def write(name, data):
        path = tmp_path / f'mono2_{name}_{compression}.tiff'
        tifffile.imwrite(path, data, photometric='minisblack', planarconfig='contig',
                         extrasamples=[0], compression=compression)
        _strip_tiff_extrasamples_tag(path)
        with tifffile.TiffFile(path) as tif:
            page = tif.pages[0]
            assert page.samplesperpixel == 2 and page.extrasamples == ()
        return path

    gray_bgr = np.repeat(gray[..., None], 3, axis=2)

    def check(actual):
        np.testing.assert_array_equal(actual, gray if actual.ndim == 2 else gray_bgr)

    opaque_path = write('opaque', pixels)
    check(decode_tiff_page(str(opaque_path)))
    frame, = sources.scan_source(opaque_path)
    check(sources.resolve_frame(frame))

    dummy = pixels.copy()
    dummy[..., 1] = 0
    dummy_path = write('dummy', dummy)
    check(decode_tiff_page(str(dummy_path)))
    frame, = sources.scan_source(dummy_path)
    check(sources.resolve_frame(frame))

    blank_path = write('blank', np.zeros((h, w, 2), np.uint16))
    with pytest.raises(UnsupportedTransparency):
        sources.scan_source(blank_path, header_only=True)
    with pytest.raises(UnsupportedTransparency):
        decode_tiff_page(str(blank_path))

    mixed = dummy.copy()
    mixed[0, 0, 1] = 32768
    mixed_path = write('mixed', mixed)
    with pytest.raises(UnsupportedTransparency):
        sources.scan_source(mixed_path, header_only=True)
    with pytest.raises(UnsupportedTransparency):
        decode_tiff_page(str(mixed_path))
