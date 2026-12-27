"""Behavioral tests for DNG 1.5-1.7 and LinearRaw compatibility helpers."""

from __future__ import annotations

import math
import struct

import numpy as np
import pytest
import rawpy
import tifffile

from utils import _dng_compat as compat
from utils import linear_dng


MATRIX = ((0.8293, -0.1611, -0.1132),
          (-0.4759, 1.2711, 0.2275),
          (-0.1013, 0.2415, 0.5509))
NEUTRAL = (1024 / 1853, 1.0, 1024 / 1667)


def _metadata(make='Example', model='Example Camera'):
    return linear_dng.LinearDNGMetadata(MATRIX, NEUTRAL, make, model)


def _profile_tags(version=(1, 4, 0, 0), backward=(1, 1, 0, 0), extra=()):
    tags = [
        (271, 's', 0, 'Example', False),
        (272, 's', 0, 'Example Camera', False),
        (50706, 'B', 4, tuple(version), False),
        (50707, 'B', 4, tuple(backward), False),
        (50708, 's', 0, 'Example Camera', False),
        (50713, 'H', 2, (1, 1), False),
        (50714, '2I', 3, linear_dng._rationals((0.0, 0.0, 0.0)), False),
        (50717, 'I', 3, (65535, 65535, 65535), False),
        (50721, '2i', 9, linear_dng._rationals(np.asarray(MATRIX).ravel(), signed=True), False),
        (50728, '2I', 3, linear_dng._rationals(NEUTRAL), False),
        (50778, 'H', 1, 21, False),
    ]
    overrides = {item[0] for item in extra}
    tags = [tag for tag in tags if tag[0] not in overrides]
    tags.extend(extra)
    return tags


def _write_linear_primary(
    path, pixels, *, tags=None, subifds=None, extra_aux=None, **kwargs,
):
    tags = tags if tags is not None else _profile_tags()
    with tifffile.TiffWriter(path) as writer:
        writer.write(
            pixels, photometric=34892, planarconfig='contig', metadata=None,
            subifds=len(extra_aux) if extra_aux else subifds, extratags=tags,
            **kwargs,
        )
        for aux, aux_subfiletype, aux_photometric in (extra_aux or ()):
            writer.write(aux, photometric=aux_photometric, metadata=None, compression=None,
                         extratags=[(254, 'I', 1, aux_subfiletype, False)])


def test_auxiliary_subifds_do_not_compete_with_primary_linearraw(tmp_path):
    pixels = np.arange(24 * 32 * 3, dtype=np.uint16).reshape(24, 32, 3)
    auxiliaries = [
        (np.zeros((6, 8), np.uint16), 0x10001, 1),
        (np.zeros((6, 8), np.uint16), 0x10002, 1),
        (np.zeros((6, 8), np.uint16), 4, 1),
        (np.zeros((12, 16, 3), np.uint8), 1, 2),
    ]
    path = tmp_path / 'dng16-aux.dng'
    _write_linear_primary(path, pixels,
                          tags=_profile_tags(version=(1, 6, 0, 0)),
                          extra_aux=auxiliaries)
    with tifffile.TiffFile(path) as tif:
        root = tif.pages[0]
        assert len(root.pages) == 4
        assert [int(page.tags[254].value) for page in root.pages] == [0x10001, 0x10002, 4, 1]
        assert compat.is_auxiliary_dng_page(root.pages[0])
        assert not compat.is_auxiliary_dng_page(root)
        assert compat.select_primary_raw_pages([root, *root.pages]) == [root]

    loaded, metadata = linear_dng.load_linear_raw(path)
    np.testing.assert_array_equal(loaded, pixels[:, :, ::-1])
    assert metadata.camera_model == 'Example Camera'


def test_auxiliary_subifds_with_primary_bayer_cfa_are_ignored(tmp_path):
    mosaic = np.full((32, 32), 12000, np.uint16)
    mosaic[0::2, 0::2] = 20000
    mosaic[1::2, 1::2] = 5000
    tags = [
        (271, 's', 0, 'Example', False), (272, 's', 0, 'Example Camera', False),
        (33421, 'H', 2, (2, 2), False), (33422, 'B', 4, (0, 1, 1, 2), False),
        (50706, 'B', 4, (1, 6, 0, 0), False), (50707, 'B', 4, (1, 1, 0, 0), False),
        (50708, 's', 0, 'Example Camera', False), (50710, 'B', 3, (0, 1, 2), False),
        (50711, 'H', 1, 1, False), (50714, '2I', 1, (0, 1), False),
        (50717, 'I', 1, 65535, False),
        (50721, '2i', 9, linear_dng._rationals(np.asarray(MATRIX).ravel(), signed=True), False),
        (50728, '2I', 3, linear_dng._rationals(NEUTRAL), False), (50778, 'H', 1, 21, False),
    ]
    path = tmp_path / 'cfa-aux.dng'
    with tifffile.TiffWriter(path) as writer:
        writer.write(mosaic, photometric=32803, metadata=None, subifds=2, extratags=tags)
        writer.write(np.zeros((8, 8), np.uint16), photometric=1, metadata=None,
                     extratags=[(254, 'I', 1, 0x10001, False)])
        writer.write(np.zeros((4, 4, 3), np.uint8), photometric=2, metadata=None,
                     extratags=[(254, 'I', 1, 1, False)])
    with tifffile.TiffFile(path) as tif:
        root = tif.pages[0]
        assert compat.select_primary_raw_pages([root, *root.pages]) == [root]
    calibration = linear_dng._linear_dng_calibration(path)
    assert calibration.camera_model == 'Example Camera'


def test_competing_primary_linearraw_and_cfa_are_still_rejected(tmp_path):
    pixels = np.zeros((16, 16, 3), np.uint16)
    path = tmp_path / 'competing.dng'
    with tifffile.TiffWriter(path) as writer:
        writer.write(pixels, photometric=34892, planarconfig='contig', metadata=None,
                     subifds=1, extratags=_profile_tags())
        writer.write(np.zeros((16, 16), np.uint16), photometric=32803, subfiletype=0, metadata=None)
    with pytest.raises(ValueError, match='Unsupported DNG'):
        linear_dng._linear_dng_calibration(path)


def test_primary_monochrome_only_used_when_no_linearraw_or_cfa_primary(tmp_path):
    mono = np.full((20, 24), 10000, np.uint16)
    tags = [
        (271, 's', 0, 'Example', False), (272, 's', 0, 'Mono Camera', False),
        (50706, 'B', 4, (1, 4, 0, 0), False), (50707, 'B', 4, (1, 1, 0, 0), False),
        (50708, 's', 0, 'Mono Camera', False), (50714, '2I', 1, (0, 1), False),
        (50717, 'I', 1, 65535, False),
        (50721, '2i', 9, linear_dng._rationals(np.asarray(MATRIX).ravel(), signed=True), False),
        (50778, 'H', 1, 21, False),
    ]
    path = tmp_path / 'mono.dng'
    with tifffile.TiffWriter(path) as writer:
        writer.write(mono, photometric=1, metadata=None, subifds=1, extratags=tags)
        writer.write(np.zeros((4, 4, 3), np.uint16), photometric=34892, metadata=None,
                     extratags=[(254, 'I', 1, 0x10002, False)])
    metadata = linear_dng._linear_dng_calibration(path)
    assert metadata.as_shot_neutral == (1.0, 1.0, 1.0)
    assert metadata.camera_model == 'Mono Camera'


def test_flexible_profile_tag_datatypes_read_normalize_and_round_trip(tmp_path):
    pixels = np.full((16, 20, 3), 12345, np.uint16)
    tags = _profile_tags(version=(1, 6, 0, 0), backward=(1, 4, 0, 0), extra=(
        (50708, 1, 13, b'Caf\xc3\xa9 Camera\x00', False),
        (50936, 1, 12, b'Profile \xe2\x98\x85\x00\x00\x00', False),
        (50942, 1, 6, b'(c) \xc2\xa9', False),
        (51110, 4, 1, 1, False),
        (50941, 4, 1, 0, False),
        (50722, '2i', 9, linear_dng._rationals(np.asarray(MATRIX).ravel() * 0.98, signed=True), False),
        (50779, 4, 1, 21, False),
        (50879, 4, 1, 0, False),
        (50727, 10, 3, (1, 1, 2, 1, 1, 2), False),
        (50728, 10, 3, (1, 2, 1, 1, 1, 3), False),
        (50721, 5, 9, (1, 1, 0, 1, 0, 1, 0, 1, 1, 1, 0, 1, 0, 1, 0, 1, 1, 1), False),
    ))
    path = tmp_path / 'flex-profile.dng'
    with tifffile.TiffWriter(path) as writer:
        writer.write(pixels, photometric=34892, planarconfig='contig', metadata=None,
                     extratags=tags)
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        assert int(page.tags[50708].dtype) == 1
        assert int(page.tags[50941].dtype) == 4
        assert int(page.tags[50728].dtype) == 10

    metadata = linear_dng._linear_dng_calibration(path)
    assert metadata.camera_model == 'Example Camera'
    profile = {code: (dtype, count, value) for code, dtype, count, value in metadata.profile_tags}
    assert profile[50708] == ('s', 13, 'Café Camera')
    assert profile[50936][2] == 'Profile ★'
    assert profile[50942][2] == '(c) ©'
    assert profile[51110][0] == 'I' and profile[51110][2] == 1
    assert profile[50941][0] == 'I' and profile[50941][2] == 0
    assert profile[50727][0] == '2I' and profile[50728][0] == '2I'
    assert profile[50721][0] == '2i'
    np.testing.assert_allclose(metadata.as_shot_neutral, (0.5, 1.0, 1 / 3), atol=1e-6)

    out = tmp_path / 'flex-profile-out.dng'
    linear_dng.write_linear_dng(out, pixels, metadata)
    with tifffile.TiffFile(out) as tif:
        page = tif.pages[0]
        assert int(page.tags[50708].dtype) == 1
        assert page.tags[50708].value.rstrip(b'\x00').decode('utf-8') == 'Café Camera'
        assert page.tags[50936].value.rstrip(b'\x00').decode('utf-8') == 'Profile ★'
        assert page.tags[50942].value.rstrip(b'\x00').decode('utf-8') == '(c) ©'
        assert int(page.tags[51110].dtype) == 4 and int(page.tags[51110].value) == 1
        assert int(page.tags[50941].dtype) == 4 and int(page.tags[50941].value) == 0
        assert int(page.tags[50728].dtype) == 5
        assert int(page.tags[50721].dtype) == 10
    recovered = linear_dng._linear_dng_calibration(out)
    np.testing.assert_allclose(recovered.as_shot_neutral, metadata.as_shot_neutral, atol=1e-5)
    loaded, _ = linear_dng.load_linear_raw(out)
    assert loaded.shape == pixels.shape


@pytest.mark.parametrize('extra_tag', [
    (50728, 10, 3, (-1, 2, 1, 1, 1, 1)),
    (50728, 10, 3, (1, 0, 1, 1, 1, 1)),
    (50727, 10, 3, (0, 1, 1, 1, 1, 1)),
    (50708, 3, 4, (1, 2, 3, 4)),
    (50708, 1, 2, b'\xff\xfe'),
])
def test_malformed_or_unsupported_profile_tags_still_rejected(tmp_path, extra_tag):
    path = tmp_path / 'bad-profile.dng'
    tags = _profile_tags(extra=(extra_tag + (False,),))
    with tifffile.TiffWriter(path) as writer:
        writer.write(np.zeros((8, 8, 3), np.uint16), photometric=34892, planarconfig='contig',
                     metadata=None, extratags=tags)
    with pytest.raises(ValueError):
        linear_dng._linear_dng_calibration(path)


def test_backward_version_is_clamped_to_exported_dng_version(tmp_path):
    pixels = np.full((16, 20, 3), 9000, np.uint16)
    source = tmp_path / 'modern.dng'
    tags = _profile_tags(version=(1, 6, 0, 0), backward=(1, 6, 0, 0))
    with tifffile.TiffWriter(source) as writer:
        writer.write(pixels, photometric=34892, planarconfig='contig', metadata=None, extratags=tags)
    metadata = linear_dng._linear_dng_calibration(source)
    assert any(code == 50707 and tuple(value) == (1, 6, 0, 0)
               for code, _, _, value in metadata.profile_tags)
    out = tmp_path / 'clamped.dng'
    linear_dng.write_linear_dng(out, pixels, metadata)
    with tifffile.TiffFile(out) as tif:
        page = tif.pages[0]
        version = tuple(int(v) for v in page.tags[50706].value)
        backward = tuple(int(v) for v in page.tags[50707].value)
        assert version == (1, 4, 0, 0)
        assert backward == (1, 4, 0, 0)
        assert backward <= version
    loaded, _ = linear_dng.load_linear_raw(out)
    np.testing.assert_array_equal(loaded, pixels[:, :, ::-1])


def test_non_ascii_camera_identity_writes_ascii_tags_without_error(tmp_path):
    pixels = np.full((12, 16, 3), 10000, np.uint16)
    metadata = linear_dng.LinearDNGMetadata(MATRIX, NEUTRAL, 'Example®', '相机™ Mark')
    out = tmp_path / 'unicode-camera.dng'
    linear_dng.write_linear_dng(out, pixels, metadata)
    with tifffile.TiffFile(out) as tif:
        tags = tif.pages[0].tags
        make, model = tags[271].value, tags[272].value
        assert make and make.isascii() and all(32 <= ord(ch) <= 126 for ch in make)
        assert model and model.isascii() and all(32 <= ord(ch) <= 126 for ch in model)
        assert tags[50708].value.isascii()
    loaded, _ = linear_dng.load_linear_raw(out)
    np.testing.assert_array_equal(loaded, pixels[:, :, ::-1])


@pytest.mark.parametrize('compression', ['deflate', 'lzw'])
@pytest.mark.parametrize('orientation', [1, 6])
def test_tiled_linearraw_direct_decode_with_levels_crop_and_lut(tmp_path, monkeypatch,
                                                               compression, orientation):
    page_h, page_w = 80, 100
    y, x = np.indices((page_h, page_w))
    raw = ((x * 7 + y * 13) % 256).astype(np.uint16)
    raw = np.stack((raw, (raw + 37) % 256, (raw * 3) % 256), axis=2)
    table = np.rint(np.linspace(0.0, 1.0, 256) ** 2 * 60000.0).astype(np.uint16)
    black = np.array([1000.0, 2000.0, 3000.0])
    white = np.array([50000.0, 55000.0, 60000.0])
    tags = _profile_tags(extra=(
        (50712, 'H', 256, tuple(int(v) for v in table), False),
        (50714, '2I', 3, (1000, 1, 2000, 1, 3000, 1), False),
        (50717, 'I', 3, (50000, 55000, 60000), False),
        (50829, 'I', 4, (8, 10, 72, 90), False),
        (50719, '2I', 2, (4, 1, 2, 1), False),
        (50720, '2I', 2, (60, 1, 50, 1), False),
        (274, 'H', 1, orientation, False),
    ))
    path = tmp_path / f'tiled-{compression}-{orientation}.dng'
    with tifffile.TiffWriter(path) as writer:
        writer.write(
            raw, photometric=34892, planarconfig='contig', metadata=None,
            compression=compression, tile=(32, 48), extratags=tags,
        )
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        assert page.is_tiled
        assert int(page.compression) in ((8, 32946) if compression == 'deflate' else (5,))

    monkeypatch.setattr(linear_dng.rawpy, 'RawPy', lambda: pytest.fail('direct path must not use rawpy'))
    loaded, metadata = linear_dng.load_linear_raw(path)
    cropped = raw[10:60, 14:74]
    linearized = table[np.clip(cropped, 0, 255)].astype(np.float64)
    normalized = (linearized - black) * (65535.0 / (white - black))
    expected_rgb = np.rint(np.clip(normalized, 0.0, 65535.0)).astype(np.uint16)
    expected = expected_rgb[:, :, ::-1]
    if orientation == 6:
        expected = np.rot90(expected, -1)
    np.testing.assert_array_equal(loaded, expected)
    assert metadata.camera_model == 'Example Camera'


@pytest.mark.parametrize('dtype_value, expected_scale', [
    (np.uint8, 257.0),
    (np.float32, 65535.0),
])
def test_direct_linearraw_uint8_and_float32_decode(tmp_path, monkeypatch, dtype_value, expected_scale):
    if dtype_value is np.uint8:
        raw = (np.arange(12 * 16 * 3, dtype=np.uint16).reshape(12, 16, 3) % 256).astype(np.uint8)
    else:
        raw = (np.arange(12 * 16 * 3, dtype=np.float32).reshape(12, 16, 3) / 200.0).astype(np.float32)
    path = tmp_path / f'direct-{np.dtype(dtype_value).name}.dng'
    tags = _profile_tags()
    # Default WhiteLevel is dtype-specific; omit the 16-bit explicit WhiteLevel.
    tags = [tag for tag in tags if tag[0] != 50717]
    with tifffile.TiffWriter(path) as writer:
        writer.write(raw, photometric=34892, planarconfig='contig', metadata=None, extratags=tags)
    monkeypatch.setattr(linear_dng.rawpy, 'RawPy', lambda: pytest.fail('direct path must not use rawpy'))
    loaded, _ = linear_dng.load_linear_raw(path)
    expected = np.clip(np.rint(raw.astype(np.float64) * expected_scale), 0, 65535).astype(np.uint16)
    np.testing.assert_array_equal(loaded, expected[:, :, ::-1])


def test_direct_linearraw_black_level_deltas_and_repeat_dim(tmp_path, monkeypatch):
    raw = np.full((8, 10, 3), 2000, np.uint16)
    raw[..., 1] = 3000
    raw[..., 2] = 4000
    repeat = np.array([[100, 200, 300], [150, 250, 350],
                       [200, 300, 400], [250, 350, 450]], dtype=np.float64)
    delta_h = np.arange(10, dtype=np.float64)
    delta_v = np.arange(8, dtype=np.float64) * 2
    tags = _profile_tags(extra=(
        (50713, 'H', 2, (2, 2), False),
        (50714, '2I', 12, tuple(int(v) for v in np.column_stack(
            (repeat.ravel(), np.ones(repeat.size, dtype=np.int64))).ravel()), False),
        (50717, 'I', 3, (6000, 6000, 6000), False),
        (50715, '2i', 10, tuple(int(v) for v in np.column_stack(
            (delta_h, np.ones(delta_h.size, dtype=np.int64))).ravel()), False),
        (50716, '2i', 8, tuple(int(v) for v in np.column_stack(
            (delta_v, np.ones(delta_v.size, dtype=np.int64))).ravel()), False),
    ))
    path = tmp_path / 'levels-repeat.dng'
    with tifffile.TiffWriter(path) as writer:
        writer.write(raw, photometric=34892, planarconfig='contig', metadata=None, extratags=tags)
    monkeypatch.setattr(linear_dng.rawpy, 'RawPy', lambda: pytest.fail('direct path must not use rawpy'))
    loaded, _ = linear_dng.load_linear_raw(path)
    black = np.zeros((8, 10, 3), dtype=np.float64)
    pattern = repeat.reshape(2, 2, 3)
    for row in range(8):
        for col in range(10):
            black[row, col] = pattern[row % 2, col % 2] + delta_h[col] + delta_v[row]
    expected = np.clip(np.rint((raw.astype(np.float64) - black) * (65535.0 / (6000.0 - black))), 0, 65535)
    np.testing.assert_array_equal(loaded, expected.astype(np.uint16)[:, :, ::-1])


def test_rawpy_failure_falls_back_to_direct_linearraw_decoder(tmp_path, monkeypatch):
    pixels = np.full((18, 24, 3), 8500, np.uint16)
    path = tmp_path / 'fallback-linear.dng'
    _write_linear_primary(path, pixels)

    class FailingRaw:
        def __enter__(self): return self
        def __exit__(self, *_args): pass
        def open_file(self, _path):
            raise rawpy.LibRawFileUnsupportedError('unsupported fixture')

    monkeypatch.setattr(rawpy, 'RawPy', FailingRaw)
    monkeypatch.setattr(linear_dng, '_extract_direct_linear_info', lambda *_a, **_k: None)
    loaded, metadata = linear_dng.load_linear_raw(path)
    np.testing.assert_array_equal(loaded, pixels[:, :, ::-1])
    assert metadata.camera_model == 'Example Camera'


def test_bigtiff_dng_camera_identity_uses_tifffile_fallback(tmp_path):
    path = tmp_path / 'big.dng'
    tags = _profile_tags()
    tags = [tag for tag in tags if tag[0] not in (271, 272)] + [
        (271, 's', 0, 'Example', False),
        (272, 's', 0, 'BigTIFF Camera', False),
    ]
    with tifffile.TiffWriter(path, bigtiff=True) as writer:
        writer.write(np.zeros((8, 8, 3), np.uint16), photometric=34892, planarconfig='contig',
                     metadata=None, extratags=tags)
    with open(path, 'rb') as stream:
        magic = stream.read(4)
    assert magic in (b'II+\x00', b'MM\x00+')
    assert linear_dng._tiff_camera_identity(path) == ('Example', 'BigTIFF Camera')
    assert linear_dng._camera_identity(path) == ('Example', 'BigTIFF Camera')
    metadata = linear_dng._linear_dng_calibration(path)
    assert metadata.camera_model == 'BigTIFF Camera'


def _vignette_payload(k0, k1, k2, k3, k4, cx, cy):
    return struct.pack('>7d', k0, k1, k2, k3, k4, cx, cy)


def _expected_vignette(image, params):
    k0, k1, k2, k3, k4, cx, cy = struct.unpack('>7d', params)
    height, width = image.shape[:2]
    cx_px, cy_px = cx * width, cy * height
    x = np.arange(width, dtype=np.float64)
    y = np.arange(height, dtype=np.float64)
    r2 = ((x[None, :] - cx_px) ** 2 + (y[:, None] - cy_px) ** 2)
    corners = ((0.0, 0.0), (float(width), 0.0), (0.0, float(height)), (float(width), float(height)))
    max_dist = max(math.hypot(px - cx_px, py - cy_px) for px, py in corners)
    r2 = r2 / (max_dist * max_dist)
    gain = np.maximum(1 + k0 * r2 + k1 * r2 ** 2 + k2 * r2 ** 3 + k3 * r2 ** 4 + k4 * r2 ** 5, 0.0)
    if image.ndim == 3:
        gain = gain[:, :, None]
    return image.astype(np.float64) * gain


def test_fix_vignette_radial_numerical_accuracy_2d_and_3d():
    params = _vignette_payload(-0.25, 0.12, -0.05, 0.02, -0.01, 0.3, 0.65)
    y2, x2 = np.indices((11, 17))
    image2 = (1.0 + x2 * 0.01 + y2 * 0.02).astype(np.float32)
    result2 = compat.apply_fix_vignette_radial(image2, params)
    assert result2.dtype == np.float32 and result2.shape == image2.shape
    np.testing.assert_allclose(result2, _expected_vignette(image2, params), rtol=1e-5, atol=1e-6)

    image3 = np.stack((image2, image2 * 2.0, image2 * 3.0), axis=2).astype(np.float32)
    result3 = compat.apply_fix_vignette_radial(image3, params)
    assert result3.dtype == np.float32 and result3.shape == image3.shape
    np.testing.assert_allclose(result3, _expected_vignette(image3, params), rtol=1e-5, atol=1e-5)

    strong_negative = _vignette_payload(-20.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5)
    clamped = compat.apply_fix_vignette_radial(np.ones((5, 5), np.float32), strong_negative)
    assert np.all(clamped >= 0.0) and np.all(clamped <= 1.0)


@pytest.mark.parametrize('payload', [
    b'', b'\x00' * 55, b'\x00' * 57,
    struct.pack('>7d', *([float('nan')] + [0.0] * 6)),
    _vignette_payload(0.0, 0.0, 0.0, 0.0, 0.0, 1.2, 0.5),
])
def test_fix_vignette_radial_rejects_malformed_payloads(payload):
    with pytest.raises(ValueError):
        compat.apply_fix_vignette_radial(np.ones((4, 4), np.float32), payload)


def _area_spec(top, left, bottom, right, plane, planes, row_pitch, col_pitch, factors):
    return (struct.pack('>8I', top, left, bottom, right, plane, planes, row_pitch, col_pitch)
            + struct.pack('>I', len(factors))
            + struct.pack(f'>{len(factors)}f', *factors))


def _scale_expected(image, params, *, per_row):
    top, left, bottom, right, plane, planes, row_pitch, col_pitch = struct.unpack_from('>8I', params, 0)
    count = struct.unpack_from('>I', params, 32)[0]
    factors = np.asarray(struct.unpack_from(f'>{count}f', params, 36), dtype=np.float32)
    result = image.astype(np.float32).copy()
    if image.ndim == 2:
        region = result[top:bottom:row_pitch, left:right:col_pitch]
        region[...] = region * (factors[:, None] if per_row else factors[None, :])
    else:
        region = result[top:bottom:row_pitch, left:right:col_pitch, plane:plane + planes]
        region[...] = region * (factors[:, None, None] if per_row else factors[None, :, None])
    return result


@pytest.mark.parametrize('per_row', [True, False])
def test_scale_per_row_and_column_2d_and_3d_with_pitch_and_planes(per_row):
    y, x = np.indices((10, 13))
    image2 = (1.0 + x * 0.05 + y * 0.1).astype(np.float32)
    # rows 1,3,5,7 (4) and columns 2,5,8,11 (4)
    factors = [2.0, 0.5, 1.5, 0.25]
    params2 = _area_spec(1, 2, 9, 12, 0, 1, 2, 3, factors)
    fn = compat.apply_scale_per_row if per_row else compat.apply_scale_per_column
    result2 = fn(image2, params2)
    assert result2.dtype == np.float32 and result2.shape == image2.shape
    np.testing.assert_allclose(result2, _scale_expected(image2, params2, per_row=per_row), rtol=1e-6, atol=1e-6)

    image3 = np.stack((image2, image2 * 2.0, image2 * 3.0), axis=2).astype(np.float32)
    params3 = _area_spec(1, 2, 9, 12, 1, 2, 2, 3, factors)
    result3 = fn(image3, params3)
    assert result3.dtype == np.float32 and result3.shape == image3.shape
    np.testing.assert_allclose(result3, _scale_expected(image3, params3, per_row=per_row), rtol=1e-6, atol=1e-5)
    np.testing.assert_array_equal(result3[..., 0], image3[..., 0])


@pytest.mark.parametrize('payload_kind', [
    'short', 'count_mismatch', 'bad_bounds', 'bad_pitch', 'bad_plane', 'nan_factor', 'trailing',
])
def test_scale_opcodes_reject_malformed_payloads(payload_kind):
    image = np.ones((8, 8, 3), np.float32)
    good = _area_spec(1, 1, 5, 5, 0, 1, 1, 1, [1.0, 1.0, 1.0, 1.0])
    if payload_kind == 'short':
        payload = good[:20]
    elif payload_kind == 'count_mismatch':
        payload = _area_spec(1, 1, 5, 5, 0, 1, 1, 1, [1.0, 1.0])
    elif payload_kind == 'bad_bounds':
        payload = _area_spec(1, 1, 9, 5, 0, 1, 1, 1, [1.0] * 8)
    elif payload_kind == 'bad_pitch':
        payload = _area_spec(1, 1, 5, 5, 0, 1, 0, 1, [1.0, 1.0, 1.0, 1.0])
    elif payload_kind == 'bad_plane':
        payload = _area_spec(1, 1, 5, 5, 2, 2, 1, 1, [1.0, 1.0, 1.0, 1.0])
    elif payload_kind == 'nan_factor':
        payload = _area_spec(1, 1, 5, 5, 0, 1, 1, 1, [1.0, float('nan'), 1.0, 1.0])
    else:
        payload = good + b'\x00'
    with pytest.raises(ValueError):
        compat.apply_scale_per_row(image, payload)
    with pytest.raises(ValueError):
        compat.apply_scale_per_column(image, payload)
