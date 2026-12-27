"""Behavioral tests for DNG opcode-list validation and GainMap application."""
import struct

import numpy as np
import pytest
import tifffile

from utils import linear_dng
from utils._dng_opcodes import (
    OPCODE_GAIN_MAP, OPCODE_LIST1_TAG, OPCODE_LIST2_TAG, OPCODE_LIST3_TAG,
    apply_gain_maps_bgr_u16, parse_gain_map, parse_opcode_list,
    validate_and_extract_opcodes,
)

_MATRIX = np.array([
    [0.8293, -0.1611, -0.1132],
    [-0.4759, 1.2711, 0.2275],
    [-0.1013, 0.2415, 0.5509],
], dtype=np.float64)
_NEUTRAL = (0.6, 1.0, 0.7)
_GAIN_HEADER = struct.Struct('>10I4dI')
_OPCODE_TAGS = (OPCODE_LIST1_TAG, OPCODE_LIST2_TAG, OPCODE_LIST3_TAG)


def _opcode_bytes(*ops):
    out = struct.pack('>I', len(ops))
    for opcode_id, flags, payload, version in ops:
        out += struct.pack('>IIII', opcode_id, version, flags, len(payload)) + payload
    return out


def _gain_payload(top=0, left=0, bottom=8, right=8, plane=0, planes=1,
                  row_pitch=1, col_pitch=1, map_points_v=2, map_points_h=2,
                  spacing_v=1.0, spacing_h=1.0, origin_v=0.0, origin_h=0.0,
                  map_planes=1, gains=None):
    header = _GAIN_HEADER.pack(
        top, left, bottom, right, plane, planes, row_pitch, col_pitch,
        map_points_v, map_points_h, float(spacing_v), float(spacing_h),
        float(origin_v), float(origin_h), map_planes)
    if gains is None:
        gains = np.ones((map_points_v, map_points_h, map_planes), np.float32)
    array = np.asarray(gains, dtype=np.float32).reshape(map_points_v, map_points_h, map_planes)
    return header + array.astype('>f4').tobytes()


def _write_linear_raw_dng(path, pixels_rgb, extra=(), orientation=None):
    tags = [
        (271, 's', 0, 'Example', False), (272, 's', 0, 'Example Camera', False),
        (50706, 'B', 4, (1, 4, 0, 0), False), (50707, 'B', 4, (1, 1, 0, 0), False),
        (50708, 's', 0, 'Example Camera', False),
        (50717, 'I', 3, (65535, 65535, 65535), False),
        (50721, '2i', 9, linear_dng._rationals(_MATRIX.ravel(), signed=True), False),
        (50728, '2I', 3, linear_dng._rationals(_NEUTRAL), False),
        (50778, 'H', 1, 21, False),
    ]
    if orientation is not None:
        tags.append((274, 'H', 1, orientation, False))
    tags.extend(extra)
    tifffile.imwrite(path, pixels_rgb, photometric=34892, planarconfig='contig',
                     metadata=None, extratags=tags)


def _bytes_tag(code, payload):
    return (code, 'B', len(payload), tuple(payload), False)


def test_parse_opcode_list_accepts_raw_buffers_and_reports_headers():
    payload = _opcode_bytes(
        (77, 1, b'abc', 0x01030000),
        (OPCODE_GAIN_MAP, 0, _gain_payload(map_points_v=1, map_points_h=1,
                                           spacing_v=0.0, spacing_h=0.0), 0x01030000))
    variants = (payload, bytearray(payload), memoryview(payload),
                np.frombuffer(payload, dtype=np.uint8), tuple(payload), list(payload))
    for raw in variants:
        opcodes = parse_opcode_list(raw, tag_code=OPCODE_LIST2_TAG)
        assert len(opcodes) == 2
        assert opcodes[0].opcode_id == 77 and opcodes[0].version == 0x01030000
        assert opcodes[0].flags == 1 and opcodes[0].optional
        assert opcodes[0].payload == b'abc' and not opcodes[1].optional


@pytest.mark.parametrize('raw', [
    b'', b'\x00\x01', struct.pack('>I', 1),
    struct.pack('>IIIII', 1, 9, 0, 0, 5),
    struct.pack('>IIIII', 1, 9, 0, 0, 0) + b'\x00',
    struct.pack('>I', 2) + struct.pack('>IIII', 9, 0, 0, 0),
    struct.pack('>I', 0xffffffff),
])
def test_parse_opcode_list_rejects_malformed_or_truncated_framing(raw):
    with pytest.raises(ValueError, match='opcode list'):
        parse_opcode_list(raw, tag_code=OPCODE_LIST2_TAG)


def test_parse_gain_map_fields_and_validation():
    gains = np.array([[[1.25]], [[2.5]]], np.float32).reshape(2, 1, 1)
    gm = parse_gain_map(_gain_payload(
        top=1, left=3, bottom=9, right=15, plane=0, planes=3, row_pitch=2, col_pitch=2,
        map_points_v=2, map_points_h=1, spacing_v=0.5, spacing_h=0.0,
        origin_v=0.1, origin_h=0.0, map_planes=1, gains=gains))
    assert (gm.top, gm.left, gm.bottom, gm.right) == (1, 3, 9, 15)
    assert (gm.plane, gm.planes, gm.row_pitch, gm.col_pitch) == (0, 3, 2, 2)
    assert gm.gains.shape == (2, 1, 1)
    np.testing.assert_array_equal(gm.gains[..., 0], [[1.25], [2.5]])

    bad_payloads = [
        b'too short',
        _gain_payload(top=2, bottom=2),
        _gain_payload(right=0, left=0, bottom=8),
        _gain_payload(map_points_v=2, spacing_v=0.0),
        _gain_payload(map_points_h=2, spacing_h=0.0),
        _gain_payload(map_planes=2, planes=1),
        _gain_payload(gains=np.array([[[np.nan], [1.0]], [[1.0], [1.0]]], np.float32)),
        _gain_payload(gains=np.array([[[-1.0], [1.0]], [[1.0], [1.0]]], np.float32)),
        _gain_payload() + b'\x00',
    ]
    for payload in bad_payloads:
        with pytest.raises((ValueError, struct.error)):
            parse_gain_map(payload)


@pytest.mark.parametrize('tag_code', [OPCODE_LIST1_TAG, OPCODE_LIST2_TAG, OPCODE_LIST3_TAG])
def test_required_unsupported_opcode_is_rejected_before_libraw(tmp_path, monkeypatch, tag_code):
    payload = _opcode_bytes((99, 0, b'', 0x01030000))
    path = tmp_path / f'required-{tag_code}.dng'
    _write_linear_raw_dng(path, np.zeros((8, 8, 3), np.uint16), [_bytes_tag(tag_code, payload)])

    def forbidden(*_args, **_kwargs):
        pytest.fail('LibRaw must not decode an unsupported required opcode')

    monkeypatch.setattr(linear_dng.rawpy, 'imread', forbidden)
    with pytest.raises(ValueError, match='opcode list'):
        linear_dng.load_linear_raw(path)


def test_truncated_opcode_list_is_rejected_before_libraw(tmp_path, monkeypatch):
    path = tmp_path / 'truncated.dng'
    _write_linear_raw_dng(path, np.zeros((8, 8, 3), np.uint16),
                          [_bytes_tag(OPCODE_LIST2_TAG, b'\x00\x00\x00\x01\x00')])

    def forbidden(*_args, **_kwargs):
        pytest.fail('LibRaw must not decode a malformed opcode list')

    monkeypatch.setattr(linear_dng.rawpy, 'imread', forbidden)
    with pytest.raises(ValueError, match='opcode list'):
        linear_dng.load_linear_raw(path)


def test_empty_and_optional_opcodes_are_accepted(tmp_path):
    pixels = (np.arange(8 * 8 * 3, dtype=np.uint16).reshape(8, 8, 3) * 10).astype(np.uint16)
    empty = _opcode_bytes()
    optional_unknown = _opcode_bytes((99, 1, b'payload', 0x01030000))
    optional_ops = _opcode_bytes(
        (1, 1, b'\x00' * 68, 0x01030000),
        (OPCODE_GAIN_MAP, 1, b'truncated gain map', 0x01030000),
        (77, 1, b'', 0x01030000))
    path = tmp_path / 'optional.dng'
    _write_linear_raw_dng(path, pixels, [
        _bytes_tag(OPCODE_LIST1_TAG, optional_unknown),
        _bytes_tag(OPCODE_LIST2_TAG, optional_ops),
        _bytes_tag(OPCODE_LIST3_TAG, empty),
    ])
    image, _metadata = linear_dng.load_linear_raw(path)
    np.testing.assert_array_equal(image, pixels[:, :, ::-1])


def test_linear_raw_gainmap_is_applied_with_bilinear_interpolation_and_clipping(tmp_path):
    pixels = np.full((8, 8, 3), 1000, np.uint16)
    pixels[0, 0] = (40000, 1000, 1000)
    required = _gain_payload(
        top=0, left=0, bottom=8, right=8, plane=0, planes=1,
        row_pitch=1, col_pitch=1, map_points_v=2, map_points_h=2,
        spacing_v=1.0, spacing_h=1.0, origin_v=0.0, origin_h=0.0, map_planes=1,
        gains=np.array([[[[2.0]], [[3.0]]], [[[4.0]], [[5.5]]]], np.float32).reshape(2, 2, 1))
    optional = _gain_payload(
        top=0, left=0, bottom=8, right=8, plane=1, planes=1,
        row_pitch=1, col_pitch=1, map_points_v=1, map_points_h=1,
        spacing_v=0.0, spacing_h=0.0, map_planes=1, gains=np.full((1, 1, 1), 1.5, np.float32))
    payload = _opcode_bytes(
        (OPCODE_GAIN_MAP, 0, required, 0x01030000),
        (OPCODE_GAIN_MAP, 1, optional, 0x01030000))
    path = tmp_path / 'gainmap-linear.dng'
    _write_linear_raw_dng(path, pixels, [_bytes_tag(OPCODE_LIST2_TAG, payload)])
    image, _metadata = linear_dng.load_linear_raw(path)
    assert image.dtype == np.uint16 and image.shape == (8, 8, 3)
    # BGR output; R is channel 2, G channel 1, B channel 0.
    assert image[0, 0].tolist() == [1000, 1500, 65535]
    assert image[4, 4].tolist() == [1000, 1500, 3625]
    assert image[2, 2].tolist() == [1000, 1500, 2781]


@pytest.mark.parametrize('cfa_pattern, gains_by_site, expected_bgr', [
    (np.array([[0, 1], [1, 2]], np.uint8),
     {(0, 0): 2.0, (0, 1): 4.0, (1, 0): 6.0, (1, 1): 3.0},
     [6000, 15000, 8000]),
    (np.array([[2, 1], [1, 0]], np.uint8),
     {(0, 0): 3.0, (0, 1): 4.0, (1, 0): 6.0, (1, 1): 2.0},
     [6000, 15000, 8000]),
])
def test_cfa_gainmaps_map_bayer_sites_and_average_green_subgrids(
        cfa_pattern, gains_by_site, expected_bgr):
    h, w = 8, 8
    image = np.empty((h, w, 3), np.uint16)
    image[..., 0], image[..., 1], image[..., 2] = 2000, 3000, 4000
    maps = []
    for (top, left), gain in gains_by_site.items():
        maps.append(parse_gain_map(_gain_payload(
            top=top, left=left, bottom=h, right=w, plane=0, planes=1,
            row_pitch=2, col_pitch=2, map_points_v=1, map_points_h=1,
            spacing_v=0.0, spacing_h=0.0, map_planes=1,
            gains=np.full((1, 1, 1), gain, np.float32))))
    result = apply_gain_maps_bgr_u16(
        image, tuple(maps), active_area=(0, 0, h, w), cfa_pattern=cfa_pattern, orientation=1)
    assert result is image
    assert result[4, 4].tolist() == expected_bgr
    # Row 0 only intersects the (0, 1) green sub-grid, so green keeps that gain alone.
    assert result[0, 4, 1] == round(3000 * 4.0)


@pytest.mark.parametrize('orientation', [1, 3, 6, 8])
def test_gainmap_orientation_matches_sensor_space_application_then_rotation(orientation):
    from core.image_loader import _apply_orientation_value

    h, w = 37, 53
    rng = np.random.default_rng(11)
    sensor = rng.integers(1000, 30000, size=(h, w, 3), dtype=np.uint16)
    gains = (np.arange(3 * 4, dtype=np.float32).reshape(3, 4, 1) / 8.0) + 1.0
    gm = parse_gain_map(_gain_payload(
        top=0, left=0, bottom=h, right=w, plane=0, planes=3,
        row_pitch=1, col_pitch=1, map_points_v=3, map_points_h=4,
        spacing_v=0.5, spacing_h=1.0 / 3.0, origin_v=0.0, origin_h=0.0,
        map_planes=1, gains=gains))

    sensor_gained = apply_gain_maps_bgr_u16(
        sensor.copy(), (gm,), active_area=(0, 0, h, w), orientation=1)
    expected = _apply_orientation_value(sensor_gained, orientation)
    oriented = _apply_orientation_value(sensor.copy(), orientation)
    actual = apply_gain_maps_bgr_u16(
        oriented, (gm,), active_area=(0, 0, h, w), orientation=orientation)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('dtype,type_number', [('I', 4), ('H', 3)])
def test_default_black_render_accepts_long_and_short_and_roundtrips(
        tmp_path, dtype, type_number):
    pixels = np.full((8, 8, 3), 12000, np.uint16)
    source = tmp_path / f'black-render-{dtype}.dng'
    _write_linear_raw_dng(source, pixels, [(51110, dtype, 1, 1, False)])
    metadata = linear_dng._linear_dng_calibration(source)
    retained = {code: (tag_dtype, count, value)
                for code, tag_dtype, count, value in metadata.profile_tags}
    assert retained[51110][0] == dtype and retained[51110][1] == 1
    output = tmp_path / f'black-render-{dtype}-out.dng'
    linear_dng.write_linear_dng(output, pixels, metadata)
    with tifffile.TiffFile(output) as tif:
        tag = tif.pages[0].tags[51110]
        assert int(tag.dtype) == type_number and int(tag.value) == 1
    _reloaded, profile = linear_dng.load_linear_raw(output)
    assert (51110, dtype) in {(code, tag_dtype) for code, tag_dtype, _, _ in profile.profile_tags}


def test_gainmap_optional_warp_and_long_black_render_end_to_end_roundtrip(tmp_path):
    pixels = np.full((8, 8, 3), 1000, np.uint16)
    gain = _gain_payload(
        top=0, left=0, bottom=8, right=8, plane=0, planes=3,
        row_pitch=1, col_pitch=1, map_points_v=1, map_points_h=1,
        spacing_v=0.0, spacing_h=0.0, map_planes=1,
        gains=np.full((1, 1, 1), 2.0, np.float32))
    opcode2 = _opcode_bytes((OPCODE_GAIN_MAP, 0, gain, 0x01030000))
    opcode3 = _opcode_bytes((1, 1, b'\x00' * 68, 0x01030000))
    source = tmp_path / 'source-opcodes.dng'
    _write_linear_raw_dng(source, pixels, [
        _bytes_tag(OPCODE_LIST2_TAG, opcode2),
        _bytes_tag(OPCODE_LIST3_TAG, opcode3),
        (51110, 'I', 1, 1, False),
    ])
    image, metadata = linear_dng.load_linear_raw(source)
    assert image.shape == (8, 8, 3)
    assert np.all(image[..., 0] == 2000) and np.all(image[..., 2] == 2000)
    assert not any(code in _OPCODE_TAGS for code, _, _, _ in metadata.profile_tags)

    output = tmp_path / 'exported.dng'
    linear_dng.write_linear_dng(output, image, metadata)
    with tifffile.TiffFile(output) as tif:
        tags = tif.pages[0].tags
        assert not any(code in tags for code in (OPCODE_LIST1_TAG, OPCODE_LIST2_TAG, OPCODE_LIST3_TAG))
        assert int(tags[51110].dtype) == 4 and int(tags[51110].value) == 1
    reloaded, reloaded_metadata = linear_dng.load_linear_raw(output)
    np.testing.assert_array_equal(reloaded, image)
    np.testing.assert_allclose(reloaded_metadata.color_matrix, metadata.color_matrix, atol=1e-5)
    np.testing.assert_allclose(reloaded_metadata.as_shot_neutral, metadata.as_shot_neutral, rtol=1e-4)


def test_empty_opcode_lists_extract_no_gain_maps(tmp_path):
    path = tmp_path / 'empty-opcodes.dng'
    _write_linear_raw_dng(path, np.zeros((8, 8, 3), np.uint16), [
        _bytes_tag(OPCODE_LIST1_TAG, _opcode_bytes()),
        _bytes_tag(OPCODE_LIST2_TAG, _opcode_bytes()),
        _bytes_tag(OPCODE_LIST3_TAG, _opcode_bytes()),
    ])
    with tifffile.TiffFile(path) as tif:
        assert validate_and_extract_opcodes(tif.pages) == ()
