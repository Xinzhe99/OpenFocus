"""RAW preview compatibility for auxiliary SubIFDs and LibRaw-unsupported LinearRaw DNGs."""
from __future__ import annotations

import os
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import tifffile

from core import image_loader, raw_develop as rd, source_frames as sources
from utils import linear_dng


_MATRIX = np.array(((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)))
_NEUTRAL = (0.5, 1.0, 2.0 / 3.0)


def _write_aux_dng(path, *, rgb=True, mask=True, gainmap=True, sensor=(8000, 6000)):
    """Write a CFA DNG with optional RGB preview and auxiliary mask/gainmap SubIFDs."""
    rgb_pixels = np.arange(24 * 32 * 3, dtype=np.uint16).reshape(24, 32, 3) * 23
    mask_pixels = np.full((600, 800), 77, dtype=np.uint8)
    gainmap_pixels = np.full((400, 500), 33, dtype=np.uint8)
    previews = int(rgb) + int(mask) + int(gainmap)
    with tifffile.TiffWriter(path) as writer:
        writer.write(
            np.zeros((8, 8), np.uint16), photometric=32803, subifds=previews,
            extratags=[(50706, 'B', 4, (1, 4, 0, 0), False)],
        )
        if rgb:
            writer.write(rgb_pixels, photometric='rgb', subfiletype=1, rowsperstrip=4)
        if mask:
            writer.write(mask_pixels, photometric='minisblack', subfiletype=0x10001, rowsperstrip=8)
        if gainmap:
            writer.write(gainmap_pixels, photometric='minisblack', subfiletype=0x10002, rowsperstrip=8)
    with tifffile.TiffFile(path, mode='r+b') as tif:
        tif.pages[0].tags['ImageWidth'].overwrite(int(sensor[0]))
        tif.pages[0].tags['ImageLength'].overwrite(int(sensor[1]))
    return rgb_pixels if rgb else None


def _write_linear_raw_dng(
    path, *, shape=(240, 320), orientation=1, crop=None, crop_origin=(0, 0), crop_size=None,
    preview=None, aux_linear=None, neutral_zero_den=False, malformed_extra_tags=False,
):
    """Write a 16-bit LinearRaw DNG with optional crop tags and auxiliary/preview SubIFDs."""
    raw = np.arange(shape[0] * shape[1] * 3, dtype=np.uint16).reshape(shape[0], shape[1], 3)
    tags = [
        (271, 's', 5, 'TestC', False),
        (272, 's', 7, 'TestCam', False),
        (274, 'H', 1, orientation, False),
        (50706, 'B', 4, (1, 4, 0, 0), False),
        (50708, 's', 7, 'TestCam', False),
        (50714, 'H', 3, (0, 0, 0), False),
        (50717, 'H', 3, (65535, 65535, 65535), False),
        (50721, '2i', 9, linear_dng._rationals(_MATRIX.ravel(), signed=True), False),
        (50728, '2I', 3, linear_dng._rationals(_NEUTRAL), False),
        (50778, 'H', 1, 21, False),
    ]
    if crop is not None:
        top, left, bottom, right = crop
        ox, oy = crop_origin
        cw, ch = (right - left, bottom - top) if crop_size is None else crop_size
        tags.extend([
            (50829, 'I', 4, (top, left, bottom, right), False),
            (50719, 'I', 2, (ox, oy), False),
            (50720, 'I', 2, (cw, ch), False),
        ])
    if neutral_zero_den:
        tags = [tag for tag in tags if tag[0] != 50728]
        tags.append((50728, '2I', 3, (1, 0, 1, 1, 1, 1), False))
    if malformed_extra_tags:
        tags.extend([
            (50730, 5, 2, (1, 1, 0, 1), False),
            (50964, 10, 2, (1, 0, 1, 1), False),
        ])
    subifds = int(preview is not None) + int(aux_linear is not None)
    with tifffile.TiffWriter(path) as writer:
        writer.write(raw, photometric=34892, subifds=subifds, extratags=tags)
        if preview is not None:
            writer.write(preview, photometric='rgb', subfiletype=1, rowsperstrip=4)
        if aux_linear is not None:
            writer.write(aux_linear, photometric=34892, subfiletype=0x10002, rowsperstrip=4)
    return raw


def _unsupported_rawpy(monkeypatch):
    rawpy = pytest.importorskip('rawpy')

    class UnsupportedRawPy:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def open_file(self, _path):
            raise rawpy.LibRawFileUnsupportedError('unsupported fixture')

    monkeypatch.setattr(rawpy, 'RawPy', UnsupportedRawPy)
    return rawpy


def test_auxiliary_subifds_are_ignored_by_bitmap_preview_and_fallback(tmp_path):
    path = tmp_path / 'auxiliary.dng'
    rgb = _write_aux_dng(path)
    preview = sources._raw_bitmap_preview(str(path), 1)
    assert preview is not None
    assert preview.shape == (24, 32, 3) and preview.dtype == np.uint16
    np.testing.assert_array_equal(preview, np.ascontiguousarray(rgb[:, :, ::-1]))

    fallback_preview, sensor_shape, width, height, orientation = sources._raw_embedded_fallback(
        str(path), None, False, None)
    assert fallback_preview is not None and sensor_shape == () and orientation == 1
    assert (width, height) == (32, 24)
    assert fallback_preview.shape == (24, 32, 3)
    np.testing.assert_array_equal(fallback_preview, np.ascontiguousarray(rgb[:, :, ::-1]))

    _, _, header_width, header_height, header_orientation = sources._raw_embedded_fallback(
        str(path), None, True, None)
    assert (header_width, header_height, header_orientation) == (8000, 6000, 1)


def test_mask_only_dng_has_no_bitmap_preview(tmp_path):
    path = tmp_path / 'mask_only.dng'
    _write_aux_dng(path, rgb=False, mask=True, gainmap=False)
    assert sources._raw_bitmap_preview(str(path), 1) is None


def test_monochrome_preview_is_still_supported(tmp_path):
    path = tmp_path / 'monochrome.dng'
    gray = np.arange(12 * 16, dtype=np.uint8).reshape(12, 16)
    with tifffile.TiffWriter(path) as writer:
        writer.write(
            np.zeros((8, 8), np.uint16), photometric=32803, subifds=1,
            extratags=[(50706, 'B', 4, (1, 4, 0, 0), False)],
        )
        writer.write(gray, photometric='minisblack', subfiletype=1, rowsperstrip=8)
    preview = sources._raw_bitmap_preview(str(path), 1)
    assert preview is not None and preview.shape == (12, 16, 3) and preview.dtype == np.uint8
    np.testing.assert_array_equal(preview, cv2.cvtColor(np.ascontiguousarray(gray), cv2.COLOR_GRAY2BGR))


@pytest.mark.parametrize('linear', [False, True])
def test_scan_raw_source_falls_back_for_unsupported_linearraw_dng(tmp_path, monkeypatch, linear):
    _unsupported_rawpy(monkeypatch)
    path = tmp_path / 'rotated_linear.dng'
    _write_linear_raw_dng(
        path, orientation=6, crop=(20, 30, 220, 300), crop_origin=(10, 10), crop_size=(200, 150),
        preview=np.full((24, 32, 3), (1200, 2000, 3000), np.uint16),
    )
    frame = sources.scan_source(str(path), linear=linear)[0]
    assert frame.shape == (200, 150, 3)
    assert frame.orientation == 6
    assert frame.linear_metadata is not None
    assert frame.raw_sensor_shape == (150, 200)
    assert frame.preview_is_available
    assert frame.preview_is_display


@pytest.mark.parametrize('linear', [False, True])
def test_corrupt_dng_still_raises_when_libraw_fails(tmp_path, monkeypatch, linear):
    _unsupported_rawpy(monkeypatch)
    path = tmp_path / 'corrupt.dng'
    path.write_bytes(b'II*\x00\xff\xff')
    with pytest.raises(Exception):
        sources.scan_source(str(path), linear=linear)


def test_raw_develop_zero_denominator_rationals_and_tag_tolerance():
    rational = SimpleNamespace(value=(1, 0), dtype=SimpleNamespace(name='RATIONAL'), count=1)
    srational = SimpleNamespace(value=(-1, 0), dtype=SimpleNamespace(name='SRATIONAL'), count=1)
    assert rd._read_dng_tag_floats(rational) is None
    assert rd._read_dng_tag_floats(srational, signed=True) is None
    assert rd._read_dng_rationals((1, 0), 1) is None
    assert np.array_equal(
        rd._read_dng_tag_floats(SimpleNamespace(value=7, dtype=SimpleNamespace(name='SHORT'), count=1)),
        [7.0],
    )
    assert np.array_equal(
        rd._read_dng_tag_floats(SimpleNamespace(value=(7,), dtype=SimpleNamespace(name='LONG'), count=1)),
        [7.0],
    )
    assert rd._read_dng_tag_floats(
        SimpleNamespace(value='ascii-text', dtype=SimpleNamespace(name='ASCII'), count=10)
    ) is None
    assert np.array_equal(
        rd._read_dng_tag_floats(SimpleNamespace(value=b'\x01\x02', dtype=SimpleNamespace(name='BYTE'), count=2)),
        [1.0, 2.0],
    )


def test_raw_develop_preview_skips_auxiliary_subifds_and_malformed_optional_tags(tmp_path):
    path = tmp_path / 'aux_linear.dng'
    _write_linear_raw_dng(
        path, shape=(96, 128),
        aux_linear=np.full((80, 60, 3), (10, 20, 30), np.uint16),
    )
    entry = rd._try_extract_linear_dng_preview_entry(str(path), max_edge=64)
    assert entry is not None
    assert entry.linear_rgb.shape == (48, 64, 3)

    malformed_path = tmp_path / 'malformed_optional.dng'
    _write_linear_raw_dng(
        malformed_path, shape=(96, 128), malformed_extra_tags=True,
    )
    malformed = rd._try_extract_linear_dng_preview_entry(str(malformed_path), max_edge=64)
    assert malformed is not None
    assert malformed.linear_rgb.shape == (48, 64, 3)


def test_raw_develop_preview_falls_back_on_zero_denominator_as_shot_neutral(tmp_path):
    path = tmp_path / 'bad_neutral.dng'
    _write_linear_raw_dng(path, shape=(64, 96), neutral_zero_den=True)
    assert rd._try_extract_linear_dng_preview_entry(str(path), max_edge=64) is None
