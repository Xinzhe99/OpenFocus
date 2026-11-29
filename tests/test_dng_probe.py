"""DNG detection reads the TIFF signature before the TIFF parser."""

import logging

import numpy as np
import pytest
import tifffile

from utils import linear_dng


@pytest.mark.parametrize('header', [b'IIRO\x08\x00\x00\x00', b'MMOR\x00\x00\x00\x08',
                                    b'\x00\x00\x00\x18ftypcrx ', b'FUJIFILMCCD-RAW ', b''])
def test_non_tiff_raw_headers_never_reach_the_tiff_parser(tmp_path, monkeypatch, caplog, header):
    path = tmp_path / 'frame.raw'
    path.write_bytes(header + bytes(64))

    def refuse(*_args, **_kwargs):
        raise AssertionError('TIFF parser opened a non-TIFF RAW')

    monkeypatch.setattr(linear_dng.tifffile, 'TiffFile', refuse)
    with caplog.at_level(logging.WARNING):
        assert linear_dng.is_dng_file(path) is False
    assert not caplog.records


def test_dng_and_plain_tiff_are_told_apart(tmp_path):
    pixels = np.zeros((4, 4), np.uint16)
    plain = tmp_path / 'plain.tif'
    tifffile.imwrite(plain, pixels)
    dng = tmp_path / 'frame.dng'
    # DNGVersion (50706) is what tifffile's is_dng checks.
    tifffile.imwrite(dng, pixels, extratags=[(50706, 'B', 4, (1, 4, 0, 0), True)])
    big = tmp_path / 'big.dng'
    tifffile.imwrite(big, pixels, bigtiff=True, extratags=[(50706, 'B', 4, (1, 4, 0, 0), True)])
    assert linear_dng.is_dng_file(plain) is False
    assert linear_dng.is_dng_file(dng) is True
    assert linear_dng.is_dng_file(big) is True


def test_missing_and_truncated_files_are_not_dng(tmp_path):
    truncated = tmp_path / 'cut.dng'
    truncated.write_bytes(b'II*\x00\xff\xff')
    assert linear_dng.is_dng_file(tmp_path / 'missing.dng') is False
    assert linear_dng.is_dng_file(truncated) is False


def test_load_linear_raw_still_rejects_a_dng_without_a_tiff_header(tmp_path):
    path = tmp_path / 'fake.dng'
    path.write_bytes(b'IIRO' + bytes(64))
    with pytest.raises(ValueError, match='Invalid DNG'):
        linear_dng.load_linear_raw(path)
