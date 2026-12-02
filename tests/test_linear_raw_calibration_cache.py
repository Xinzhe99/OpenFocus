"""Linear RAW scans reuse only calibration verified for the same file."""

import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from core import image_loader
from core import source_frames as sources

rawpy = pytest.importorskip('rawpy')

MATRIX = np.array([[0.9, -0.3, -0.1], [-0.4, 1.2, 0.2], [-0.1, 0.2, 0.6], [0, 0, 0]], np.float32)
WB = [2.25, 1.0, 1.5, 0.0]


@pytest.fixture
def calibration_reads(monkeypatch):
    reads = []

    class HeaderRaw:
        sizes = SimpleNamespace(width=80, height=60, raw_width=80, raw_height=60,
                                pixel_aspect=1.0, flip=0)

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def open_file(self, path):
            self.path = Path(path)
            self.generation = self.path.read_bytes()[0]

        @property
        def rgb_xyz_matrix(self):
            reads.append(self.path)
            matrix = MATRIX.copy()
            matrix[0, 0] += self.generation / 100
            return matrix

        @property
        def camera_whitebalance(self):
            return [WB[0] + self.generation / 100, *WB[1:]]

    monkeypatch.setattr(rawpy, 'RawPy', HeaderRaw)
    monkeypatch.setattr(image_loader, 'is_raw_source', lambda _path: True)
    monkeypatch.setattr('utils.linear_dng._camera_identity', lambda *_args: ('OM Digital Solutions', 'OM-1'))
    return reads


def _scan(path):
    return sources.scan_source(path, linear=True, header_only=True)[0]


def test_reopening_unchanged_frames_reuses_each_files_verified_calibration(
        tmp_path, calibration_reads):
    first, second = tmp_path / 'first.orf', tmp_path / 'second.orf'
    first.write_bytes(b'A-header')
    second.write_bytes(b'B-header')

    initial = [_scan(path).linear_metadata for path in (first, second)]
    assert initial[0].camera_model == initial[1].camera_model
    assert initial[0].color_matrix != initial[1].color_matrix
    assert initial[0].as_shot_neutral != initial[1].as_shot_neutral
    assert [_scan(path).linear_metadata for path in (first, second)] == initial
    assert calibration_reads == [first, second]


@pytest.mark.parametrize('replace_file', [False, True])
def test_calibration_is_refreshed_after_same_size_change_with_original_mtime(
        tmp_path, calibration_reads, replace_file):
    frame = tmp_path / 'frame.orf'
    frame.write_bytes(b'A-header')
    old = frame.stat()
    original = _scan(frame)
    # The cache detects this change through the file's change time. Windows
    # stamps it from a clock that can tick only every ~16 ms, so let it advance.
    time.sleep(0.05)

    target = tmp_path / 'replacement.orf' if replace_file else frame
    target.write_bytes(b'B-header')
    os.utime(target, ns=(old.st_atime_ns, old.st_mtime_ns))
    if replace_file:
        target.replace(frame)
    updated = _scan(frame)

    assert updated.fingerprint == original.fingerprint
    assert updated.linear_metadata != original.linear_metadata
    assert _scan(frame).linear_metadata == updated.linear_metadata
    assert calibration_reads == [frame, frame]


def test_raw_calibration_without_file_generation_uses_authoritative_reader(
        tmp_path, calibration_reads, monkeypatch):
    frame = tmp_path / 'uncached.orf'
    frame.write_bytes(b'A-header')
    monkeypatch.setattr(sources, '_raw_file_generation', lambda _path: None)
    assert _scan(frame).linear_metadata == _scan(frame).linear_metadata
    assert calibration_reads == [frame, frame]


def test_raw_calibration_cache_matches_pixel_resolution(tmp_path, calibration_reads, monkeypatch):
    from utils import linear_dng

    path = tmp_path / 'frame.orf'
    path.write_bytes(b'B-header')
    first = _scan(path)
    reopened = _scan(path)
    pixels = np.full(first.shape, 32000, np.uint16)

    def decode(path, **_kwargs):
        with rawpy.RawPy() as raw:
            raw.open_file(path)
            return pixels, linear_dng._camera_raw_calibration(path, raw)

    monkeypatch.setattr(linear_dng, 'load_linear_raw', decode)
    np.testing.assert_array_equal(sources.resolve_frame(reopened), pixels)
    assert calibration_reads == [path, path]
