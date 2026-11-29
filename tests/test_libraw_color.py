"""Linear RAW scans reuse a camera's calibration instead of unpacking each sensor."""

from types import SimpleNamespace

import numpy as np
import pytest

from core import image_loader
from core import source_frames as sources
from utils import libraw_color

rawpy = pytest.importorskip('rawpy')

MATRIX = np.array([[0.9, -0.3, -0.1], [-0.4, 1.2, 0.2], [-0.1, 0.2, 0.6], [0, 0, 0]], np.float32)
WB = [2.25, 1.0, 1.5, 0.0]


@pytest.fixture(autouse=True)
def _fresh_cache():
    libraw_color._reset_for_tests()
    yield
    libraw_color._reset_for_tests()


def _raw_class(unpacks, wb=WB):
    class HeaderRaw:
        sizes = SimpleNamespace(width=80, height=60, raw_width=80, raw_height=60, pixel_aspect=1.0, flip=0)

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def open_file(self, _path):
            pass

        @property
        def rgb_xyz_matrix(self):
            unpacks.append('matrix')
            return MATRIX.copy()

        @property
        def camera_whitebalance(self):
            unpacks.append('wb')
            return list(wb)

        def extract_thumb(self):
            raise AssertionError('header scan decoded a thumbnail')

    return HeaderRaw


def _scan_stack(tmp_path, monkeypatch, calibration_for, count=3, wb=WB):
    unpacks = []
    monkeypatch.setattr(rawpy, 'RawPy', _raw_class(unpacks, wb))
    monkeypatch.setattr(image_loader, 'is_raw_source', lambda _path: True)
    monkeypatch.setattr('utils.linear_dng._camera_identity', lambda *_a: ('OM Digital Solutions', 'OM-1'))
    monkeypatch.setattr(libraw_color, 'read_color_calibration', calibration_for)
    frames = []
    for index in range(count):
        path = tmp_path / f'frame{index}.orf'
        path.write_bytes(b'header fixture')
        frames.append(sources.scan_source(str(path), linear=True, header_only=True)[0])
    return frames, unpacks


def _calibration(camera_wb=WB):
    return libraw_color._ColorCalibration(np.asarray(camera_wb, np.float32), ('key',))


def test_second_frame_reuses_the_learned_matrix_without_unpacking(tmp_path, monkeypatch):
    frames, unpacks = _scan_stack(tmp_path, monkeypatch, lambda *_a: _calibration())
    assert unpacks == ['matrix', 'wb']  # only the first frame reads through rawpy
    first = frames[0].linear_metadata
    assert all(frame.linear_metadata == first for frame in frames)
    np.testing.assert_array_equal(np.asarray(first.color_matrix), MATRIX[:3].astype(np.float64))
    assert first.as_shot_neutral == tuple(np.float64(WB[1]) / np.asarray(WB[:3], np.float64))


def test_frames_without_pre_unpack_values_keep_the_rawpy_path(tmp_path, monkeypatch):
    frames, unpacks = _scan_stack(tmp_path, monkeypatch, lambda *_a: None)
    assert unpacks == ['matrix', 'wb'] * 3
    assert len({frame.linear_metadata for frame in frames}) == 1


def test_disagreeing_white_balance_is_never_learned(tmp_path, monkeypatch):
    # LibRaw's pre-unpack value differs from rawpy's unpacked one: keep rawpy.
    frames, unpacks = _scan_stack(tmp_path, monkeypatch, lambda *_a: _calibration([2.0, 1.0, 1.5, 0.0]))
    assert unpacks == ['matrix', 'wb'] * 3


def test_learned_matrix_is_keyed_by_calibration():
    first, other = _calibration(), libraw_color._ColorCalibration(np.asarray(WB, np.float32), ('other',))
    libraw_color.learn_matrix(first, MATRIX, WB)
    np.testing.assert_array_equal(libraw_color.learned_matrix(first), MATRIX)
    assert libraw_color.learned_matrix(other) is None
    assert libraw_color.learned_matrix(None) is None


def test_bundled_libraw_loads_and_rejects_a_non_raw_file(tmp_path):
    lib = libraw_color._get_library()
    if lib is None:
        # rawpy wheels bundle LibRaw (libraw_r.so*, libraw_r.dylib, raw_r.dll).
        # A rawpy built against a system LibRaw has none to find.
        assert not list(libraw_color._library_candidates()), 'bundled LibRaw found but not loadable'
        pytest.skip("this rawpy has no bundled LibRaw library")
    for name in ('libraw_init', 'libraw_open_file', 'libraw_close', 'libraw_get_cam_mul',
                 'libraw_get_pre_mul', 'libraw_get_rgb_cam'):
        assert hasattr(lib, name)
    path = tmp_path / 'not_raw.orf'
    path.write_bytes(b'not a raw file' * 64)
    assert libraw_color.read_color_calibration(path, ('Make', 'Model')) is None
    assert libraw_color.read_color_calibration(tmp_path / 'missing.orf', ('Make', 'Model')) is None


def test_missing_library_keeps_the_rawpy_path(monkeypatch, tmp_path):
    monkeypatch.setattr(libraw_color, '_load_library', lambda: None)
    path = tmp_path / 'frame.orf'
    path.write_bytes(b'header fixture')
    assert libraw_color.read_color_calibration(path, ('Make', 'Model')) is None
