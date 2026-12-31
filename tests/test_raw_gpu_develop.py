"""RAW photos developed on the GPU look like LibRaw's, and only where that was checked."""
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest

from core import raw_gpu_develop as gpu
from core.frame_resolution_cache import current, render_scope
from core.raw_develop import (
    RawDevelopSettings, balanced_linear_kwargs, build_linear_rawpy_postprocess_kwargs, build_rawpy_postprocess_kwargs,
    linear_demosaic_balance, undo_linear_balance,
)
from tests.test_raw_develop import LAYOUTS, _mosaic_scene, _write_native_dng

rawpy = pytest.importorskip('rawpy')
tifffile = pytest.importorskip('tifffile')


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.delenv('OPENFOCUS_GPU_RAW', raising=False)
    gpu.reset()
    yield
    gpu.reset()


@pytest.fixture
def engine(monkeypatch):
    if (found := gpu._device_engine()) is None:
        pytest.skip(f'no OpenCL GPU for RAW photos: {gpu._failed}')
    from core import _raw_develop_gpu
    monkeypatch.setattr(_raw_develop_gpu, '_BAND_ROWS', 32)      # so that small photos have band borders too
    return found


def _smooth_scene(height, width, black=64):
    """Edges and slopes with some noise, as in a photo."""
    y, x = np.indices((height, width))
    scene = 5000 + 3000 * np.sin(x / 7) * np.cos(y / 9) + 4000 * ((x + 2 * y) % 60 < 25)
    return np.clip(scene + np.random.default_rng(3).normal(0, 40, scene.shape) + black, 1, 16383).astype(np.uint16)


def _photo(folder, name='a.dng', **options):
    return _write_native_dng(tifffile, folder / name, _smooth_scene(110, 142), **options)


def _assert_alike(found, expected):
    assert found.shape == expected.shape and found.dtype == np.uint16
    apart = np.abs(found.astype(np.int32) - expected).max(axis=2)
    assert np.count_nonzero(apart > 2) <= 0.002 * apart.size


def _linear_kwargs():
    return build_linear_rawpy_postprocess_kwargs(None, rawpy_module=rawpy)


@pytest.mark.parametrize('layout', sorted(LAYOUTS))
@pytest.mark.parametrize('orientation', (1, 3, 6, 8))
def test_linear_develop_matches_libraw(tmp_path, engine, layout, orientation):
    path, plain = _photo(tmp_path, layout=layout, orientation=orientation, black=(70, 64, 66, 80)), _linear_kwargs()
    for balance in (None, linear_demosaic_balance((0.6, 1.0, 0.7), plain, rawpy_module=rawpy)):
        with rawpy.imread(str(path)) as raw:
            white = float(raw.white_level) - min(raw.black_level_per_channel)
            found = engine.develop(*gpu._linear_recipe(raw, path, plain, balance, white, rawpy))
            if balance is None:
                from utils.linear_dng import _build_linear_lut
                expected = _build_linear_lut(0.0, white)[raw.postprocess(**plain)][..., ::-1]
            else:
                developed = raw.postprocess(**balanced_linear_kwargs(plain, balance, rawpy_module=rawpy))
                expected = undo_linear_balance(developed, balance, bgr=True)
        _assert_alike(found, expected)


@pytest.mark.parametrize('brightest', (16383, 14000, 6000))      # LibRaw moves its white for the second one
def test_display_develop_matches_libraw(tmp_path, engine, brightest):
    mosaic = np.minimum(_smooth_scene(110, 142), brightest)
    mosaic[50:52, 60:62] = brightest
    path = _write_native_dng(tifffile, tmp_path / 'a.dng', mosaic)
    kwargs = build_rawpy_postprocess_kwargs(RawDevelopSettings(), rawpy_module=rawpy)
    with rawpy.imread(str(path)) as raw:
        found = engine.develop(*gpu._display_recipe(raw, path, kwargs, rawpy))
        expected = raw.postprocess(**kwargs)[..., ::-1]
    _assert_alike(found, expected)


def test_other_settings_and_photos_stay_with_libraw(tmp_path):
    path = _photo(tmp_path)
    with rawpy.imread(str(path)) as raw:
        for change in (dict(exposure_ev=0.5), dict(wb_mode='daylight'), dict(demosaic='dcb'), dict(output_color='adobe')):
            kwargs = build_rawpy_postprocess_kwargs(RawDevelopSettings(**change), rawpy_module=rawpy)
            assert gpu._display_recipe(raw, path, kwargs, rawpy) is None, change
        half = build_linear_rawpy_postprocess_kwargs(None, half_size=True, rawpy_module=rawpy)
        assert gpu._linear_recipe(raw, path, half, None, 65535, rawpy) is None
    mosaic = _smooth_scene(110, 142)
    mosaic[40:50, 40:50] = 0            # LibRaw may fill such samples in
    dark = _write_native_dng(tifffile, tmp_path / 'dark.dng', mosaic)
    with rawpy.imread(str(dark)) as raw:
        assert gpu._linear_recipe(raw, dark, _linear_kwargs(), None, 65535, rawpy) is None


class _Engine:
    """Stands for the device: a flat picture, off from LibRaw's by ``error``."""

    def __init__(self, error=0, fails=False):
        self.error, self.fails, self.developed = error, fails, 0

    def develop(self, mosaic, _recipe, cancel):
        cancel()
        self.developed += 1
        if self.fails:
            raise RuntimeError('device lost')
        return np.full((*mosaic.shape, 3), 1000 + self.error, np.uint16)

    def fits(self, _mosaic):
        return True

    def release(self):
        pass


def _develop(path, calls):
    def libraw():
        calls.append(1)
        return np.full((110, 142, 3), 1000, np.uint16)

    with rawpy.imread(str(path)) as raw:
        return gpu.develop_linear(raw, path, _linear_kwargs(), None, 65535, libraw, lambda: None, rawpy_module=rawpy)


@pytest.mark.parametrize('error, trusted', [(0, True), (500, False)])
def test_first_photo_of_a_camera_decides(tmp_path, monkeypatch, error, trusted):
    device, calls = _Engine(error), []
    monkeypatch.setattr(gpu, '_engine', device)
    with render_scope([]):
        assert _develop(_photo(tmp_path), calls) is None and not device.developed      # the fusion has not allowed it
        gpu.allow_for([])
        assert np.all(_develop(_photo(tmp_path), calls) == 1000) and len(calls) == 1
        second = _develop(_photo(tmp_path, 'b.dng'), calls)
        assert len(calls) == 1 and (second is not None) is trusted
        assert device.developed == (2 if trusted else 1)
        monkeypatch.setenv('OPENFOCUS_GPU_RAW', '0')
        assert _develop(_photo(tmp_path), calls) is None
    assert _develop(_photo(tmp_path), calls) is None        # outside a render


def test_device_trouble_leaves_the_rest_to_libraw(tmp_path, monkeypatch):
    device, calls = _Engine(fails=True), []
    monkeypatch.setattr(gpu, '_engine', device)
    with render_scope([]):
        gpu.allow_for([])
        assert _develop(_photo(tmp_path), calls) is None and _develop(_photo(tmp_path), calls) is None
    assert device.developed == 1 and not calls


def test_a_device_short_of_memory_is_left_to_the_fusion(engine, monkeypatch):
    from core import resource_policy
    from fusion_methods import _openfocus_gpu
    mosaic = np.empty((400, 600), np.uint16)
    for free, expected in ((1 << 20, False), (1 << 30, True)):
        engine.release()
        monkeypatch.setattr(resource_policy, 'ram_ceiling', lambda _snapshot, free=free: free)
        monkeypatch.setattr(_openfocus_gpu, '_free_vram', lambda _device, free=free: (free, free))
        assert engine.fits(mosaic) is expected
    engine.release()


def test_alignment_measured_on_pixels_keeps_libraw():
    from core.openfocus_alignment import AlignmentTransform, apply_alignment
    from core.source_frames import ProcessedFrame

    def frame(kind):
        transform = AlignmentTransform.__new__(AlignmentTransform)
        object.__setattr__(transform, 'source', SimpleNamespace(digest_kind=kind))
        return ProcessedFrame(np.zeros((4, 4, 3), np.uint16), partial(apply_alignment, transform=transform), (4, 4, 3), np.dtype(np.uint16))

    for kinds, allowed in ((('file', 'descriptor'), True), (('file', 'pixel'), False)):
        with render_scope([]):
            gpu.allow_for([frame(kind) for kind in kinds])
            assert current().develop_on_gpu is allowed


@pytest.mark.parametrize('linear', (True, False))
def test_loaders_keep_the_unpacked_photo_for_the_next_pass(tmp_path, engine, linear):
    from core.image_loader import _read_raw
    from core.raw_sessions import active_sessions, open_unpacked_raw
    from core.source_frames import _fingerprint
    from utils.linear_dng import load_linear_raw
    paths = [str(_photo(tmp_path, name)) for name in ('a.dng', 'b.dng')]
    load = (lambda path: load_linear_raw(path)[0]) if linear else _read_raw
    expected = [load(path) for path in paths]
    with render_scope([]):
        gpu.allow_for([])
        load(paths[0])          # the comparison, which uses its session up
        for path in paths:
            with open_unpacked_raw(path, RawDevelopSettings(), rawpy_module=rawpy, keep_stamp=_fingerprint(path)) as (raw, _, _, retain):
                raw.unpack()
                retain()
        for _ in range(2):
            for path, picture in zip(paths, expected):
                _assert_alike(load(path), picture)
        sessions = active_sessions()
        assert gpu._verdicts and all(gpu._verdicts.values())
        assert sessions.reused == 4 and sessions.retained == 6
