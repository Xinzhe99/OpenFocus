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
        with gpu.developing_for([None]):
            assert np.all(_develop(_photo(tmp_path), calls) == 1000) and len(calls) == 1
            second = _develop(_photo(tmp_path, 'b.dng'), calls)
            assert len(calls) == 1 and (second is not None) is trusted
            assert device.developed == (2 if trusted else 1)
            monkeypatch.setenv('OPENFOCUS_GPU_RAW', '0')
            assert _develop(_photo(tmp_path), calls) is None
    assert _develop(_photo(tmp_path), calls) is None        # outside a render


def test_photos_whose_black_levels_differ_a_little_share_a_comparison():
    first = gpu._known_black(('camera',), np.array([254, 255, 255, 254]))
    for near in ([256, 255, 254, 253], [270, 255, 255, 254]):
        assert gpu._known_black(('camera',), np.array(near)) is first
    for other in ([271, 255, 255, 254], [0, 255, 255, 254]):       # far away, and a level of 0 has a meaning of its own
        assert gpu._known_black(('camera',), np.array(other)) is not first
    assert gpu._known_black(('other',), np.array([254, 255, 255, 254])) is not first


def test_device_trouble_leaves_the_rest_to_libraw(tmp_path, monkeypatch):
    device, calls = _Engine(fails=True), []
    monkeypatch.setattr(gpu, '_engine', device)
    with render_scope([]), gpu.developing_for([None]):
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


@pytest.mark.parametrize('warp', ('whole', 'region', 'translation', 'perspective'))
def test_alignment_measured_on_pixels_keeps_libraw(warp):
    from core import openfocus_alignment as alignment
    from core.registration import PerspectiveWarp
    from core.source_frames import ProcessedFrame, crop_frame

    def frame(kind):
        measured = SimpleNamespace(digest_kind=kind)
        if warp == 'perspective':
            processor = PerspectiveWarp(measured, (1, 0, 0, 0, 1, 0, 0, 0, 1), '<f8', (4, 4))
        else:
            cls = alignment.TranslationTransform if warp == 'translation' else alignment.AlignmentTransform
            transform = cls.__new__(cls)
            object.__setattr__(transform, 'source', measured)
            apply = {'whole': alignment.apply_alignment, 'translation': alignment.apply_translation,
                     'region': partial(alignment.apply_alignment_region, x=0, y=0, width=4, height=4)}[warp]
            processor = partial(apply, transform=transform)
        aligned = ProcessedFrame(np.zeros((4, 4, 3), np.uint16), processor, (4, 4, 3), np.dtype(np.uint16))
        return crop_frame(aligned, 0, 0, 2, 2)

    for kinds, allowed in ((('file', 'descriptor'), True), (('file', 'pixel'), False)):
        with render_scope([]):
            with gpu.developing_for([frame(kind) for kind in kinds]):
                assert gpu.enabled() is allowed
            assert not gpu.enabled()


@pytest.mark.parametrize('linear', (True, False))
def test_loaders_keep_the_unpacked_photo_for_the_next_pass(tmp_path, engine, linear):
    from core.image_loader import _read_raw
    from core.raw_sessions import active_sessions, open_unpacked_raw
    from core.source_frames import _fingerprint
    from utils.linear_dng import load_linear_raw
    paths = [str(_photo(tmp_path, name)) for name in ('a.dng', 'b.dng')]
    load = (lambda path: load_linear_raw(path)[0]) if linear else _read_raw
    expected = [load(path) for path in paths]
    with render_scope([]), gpu.developing_for([None]):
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


@pytest.fixture
def rounding(monkeypatch):
    """A device whose pictures are one 16-bit step off from LibRaw's; lists the photos it developed."""
    from core.source_frames import SOURCE_CACHE
    developed = []

    def develop(raw, path, post_kwargs, _retain, **_options):
        if not gpu.enabled():
            return None
        developed.append(path)
        picture = raw.postprocess(**post_kwargs)[..., ::-1]
        return np.where(picture < 65535, picture + 1, picture).astype(np.uint16)

    monkeypatch.setattr(gpu, 'develop_display', develop)
    SOURCE_CACHE.clear()
    yield developed
    SOURCE_CACHE.clear()


def _flipped(folder, count=3):
    """Turned photos, whose alignment compares exact pixels."""
    from core.source_frames import scan_source, transform_frame
    return [transform_frame(scan_source(str(_photo(folder, f'{index}.dng')))[0], 'flip', code=1) for index in range(count)]


def _fuse(frames, method='guided_filter'):
    from core.multi_focus_fusion import MultiFocusFusion
    fusion = MultiFocusFusion(method, use_gpu=True)
    fusion.use_gpu = True       # also where the tests have no device: the fusion then uses the CPU
    return fusion.fuse(frames)


def test_align_and_crop_measured_on_pixels_keeps_libraw(tmp_path, rounding):
    from core.source_frames import SOURCE_CACHE
    from core.stack_align_crop import align_and_crop_stack
    aligned = align_and_crop_stack(_flipped(tmp_path), defer_warps=True)
    assert {frame.processor.keywords['transform'].source.digest_kind for frame in aligned} == {'pixel'}
    SOURCE_CACHE.clear()
    with render_scope([]):
        assert _fuse(aligned).shape == aligned[0].shape
    assert not rounding


def test_a_fusion_allows_the_gpu_only_for_itself(tmp_path, rounding):
    from core.source_frames import SOURCE_CACHE, resolve_frame
    from core.stack_align_crop import align_and_crop_stack
    aligned = align_and_crop_stack(_flipped(tmp_path), defer_warps=True)
    SOURCE_CACHE.clear()
    with render_scope([]):
        _fuse([np.full((64, 64, 3), 900 * index, np.uint16) for index in range(3)])
        for frame in aligned:       # read for the next method of a comparison
            resolve_frame(frame)
        _fuse(aligned)
    assert not rounding


def test_later_alignments_do_not_measure_photos_from_the_gpu(tmp_path, rounding, monkeypatch):
    from core.frame_resolution_cache import ScopedCache
    from core.source_frames import SOURCE_CACHE, resolve_frame
    frames = _flipped(tmp_path)
    exact = [resolve_frame(frame).copy() for frame in frames]
    SOURCE_CACHE.clear()
    monkeypatch.setattr(ScopedCache, 'put', lambda *_args, **_options: None)       # no room in the render's own cache
    with render_scope([]), gpu.developing_for(frames):
        for _ in range(2):
            for frame, expected in zip(frames, exact):
                assert not np.array_equal(resolve_frame(frame), expected) and frame.cached_pixels() is not None
    assert len(rounding) == len(frames)         # the second time from the cache
    for frame, expected in zip(frames, exact):
        assert frame.cached_pixels() is None and np.array_equal(resolve_frame(frame), expected)
    with render_scope([]), gpu.developing_for(frames):
        assert np.array_equal(resolve_frame(frames[0]), exact[0])       # LibRaw's is as good


@pytest.fixture
def spare(monkeypatch):
    """Spare RAM as the store reads it; tests change ``spare.bytes``."""
    from core import resource_policy
    monkeypatch.setattr(gpu, '_LEFT_FREE', 0)
    found = SimpleNamespace(bytes=1 << 40)
    monkeypatch.setattr(resource_policy, 'ram_budget', lambda _snapshot: found.bytes)
    return found


def _picture(value=0):
    return np.full((10, 10, 3), value, np.uint16)       # 600 bytes


def test_the_next_pass_reads_the_photos_kept_by_the_first(tmp_path, rounding, spare, monkeypatch):
    from core.frame_resolution_cache import ScopedCache
    from core.source_frames import SOURCE_CACHE, resolve_frame, scan_source
    monkeypatch.setattr(ScopedCache, 'put', lambda *_args, **_options: None)       # no room in the caches
    monkeypatch.setattr(SOURCE_CACHE, 'put', lambda *_args, **_options: None)
    frames = [scan_source(str(_photo(tmp_path, f'{index}.dng')))[0] for index in range(3)]
    with render_scope([]):
        with gpu.developing_for(frames):
            first = [resolve_frame(frame) for frame in frames]
            assert len(rounding) == 3 and not any(picture.flags.writeable for picture in first)
            with gpu.developing_for(frames):            # a fusion within the fusion shares them
                assert all(resolve_frame(frame) is picture for frame, picture in zip(frames, first))
            assert len(rounding) == 3 and gpu.developed_photos().kept_bytes == sum(picture.nbytes for picture in first)
            kept = gpu.developed_photos()
        assert gpu.developed_photos() is None and current().developed_photos is None and kept.kept_bytes == 0
        exact = resolve_frame(frames[0])                # after the fusion, LibRaw's
        assert len(rounding) == 3 and not np.array_equal(exact, first[0])


def test_kept_photos_fill_only_a_part_of_the_spare_memory(spare):
    store = gpu.DevelopedPhotos()
    spare.bytes = 3 * 1300
    assert [store.offer(index, _picture(index)) for index in range(3)] == [True, True, False]
    assert store.kept_bytes == 1200 and store.get(1).max() == 1 and store.get(2) is None
    assert store.release_last() and store.get(1) is None and store.get(0) is not None
    spare.bytes = 1300 + 599                    # another program took the rest
    assert not store.offer(3, _picture())
    store.close()
    spare.bytes = 1 << 40
    assert store.kept_bytes == 0 and not store.release_last() and not store.offer(4, _picture())


def test_kept_photos_leave_memory_for_the_fusion(spare, monkeypatch):
    monkeypatch.setattr(gpu, '_LEFT_FREE', 5000)
    for room, kept in ((5599, False), (5600, True)):
        spare.bytes = room
        assert gpu.DevelopedPhotos().offer(0, _picture()) is kept
    monkeypatch.setattr('core.resource_policy.probe_memory', lambda: SimpleNamespace(ram_known=False))
    assert not gpu.DevelopedPhotos().offer(0, _picture())


def test_only_whole_pictures_in_memory_are_kept(tmp_path, spare):
    store, picture = gpu.DevelopedPhotos(), _picture()
    mapped = np.memmap(tmp_path / 'a.bin', np.uint16, 'w+', shape=(10, 10, 3))
    for other in (mapped, mapped[..., ::-1], picture[:5], np.frombuffer(bytearray(600), np.uint16)):
        assert not store.offer('other', other) and other.flags.writeable
    assert store.offer('reversed', picture[..., ::-1])


def test_kept_photos_are_given_back_before_an_admission_fails(spare):
    from core.raw_sessions import admit_releasing_kept
    from core.resource_policy import ResourceLimitError
    with render_scope([]), gpu.developing_for([None]):
        store = gpu.developed_photos()
        for index in range(3):
            assert store.offer(index, _picture())

        def admit(limit):
            if store.kept_bytes > limit:
                raise ResourceLimitError('short of memory')
            return store.kept_bytes

        assert admit_releasing_kept(lambda: admit(700)) == 600 and store.get(0) is not None
        with pytest.raises(ResourceLimitError):
            admit_releasing_kept(lambda: admit(-1))
        assert store.kept_bytes == 0


def test_decoding_a_photo_takes_back_the_memory_of_kept_ones(spare, monkeypatch):
    from core import resource_policy, source_frames
    with render_scope([]), gpu.developing_for([None]):
        store = gpu.developed_photos()
        for index in range(3):
            assert store.offer(index, _picture())

        def require(_bytes, snapshot=None, **_options):
            if store.kept_bytes > 600:
                raise resource_policy.ResourceLimitError('short of memory')

        monkeypatch.setattr(resource_policy, 'require_memory', require)
        with source_frames._admit_source_decode(1000):
            assert store.kept_bytes == 600 and store.get(0) is not None


def test_nothing_is_kept_without_the_gpu():
    with render_scope([]), gpu.developing_for([]):
        assert gpu.developed_photos() is None and current().developed_photos is None


def test_the_cache_of_a_render_keeps_photos_from_the_gpu_apart(tmp_path, rounding):
    from core.source_frames import SOURCE_CACHE, process_frame, resolve_frame
    frames = _flipped(tmp_path)
    turned = [process_frame(frame, np.flipud) for frame in frames]
    exact = [resolve_frame(frame).copy() for frame in (*frames, *turned)]
    SOURCE_CACHE.clear()
    with render_scope([*frames, *turned]):
        for _ in range(2):
            with gpu.developing_for(frames):
                for frame, expected in zip((*frames, *turned), exact):
                    assert not np.array_equal(resolve_frame(frame), expected)
        assert len(rounding) == len(frames)         # the second fusion reads what the first one stored
        for frame, expected in zip((*frames, *turned), exact):
            assert np.array_equal(resolve_frame(frame), expected)


@pytest.mark.parametrize('broken', ('fits', 'release', 'develop'))
def test_a_device_error_loses_neither_the_photo_nor_the_render(tmp_path, monkeypatch, broken):
    import gc
    import weakref
    device, calls = _Engine(), []
    monkeypatch.setattr(gpu, '_engine', device)

    def fail(*_args):
        big = np.zeros(1000)
        held.append(weakref.ref(big))
        raise RuntimeError('device lost')

    held = []
    monkeypatch.setattr(device, broken, fail)
    with render_scope([]), gpu.developing_for([None]):
        picture = _develop(_photo(tmp_path), calls)
        assert picture is None if broken != 'release' else np.all(picture == 1000)
    assert gpu._failed is not None
    gc.collect()
    assert held and held[0]() is None       # the kept reason does not hold what the render used


def test_the_cache_of_a_render_keeps_photos_from_the_gpu_apart(tmp_path, rounding):
    from core.source_frames import SOURCE_CACHE, process_frame, resolve_frame
    frames = _flipped(tmp_path)
    turned = [process_frame(frame, np.flipud) for frame in frames]
    exact = [resolve_frame(frame).copy() for frame in (*frames, *turned)]
    SOURCE_CACHE.clear()
    with render_scope([*frames, *turned]):
        for _ in range(2):
            with gpu.developing_for(frames):
                for frame, expected in zip((*frames, *turned), exact):
                    assert not np.array_equal(resolve_frame(frame), expected)
        assert len(rounding) == len(frames)         # the second fusion reads what the first one stored
        for frame, expected in zip((*frames, *turned), exact):
            assert np.array_equal(resolve_frame(frame), expected)


def test_background_photos_are_not_developed_again(tmp_path, rounding):
    """Automatic background modes take over what the fusion read, also from the GPU; exact pixels stay apart."""
    from core.frame_resolution_cache import capture_background_frames, retain_aligned_frames
    from core.source_frames import SOURCE_CACHE, RetainedFrame, process_frame, resolve_frame
    frames = [process_frame(frame, np.flipud) for frame in _flipped(tmp_path)]
    exact = [resolve_frame(frame).copy() for frame in frames]
    SOURCE_CACHE.clear()
    with render_scope(frames):
        with capture_background_frames(frames) as background, gpu.developing_for(frames):
            seen = [resolve_frame(frame).copy() for frame in frames]
        assert all(isinstance(frame, RetainedFrame) for frame in background)
        for frame, pixels in zip(background, seen):
            assert np.array_equal(resolve_frame(frame), pixels)
        assert len(rounding) == len(frames)
        assert retain_aligned_frames(frames) == frames          # a later alignment could measure these
        for frame, expected in zip(frames, exact):
            assert np.array_equal(resolve_frame(frame), expected)
