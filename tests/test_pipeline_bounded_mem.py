"""Pipeline speed & bounded-memory contracts.

Covers the 1/8 JPEG exposure proxies, the bounded resolution-cache working set
(LRU eviction and single-use tile crops), the streaming resource estimators that
keep large lazy stacks on the full-frame path, the lazy tiled-worker decode cap,
and the graceful OpenFocus-B snapshot fallback under a memory ceiling.
"""
import concurrent.futures
import os
from contextlib import contextmanager
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from core import (algorithm_adapters, exposure_proxy, frame_resolution_cache as cache_module, frame_storage,
                  image_loader, multi_focus_fusion as mff, precision, resource_policy as policy, source_frames)
from core.algorithms import get_fusion
from core.multi_focus_fusion import MultiFocusFusion
from core.registration import RegistrationCancelled
from core.source_frames import SOURCE_CACHE, crop_frame, process_frame, scan_source

MiB = 1024 ** 2
GiB = 1024 ** 3


def _write_image(path, image, ext):
    # ``tofile`` keeps non-ASCII directory names reliable on Windows, where
    # cv2.imwrite has historically dropped Unicode paths.
    ok, buffer = cv2.imencode(ext, image)
    assert ok
    buffer.tofile(str(path))


def _smooth_frame(index, height, width):
    yy, xx = np.mgrid[0:height, 0:width]
    base = 60 + 120 * (xx / width) + 40 * (yy / height) + 12 * index
    return np.repeat(np.clip(base, 0, 255).astype(np.uint8)[..., None], 3, axis=2)


def _jpeg_frames(directory, count, *, height=1536, width=2048, builder=None):
    directory.mkdir(parents=True, exist_ok=True)
    frames = []
    for index in range(count):
        image = builder(index, height, width) if builder else _smooth_frame(index, height, width)
        path = directory / f'frame-{index}.jpg'
        _write_image(path, image, '.jpg')
        frames.append(scan_source(str(path))[0])
    return frames


def _png_source(tmp_path, name='a.png', value=32, shape=(8, 10, 3)):
    path = tmp_path / name
    _write_image(path, np.full(shape, value, np.uint8), '.png')
    return scan_source(str(path))[0]


@contextmanager
def _decode_counter(monkeypatch):
    calls = []
    real = image_loader.decode_image

    def counted(path, *args, **kwargs):
        calls.append(path)
        return real(path, *args, **kwargs)

    monkeypatch.setattr(image_loader, 'decode_image', counted)
    yield calls


def _scratch_file_count(directory):
    return sum(len(files) for _, _, files in os.walk(directory))


# --------------------------------------------------------------------------
# 1/8 JPEG exposure proxies
# --------------------------------------------------------------------------

def test_exposure_gains_use_the_jpeg_proxy_without_full_decodes(tmp_path, monkeypatch):
    frames = _jpeg_frames(tmp_path / '帧 stack αβ', 3, height=1536, width=2048)
    fusion = MultiFocusFusion('dct', use_gpu=False)
    with _decode_counter(monkeypatch) as calls:
        SOURCE_CACHE.clear()
        with precision.precision_scope(precision.BIT_EXACT):
            reference = fusion._exposure_gains_for_source(frames)
        assert len(calls) == 3  # bit-exact: every frame decoded in full once
        del calls[:]
        SOURCE_CACHE.clear()
        with precision.precision_scope('fast'):
            assert exposure_proxy.estimate_proxy_decode_bytes(frames[0]) < 16 * MiB
            proxy_gains = fusion._exposure_gains_for_source(frames)
        assert calls == []  # the proxy replaced every full-resolution decode
    assert len(reference) == len(proxy_gains) == 3
    for got, expected in zip(proxy_gains, reference):
        assert abs(got - expected) < 0.01


def test_exposure_proxy_maps_small_crop_rois_onto_the_thumbnail(tmp_path):
    def two_tone(index, height, width):
        image = np.full((height, width, 3), 70 + 10 * index, np.uint8)
        image[:, : width * 2 // 5] = 210 + 8 * index  # bright left 40%
        return image

    frames = _jpeg_frames(tmp_path / 'roi stack', 2, height=1536, width=2048, builder=two_tone)
    crops = [crop_frame(frame, 0, 0, 2048 * 2 // 5, 1536 // 2) for frame in frames]
    fusion = MultiFocusFusion('dct', use_gpu=False)
    with precision.precision_scope('fast'):
        for frame, crop in zip(frames, crops):
            proxy_mean = exposure_proxy.fast_proxy_exposure_mean(crop, None)
            full_crop = _exposure_mean_of(crop)
            full_frame = _exposure_mean_of(frame)
            assert abs(proxy_mean - full_crop) < 2.0
            assert abs(proxy_mean - full_frame) > 20.0  # the ROI really was mapped
        SOURCE_CACHE.clear()
        proxy_gains = fusion._exposure_gains_for_source(crops)
    SOURCE_CACHE.clear()
    reference = fusion._exposure_gains_for_source(crops)
    for got, expected in zip(proxy_gains, reference):
        assert abs(got - expected) < 0.01


def _exposure_mean_of(frame):
    from utils.image_utils import _exposure_mean
    with frame_storage.frame_region(frame.full_resolution()) as pixels:
        return _exposure_mean(pixels)


def test_exposure_proxy_matches_per_channel_rgb_means(tmp_path):
    def striped(index, height, width):
        image = np.empty((height, width, 3), np.uint8)
        third = width // 3
        bands = [(210, 90, 60), (80, 200, 70), (70, 80, 190)]
        factors = (1 - 0.30 * index, 1 - 0.10 * index, 1 - 0.20 * index)  # per-channel
        for part, (blue, green, red) in enumerate(bands):
            stop = width if part == 2 else (part + 1) * third
            image[:, part * third:stop] = (int(blue * factors[0]), int(green * factors[1]),
                                           int(red * factors[2]))
        return image

    frames = _jpeg_frames(tmp_path / 'rgb stack', 2, height=1536, width=2048, builder=striped)
    frame = frames[0]
    with precision.precision_scope('fast'):
        proxy_rgb = exposure_proxy.fast_proxy_exposure_mean(frame, None, match_rgb=True)
        proxy_scalar = exposure_proxy.fast_proxy_exposure_mean(frame, None)
    full = frame.full_resolution()
    SOURCE_CACHE.clear()
    from utils.image_utils import _exposure_mean
    full_rgb = _exposure_mean(full, match_rgb=True)
    full_scalar = _exposure_mean(full)
    assert len(proxy_rgb) == 3
    for got, expected in zip(proxy_rgb, full_rgb):
        assert abs(got - expected) < 2.0
    assert abs(proxy_scalar - full_scalar) < 2.0
    assert proxy_rgb[0] != proxy_rgb[1]  # the channels really differ

    fusion = MultiFocusFusion('dct', use_gpu=False, exposure_match=True, exposure_match_rgb=True)
    with precision.precision_scope('fast'):
        SOURCE_CACHE.clear()
        proxy_gains = fusion._exposure_gains_for_source(frames)
    SOURCE_CACHE.clear()
    reference = fusion._exposure_gains_for_source(frames)
    assert any(isinstance(g, tuple) for g in proxy_gains)  # the channels really diverge
    for got, expected in zip(proxy_gains, reference):
        got_parts = got if isinstance(got, tuple) else (got, got, got)
        exp_parts = expected if isinstance(expected, tuple) else (expected, expected, expected)
        for g, e in zip(got_parts, exp_parts):
            assert abs(g - e) < 0.01


def test_exposure_proxy_scalar_path_decodes_the_grayscale_y_plane(tmp_path, monkeypatch):
    frames = _jpeg_frames(tmp_path / 'gray stack', 1, height=1536, width=2048)
    frame = frames[0]
    flags = []
    real_imdecode = cv2.imdecode

    def spy(data, flag=0):
        flags.append(int(flag))
        return real_imdecode(data, flag)

    monkeypatch.setattr(cv2, 'imdecode', spy)
    with precision.precision_scope('fast'):
        exposure_proxy.fast_proxy_exposure_mean(frame, None)  # default scalar luminance
        assert flags[-1] == cv2.IMREAD_REDUCED_GRAYSCALE_8
        exposure_proxy.fast_proxy_exposure_mean(frame, None, match_rgb=True)
        assert flags[-1] == cv2.IMREAD_REDUCED_COLOR_8

    # The grayscale decode is the JPEG's BT.601 Y plane itself: same 1/8
    # geometry as the color reduction, and its mean matches the luma of that
    # color reduction to within one level.
    buffer = np.fromfile(frame.path, dtype=np.uint8)
    gray = real_imdecode(buffer, cv2.IMREAD_REDUCED_GRAYSCALE_8)
    color = real_imdecode(buffer, cv2.IMREAD_REDUCED_COLOR_8)
    assert gray.shape == color.shape[:2] and gray.dtype == np.uint8
    from utils.image_utils import _exposure_mean
    luma_of_color = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    assert abs(_exposure_mean(gray) - _exposure_mean(luma_of_color)) < 1.0


def test_exposure_proxy_gates_and_bit_exact_bypass(tmp_path):
    frames = _jpeg_frames(tmp_path / 'gates', 1, height=1536, width=2048)
    frame = frames[0]
    small_dir = tmp_path / 'small'
    small_frames = _jpeg_frames(small_dir, 1, height=512, width=640)
    png_dir = tmp_path / 'pngs'
    png_dir.mkdir()
    png_path = png_dir / 'wide.png'
    _write_image(png_path, _smooth_frame(0, 1536, 2048), '.png')
    png_frame = scan_source(str(png_path))[0]
    unknown = process_frame(frame, lambda image: image)
    array = frame.full_resolution()
    SOURCE_CACHE.clear()

    with precision.precision_scope('fast'):
        assert exposure_proxy.is_jpeg_exposure_proxy(frame)
        assert exposure_proxy.fast_proxy_exposure_mean(frame, None) is not None
        assert exposure_proxy.fast_proxy_exposure_mean(small_frames[0], None) is None
        assert exposure_proxy.fast_proxy_exposure_mean(png_frame, None) is None
        assert exposure_proxy.fast_proxy_exposure_mean(array, None) is None
        assert exposure_proxy.fast_proxy_exposure_mean(unknown, None) is None
        assert not exposure_proxy.is_jpeg_exposure_proxy(png_frame)
        assert not exposure_proxy.is_jpeg_exposure_proxy(small_frames[0])
    # The internal bit-exact diagnostic mode opts the proxy out entirely.
    with precision.precision_scope(precision.BIT_EXACT):
        assert precision.precision_mode() == precision.BIT_EXACT
        assert exposure_proxy.fast_proxy_exposure_mean(frame, None) is None
        assert not exposure_proxy.is_jpeg_exposure_proxy(frame)
    assert exposure_proxy.estimate_proxy_decode_bytes(png_frame) == 0
    assert exposure_proxy.unwrap_jpeg_exposure_chain(unknown) is None
    assert exposure_proxy.unwrap_jpeg_exposure_chain(array) is None


def test_exposure_proxy_honours_cancellation(tmp_path):
    frames = _jpeg_frames(tmp_path / 'cancelled', 1, height=1536, width=2048)
    with precision.precision_scope('fast'):
        with pytest.raises(RegistrationCancelled):
            exposure_proxy.fast_proxy_exposure_mean(frames[0], lambda: True)


def test_exposure_measurement_runs_eight_proxy_workers(tmp_path, monkeypatch):
    frames = _jpeg_frames(tmp_path / 'wide', 10, height=1024, width=1024)
    png_dir = tmp_path / 'wide_png'
    png_dir.mkdir()
    png_frames = []
    for index in range(10):
        path = png_dir / f'frame-{index}.png'
        _write_image(path, _smooth_frame(index, 1024, 1024), '.png')
        png_frames.append(scan_source(str(path))[0])
    monkeypatch.setattr(os, 'cpu_count', lambda: 16)
    recorded = []
    real = concurrent.futures.ThreadPoolExecutor

    class Recorder(real):
        def __init__(self, *args, **kwargs):
            recorded.append(kwargs.get('max_workers'))
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(concurrent.futures, 'ThreadPoolExecutor', Recorder)
    fusion = MultiFocusFusion('dct', use_gpu=False)
    SOURCE_CACHE.clear()
    with precision.precision_scope('fast'):
        fusion._exposure_gains_for_source(frames)
    assert recorded[-1] == min(8, 16 // 2)
    fusion._exposure_gains_for_source(png_frames)
    assert recorded[-1] == 4  # non-proxy stacks keep the classic cap


# --------------------------------------------------------------------------
# Bounded resolution-cache working set
# --------------------------------------------------------------------------

def test_resolution_cache_resident_default_tracks_stack_size_and_ram(monkeypatch):
    monkeypatch.setattr(policy, 'probe_memory', lambda: policy.ResourceSnapshot(
        available_ram=8 * GiB, total_ram=8 * GiB))
    monkeypatch.setattr(policy, 'ram_budget', lambda _snap: 2 * GiB)
    monkeypatch.setattr(cache_module, '_retained_frame_limit', lambda: 1 * GiB)
    small = cache_module.ResolutionCache(512 * MiB, max_bytes=4 * GiB)
    assert small.max_resident_bytes == 4 * GiB  # small stack: everything resident
    large = cache_module.ResolutionCache(4 * GiB, max_bytes=8 * GiB)
    assert large.max_resident_bytes == 1 * GiB  # min(max_bytes, max(512 MiB, ram // 2))
    monkeypatch.setattr(policy, 'ram_budget', lambda _snap: 8 * GiB)
    capped = cache_module.ResolutionCache(1200 * MiB, max_bytes=1400 * MiB)
    assert capped.max_resident_bytes == 1400 * MiB  # bounded by max_bytes
    monkeypatch.setattr(policy, 'ram_budget', lambda _snap: 128 * MiB)
    floor = cache_module.ResolutionCache(4 * GiB, max_bytes=8 * GiB)
    assert floor.max_resident_bytes == 512 * MiB  # never below the floor


def test_resolution_cache_evicts_lru_entries_to_the_working_set(tmp_path):
    entry = np.full((256, 256), 7, np.uint8)  # 64 KiB per stored frame
    scratch_dir = tmp_path / 'scratch'
    scratch_dir.mkdir()
    with frame_storage.scratch_directory(separate=True, explicit_directory=str(scratch_dir)):
        cache = cache_module.ResolutionCache(64 * MiB, max_bytes=128 * MiB, resident_bytes=2 * MiB)
        try:
            keys = [(index,) for index in range(300)]
            for key in keys:
                cache.put(key, entry)
                assert cache._used <= 2 * MiB
                assert len(cache._entries) <= 33
            for key in keys[:-40]:
                assert cache.get(key) is None
            assert cache.get(keys[-1]) is not None
            # Evicted entries release their scratch files, not just the mapping.
            assert _scratch_file_count(str(scratch_dir)) <= len(cache._entries)
        finally:
            cache.close()


def test_resolution_cache_get_refreshes_entry_order(tmp_path):
    entry = np.full((1024, 1024), 9, np.uint8)  # 1 MiB per stored frame
    with frame_storage.scratch_directory():
        cache = cache_module.ResolutionCache(8 * MiB, max_bytes=16 * MiB, resident_bytes=4 * MiB)
        try:
            for index in range(5):
                cache.put((index,), entry)
            assert cache.get((1,)) is not None  # refresh the middle of the queue
            cache.put((5,), entry)
            cache.put((6,), entry)
            for key in ((0,), (2,), (3,)):
                assert cache.get(key) is None
            for key in ((1,), (4,), (6,)):
                assert cache.get(key) is not None
        finally:
            cache.close()


def test_resolution_cache_crop_entries_stop_accumulating_past_the_crop_limit(tmp_path, monkeypatch):
    source = _png_source(tmp_path)
    crop = crop_frame(source, 1, 2, 4, 4)
    monkeypatch.setattr(cache_module, 'CROP_RESIDENT_LIMIT', 128)
    with frame_storage.scratch_directory():
        cache = cache_module.ResolutionCache(8 * MiB)
        try:
            assert cache.put(source, np.full(source.shape, 32, np.uint8)) is not None
            assert cache._used == 240
            assert cache.put(crop, np.full(crop.shape, 32, np.uint8)) is None
            assert list(cache._entries) == [source]
            monkeypatch.setattr(cache_module, 'CROP_RESIDENT_LIMIT', 1024)
            assert cache.put(crop, np.full(crop.shape, 32, np.uint8)) is not None
            assert len(cache._entries) == 2
        finally:
            cache.close()


def test_uncached_crop_still_resolves_correct_pixels(tmp_path, monkeypatch):
    source = _png_source(tmp_path, value=44)
    other = _png_source(tmp_path, 'b.png', value=77)
    crop = crop_frame(source, 1, 2, 4, 4)
    monkeypatch.setattr(cache_module, 'CROP_RESIDENT_LIMIT', 128)
    with cache_module.render_scope([source, other, crop]) as scope:
        source_frames.select_frame_scratch([source])
        other.full_resolution()  # one resident source entry pushes past the crop limit
        pixels = crop.full_resolution()
        inner = scope._cache
        kinds = [cache_module.entry_kind(key) for key in inner._entries]
    np.testing.assert_array_equal(pixels, np.full((4, 4, 3), 44, np.uint8))
    assert kinds == ['source']  # the crop resolved correctly but was not retained


# --------------------------------------------------------------------------
# Streaming resource estimators
# --------------------------------------------------------------------------

@pytest.mark.parametrize('method,hook', [('guided_filter', 'guided_needs_tiles'),
                                         ('gfgfgf', 'gfg_needs_tiles'), ('dct', 'dct_needs_tiles')])
def test_spatial_estimators_keep_8k_stacks_on_the_full_frame_path(monkeypatch, method, hook):
    frame = SimpleNamespace(shape=(5010, 7634, 3), ndim=3, dtype=np.dtype(np.uint8))
    frames = [frame] * 2
    monkeypatch.setattr(mff, 'memory_budget_bytes', lambda: 1536 * MiB)
    decide = getattr(algorithm_adapters, hook)
    assert not decide(frames, mff._DEFAULT_TILE_THRESHOLD, height=5010, width=7634)
    # A realistic lazy 8K stack also carries one full decode workspace plus the
    # source-cache growth reserve; that overhead must still fit.
    assert not decide(frames, mff._DEFAULT_TILE_THRESHOLD, height=5010, width=7634,
                      memory_overhead=512 * MiB)
    fixed, per_worker = resolve_estimator(method)(5010, 7634, {}, 273)
    assert fixed + per_worker <= 1536 * MiB


def resolve_estimator(method):
    from core.algorithms import resolve_runner
    return resolve_runner(get_fusion(method).resource_estimator)


def test_spatial_estimators_still_tile_when_constrained(monkeypatch):
    frame = SimpleNamespace(shape=(5464, 8192, 3), ndim=3, dtype=np.dtype(np.uint8))
    frames = [frame] * 2
    monkeypatch.setattr(mff, 'memory_budget_bytes', lambda: 512 * MiB)
    for hook in ('guided_needs_tiles', 'gfg_needs_tiles', 'dct_needs_tiles'):
        assert getattr(algorithm_adapters, hook)(frames, mff._DEFAULT_TILE_THRESHOLD,
                                                 height=5464, width=8192)
    # The 45 MP boundary pinned by the memory guard stays above 512 MiB.
    for method in ('guided_filter', 'gfgfgf', 'dct'):
        assert sum(resolve_estimator(method)(5464, 8192, {}, 92)) > 512 * MiB


# --------------------------------------------------------------------------
# Lazy tiled-worker decode cap and bounded tile-crop retention
# --------------------------------------------------------------------------

def test_plan_tiled_workers_caps_lazy_decode_concurrency(tmp_path, monkeypatch):
    frames = _jpeg_frames(tmp_path / 'tiled', 4, height=512, width=512)
    descriptor = get_fusion('dct')
    fusion = MultiFocusFusion('dct', use_gpu=False)
    tile_coords = [(0, 0, 64, 64)] * 10
    monkeypatch.setattr(source_frames, 'frame_resolution_bytes', lambda _frame, **_kwargs: 50 * MiB)
    monkeypatch.setattr(source_frames, 'source_cache_growth_bytes', lambda _frames: 0)
    monkeypatch.setattr(source_frames, 'frame_has_mapped_pixels', lambda _frame: False)
    monkeypatch.setattr(policy, 'probe_resources', lambda *args, **kwargs: policy.ResourceSnapshot(
        available_ram=8 * GiB, total_ram=8 * GiB, physical_cores=8, logical_cpus=8))
    monkeypatch.setattr(mff, 'memory_budget_bytes', lambda: 300 * MiB)
    tight = fusion._plan_tiled_workers(descriptor, 'dct', frames, 512, 512, 3, 4, 512,
                                       np.uint8, tile_coords, None, {})
    assert tight == 300 * MiB // (2 * 50 * MiB)  # 300 // 100
    monkeypatch.setattr(mff, 'memory_budget_bytes', lambda: 1300 * MiB)
    roomy = fusion._plan_tiled_workers(descriptor, 'dct', frames, 512, 512, 3, 4, 512,
                                       np.uint8, tile_coords, None, {})
    assert roomy == 8  # maximum default binds at physical core count before decode cap
    balanced = MultiFocusFusion('dct', use_gpu=False, resource_preference='balanced')._plan_tiled_workers(
        descriptor, 'dct', frames, 512, 512, 3, 4, 512, np.uint8, tile_coords, None, {})
    assert balanced == 6  # balanced binds at 80% physical cores before decode cap


@pytest.mark.parametrize('retain_limit,retains_crops', [(1 * MiB, False), (1 << 40, True)])
def test_tiled_lazy_stack_keeps_the_resolution_cache_bounded(tmp_path, monkeypatch, retain_limit, retains_crops):
    def flat(index, height, width):
        return np.full((height, width, 3), 60 + 15 * index, np.uint8)

    frames = _jpeg_frames(tmp_path / '帧 目录', 4, height=512, width=512, builder=flat)
    monkeypatch.setattr(cache_module, '_retained_frame_limit', lambda: retain_limit)
    SOURCE_CACHE.clear()
    fusion = MultiFocusFusion('dct', use_gpu=False, exposure_match=False, tile_enabled=True)
    retained = None
    with cache_module.render_scope(frames) as scope:
        with frame_storage.scratch_directory():
            source_frames.select_frame_scratch(frames)
            result = fusion._fuse_tiled(frames, 'dct', block_size=256, overlap=0, thread_count=1)
            inner = scope._cache  # close() clears entries, so count them here
            retained = 0 if inner is None else len(inner._entries)
    np.testing.assert_array_equal(result, np.full((512, 512, 3), 60, np.uint8))
    if retains_crops:
        assert retained >= 1
    else:
        # Reuse-only streaming: no crop mappings were planned or retained.
        assert retained == 0


# --------------------------------------------------------------------------
# Graceful OpenFocus-B snapshot fallback
# --------------------------------------------------------------------------

def _snapshot_arguments(fusion, sources, *, needs_tiles):
    spec = get_fusion('openfocus_b')
    height, width = sources[0].shape[0], sources[0].shape[1]
    return fusion, spec, dict(
        native_sources=None, preparation_options=(), spec=spec, img_resize=None,
        h=height, w=width, height=height, width=width, count=len(sources),
        needs_tiles=needs_tiles, can_proxy_b_depth=False, large_native_stack=False,
        over_native_cap=False, progress_callback=None, ecc_warp=None, kwargs={}, should_cancel=None)


def test_snapshot_native_sources_falls_back_when_the_memory_ceiling_hits(tmp_path, monkeypatch):
    def flat(index, height, width):
        return np.full((height, width, 3), 30 + 10 * index, np.uint8)

    sources = _jpeg_frames(tmp_path / 'snapshot stack', 4, height=2048, width=4096, builder=flat)
    sources[1] = process_frame(sources[1], lambda image: image)
    monkeypatch.setattr(mff, 'memory_budget_bytes', lambda: 8 * GiB)
    monkeypatch.setattr(policy, 'frame_ram_budget', lambda _snap: 1 * GiB)
    monkeypatch.setattr(frame_storage, 'assess_scratch', lambda *args, **kwargs: {'status': 'ok'})
    skipped = []
    monkeypatch.setattr(mff, 'log_debug', lambda name, **fields: skipped.append((name, fields)))

    def exhausted(*args, **kwargs):
        raise policy.ResourceLimitError('needs 602 MB, ceiling 447 MB')

    monkeypatch.setattr(source_frames, 'materialize_for_repeated_access', exhausted)
    fusion, spec, arguments = _snapshot_arguments(MultiFocusFusion('openfocus_b', use_gpu=False,
                                                                   tile_enabled=True), sources, needs_tiles=False)
    result, native_cache = fusion._snapshot_native_sources(sources, **arguments)
    assert native_cache is None
    assert result[0] is sources[0] and result[1] is sources[1]  # streamed originals kept
    assert ('fusion_b_snapshots_skipped', {'reason': 'memory ceiling reached'}) in skipped

    # A required snapshot still propagates the failure.
    fusion, spec, arguments = _snapshot_arguments(MultiFocusFusion('openfocus_b', use_gpu=False,
                                                                   tile_enabled=True), sources, needs_tiles=True)
    with pytest.raises(policy.ResourceLimitError):
        fusion._snapshot_native_sources(sources, **arguments)


def test_opencl_padded_work_size_handles_prime_dims_and_mock_queues():
    from types import SimpleNamespace
    from fusion_methods._openfocus_gpu_dispatch import padded_work_size

    dev = SimpleNamespace(max_work_group_size=1024, max_work_item_sizes=(1024, 1024, 64))
    q = SimpleNamespace(device=dev)
    k = SimpleNamespace()
    assert padded_work_size(k, q, (7726, 5039)) == ((7744, 5040), (32, 8))
    assert padded_work_size(k, q, (1, 5039)) == ((1, 5056), (1, 64))
    assert padded_work_size(k, q, (7688, 1)) == ((7744, 1), (64, 1))
    assert padded_work_size(k, q, (5039,)) == ((5120,), (256,))
    assert padded_work_size(k, SimpleNamespace(), (7726, 5039)) == ((7726, 5039), None)


def test_alignment_pixels_equal_early_exit_exact_parity():
    from core.openfocus_alignment import _alignment_pixels_equal

    base = np.arange(300 * 40, dtype=np.uint16).reshape(300, 40)
    assert _alignment_pixels_equal(base, base.copy(), None)
    for coord in ((0, 0), (150, 20), (-1, -1), (200, 17)):
        other = base.copy()
        other[coord] ^= 1
        assert not _alignment_pixels_equal(base, other, None)


def test_fast_exposure_proxy_handles_aligned_jpeg_frames(tmp_path):
    from functools import partial
    from core import openfocus_alignment as oa

    frames = _jpeg_frames(tmp_path / 'aligned_exp', 2, height=1024, width=1024)
    fp = oa._build_source_fingerprint(frames[0], frames[0].full_resolution(), None)
    tr = oa.TranslationTransform(1, 2.0, -1.0, 2.0, -1.0, fp)
    aligned = process_frame(frames[1], partial(oa.apply_translation, transform=tr))
    SOURCE_CACHE.clear()
    with precision.precision_scope('fast'):
        mean = exposure_proxy.fast_proxy_exposure_mean(aligned, None)
        assert mean is not None and mean > 0.0


def test_render_alignment_mask_fast_skips_decode_for_analytic_bounds(monkeypatch):
    from functools import partial
    from core import openfocus_alignment as oa
    from core.render_context import RenderAlignmentMask

    src = np.full((64, 64, 3), 120, np.uint8)
    fp = oa._build_source_fingerprint(src, src, None)
    tr = oa.TranslationTransform(0, 2.0, 1.0, 2.0, 1.0, fp)
    aligned = process_frame(src, partial(oa.apply_translation, transform=tr))
    cropped = crop_frame(aligned, 4, 4, 56, 56)

    def _boom(*_a, **_kw):
        raise AssertionError('fast analytic mask must not resolve pixels')

    monkeypatch.setattr('core.render_context.resolve_frame', _boom)
    with precision.precision_scope('fast'):
        mask, failed = RenderAlignmentMask([cropped], None, None).complete()
    assert not failed and mask is None


def test_passthrough_source_bytes_and_half_jpeg_depth_eligibility(tmp_path):
    from functools import partial
    from core import openfocus_alignment as oa
    from core._device_ingest_handoff import passthrough_source_bytes
    from fusion_methods._openfocus_gpu_dispatch import half_jpeg_depth_eligible

    frames = _jpeg_frames(tmp_path / 'pt_bytes', 2, height=1536, width=2048)
    fp = oa._build_source_fingerprint(frames[0], frames[0].full_resolution(), None)
    f8 = (1024.0, 768.0, 1024.0, 768.0, 0.0, 1.0, 1.0, 1.0)
    tr = oa.AlignmentTransform(1, f8, f8, fp, 0, 1, '')
    aligned = [process_frame(f, partial(oa.apply_alignment, transform=tr)) for f in frames]
    assert passthrough_source_bytes(aligned[0]) == frames[0].nbytes
    with precision.precision_scope(precision.BIT_EXACT):
        assert not half_jpeg_depth_eligible(aligned, None, preserve_detail=False)
    with precision.precision_scope('fast'):
        assert half_jpeg_depth_eligible(aligned, None, preserve_detail=False)
        assert not half_jpeg_depth_eligible(aligned, None, preserve_detail=True)
