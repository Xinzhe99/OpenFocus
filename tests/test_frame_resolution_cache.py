"""Small-stack contract for the render-scoped frame resolution cache."""
import hashlib
import os
import threading
from contextlib import contextmanager
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from core import frame_resolution_cache as cache_module
from core import frame_storage, image_loader
from core.openfocus_alignment import SourceFingerprint, _pixel_digest
from core.registration import ImageRegistration, RegistrationCancelled
from core.source_frames import (
    SOURCE_CACHE,
    crop_frame,
    materialize_for_repeated_access,
    materialize_frames,
    process_frame,
    resolve_region,
    scan_source,
    select_frame_scratch,
    transform_frame,
)


def _source(tmp_path, name='a.png', value=32):
    path = tmp_path / name
    cv2.imwrite(str(path), np.full((8, 10, 3), value, np.uint8))
    return scan_source(str(path))[0]


@contextmanager
def _bound(frames):
    with frame_storage.scratch_directory():
        select_frame_scratch(frames)
        yield


def _processed(source, counter):
    def processor(image):
        counter.append(1)
        return np.array(image, copy=True)

    return process_frame(source, processor)


def _count_decodes(monkeypatch):
    calls = []
    real = image_loader.decode_image

    def counted(path, *args, **kwargs):
        calls.append(path)
        return real(path, *args, **kwargs)

    monkeypatch.setattr(image_loader, 'decode_image', counted)
    return calls


def _count_hashes(monkeypatch):
    from core import openfocus_alignment as alignment

    hashed = []
    real = alignment._hash_pixels

    def counted(image, should_cancel):
        hashed.append(image)
        return real(image, should_cancel)

    monkeypatch.setattr(alignment, '_hash_pixels', counted)
    return hashed


def _digest_counter():
    computations = []
    return computations, (lambda: computations.append(1) or 'digest')


def test_source_frame_decodes_once_per_scope(tmp_path, monkeypatch):
    frame = _source(tmp_path)
    calls = _count_decodes(monkeypatch)
    SOURCE_CACHE.clear()
    with cache_module.render_scope([frame]), _bound([frame]):
        first = frame.full_resolution()
        SOURCE_CACHE.clear()
        second = frame.full_resolution()
    assert len(calls) == 1
    assert np.array_equal(np.asarray(first), np.asarray(second))
    assert second.flags.writeable is False
    assert cache_module.current() is None


def test_openfocus_alignment_reuses_cache_without_filling_it_on_deep_stacks(tmp_path, monkeypatch):
    first = _source(tmp_path, 'first.png')
    last = _source(tmp_path, 'last.png', value=57)
    frames = [first, last]
    monkeypatch.setattr(cache_module, 'RETAINED_FRAME_LIMIT_BYTES', first.nbytes)
    reads = _count_decodes(monkeypatch)
    with cache_module.render_scope(frames) as cache, _bound(frames):
        first.full_resolution()
        aligned = ImageRegistration(
            'openfocus', defer_warps=True,
            parameters={'max_shift_ratio': 0.0, 'magnification': 0.0},
        ).process(frames, thread_count=1)
        assert reads == [first.path, last.path]
        assert cache.get(last) is None
        np.testing.assert_array_equal(aligned[-1].full_resolution(), np.full(last.shape, 57, np.uint8))
        assert reads == [first.path, last.path, last.path]


def test_source_frame_can_use_direct_disk_cache(tmp_path):
    frame = _source(tmp_path, value=57)
    disk = cache_module.ResolutionCache(frame.nbytes)
    try:
        with cache_module.active(disk), _bound([frame]):
            image = frame.full_resolution()
            stored = disk.get(frame)
            assert np.shares_memory(image, stored)
            np.testing.assert_array_equal(stored, np.full(frame.shape, 57, np.uint8))
    finally:
        disk.close()


@pytest.mark.parametrize('threaded', [False, True])
def test_processed_frame_runs_processor_once_and_is_read_only(tmp_path, threaded):
    counter = []
    processed = _processed(_source(tmp_path), counter)
    SOURCE_CACHE.clear()
    with cache_module.render_scope([processed]):
        results = []
        if threaded:
            thread = threading.Thread(target=lambda: results.append(processed.full_resolution()))
            thread.start()
            thread.join()
        else:
            results.append(processed.full_resolution())
        main = processed.full_resolution()
    assert len(counter) == 1
    assert np.array_equal(np.asarray(main), np.asarray(results[0]))
    assert main.flags.writeable is False
    with pytest.raises(ValueError):
        main[0, 0] = 0


@pytest.mark.parametrize('failure_mode', ['disabled_budget', 'write_error', 'put_admission'])
def test_source_frame_keeps_ram_fallback_on_cache_unavailability(tmp_path, monkeypatch, failure_mode):
    frame = _source(tmp_path)
    calls = _count_decodes(monkeypatch)
    if failure_mode == 'disabled_budget':
        monkeypatch.setattr(cache_module, '_lazy_frame_stats', lambda _frames: (1 << 60, frame.nbytes))
    elif failure_mode == 'write_error':
        monkeypatch.setattr(frame_storage, 'store_frame', lambda *_a, **_kw: (_ for _ in ()).throw(OSError('scratch unavailable')))
    else:
        real_admit = frame_storage.require_disk_space
        state = {'calls': 0}

        def flaky(size, directory=None):
            state['calls'] += 1
            if state['calls'] >= 2:
                raise frame_storage.ScratchSpaceError(directory, size, 0)
            return real_admit(size, directory)

        monkeypatch.setattr(frame_storage, 'require_disk_space', flaky)

    SOURCE_CACHE.clear()
    with cache_module.render_scope([frame]) as cache, _bound([frame]):
        frame.full_resolution()
        if failure_mode == 'disabled_budget':
            assert cache.enabled is False
        else:
            assert cache.degraded is True
        frame.full_resolution()
    assert len(calls) == 1


def test_programming_error_is_not_swallowed(tmp_path, monkeypatch):
    frame = _source(tmp_path)
    monkeypatch.setattr(frame_storage, 'store_frame', lambda *_a, **_kw: (_ for _ in ()).throw(ValueError('implementation error')))
    SOURCE_CACHE.clear()
    with cache_module.render_scope([frame]) as cache, _bound([frame]):
        with pytest.raises(ValueError):
            frame.full_resolution()
        assert cache.degraded is False


def test_low_available_space_disables_cache_but_allows_pipeline_staging(tmp_path, monkeypatch):
    source = _source(tmp_path)
    limit = 128 * 1024
    usage = SimpleNamespace(total=10 ** 12, used=10 ** 12 - limit, free=limit)
    monkeypatch.setattr(frame_storage, '_space', lambda _d: (usage, 0, limit))
    SOURCE_CACHE.clear()
    with cache_module.render_scope([source]) as cache, _bound([source]):
        pixels = source.full_resolution()
        assert pixels.shape == source.shape
        assert cache.enabled is False
        staged = materialize_frames([_processed(source, [])], prefer_ram=False)
        assert len(staged) == 1 and frame_storage.is_mapped_frame(staged[0])
    assert cache.enabled is False and cache.closed is True


def test_derived_frame_grows_budget_and_volume_change_refuses_cache(tmp_path, monkeypatch):
    source = _source(tmp_path)
    counter = []
    with cache_module.render_scope([source]) as cache, _bound([source]):
        source.full_resolution()
        inner = cache._cache
        initial_budget = inner.budget
        derived = _processed(source, counter)
        derived.full_resolution()
        assert cache.enabled and cache.degraded is False
        assert inner.budget > initial_budget and inner._used > initial_budget
        derived.full_resolution()
    assert len(counter) == 1

    frame = _source(tmp_path, 'b.png')
    with cache_module.render_scope([frame]) as cache, _bound([frame]):
        frame.full_resolution()
        assert cache.enabled
        other = tmp_path / 'other'
        other.mkdir()
        monkeypatch.setattr(frame_storage, 'storage_directory', lambda: str(other))
        _processed(frame, []).full_resolution()
        assert cache.degraded is True


def test_source_fingerprint_change_rejects_cached_copy(tmp_path):
    frame = _source(tmp_path)
    with cache_module.render_scope([frame]) as cache, _bound([frame]):
        frame.full_resolution()
        assert cache.enabled
        stamp = int(frame.fingerprint[1]) + 10_000_000_000
        os.utime(frame.path, ns=(stamp, stamp))
        with pytest.raises(OSError):
            cache.get(frame)


@pytest.mark.parametrize('mode', ['budget', 'store_error'])
def test_processed_scope_disables_or_degrades_cleanly(tmp_path, monkeypatch, mode):
    counter = []
    processed = _processed(_source(tmp_path), counter)
    if mode == 'budget':
        monkeypatch.setattr(cache_module, '_lazy_frame_stats', lambda _frames: (1 << 60, processed.nbytes))
    else:
        monkeypatch.setattr(frame_storage, 'store_frame', lambda *_a, **_kw: (_ for _ in ()).throw(OSError('scratch unavailable')))
    with cache_module.render_scope([processed]) as cache, _bound([processed]):
        processed.full_resolution()
        assert (cache.enabled is False) if mode == 'budget' else (cache.degraded is True)
        processed.full_resolution()
    assert len(counter) == 2


def test_scope_closes_and_transform_frame_is_cached_by_identity(tmp_path):
    counter = []
    transformed = transform_frame(_source(tmp_path), 'flip', code=1)
    processed = _processed(transformed, counter)
    with cache_module.render_scope([processed]) as cache:
        first = processed.full_resolution()
        second = processed.full_resolution()
        inner = cache._cache
        assert inner is not None and inner._entries
    assert len(counter) == 1
    assert np.array_equal(np.asarray(first), np.asarray(second))
    assert cache.closed is True and inner.closed is True and not inner._entries
    assert cache_module.current() is None


def test_cached_pixels_are_hashed_once_per_scope_and_validated(tmp_path, monkeypatch):
    frame = _source(tmp_path)
    hashed = _count_hashes(monkeypatch)
    with cache_module.render_scope([frame]), _bound([frame]):
        first = frame.full_resolution()
        digest = _pixel_digest(first, None)
        SOURCE_CACHE.clear()
        second = frame.full_resolution()
        assert second is not first
        assert _pixel_digest(second, None) == digest
        assert _pixel_digest(first, None) == digest
        SourceFingerprint(first.shape, first.dtype.str, digest).validate_pixels(first)
        with pytest.raises(ValueError, match='source pixels changed'):
            SourceFingerprint(first.shape, first.dtype.str, '0' * 64).validate_pixels(first)
    assert len(hashed) == 1
    assert digest == hashlib.sha256(np.full((8, 10, 3), 32, np.uint8).tobytes()).hexdigest()


def test_other_arrays_are_hashed_every_time(tmp_path, monkeypatch):
    path = tmp_path / 'gradient.png'
    pixels = np.arange(8 * 10 * 3, dtype=np.uint8).reshape(8, 10, 3)
    cv2.imwrite(str(path), pixels)
    frame = scan_source(str(path))[0]
    hashed = _count_hashes(monkeypatch)
    with cache_module.render_scope([frame]), _bound([frame]):
        cached = frame.full_resolution()
        digest = _pixel_digest(cached, None)
        assert len(hashed) == 1
        others = [np.array(cached), cached[::-1], cached[:, ::-1], cached[1:], cached[:, :, :1], pixels]
        for count, other in enumerate(others, 1):
            assert _pixel_digest(other, None) == _pixel_digest(other, None)
            assert len(hashed) == 1 + 2 * count
        assert _pixel_digest(cached[::-1], None) != digest
        assert _pixel_digest(np.array(cached), None) == digest


def test_digest_is_not_remembered_outside_scope_or_when_cancelled(tmp_path, monkeypatch):
    frame = _source(tmp_path)
    hashed = _count_hashes(monkeypatch)
    image = np.full((8, 10, 3), 32, np.uint8)
    assert _pixel_digest(image, None) == _pixel_digest(image, None)
    assert len(hashed) == 2
    with cache_module.render_scope([frame]) as cache:
        assert _pixel_digest(image, None) == _pixel_digest(image, None)
        assert len(hashed) == 4 and cache.enabled is False
        with _bound([frame]):
            cached = frame.full_resolution()
            checks = iter((False, False, True))
            with pytest.raises(RegistrationCancelled):
                _pixel_digest(cached, lambda: next(checks))
            digest = _pixel_digest(cached, None)
            assert _pixel_digest(cached, None) == digest
            assert len(hashed) == 6
            inner = cache._cache
    assert not inner._digests
    assert _pixel_digest(cached, None) == digest
    assert len(hashed) == 7


def test_cached_tile_does_not_need_room_for_another_full_decode(tmp_path, monkeypatch):
    from core import resource_policy

    frame = _source(tmp_path)
    with cache_module.render_scope([frame]), _bound([frame]):
        pixels = frame.full_resolution()

        def only_tile_fits(size, *_args, **_kwargs):
            if size > 12:
                raise resource_policy.ResourceLimitError('Only the tile fits')

        monkeypatch.setattr(resource_policy, 'require_memory', only_tile_fits)
        tile = resolve_region(frame, 1, 2, 2, 2)
        np.testing.assert_array_equal(tile, pixels[2:4, 1:3])
        assert not np.shares_memory(tile, pixels)


def test_cached_materialized_snapshot_retains_original_identity(tmp_path):
    source = _source(tmp_path)
    snapshot = materialize_for_repeated_access([source], required=True)[0]
    crop = crop_frame(snapshot, 0, 0, 4, 4)
    second = materialize_for_repeated_access([crop], required=True)[0]
    with cache_module.render_scope([snapshot, crop]):
        first = snapshot.full_resolution()
        assert np.shares_memory(first, snapshot.source)
        assert not first.flags.writeable
        np.testing.assert_array_equal(first, snapshot.full_resolution())
        np.testing.assert_array_equal(second.full_resolution(), first[:4, :4])
        crop.full_resolution()
        stamp = source.fingerprint[1] + 10_000_000_000
        os.utime(source.path, ns=(stamp, stamp))
        for frame in (snapshot, crop, second):
            with pytest.raises(OSError):
                frame.full_resolution()


def test_cache_discards_unpublished_store_on_cancellation(monkeypatch):
    cancelled = []

    def store(image, **_kwargs):
        cancelled.append(True)
        return image.copy()

    monkeypatch.setattr(frame_storage, 'store_frame', store)
    cache = cache_module.ResolutionCache(1000)
    with pytest.raises(RegistrationCancelled):
        cache.put(object(), np.zeros((2, 2), np.uint8), should_cancel=lambda: bool(cancelled))
    assert cache._used == 0 and not cache._entries


@pytest.mark.parametrize('method, force_numba', [
    pytest.param('openfocus_a', False, id='openfocus_a'),
    pytest.param('openfocus_c', False, id='openfocus_c'),
    pytest.param('openfocus_c', True, id='openfocus_c-numba'),
])
def test_whole_cpu_fusion_reuses_existing_snapshots_without_new_writes(tmp_path, monkeypatch, method, force_numba):
    from core.multi_focus_fusion import MultiFocusFusion
    from utils.performance_profile import PerformanceProfile, active

    if force_numba:
        monkeypatch.setattr('core._native.load_native', lambda: None)

    frames = [_source(tmp_path, f'source-{i}.png', value) for i, value in enumerate((12, 64, 220))]
    eager = [frame.full_resolution().copy() for frame in frames]
    options = dict(algorithm=method, use_gpu=False, exposure_match=False, tile_enabled=False)
    expected = MultiFocusFusion(**options).fuse(eager, thread_count=1)
    SOURCE_CACHE.clear()
    profile = PerformanceProfile()
    with active(profile), cache_module.render_scope(frames) as scope, _bound(frames):
        frames[0].full_resolution()
        with monkeypatch.context() as patch:
            patch.setattr(SOURCE_CACHE, 'put',
                          lambda *_a, **_kw: pytest.fail('single-pass source retained in RAM'))
            actual = MultiFocusFusion(**options).fuse(frames, thread_count=1)
        np.testing.assert_array_equal(actual, expected)
        assert scope.get(frames[1]) is None
        np.testing.assert_array_equal(frames[1].full_resolution(), eager[1])
        np.testing.assert_array_equal(scope.get(frames[1]), eager[1])
    counts = profile.report('completed')['cache']['by_kind']['source']
    assert counts['puts'] == 2 and counts['hits'] >= 2


def test_scope_file_digest_generation_and_outside_scope_contracts(tmp_path, monkeypatch):
    from core import source_frames

    frame = _source(tmp_path)
    other = _source(tmp_path, 'b.png')

    # Unchanged generation is cached; moving generation recomputes; closed scope forgets.
    generation = [('identity', 'change-time', 1)]
    computations, compute = _digest_counter()
    monkeypatch.setattr(source_frames, '_file_generation_at', lambda _p: generation[0])
    with cache_module.render_scope([frame]):
        assert cache_module.file_digest(frame, compute) == 'digest'
        assert cache_module.file_digest(frame, compute) == 'digest'
        assert len(computations) == 1
        generation[0] = ('identity', 'change-time', 2)
        assert cache_module.file_digest(frame, compute) == 'digest'
        assert len(computations) == 2
    assert cache_module.file_digest(frame, compute) == 'digest'
    assert len(computations) == 3

    # Missing generation hashes every time.
    computations, compute = _digest_counter()
    monkeypatch.setattr(source_frames, '_file_generation_at', lambda _p: None)
    with cache_module.render_scope([frame]):
        for _ in range(3):
            assert cache_module.file_digest(frame, compute) == 'digest'
    assert len(computations) == 3

    # Changing generation mid-read is not cached until stable.
    probes = iter([(1,), (2,), (2,), (2,), (2,)])
    computations, compute = _digest_counter()
    monkeypatch.setattr(source_frames, '_file_generation_at', lambda _p: next(probes))
    with cache_module.render_scope([frame]):
        assert cache_module.file_digest(frame, compute) == 'digest'
        assert cache_module.file_digest(frame, compute) == 'digest'
        assert len(computations) == 2
        assert cache_module.file_digest(frame, compute) == 'digest'
        assert len(computations) == 2

    # Outside a scope always computes.
    computations, compute = _digest_counter()
    assert cache_module.current() is None
    assert cache_module.file_digest(frame, compute) == 'digest'
    assert cache_module.file_digest(other, compute) == 'digest'
    assert len(computations) == 2


def test_cache_ignores_ndarray_keys_and_preserves_cancellation(tmp_path):
    frame = _source(tmp_path)
    arr = np.zeros((8, 10, 3), dtype=np.uint8)

    with cache_module.render_scope([frame]) as scope:
        assert scope.get(arr) is None
        assert scope.put(arr, arr) is None
        assert scope.enabled is False
        with _bound([frame]):
            frame.full_resolution()
            assert scope.enabled is True
            assert scope.get(arr) is None
            assert scope.put(arr, arr) is None
            assert scope.degraded is False
            for fn in (lambda: scope.get(arr, should_cancel=lambda: True),
                       lambda: scope.put(arr, arr, should_cancel=lambda: True)):
                with pytest.raises(RegistrationCancelled):
                    fn()

    disk = cache_module.ResolutionCache(frame.nbytes)
    try:
        assert disk.get(arr) is None
        assert disk.put(arr, arr) is None
        for fn in (lambda: disk.get(arr, should_cancel=lambda: True),
                   lambda: disk.put(arr, arr, should_cancel=lambda: True)):
            with pytest.raises(RegistrationCancelled):
                fn()
    finally:
        disk.close()


def _textured_source(tmp_path, name, dtype, seed):
    rng = np.random.default_rng(seed)
    gradient = np.linspace(10, 220, 64, dtype=np.float32)
    texture = np.clip(gradient[:, None] + rng.uniform(0, 60, (64, 64)), 0, 255)
    image = np.repeat(texture[..., None], 3, axis=2)
    if dtype is np.uint16:
        image = image * 257
    cv2.imwrite(str(tmp_path / name), image.astype(dtype))
    return scan_source(str(tmp_path / name))[0]


def _scratch_files(directory):
    return sum(len(files) for _, _, files in os.walk(directory))


@pytest.mark.parametrize("exposure", (False, True))
def test_over_native_cap_b_reuses_cached_frames_without_new_disk_copies(tmp_path, monkeypatch, exposure):
    from core.multi_focus_fusion import MultiFocusFusion
    from utils.performance_profile import PerformanceProfile, active

    frames = [_textured_source(tmp_path, f'tex-{i}.tif', np.uint16 if i % 2 else np.uint8, i)
              for i in range(6)]
    total = sum(frame.nbytes for frame in frames)
    monkeypatch.setattr(cache_module, 'NATIVE_PREPARED_FRAME_LIMIT_BYTES', total // 2)
    eager = [frame.full_resolution().copy() for frame in frames]
    options = dict(algorithm='openfocus_b', use_gpu=False, exposure_match=exposure, tile_enabled=False)
    expected = MultiFocusFusion(**options).fuse(eager, thread_count=1)
    SOURCE_CACHE.clear()
    profile = PerformanceProfile()
    scratch_dir = tmp_path / 'scratch'
    scratch_dir.mkdir(exist_ok=True)
    with active(profile), cache_module.render_scope(frames) as scope, frame_storage.scratch_directory(
            separate=True, explicit_directory=str(scratch_dir)) as scratch:
        select_frame_scratch(frames)
        frames[0].full_resolution()
        directory = scratch.directory
        assert directory
        before = _scratch_files(directory)
        with monkeypatch.context() as patch:
            patch.setattr(SOURCE_CACHE, 'put',
                          lambda *_a, **_kw: pytest.fail('whole-stack processed copy stored'))
            actual = MultiFocusFusion(**options).fuse(frames, thread_count=1)
        np.testing.assert_array_equal(actual, expected)
        assert _scratch_files(directory) == before
        np.testing.assert_array_equal(scope.get(frames[0]), frames[0].full_resolution())
    # A cancelled run leaves the scope healthy and still readable.
    with cache_module.render_scope(frames) as scope, frame_storage.scratch_directory(
            separate=True, explicit_directory=str(scratch_dir)):
        select_frame_scratch(frames)
        frames[0].full_resolution()
        with pytest.raises(RegistrationCancelled):
            MultiFocusFusion(**options).fuse(frames, thread_count=1, should_cancel=lambda: True)
        assert scope.enabled is True
        np.testing.assert_array_equal(scope.get(frames[0]), frames[0].full_resolution())


def test_expensive_decode_with_budget_still_does_not_stage_over_cap(tmp_path, monkeypatch):
    from core import source_frames
    from core.multi_focus_fusion import MultiFocusFusion

    frames = [_textured_source(tmp_path, f'big-{i}.tif', np.uint8, i) for i in range(6)]
    total = sum(frame.nbytes for frame in frames)
    monkeypatch.setattr(cache_module, 'NATIVE_PREPARED_FRAME_LIMIT_BYTES', total // 2)
    monkeypatch.setattr(source_frames, 'frame_resolution_bytes', lambda _frame, **_kw: 512 * 1024 ** 2)
    monkeypatch.setattr('core.multi_focus_fusion.memory_budget_bytes', lambda: 8 * 1024 ** 3)
    options = dict(algorithm='openfocus_b', use_gpu=False, exposure_match=False, tile_enabled=False)
    scratch_dir = tmp_path / 'scratch'
    scratch_dir.mkdir(exist_ok=True)
    with cache_module.render_scope(frames) as scope, frame_storage.scratch_directory(
            separate=True, explicit_directory=str(scratch_dir)) as scratch:
        select_frame_scratch(frames)
        frames[0].full_resolution()
        directory = scratch.directory
        assert directory
        before = _scratch_files(directory)
        MultiFocusFusion(**options).fuse(frames, thread_count=1)
        assert _scratch_files(directory) == before


def test_retained_frame_limit_adapts_to_ram_budget(monkeypatch):
    from core import resource_policy as policy
    MiB, GiB = 1024 ** 2, 1024 ** 3
    monkeypatch.setattr(policy, "probe_memory", lambda: SimpleNamespace())
    cases = ((512 * MiB, 256 * MiB), (1 * GiB, 256 * MiB), (2 * GiB, 512 * MiB),
             (8 * GiB, 2 * GiB), (64 * GiB, 2 * GiB))
    for budget, expected in cases:
        monkeypatch.setattr(policy, "ram_budget", lambda snap, b=budget: b)
        assert cache_module._retained_frame_limit() == expected


def test_within_retention_limit_uses_adaptive_cap(monkeypatch):
    from core import resource_policy as policy
    MiB, GiB = 1024 ** 2, 1024 ** 3
    monkeypatch.setattr(policy, "probe_memory", lambda: SimpleNamespace())
    monkeypatch.setattr(policy, "ram_budget", lambda snap: 2 * GiB)  # cap -> 512 MiB
    small = SimpleNamespace(nbytes=400 * MiB)
    big = SimpleNamespace(nbytes=600 * MiB)
    assert cache_module.within_retention_limit([small]) is True
    assert cache_module.within_retention_limit([small, small]) is False
    assert cache_module.within_retention_limit([big], limit_bytes=GiB) is True
