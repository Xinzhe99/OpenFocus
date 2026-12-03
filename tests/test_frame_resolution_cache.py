"""Small-stack contract for the render-scoped frame resolution cache."""
import os
import threading
from contextlib import contextmanager

import numpy as np
import pytest

from core import frame_resolution_cache as cache_module
from core import frame_storage
from core.source_frames import (SOURCE_CACHE, process_frame, scan_source,
                                transform_frame)


def _source(tmp_path, name='a.png', value=32):
    import cv2
    path = tmp_path / name
    cv2.imwrite(str(path), np.full((8, 10, 3), value, np.uint8))
    return scan_source(str(path))[0]


@contextmanager
def _bound(frames):
    from core.frame_storage import scratch_directory
    from core.source_frames import select_frame_scratch
    with scratch_directory():
        select_frame_scratch(frames)
        yield


def _processed(source, counter):
    def processor(image):
        counter.append(1)
        return np.array(image, copy=True)
    return process_frame(source, processor)


def test_source_frame_decodes_once_per_scope(tmp_path, monkeypatch):
    frame = _source(tmp_path)
    calls = []
    from core import image_loader
    real = image_loader.decode_image

    def counted(*args, **kwargs):
        calls.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(image_loader, 'decode_image', counted)
    SOURCE_CACHE.clear()
    with cache_module.render_scope([frame]) as cache:
        with _bound([frame]):
            first = frame.full_resolution()
            SOURCE_CACHE.clear()      # the disk cache must be the only reuse
            second = frame.full_resolution()
    assert len(calls) == 1
    assert np.array_equal(np.asarray(first), np.asarray(second))
    assert second.flags.writeable is False
    assert cache_module.current() is None


def test_openfocus_alignment_reuses_cache_without_filling_it_on_deep_stacks(tmp_path, monkeypatch):
    from core import image_loader
    from core.registration import ImageRegistration

    first = _source(tmp_path, 'first.png')
    last = _source(tmp_path, 'last.png', value=57)
    frames = [first, last]
    monkeypatch.setattr(cache_module, 'RETAINED_FRAME_LIMIT_BYTES', first.nbytes)
    decode = image_loader.decode_image
    reads = []

    def counted(path, **options):
        reads.append(path)
        return decode(path, **options)

    monkeypatch.setattr(image_loader, 'decode_image', counted)
    with cache_module.render_scope(frames) as cache, _bound(frames):
        first.full_resolution()
        registration = ImageRegistration('openfocus', defer_warps=True,
            parameters={'max_shift_ratio': 0.0, 'magnification': 0.0})
        aligned = registration.process(frames, thread_count=1)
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


def test_processed_frame_runs_processor_once(tmp_path):
    counter = []
    processed = _processed(_source(tmp_path), counter)
    SOURCE_CACHE.clear()
    with cache_module.render_scope([processed]):
        first = processed.full_resolution()
        second = processed.full_resolution()
    assert len(counter) == 1
    assert np.array_equal(np.asarray(first), np.asarray(second))


def test_cache_is_visible_to_producer_threads(tmp_path):
    counter = []
    processed = _processed(_source(tmp_path), counter)
    with cache_module.render_scope([processed]):
        results = []

        def work():
            results.append(processed.full_resolution())

        thread = threading.Thread(target=work)
        thread.start()
        thread.join()
        main = processed.full_resolution()
    assert len(counter) == 1
    assert np.array_equal(np.asarray(main), np.asarray(results[0]))


def test_cache_returns_read_only_views(tmp_path):
    counter = []
    processed = _processed(_source(tmp_path), counter)
    with cache_module.render_scope([processed]):
        image = processed.full_resolution()
        assert image.flags.writeable is False
        with pytest.raises(ValueError):
            image[0, 0] = 0


def test_source_frame_keeps_ram_fallback_when_disk_cache_is_disabled(tmp_path, monkeypatch):
    frame = _source(tmp_path)
    calls = []
    from core import image_loader
    real = image_loader.decode_image

    def counted(*args, **kwargs):
        calls.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(image_loader, 'decode_image', counted)
    monkeypatch.setattr(cache_module, '_frame_need', lambda frames: 1 << 60)
    SOURCE_CACHE.clear()
    with cache_module.render_scope([frame]) as cache:
        with _bound([frame]):
            frame.full_resolution()
            frame.full_resolution()
    assert cache.enabled is False
    assert len(calls) == 1


def test_source_frame_keeps_ram_fallback_when_cache_write_fails(tmp_path, monkeypatch):
    frame = _source(tmp_path)
    calls = []
    from core import image_loader
    real = image_loader.decode_image

    def counted(*args, **kwargs):
        calls.append(args)
        return real(*args, **kwargs)

    def refuse(*_args, **_kwargs):
        raise OSError('scratch unavailable')

    monkeypatch.setattr(image_loader, 'decode_image', counted)
    monkeypatch.setattr(frame_storage, 'store_frame', refuse)
    SOURCE_CACHE.clear()
    with cache_module.render_scope([frame]) as cache:
        with _bound([frame]):
            frame.full_resolution()
            assert cache.degraded is True
            frame.full_resolution()
    assert len(calls) == 1


def test_programming_error_is_not_swallowed(tmp_path, monkeypatch):
    frame = _source(tmp_path)

    def broken(*_args, **_kwargs):
        raise ValueError('implementation error')

    monkeypatch.setattr(frame_storage, 'store_frame', broken)
    SOURCE_CACHE.clear()
    with cache_module.render_scope([frame]) as cache:
        with _bound([frame]):
            with pytest.raises(ValueError):
                frame.full_resolution()
            assert cache.degraded is False


def test_put_admission_failure_degrades_without_raising(tmp_path, monkeypatch):
    frame = _source(tmp_path)
    calls = []
    from core import image_loader
    real_decode = image_loader.decode_image

    def counted(*args, **kwargs):
        calls.append(args)
        return real_decode(*args, **kwargs)

    real_admit = frame_storage.require_disk_space
    state = {'calls': 0}

    def flaky(size, directory=None):
        state['calls'] += 1
        if state['calls'] >= 2:
            raise frame_storage.ScratchSpaceError(directory, size, 0)
        return real_admit(size, directory)

    monkeypatch.setattr(image_loader, 'decode_image', counted)
    monkeypatch.setattr(frame_storage, 'require_disk_space', flaky)
    SOURCE_CACHE.clear()
    with cache_module.render_scope([frame]) as cache:
        with _bound([frame]):
            frame.full_resolution()      # plan admits, put admission fails
            assert cache.degraded is True
            frame.full_resolution()      # RAM fallback, no second decode
    assert len(calls) == 1


def test_low_available_space_disables_cache_but_allows_pipeline_staging(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from core.frame_storage import is_mapped_frame
    from core.source_frames import materialize_frames

    source = _source(tmp_path)
    limit = 128 * 1024
    usage = SimpleNamespace(total=10 ** 12, used=10 ** 12 - limit, free=limit)

    def fake_space(directory):
        return usage, 0, limit

    monkeypatch.setattr(frame_storage, '_space', fake_space)
    SOURCE_CACHE.clear()
    with cache_module.render_scope([source]) as cache:
        with _bound([source]):
            # The chosen volume only has room for the pipeline, not for the
            # cache's mandatory reserve: the cache must disable itself.
            pixels = source.full_resolution()
            assert pixels.shape == source.shape
            assert cache.enabled is False

            # Necessary pipeline staging underneath that volume still fits;
            # the cache has not consumed it.
            derived = _processed(source, [])
            staged = materialize_frames([derived], prefer_ram=False)
            assert len(staged) == 1
            assert is_mapped_frame(staged[0])
    assert cache.enabled is False
    assert cache.closed is True


def test_derived_frame_grows_budget_beyond_initial_need(tmp_path):
    from core.frame_storage import scratch_directory
    from core.source_frames import select_frame_scratch
    source = _source(tmp_path)
    counter = []
    with cache_module.render_scope([source]) as cache:
        with scratch_directory():
            select_frame_scratch([source])
            source.full_resolution()
            inner = cache._cache
            initial_budget = inner.budget
            derived = _processed(source, counter)   # created after planning
            derived.full_resolution()
            assert cache.enabled
            assert cache.degraded is False
            assert inner.budget > initial_budget
            assert inner._used > initial_budget
            derived.full_resolution()
    assert len(counter) == 1


def test_source_fingerprint_change_rejects_cached_copy(tmp_path):
    frame = _source(tmp_path)
    with cache_module.render_scope([frame]) as cache:
        with _bound([frame]):
            frame.full_resolution()
            assert cache.enabled
            # Explicit nanosecond stamp: os.utime(path, None) can round to the
            # same coarse timestamp on Windows and leave the fingerprint
            # unchanged.
            stamp = int(frame.fingerprint[1]) + 10_000_000_000
            os.utime(frame.path, ns=(stamp, stamp))
            with pytest.raises(OSError):
                cache.get(frame)


def test_cache_refuses_when_storage_volume_changes(tmp_path, monkeypatch):
    frame = _source(tmp_path)
    with cache_module.render_scope([frame]) as cache:
        with _bound([frame]):
            frame.full_resolution()
            assert cache.enabled
            other = tmp_path / "other"
            other.mkdir()
            monkeypatch.setattr(frame_storage, "storage_directory",
                                lambda: str(other))
            derived = _processed(frame, [])
            derived.full_resolution()
            assert cache.degraded is True


def test_scope_disables_when_budget_cannot_cover_working_set(tmp_path, monkeypatch):
    counter = []
    processed = _processed(_source(tmp_path), counter)
    monkeypatch.setattr(cache_module, '_frame_need', lambda frames: 1 << 60)
    with cache_module.render_scope([processed]) as cache:
        processed.full_resolution()
        assert cache.enabled is False
        processed.full_resolution()
    assert len(counter) == 2


def test_store_failure_degrades_without_raising(tmp_path, monkeypatch):
    counter = []
    processed = _processed(_source(tmp_path), counter)

    def refuse(*_args, **_kwargs):
        raise OSError('scratch unavailable')

    monkeypatch.setattr(frame_storage, 'store_frame', refuse)
    with cache_module.render_scope([processed]) as cache:
        processed.full_resolution()
        assert cache.degraded is True
        processed.full_resolution()
    assert len(counter) == 2


def test_scope_closes_and_clears_entries(tmp_path):
    counter = []
    processed = _processed(_source(tmp_path), counter)
    with cache_module.render_scope([processed]) as cache:
        processed.full_resolution()
        inner = cache._cache
        assert inner is not None and inner._entries
    assert cache.closed is True
    assert inner.closed is True
    assert not inner._entries
    assert cache_module.current() is None


def test_transform_frame_is_cached_by_identity(tmp_path):
    source = _source(tmp_path)
    transformed = transform_frame(source, 'flip', code=1)
    counter = []
    processed = _processed(transformed, counter)
    with cache_module.render_scope([processed]):
        first = processed.full_resolution()
        second = processed.full_resolution()
    assert len(counter) == 1
    assert np.array_equal(np.asarray(first), np.asarray(second))


def _count_hashes(monkeypatch):
    from core import openfocus_alignment as alignment
    hashed = []
    real = alignment._hash_pixels

    def counted(image, should_cancel):
        hashed.append(image)
        return real(image, should_cancel)

    monkeypatch.setattr(alignment, '_hash_pixels', counted)
    return hashed


def test_cached_pixels_are_hashed_once_per_scope(tmp_path, monkeypatch):
    import hashlib
    from core.openfocus_alignment import _pixel_digest
    frame = _source(tmp_path)
    hashed = _count_hashes(monkeypatch)
    with cache_module.render_scope([frame]):
        with _bound([frame]):
            first = frame.full_resolution()
            digest = _pixel_digest(first, None)
            SOURCE_CACHE.clear()
            second = frame.full_resolution()      # another view of the stored entry
            assert second is not first
            assert _pixel_digest(second, None) == digest
            assert _pixel_digest(first, None) == digest
    assert len(hashed) == 1
    assert digest == hashlib.sha256(np.full((8, 10, 3), 32, np.uint8).tobytes()).hexdigest()


def test_other_arrays_are_hashed_every_time(tmp_path, monkeypatch):
    import cv2
    from core.openfocus_alignment import _pixel_digest
    path = tmp_path / 'gradient.png'
    pixels = np.arange(8 * 10 * 3, dtype=np.uint8).reshape(8, 10, 3)
    cv2.imwrite(str(path), pixels)
    frame = scan_source(str(path))[0]
    hashed = _count_hashes(monkeypatch)
    with cache_module.render_scope([frame]):
        with _bound([frame]):
            cached = frame.full_resolution()
            digest = _pixel_digest(cached, None)
            assert len(hashed) == 1
            # Same shape and memory, but not the stored layout or extent.
            others = [np.array(cached), cached[::-1], cached[:, ::-1], cached[1:],
                      cached[:, :, :1], pixels]
            for count, other in enumerate(others, 1):
                assert _pixel_digest(other, None) == _pixel_digest(other, None)
                assert len(hashed) == 1 + 2 * count
            assert _pixel_digest(cached[::-1], None) != digest
            assert _pixel_digest(np.array(cached), None) == digest


def test_digest_is_not_remembered_outside_its_scope(tmp_path, monkeypatch):
    from core.openfocus_alignment import _pixel_digest
    frame = _source(tmp_path)
    hashed = _count_hashes(monkeypatch)
    image = np.full((8, 10, 3), 32, np.uint8)
    assert _pixel_digest(image, None) == _pixel_digest(image, None)
    assert len(hashed) == 2                        # no scope: nothing is remembered
    with cache_module.render_scope([frame]) as cache:
        # Before the job binds a scratch volume the scope stays dormant, and a
        # digest request must not plan it.
        assert _pixel_digest(image, None) == _pixel_digest(image, None)
        assert len(hashed) == 4 and cache.enabled is False
        with _bound([frame]):
            cached = frame.full_resolution()
            digest = _pixel_digest(cached, None)
            assert _pixel_digest(cached, None) == digest
            assert len(hashed) == 5
            inner = cache._cache
    assert not inner._digests
    assert _pixel_digest(cached, None) == digest   # closed scope: hashed again
    assert len(hashed) == 6


def test_cancelled_hash_is_not_remembered(tmp_path, monkeypatch):
    from core.openfocus_alignment import _pixel_digest
    from core.registration import RegistrationCancelled
    frame = _source(tmp_path)
    hashed = _count_hashes(monkeypatch)
    with cache_module.render_scope([frame]):
        with _bound([frame]):
            cached = frame.full_resolution()
            checks = iter((False, False, True))
            with pytest.raises(RegistrationCancelled):
                _pixel_digest(cached, lambda: next(checks))
            digest = _pixel_digest(cached, None)
            assert _pixel_digest(cached, None) == digest
    assert len(hashed) == 2                        # the cancelled attempt and one full hash


def test_remembered_digest_still_rejects_a_mismatched_fingerprint(tmp_path, monkeypatch):
    from core.openfocus_alignment import SourceFingerprint, _pixel_digest
    frame = _source(tmp_path)
    hashed = _count_hashes(monkeypatch)
    with cache_module.render_scope([frame]):
        with _bound([frame]):
            cached = frame.full_resolution()
            digest = _pixel_digest(cached, None)
            SourceFingerprint(cached.shape, cached.dtype.str, digest).validate_pixels(cached)
            with pytest.raises(ValueError, match='source pixels changed'):
                SourceFingerprint(cached.shape, cached.dtype.str, '0' * 64).validate_pixels(cached)
    assert len(hashed) == 1


def test_cached_tile_does_not_need_room_for_another_full_decode(tmp_path, monkeypatch):
    from core import resource_policy
    from core.source_frames import resolve_region
    frame = _source(tmp_path)
    with cache_module.render_scope([frame]), _bound([frame]):
        pixels = frame.full_resolution()
        def only_tile_fits(size, *args, **kwargs):
            if size > 12:
                raise resource_policy.ResourceLimitError('Only the tile fits')
        monkeypatch.setattr(resource_policy, 'require_memory', only_tile_fits)
        tile = resolve_region(frame, 1, 2, 2, 2)
        np.testing.assert_array_equal(tile, pixels[2:4, 1:3])
        assert not np.shares_memory(tile, pixels)


def test_cached_materialized_snapshot_retains_original_identity(tmp_path):
    from core.source_frames import materialize_for_repeated_access, crop_frame
    source = _source(tmp_path)
    snapshot = materialize_for_repeated_access([source], required=True)[0]
    crop = crop_frame(snapshot, 0, 0, 4, 4)
    # Staging a crop of prepared pixels must carry the original fingerprint
    # through a second snapshot, including after a cache hit.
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
    from core.registration import RegistrationCancelled
    cancelled = []
    def store(image, **kwargs):
        cancelled.append(True)
        return image.copy()
    monkeypatch.setattr(frame_storage, 'store_frame', store)
    cache = cache_module.ResolutionCache(1000)
    with pytest.raises(RegistrationCancelled):
        cache.put(object(), np.zeros((2, 2), np.uint8), should_cancel=lambda: bool(cancelled))
    assert cache._used == 0 and not cache._entries


@pytest.mark.parametrize('method', ['openfocus_a', 'openfocus_c'])
def test_whole_cpu_fusion_reuses_existing_snapshots_without_new_writes(tmp_path, monkeypatch, method):
    from core.multi_focus_fusion import MultiFocusFusion
    from utils.performance_profile import PerformanceProfile, active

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
                          lambda *args, **kwargs: pytest.fail('single-pass source retained in RAM'))
            actual = MultiFocusFusion(**options).fuse(frames, thread_count=1)
        np.testing.assert_array_equal(actual, expected)
        assert scope.get(frames[1]) is None
        np.testing.assert_array_equal(frames[1].full_resolution(), eager[1])
        np.testing.assert_array_equal(scope.get(frames[1]), eager[1])
    counts = profile.report('completed')['cache']['by_kind']['source']
    assert counts['puts'] == 2 and counts['hits'] >= 2


def _digest_counter():
    computations = []
    return computations, (lambda: computations.append(1) or 'digest')


def test_scope_file_digest_is_remembered_only_while_the_file_generation_is_unchanged(
        tmp_path, monkeypatch):
    from core import source_frames

    frame = _source(tmp_path)
    generation = [('identity', 'change-time', 1)]
    computations, compute = _digest_counter()
    monkeypatch.setattr(source_frames, '_file_generation_at', lambda path: generation[0])
    with cache_module.render_scope([frame]):
        assert cache_module.file_digest(frame, compute) == 'digest'
        assert cache_module.file_digest(frame, compute) == 'digest'
        assert len(computations) == 1
        # A rewrite, replacement or timestamp reset moves the generation.
        generation[0] = ('identity', 'change-time', 2)
        assert cache_module.file_digest(frame, compute) == 'digest'
        assert len(computations) == 2
    # A closed scope remembers nothing.
    assert cache_module.file_digest(frame, compute) == 'digest'
    assert len(computations) == 3


def test_scope_file_digest_hashes_every_time_without_a_file_generation(tmp_path, monkeypatch):
    from core import source_frames

    frame = _source(tmp_path)
    monkeypatch.setattr(source_frames, '_file_generation_at', lambda path: None)
    computations, compute = _digest_counter()
    with cache_module.render_scope([frame]):
        for _ in range(3):
            assert cache_module.file_digest(frame, compute) == 'digest'
    assert len(computations) == 3


def test_scope_file_digest_never_remembers_a_read_during_a_change(tmp_path, monkeypatch):
    from core import source_frames

    frame = _source(tmp_path)
    # The file changes while its first digest is read, then stays as it is.
    probes = iter([(1,), (2,), (2,), (2,), (2,)])
    monkeypatch.setattr(source_frames, '_file_generation_at', lambda path: next(probes))
    computations, compute = _digest_counter()
    with cache_module.render_scope([frame]):
        assert cache_module.file_digest(frame, compute) == 'digest'
        assert cache_module.file_digest(frame, compute) == 'digest'
        assert len(computations) == 2
        assert cache_module.file_digest(frame, compute) == 'digest'
        assert len(computations) == 2


def test_file_digest_outside_a_scope_is_always_computed(tmp_path):
    computations, compute = _digest_counter()
    assert cache_module.current() is None
    assert cache_module.file_digest(_source(tmp_path), compute) == 'digest'
    assert cache_module.file_digest(_source(tmp_path, 'b.png'), compute) == 'digest'
    assert len(computations) == 2


def test_cache_ignores_ndarray_keys_and_preserves_cancellation(tmp_path):
    from core.registration import RegistrationCancelled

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

            with pytest.raises(RegistrationCancelled):
                scope.get(arr, should_cancel=lambda: True)
            with pytest.raises(RegistrationCancelled):
                scope.put(arr, arr, should_cancel=lambda: True)

    disk = cache_module.ResolutionCache(frame.nbytes)
    try:
        assert disk.get(arr) is None
        assert disk.put(arr, arr) is None
        with pytest.raises(RegistrationCancelled):
            disk.get(arr, should_cancel=lambda: True)
        with pytest.raises(RegistrationCancelled):
            disk.put(arr, arr, should_cancel=lambda: True)
    finally:
        disk.close()
