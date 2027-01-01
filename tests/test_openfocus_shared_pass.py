"""OpenFocus B's edge detail works on the photos that the merge reads, and looks for hot pixels in the background."""
import threading

import cv2
import numpy as np
import pytest

from core import resource_policy
from core.registration import ImageRegistration, RegistrationCancelled
from core.source_frames import SourceFrame, decoding_each_source_once, resolve_frame, scan_source
from fusion_methods import openfocus_bc
from fusion_methods._openfocus_gpu_base import GpuError
from tests.test_fixed_marks import _stack
from utils import sensor_cleanup
from utils._repaired_photos import RepairSearch, repaired_photos

COUNT = 7


@pytest.fixture
def photos(tmp_path):
    frames = []
    for index, photo in enumerate(_stack(COUNT, step=4)):
        path = str(tmp_path / f'{index}.png')
        assert cv2.imwrite(path, photo)
        frames.append(scan_source(path)[0])
    return ImageRegistration('openfocus', defer_warps=True).process(frames, thread_count=1)


@pytest.fixture
def stepped():
    from fusion_methods._openfocus_gpu_c import GpuC, SteppedC
    try:
        GpuC()
    except GpuError as exc:
        pytest.skip(f'needs an OpenCL GPU: {exc}')
    return SteppedC


@pytest.fixture
def later(monkeypatch):
    """The merges with OpenFocus C that ran on their own, after the merge with B."""
    calls, merge = [], openfocus_bc.openfocus_c_impl

    def watched(*args, **options):
        calls.append(args)
        return merge(*args, **options)
    monkeypatch.setattr(openfocus_bc, 'openfocus_c_impl', watched)
    return calls


def _render(photos, **options):
    return np.array(openfocus_bc.openfocus_b_impl(list(photos), edge_detail=True, **options))


def _searching():
    return [thread for thread in threading.enumerate() if thread.name.startswith('openfocus-repair')]


@pytest.fixture
def separate(photos, monkeypatch):
    """The picture of three passes, one after the other."""
    with monkeypatch.context() as patch:
        patch.setattr(openfocus_bc, '_search_repairs', lambda *_args: None)
        return _render(photos)


def test_one_pass_gives_the_picture_of_two(photos, stepped, separate, later):
    steps = []
    result = _render(photos, progress_callback=lambda done, total: steps.append((done, total)))
    np.testing.assert_array_equal(result, separate)
    assert not later and not _searching()
    done = [step for step, _total in steps]
    assert done == sorted(done) and steps[-1] == (steps[0][1],) * 2 and len({total for _step, total in steps}) == 1


@pytest.mark.parametrize('trouble', ['start', 'prepare', 'take', 'finish'])
def test_trouble_beside_the_merge_leaves_the_pass_for_later(photos, stepped, separate, later, monkeypatch, trouble):
    if trouble == 'start':
        def refuse(*_args, **_options):
            raise GpuError('full')
        monkeypatch.setattr(stepped, '__init__', refuse)
    elif trouble == 'prepare':
        prepare = stepped.prepare
        monkeypatch.setattr(stepped, 'prepare', lambda self, index, cancel: MemoryError() if index == 2 else prepare(self, index, cancel))
    elif trouble == 'take':
        take = stepped.take
        monkeypatch.setattr(stepped, 'take', lambda self, index, item: self._fail('lost') if index == 2 else take(self, index, item))
    else:
        monkeypatch.setattr(stepped, 'finish', lambda self: self._fail('lost'))
    steps = []
    np.testing.assert_array_equal(_render(photos, progress_callback=lambda done, total: steps.append((done, total))), separate)
    assert len(later) == 1
    done = [step for step, _total in steps]
    assert done == sorted(done) and steps[-1] == (3 * COUNT + 1,) * 2
    if trouble in ('prepare', 'take'):      # what is left shows while the second merge runs
        assert set(range(2 * COUNT, 3 * COUNT + 1)) <= set(done)


@pytest.mark.parametrize('lost', [1, COUNT - 1, None])
def test_progress_never_goes_back_when_the_shared_pass_fails(photos, separate, monkeypatch, lost):
    """Without a GPU: stand-ins for the merge on the device and for Method C beside it."""
    from fusion_methods import _openfocus_gpu, _openfocus_gpu_c

    class Merge:
        failed = False

        def __init__(self, *_args, **_options):
            pass

        def begin_merge(self, *_args):
            return True

        def resident_frame(self, *_args):
            pass

        def finish_merge(self, _result):
            raise GpuError('lost')

        def preview_sample(self):
            return None

        def end_merge(self):
            pass

    class Shared:
        item_bytes, running = 0, True

        def __init__(self, *_args):
            pass

        def prepare(self, _index, _cancel):
            return None

        def take(self, index, _item):
            self.running = self.running and index != lost

        def finish(self):
            return None

        def close(self):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            self.close()
    merge, steps = openfocus_bc.openfocus_c_impl, []
    monkeypatch.setattr(_openfocus_gpu, 'Merge', Merge)
    monkeypatch.setattr(_openfocus_gpu_c, 'SteppedC', Shared)
    monkeypatch.setattr(openfocus_bc, '_depth', lambda frames, shape, *_args, **_options: np.zeros(shape[:2], np.uint16))
    monkeypatch.setattr(openfocus_bc, '_depth_proxy_frames', lambda *_args, **_options: None)
    monkeypatch.setattr(openfocus_bc, 'openfocus_c_impl', lambda *args, **options: merge(*args, **{**options, 'use_gpu': False}))
    _render(photos, progress_callback=lambda done, total: steps.append((done, total)))
    done, total = [step for step, _total in steps], 3 * COUNT + 1
    assert done == sorted(done) and steps[-1] == (total, total)
    if lost is not None:
        assert max(done[:-1]) == total - 1 and len([step for step in done if step > COUNT + 2 * lost]) > COUNT - lost


def test_canceling_leaves_nothing_behind(photos, stepped, monkeypatch):
    take, seen = stepped.take, []

    def watched(self, index, item):
        seen.append(index)
        return take(self, index, item)
    monkeypatch.setattr(stepped, 'take', watched)
    with pytest.raises(RegistrationCancelled):
        _render(photos, should_cancel=lambda: len(seen) >= 2)
    assert len(seen) == 2 and not _searching()


def test_an_error_stops_the_search(photos, monkeypatch):
    started = threading.Event()

    def endless(_frames, should_cancel):
        started.set()
        while not should_cancel():
            threading.Event().wait(.005)
        raise RegistrationCancelled()

    def broken(*_args, **_options):
        assert started.wait(10)
        raise ValueError('broken')
    monkeypatch.setattr(sensor_cleanup, 'repair_persistent_defects', endless)
    monkeypatch.setattr(openfocus_bc, '_depth', broken)
    with pytest.raises(ValueError, match='broken'):
        _render(photos, use_gpu=False)
    assert not _searching()


def test_the_search_looks_again_when_memory_was_short(photos, monkeypatch):
    expected, real, calls = [resolve_frame(frame) for frame in repaired_photos(photos)], sensor_cleanup.repair_persistent_defects, []

    def first_refused(*args):
        calls.append(threading.current_thread().name)
        if len(calls) == 1:
            raise resource_policy.ResourceLimitError('full')
        return real(*args)
    monkeypatch.setattr(sensor_cleanup, 'repair_persistent_defects', first_refused)
    with RepairSearch(photos) as search:
        result = search.result()
    assert len(calls) == 2 and calls[1] == threading.current_thread().name
    for frame, wanted in zip(result, expected):
        np.testing.assert_array_equal(resolve_frame(frame), wanted)


def test_no_search_beside_the_depth_when_memory_is_short(photos, monkeypatch):
    monkeypatch.setattr(resource_policy, 'ram_budget', lambda _snapshot: photos[0].nbytes)
    assert openfocus_bc._search_repairs(photos, None, None) is None


def test_a_photo_and_its_repaired_copy_are_decoded_once(photos, monkeypatch):
    fixed, decode, decoded = repaired_photos(photos), SourceFrame._decode, []

    def watched(self, *args, **options):
        decoded.append(self.path)
        return decode(self, *args, **options)
    monkeypatch.setattr(SourceFrame, '_decode', watched)
    monkeypatch.setattr('core.source_frames.SOURCE_CACHE.get', lambda _key: None)
    plain = [np.array(resolve_frame(frame)) for frame in (photos[1], fixed[1])]
    assert len(decoded) == 2
    decoded.clear()
    with decoding_each_source_once():
        shared = [np.array(resolve_frame(frame)) for frame in (photos[1], fixed[1])]
    assert len(decoded) == 1 and (plain[0] != plain[1]).any()
    for one, other in zip(plain, shared):
        np.testing.assert_array_equal(one, other)
