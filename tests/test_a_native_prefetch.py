"""Native OpenFocus A prefetch across memory, cancellation and threading boundaries."""
import threading

import numpy as np
import pytest
import tifffile

from core._native import native_available
from core.registration import RegistrationCancelled
from core.source_frames import scan_source
from fusion_methods import _frame_prefetch as prefetch_mod
from fusion_methods import openfocus_a as oa

SHAPE = (512, 512)  # band_count 4 -> row_workers >= 3 with 4 threads
RADIUS, BAND, THREADS, NFRAMES = 8, 128, 4, 6

pytestmark = pytest.mark.skipif(
    not native_available(), reason="OpenFocus A native kernel unavailable")


def _stack(tmp_path, dtype, name):
    rng = np.random.default_rng(7)
    high = 255 if dtype is np.uint8 else 65535
    paths = []
    for i in range(NFRAMES):
        img = rng.integers(0, high + 1, SHAPE + (3,)).astype(dtype)
        path = tmp_path / f"{name}_{i:02d}.tif"
        tifffile.imwrite(str(path), img)
        paths.append(str(path))
    return paths


def _sources(paths):
    frames = []
    for path in paths:
        frames.extend(scan_source(path))
    return frames


def _run(frames, should_cancel=None):
    result = oa._try_native_hard_a(frames, RADIUS, BAND, THREADS,
                                   oa._peak_decode_bytes(frames),
                                   should_cancel, None, None, None)
    assert result is not None
    return result


def _window_spy(monkeypatch, budget=None):
    real = prefetch_mod.prefetch_window
    seen = []

    def spy(**kw):
        value = real(**({**kw, "host_budget": budget} if budget is not None else kw))
        seen.append(value)
        return value

    monkeypatch.setattr(prefetch_mod, "prefetch_window", spy)
    return seen


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
def test_prefetch_matches_serial_with_resident_and_deferred_frames(tmp_path, monkeypatch, dtype):
    frames = _sources(_stack(tmp_path, dtype, 'sources'))
    resident = [oa.resolve_uncached(frame).copy() for frame in frames]
    expected = _run(resident)
    frames[1], frames[-2] = resident[1], resident[-2]
    monkeypatch.setattr(prefetch_mod.os, 'cpu_count', lambda: 4)
    with monkeypatch.context() as patch:
        seen = _window_spy(patch)
        np.testing.assert_array_equal(_run(frames), expected)
        assert seen == [2]
    with monkeypatch.context() as patch:
        seen = _window_spy(patch, budget=0)
        np.testing.assert_array_equal(_run(frames), expected)
        assert seen == [0]


def test_cancel_mid_window_propagates_and_recycles(tmp_path):
    frames = _sources(_stack(tmp_path, np.uint8, "u8c"))
    calls = {"n": 0}

    def cancel():
        calls["n"] += 1
        return calls["n"] > 6

    before = threading.active_count()
    with pytest.raises(RegistrationCancelled):
        _run(frames, should_cancel=cancel)
    assert threading.active_count() <= before


def test_window_active_off_main_thread(tmp_path, monkeypatch):
    frames = _sources(_stack(tmp_path, np.uint8, "u8w"))
    monkeypatch.setattr(prefetch_mod.os, 'cpu_count', lambda: 4)
    seen = _window_spy(monkeypatch)
    box = {}

    def go():
        box["result"] = _run(frames)

    thread = threading.Thread(target=go)
    thread.start()
    thread.join()
    assert seen and seen[0] >= 2
    assert (np.asarray(box["result"]) == np.asarray(_run(frames))).all()


def test_window_threads_recycled(tmp_path):
    frames = _sources(_stack(tmp_path, np.uint8, "u8r"))
    before = threading.active_count()
    _run(frames)
    assert threading.active_count() <= before


def test_prefetch_window_converges_under_inflight_budget(monkeypatch):
    from core import resource_policy as policy
    monkeypatch.setattr(prefetch_mod.os, 'cpu_count', lambda: 4)
    monkeypatch.setattr(policy, 'frame_ram_budget', lambda snap: 250 * 1024 * 1024)
    kwargs = dict(host_budget=64 * 1024 ** 3, host_staging=0,
                  frame_bytes=100 * 1024 * 1024, count=10)
    assert prefetch_mod.prefetch_window(**kwargs) == 2
    with policy.reserve_decode_bytes(150 * 1024 * 1024):
        assert prefetch_mod.prefetch_window(**kwargs) == 1
        with policy.reserve_decode_bytes(150 * 1024 * 1024):
            assert prefetch_mod.prefetch_window(**kwargs) == 1  # floor: never zero


def test_pool_reserves_item_bytes_in_ledger():
    from core import resource_policy as policy
    observed = []

    def prepare(idx, cancelled):
        observed.append(policy._inflight_decode_bytes())
        return idx

    items = list(prefetch_mod._iter_prefetched_indices(
        range(4), prepare, slots=2, item_bytes=50 * 1024 * 1024))
    assert [key for _, key in items] == [0, 1, 2, 3]
    assert max(observed) >= 50 * 1024 * 1024
    assert policy._inflight_decode_bytes() == 0