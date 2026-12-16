"""Host-staging accounting, bounded prefetch windows, and multi-worker decode budgets.

These tests pin the OpenFocus GPU/CPU prefetch contracts: per-slot staging must
reflect the real decode peak (no multi-fold inflation), the prefetch window must
scale with cores and budget yet stay under a hard 1 GiB in-flight ceiling, the
ping-pong upload must survive a one-slot trade instead of collapsing to
synchronous uploads, and the parallel prefetch iterator must stay ordered,
cancel cleanly, and charge its decode ledger accurately.
"""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from core import resource_policy
from core.registration import RegistrationCancelled
from core.source_frames import SourceFrame, frame_resolution_bytes
from fusion_methods import _frame_prefetch
from fusion_methods._openfocus_gpu_base import (
    _compute_ping_pong,
    _gf_source_staging_bytes,
    _source_staging_bytes_common,
)

_GIB = 1024 ** 3
_MIB = 1024 ** 2
_8K_SHAPE = (5010, 7634, 3)  # 8K-class stack: ~115 MB of uint8 pixels per frame


def _patch_cpus(monkeypatch, count):
    monkeypatch.setattr(_frame_prefetch.os, 'cpu_count', lambda: count)


def _patch_decode_budget(monkeypatch, budget=1 << 40):
    monkeypatch.setattr(resource_policy, 'probe_memory',
                        lambda *a, **kw: resource_policy.ResourceSnapshot(available_ram=64 * _GIB, total_ram=64 * _GIB))
    monkeypatch.setattr(resource_policy, 'available_decode_budget', lambda snapshot: budget)


def _lazy_8k_frame(tmp_path):
    """A lazy JPEG-class 8K source: decode peak lives in the resolution estimate."""
    path = tmp_path / 'stack_0008K.jpg'
    path.write_bytes(b'\x00' * (1 << 20))
    return SourceFrame(str(path), 0, _8K_SHAPE, np.dtype(np.uint8), None, ('fp', 0),
                       _jpeg_components=3, _jpeg_single_scan=True)


# --- Per-slot staging accounting ---------------------------------------------

def test_source_staging_is_one_buffer_for_contiguous_uint8():
    frame = np.zeros((37, 53, 3), np.uint8)
    assert _source_staging_bytes_common(frame, False, 0) == frame.nbytes


def test_source_staging_is_one_buffer_for_contiguous_uint16():
    frame = np.zeros((37, 53, 3), np.uint16)
    assert _source_staging_bytes_common(frame, False, 0) == frame.nbytes


def test_source_staging_adds_only_the_conversion_copy_for_float64():
    frame = np.zeros((101, 97, 3), np.float64)
    # The decoded buffer plus exactly one float32 conversion copy.
    assert _source_staging_bytes_common(frame, False, 0) == frame.nbytes + frame.size * 4


def test_source_staging_for_resized_frame_adds_only_the_resized_output():
    frame = np.zeros((101, 97, 3), np.uint8)
    resized = 64 * 48 * 3 * 12
    assert _source_staging_bytes_common(frame, True, resized) == frame.nbytes + resized


def test_source_staging_for_lazy_8k_frame_has_no_packing_inflation(tmp_path):
    frame = _lazy_8k_frame(tmp_path)
    resolution = frame_resolution_bytes(frame)
    staging = _source_staging_bytes_common(frame, False, 0)
    # The resolution estimate already carries the decoded buffer, so a uint8
    # slot adds nothing on top; the old formula stacked packed + dtype bytes
    # over it and reached ~4x the frame size.
    assert staging == resolution
    assert resolution < 2.1 * frame.nbytes
    assert staging < 1.5 * _GIB  # fits a realistic laptop budget with room to spare


def test_gf_source_staging_delegates_to_the_common_accounting():
    frame = np.zeros((37, 53, 3), np.uint8)
    shape = (37, 53, 3)
    assert _gf_source_staging_bytes(frame, shape, None) == _source_staging_bytes_common(frame, False, 37 * 53 * 3 * 12)
    assert _gf_source_staging_bytes(frame, (20, 25, 3), (25, 20)) == _source_staging_bytes_common(frame, True, 20 * 25 * 3 * 12)


# --- Bounded prefetch window ---------------------------------------------------

def test_prefetch_window_scales_to_six_slots_for_8k_on_16_cores(monkeypatch):
    _patch_cpus(monkeypatch, 16)
    _patch_decode_budget(monkeypatch)
    frame_bytes = _8K_SHAPE[0] * _8K_SHAPE[1] * _8K_SHAPE[2]  # ~110 MiB decoded
    slots = _frame_prefetch.prefetch_window(4 * _GIB, 0, frame_bytes, 273)
    assert slots == 6
    assert slots * frame_bytes <= _GIB  # the hard in-flight ceiling holds


def test_prefetch_window_scales_to_four_slots_at_decode_peak(monkeypatch):
    _patch_cpus(monkeypatch, 16)
    _patch_decode_budget(monkeypatch)
    frame_bytes = 225 * _MIB  # 8K decode-peak class per slot
    slots = _frame_prefetch.prefetch_window(4 * _GIB, 0, frame_bytes, 273)
    assert slots == 4  # 1 GiB ceiling / 225 MiB per slot
    assert slots * frame_bytes <= _GIB


def test_prefetch_window_shrinks_under_tight_budgets(monkeypatch):
    _patch_cpus(monkeypatch, 16)
    _patch_decode_budget(monkeypatch)
    frame_bytes = 110 * _MIB
    # ~200 MiB of headroom affords exactly one decoded frame.
    assert _frame_prefetch.prefetch_window(1200 * _MIB, 1000 * _MIB, frame_bytes, 273) == 1
    # Below one frame of headroom the window collapses to zero.
    assert _frame_prefetch.prefetch_window(1100 * _MIB, 1000 * _MIB, frame_bytes, 273) == 0
    # Degenerate inputs never allocate a slot.
    assert _frame_prefetch.prefetch_window(4 * _GIB, 0, frame_bytes, 1) == 0
    assert _frame_prefetch.prefetch_window(4 * _GIB, 0, 0, 10) == 0


def test_prefetch_window_respects_thread_and_slot_caps(monkeypatch):
    _patch_cpus(monkeypatch, 16)
    _patch_decode_budget(monkeypatch)
    frame_bytes = 10 * _MIB
    assert _frame_prefetch.prefetch_window(4 * _GIB, 0, frame_bytes, 273, thread_count=1) == 0
    assert _frame_prefetch.prefetch_window(4 * _GIB, 0, frame_bytes, 273, thread_count=2) == 1
    assert _frame_prefetch.prefetch_window(4 * _GIB, 0, frame_bytes, 273, max_slots=3) == 3


def test_prefetch_window_scales_bounded_on_high_core_high_ram(monkeypatch):
    _patch_cpus(monkeypatch, 32)
    _patch_decode_budget(monkeypatch)
    frame_bytes = _8K_SHAPE[0] * _8K_SHAPE[1] * _8K_SHAPE[2]  # ~110 MiB decoded
    # High-core (>= 20) with >= 8 GiB headroom widens the window to 10 slots,
    # still bounded by the 2 GiB in-flight ceiling.
    slots = _frame_prefetch.prefetch_window(32 * _GIB, 0, frame_bytes, 273)
    assert slots == 10
    assert slots * frame_bytes <= 2 * _GIB
    # Tight headroom (< 8 GiB) keeps the high-core scaling off: 6 slots, 1 GiB.
    slots = _frame_prefetch.prefetch_window(4 * _GIB, 0, frame_bytes, 273)
    assert slots == 6
    assert slots * frame_bytes <= _GIB
    # Below 20 cores the scaling stays off even with ample headroom.
    _patch_cpus(monkeypatch, 16)
    slots = _frame_prefetch.prefetch_window(32 * _GIB, 0, frame_bytes, 273)
    assert slots == 6
    assert slots * frame_bytes <= _GIB
    # An explicit max_slots overrides the high-core widening.
    _patch_cpus(monkeypatch, 32)
    assert _frame_prefetch.prefetch_window(32 * _GIB, 0, frame_bytes, 273, max_slots=4) == 4


# --- Ping-pong admission -------------------------------------------------------

def _device(unified=False):
    return SimpleNamespace(host_unified_memory=unified)


def test_compute_ping_pong_trades_one_slot_to_stay_double_buffered(monkeypatch):
    _patch_cpus(monkeypatch, 16)
    _patch_decode_budget(monkeypatch)
    # Full window (4 slots) leaves no room for the second upload buffer;
    # trading one slot must keep the overlapped upload alive.
    budget, slots, ping_pong = _compute_ping_pong(_device(), 5, 100, 350, 10_000, 1000, 0, 100)
    assert budget == 1000 and ping_pong and slots == 3


def test_compute_ping_pong_keeps_the_full_window_when_upload_fits(monkeypatch):
    _patch_cpus(monkeypatch, 16)
    _patch_decode_budget(monkeypatch)
    budget, slots, ping_pong = _compute_ping_pong(_device(), 5, 100, 100, 10_000, 1000, 0, 100)
    assert budget == 1000 and ping_pong and slots == 4


def test_compute_ping_pong_unified_memory_trades_one_slot(monkeypatch):
    _patch_cpus(monkeypatch, 16)
    _patch_decode_budget(monkeypatch)
    # Unified memory: the workspace comes out of the host budget and the
    # upload buffer is charged twice (device slot + unified copy).
    budget, slots, ping_pong = _compute_ping_pong(_device(unified=True), 5, 100, 200, 5000, 1000, 0, 100)
    assert budget == 900 and ping_pong and slots == 3


def test_compute_ping_pong_declines_when_the_device_cannot_hold_uploads(monkeypatch):
    _patch_cpus(monkeypatch, 16)
    _patch_decode_budget(monkeypatch)
    budget, slots, ping_pong = _compute_ping_pong(_device(), 5, 2000, 350, 1000, 1000, 0, 100)
    assert budget == 1000 and not ping_pong and slots == 4
    # Disabled admission never opens a window.
    assert _compute_ping_pong(_device(), 5, 100, 100, 10_000, 1000, 0, 100, enabled=False) == (1000, 0, False)


# --- Parallel prefetch iteration ------------------------------------------------

def test_iter_prefetched_runs_workers_in_parallel_and_keeps_order(monkeypatch):
    _patch_cpus(monkeypatch, 16)
    items = list(range(8))
    active = peak = 0
    lock = threading.Lock()

    def prepare(idx, item, cancelled):
        nonlocal active, peak
        assert not cancelled()
        time.sleep(((7 - idx) % 4) * 0.01)  # completion order differs from issue order
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.02)
        with lock:
            active -= 1
        return f"item-{item}"

    got = list(_frame_prefetch._iter_prefetched(items, prepare, enabled=True, max_in_flight=4))
    assert got == [(i, f"item-{i}") for i in items]
    assert peak >= 2  # decode workers genuinely overlap


def test_iter_prefetched_charges_item_bytes_to_the_decode_ledger():
    item_bytes = 64 * _MIB
    observed = []

    def prepare(idx, item, cancelled):
        observed.append(resource_policy._inflight_decode_bytes())
        return item

    got = list(_frame_prefetch._iter_prefetched(range(4), prepare, enabled=True,
                                                max_in_flight=2, item_bytes=item_bytes))
    assert got == [(i, i) for i in range(4)]
    assert max(observed) >= item_bytes
    assert resource_policy._inflight_decode_bytes() == 0


def test_iter_prefetched_cancel_and_close_leave_no_threads():
    before = threading.active_count()
    cancel_flag = False

    def slow(idx, item, cancelled):
        if idx == 1:
            time.sleep(0.05)
        return item

    with pytest.raises(RegistrationCancelled):
        it = _frame_prefetch._iter_prefetched(range(10), slow, enabled=True,
                                              should_cancel=lambda: cancel_flag)
        assert next(it) == (0, 0)
        cancel_flag = True
        next(it)
    assert threading.active_count() <= before

    it_early = _frame_prefetch._iter_prefetched(range(6), lambda idx, item, _c: item, enabled=True)
    assert next(it_early) == (0, 0)
    it_early.close()
    assert threading.active_count() <= before