"""Native/fallback parity and native-absent coverage for the live preview kernels."""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import math
import threading

import numpy as np
import pytest

import core._native as native_mod
import core.live_preview as lp


def _native_mode(monkeypatch, enabled: bool) -> None:
    if enabled and not lp._ensure_native():
        pytest.skip("Native extension is not built")
    monkeypatch.setattr(lp, "_ensure_native", lambda: enabled)


def _rng(seed: int = 20261228) -> np.random.Generator:
    return np.random.default_rng(seed)


def test_update_max_plane_native_matches_fallback(monkeypatch):
    rng = _rng()
    cur = rng.integers(0, 256, (9, 13), dtype=np.uint8)
    best = rng.integers(0, 256, (9, 13), dtype=np.uint8)
    win = rng.integers(-30000, 30000, (9, 13), dtype=np.int16)
    # Ties must not replace the incumbent winner.
    cur[:, :4] = best[:, :4]
    mask_u8 = np.empty(best.shape, dtype=np.uint8)
    mask_bool = mask_u8.view(bool)

    cur_n, best_n, win_n = cur.copy(), best.copy(), win.copy()
    _native_mode(monkeypatch, True)
    lp._update_max_plane(cur_n, best_n, win_n, 123, mask_u8, mask_bool)

    cur_f, best_f, win_f = cur.copy(), best.copy(), win.copy()
    _native_mode(monkeypatch, False)
    lp._update_max_plane(cur_f, best_f, win_f, 123, mask_u8, mask_bool)

    np.testing.assert_array_equal(best_n, best_f)
    np.testing.assert_array_equal(win_n, win_f)
    assert not np.any(win_f[:, :4] == 123)


def test_merge_max_chunks_native_matches_fallback(monkeypatch):
    rng = _rng(7)
    chunks = [
        (rng.integers(0, 256, (11, 15), dtype=np.uint8),
         rng.integers(-30000, 30000, (11, 15), dtype=np.int16),
         np.float32(1.5))
        for _ in range(4)
    ]
    # Equal values in later chunks must keep the earlier winner.
    chunks[1][0][:, :4] = chunks[0][0][:, :4]

    def copy_chunks():
        return [(v.copy(), i.copy(), s) for v, i, s in chunks]

    _native_mode(monkeypatch, True)
    best_v, best_i, total = lp._merge_max_chunks(copy_chunks())
    assert total is not None

    _native_mode(monkeypatch, False)
    fallback_v, fallback_i, fallback_total = lp._merge_max_chunks(copy_chunks())

    np.testing.assert_array_equal(best_v, fallback_v)
    np.testing.assert_array_equal(best_i, fallback_i)
    assert float(total) == float(fallback_total) == float(np.float32(6.0))


def test_gather_color_indexed_native_matches_fallback(monkeypatch):
    rng = _rng(11)
    stack = rng.integers(0, 256, (4, 13, 17, 3), dtype=np.uint8)
    indices = rng.integers(-2, stack.shape[0] + 2, (13, 17), dtype=np.int16)
    expected = stack[np.clip(indices, 0, stack.shape[0] - 1), np.arange(13)[:, None], np.arange(17)[None, :]]

    _native_mode(monkeypatch, True)
    native = lp._gather_color_indexed(stack, indices)
    _native_mode(monkeypatch, False)
    fallback = lp._gather_color_indexed(stack, indices)
    np.testing.assert_array_equal(native, expected)
    np.testing.assert_array_equal(fallback, expected)


def test_gather_color_continuous_native_matches_fallback(monkeypatch):
    rng = _rng(13)
    stack = rng.integers(0, 256, (4, 9, 11, 3), dtype=np.uint8)
    depth = np.empty((9, 11), dtype=np.float32)
    values = np.array([-0.5, 0.0, 0.25, 0.5, 0.75, 1.0, 1.1, 2.6, 3.0, 3.5, np.inf], dtype=np.float32)
    depth[:] = values[None, :]

    _native_mode(monkeypatch, True)
    native = lp._gather_color_continuous(stack, depth)
    _native_mode(monkeypatch, False)
    fallback = lp._gather_color_continuous(stack, depth)
    np.testing.assert_array_equal(native, fallback)


def test_gather_normalized_detail_native_matches_fallback(monkeypatch):
    rng = _rng(17)
    m, th, tw = 3, 13, 17
    ch, cw = 7, 9
    fine = rng.integers(0, 256, (m, th, tw, 3), dtype=np.uint8)
    coarse = rng.integers(0, 256, (m, ch, cw, 3), dtype=np.uint8)
    winner = rng.integers(-1, m + 1, (th, tw), dtype=np.int16)

    _native_mode(monkeypatch, True)
    native = lp._gather_normalized_detail_parallel(fine, coarse, winner, (th, tw))
    _native_mode(monkeypatch, False)
    fallback = lp._gather_normalized_detail_parallel(fine, coarse, winner, (th, tw))
    np.testing.assert_array_equal(native, fallback)


def _detail_top2_reference(d_sub: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    m, h, w = d_sub.shape
    best = np.zeros((h, w), dtype=np.uint16)
    second = np.zeros((h, w), dtype=np.uint16)
    winner = np.zeros((h, w), dtype=np.int16)
    for local_i in range(m):
        det = d_sub[local_i]
        take_best = det > best
        second = np.where(take_best, best, np.where(det > second, det, second))
        winner = np.where(take_best, np.int16(local_i), winner)
        best = np.where(take_best, det, best)
    return best, second, winner


def _run_b_detail_top2(monkeypatch, enabled: bool, detail_half: np.ndarray,
                       start: int = 0, end: int | None = None):
    if end is None:
        end = detail_half.shape[0] - 1
    _native_mode(monkeypatch, enabled)
    workers = 4
    session = object.__new__(lp.LivePreviewSession)
    session._lock = threading.RLock()
    session._closed = False
    session._compute_workers = workers
    session._b_detail_top2_cache = OrderedDict()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        session._pool = pool
        return session._b_detail_top2(start, end, detail_half, cancel_check=None)


def _detail_top2_cases() -> dict[str, np.ndarray]:
    rng = _rng(23)
    h, w = 9, 13
    ramp = np.arange(h * w, dtype=np.uint16).reshape(h, w)
    ties = np.zeros((6, h, w), dtype=np.uint16)
    ties[0], ties[1], ties[2], ties[3], ties[4], ties[5] = 10, 10, 4, 10, 4, 7
    ties[:, :2, :3] = 0
    ties[2:, 3, :] = 3
    ascending = np.stack([(i * 1000 + (ramp % 97) + 5).astype(np.uint16) for i in range(5)])
    descending = np.ascontiguousarray(ascending[::-1])
    single = (((ramp.astype(np.int32) * 37 + 11) % 65536).astype(np.uint16))[None]
    random_base = rng.integers(0, 65536, (9, h, w), dtype=np.uint16)
    storage = np.empty((random_base.shape[0] * 2, h, w), dtype=np.uint16)
    storage[::2] = random_base
    storage[1::2] = 65000
    strided = storage[::2]
    assert not strided.flags.c_contiguous
    return {
        "single_zero": np.zeros((1, h, w), dtype=np.uint16),
        "single_frame": single,
        "ties": ties,
        "ascending": ascending,
        "descending": descending,
        "multi_random": rng.integers(0, 65536, (7, 70, 67), dtype=np.uint16),
        "strided_axis0": strided,
    }


@pytest.mark.parametrize("case_name", [
    "single_zero", "single_frame", "ties", "ascending", "descending", "multi_random", "strided_axis0",
])
def test_detail_top2_native_matches_python_reference(monkeypatch, case_name):
    d_sub = _detail_top2_cases()[case_name]
    native = _run_b_detail_top2(monkeypatch, True, d_sub)
    fallback = _run_b_detail_top2(monkeypatch, False, d_sub)
    expected = _detail_top2_reference(d_sub)
    for got in (native, fallback):
        assert got[0].dtype == got[1].dtype == got[2].dtype == np.float32
        np.testing.assert_array_equal(got[0], expected[0].astype(np.float32))
        np.testing.assert_array_equal(got[1], expected[1].astype(np.float32))
        np.testing.assert_array_equal(got[2], expected[2].astype(np.float32))


def test_detail_top2_subrange_matches_reference(monkeypatch):
    rng = _rng(29)
    detail = rng.integers(0, 65536, (12, 8, 10), dtype=np.uint16)
    detail[5] = detail[4]  # tie across the subrange end boundary
    native = _run_b_detail_top2(monkeypatch, True, detail, 3, 9)
    fallback = _run_b_detail_top2(monkeypatch, False, detail, 3, 9)
    expected = _detail_top2_reference(detail[3:10])
    for got in (native, fallback):
        for actual, ref in zip(got, expected):
            np.testing.assert_array_equal(actual, ref.astype(np.float32))
    assert np.all((native[2] >= 0) & (native[2] <= 6))  # local index, not absolute frame index


def test_live_preview_helpers_keep_native_absent_fallback(monkeypatch):
    monkeypatch.setattr(native_mod, "load_native", lambda: None)
    monkeypatch.setattr(lp, "_NATIVE_STATE", 0)
    monkeypatch.setattr(lp, "_HAS_NATIVE", False)
    monkeypatch.setattr(lp, "_LP_KERNELS", {})

    assert lp._ensure_native() is False
    assert lp._LP_KERNELS == {}

    rng = _rng(19)
    cur = rng.integers(0, 256, (7, 11), dtype=np.uint8)
    best = np.full((7, 11), 10, dtype=np.uint8)
    win = np.full((7, 11), -1, dtype=np.int16)
    expected_best = np.maximum(best, cur)
    mask_u8 = np.empty(best.shape, dtype=np.uint8)
    lp._update_max_plane(cur, best, win, 9, mask_u8, mask_u8.view(bool))
    np.testing.assert_array_equal(best, expected_best)

    stack = rng.integers(0, 256, (3, 5, 6, 3), dtype=np.uint8)
    indices = np.array([[0, 2, -4, 1, 0, 2]] * 5, dtype=np.int16)
    np.testing.assert_array_equal(
        lp._gather_color_indexed(stack, indices),
        stack[np.clip(indices, 0, 2), np.arange(5)[:, None], np.arange(6)[None, :]],
    )


@pytest.mark.parametrize("num_threads", [1, 0])
def test_weber_contrast_f32_native_matches_reference(monkeypatch, num_threads):
    rng = _rng(31)
    shape = (260, 260) if num_threads == 0 else (37, 41)
    gray = rng.integers(0, 256, shape, dtype=np.uint8).astype(np.float32)
    fine = rng.integers(0, 256, shape, dtype=np.uint8).astype(np.float32)
    gray[:4] = fine[:4]  # zero-numerator tie case
    expected = np.abs(gray - fine) / (np.maximum(gray, fine) + np.float32(25.5))

    _native_mode(monkeypatch, True)
    out = np.empty(shape, dtype=np.float32)
    lp._LP_KERNELS["weber_contrast_f32"](gray, fine, out, num_threads=num_threads)
    np.testing.assert_array_equal(out, expected)


@pytest.mark.parametrize("num_threads", [1, 0])
def test_accumulate_max_f32_native_matches_reference(monkeypatch, num_threads):
    rng = _rng(37)
    shape = (260, 260) if num_threads == 0 else (33, 39)
    act = rng.standard_normal(shape, dtype=np.float32)
    sum_start = rng.standard_normal(shape, dtype=np.float32)
    best_start = rng.standard_normal(shape, dtype=np.float32)
    idx_start = rng.integers(-30000, 30000, shape, dtype=np.int16)
    # Equal values must not replace the incumbent best/index.
    act[:5] = best_start[:5]
    exp_sum = sum_start + act
    take = act > best_start
    exp_best = np.where(take, act, best_start)
    exp_idx = np.where(take, np.int16(123), idx_start)

    _native_mode(monkeypatch, True)
    sum_act, best_act, best_idx = sum_start.copy(), best_start.copy(), idx_start.copy()
    lp._LP_KERNELS["accumulate_max_f32"](
        act, sum_act, best_act, best_idx, 123, num_threads=num_threads
    )
    np.testing.assert_array_equal(sum_act, exp_sum)
    np.testing.assert_array_equal(best_act, exp_best)
    np.testing.assert_array_equal(best_idx, exp_idx)


def _run_b_compute_activity(monkeypatch, enabled: bool, g_sub: np.ndarray, radius: int = 8):
    _native_mode(monkeypatch, enabled)
    workers = 4
    session = object.__new__(lp.LivePreviewSession)
    session._lock = threading.RLock()
    session._closed = False
    session._compute_workers = workers
    with ThreadPoolExecutor(max_workers=workers) as pool:
        session._pool = pool
        return session._b_compute_activity(
            g_sub, radius, None, subsample_conf=True, contiguous_slice=False
        )


@pytest.mark.parametrize("case_name", ["small", "subsample_conf"])
def test_b_compute_activity_native_matches_fallback(monkeypatch, case_name):
    rng = _rng(41)
    shape = (7, 70, 67) if case_name == "subsample_conf" else (5, 23, 29)
    g_sub = rng.integers(0, 256, shape, dtype=np.uint8).astype(np.float32)
    g_sub[2:4, :4] = g_sub[0, :4]
    native = _run_b_compute_activity(monkeypatch, True, g_sub)
    fallback = _run_b_compute_activity(monkeypatch, False, g_sub)
    for got, ref in zip(native, fallback):
        assert got.dtype == ref.dtype
        np.testing.assert_array_equal(got, ref)


@pytest.mark.parametrize("shape", [(17, 19), (256, 256)])
def test_pyramid_weight_u8_native_matches_reference(monkeypatch, shape):
    _native_mode(monkeypatch, True)
    rng = _rng(73)
    h, w = shape
    fine = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    up = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    out = np.empty((h, w), dtype=np.uint8)
    lp._LP_KERNELS["pyramid_weight_u8"](fine, up, out, num_threads=2)

    diff = np.abs(fine.astype(np.int16) - up.astype(np.int16)).astype(np.uint8)
    d = diff[:, :, 0].astype(np.float32) + diff[:, :, 1].astype(np.float32)
    d += diff[:, :, 2]
    den = up[:, :, 0].astype(np.float32) + up[:, :, 1].astype(np.float32)
    den += up[:, :, 2]
    den *= np.float32(1.0 / 3.0)
    den += np.float32(25.5)
    val = np.sqrt(d / den) * np.float32(255.0 / math.sqrt(3.0))
    ref = np.clip(val, 0.0, 255.0).astype(np.uint8)
    if h > 2:
        ref[0, :] = ref[-1, :] = 0
    if w > 2:
        ref[:, 0] = ref[:, -1] = 0

    assert int(np.max(np.abs(out.astype(np.int16) - ref.astype(np.int16)))) <= 1
    if h > 2 and w > 2:
        assert not out[0, :].any() and not out[-1, :].any()
        assert not out[:, 0].any() and not out[:, -1].any()
