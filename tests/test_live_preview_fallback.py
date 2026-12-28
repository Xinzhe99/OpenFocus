"""Native/fallback parity and native-absent coverage for the live preview kernels."""
from __future__ import annotations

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
