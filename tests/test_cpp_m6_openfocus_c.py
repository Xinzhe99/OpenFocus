"""C++17 M6 single-call frame ingest and ring-buffered OpenFocus C fuser coverage."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from core import _lanczos_warp as lw
from core import _native
from fusion_methods import _openfocus_pyramid as pyr
from fusion_methods.openfocus_bc import openfocus_c_impl
from utils.image_utils import apply_exposure_gain


def _require_native():
    mod = _native.load_native()
    if (mod is None or not hasattr(mod, "of_pyr_process_frame_raw")
            or not hasattr(mod, "of_fuse_openfocus_c_ring")):
        pytest.skip("Native C++17 M6 kernels not built")
    return mod


class _CountingFrameRawProxy:
    def __init__(self, native):
        self._native = native
        self.calls = 0

    def __getattr__(self, name):
        value = getattr(self._native, name)
        if name == "of_pyr_process_frame_raw":
            def counted(*args, **kwargs):
                self.calls += 1
                return value(*args, **kwargs)
            return counted
        return value


class _NoFrameRawProxy:
    def __init__(self, native):
        self._native = native

    def __getattr__(self, name):
        if name == "of_pyr_process_frame_raw":
            raise AttributeError(name)
        return getattr(self._native, name)


def _stack(dtype, channels, count=3, shape=(67, 83), seed=20261206):
    rng = np.random.default_rng(seed)
    hi = 256 if dtype == np.uint8 else 65536
    if channels == 1:
        return [rng.integers(0, hi, shape, dtype=dtype) for _ in range(count)]
    return [rng.integers(0, hi, shape + (channels,), dtype=dtype) for _ in range(count)]


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("channels", [1, 3])
@pytest.mark.parametrize("smoothing", [0.0, 4.0])
def test_frame_raw_matches_reference_per_level_path_bit_exact(monkeypatch, dtype, channels, smoothing):
    mod = _require_native()
    frames = _stack(dtype, channels)
    original_load = _native.load_native
    proxy = _CountingFrameRawProxy(mod)
    winners_raw, winners_ref = [], []
    monkeypatch.setattr(_native, "load_native", lambda: proxy)
    raw = openfocus_c_impl(
        [frame.copy() for frame in frames], use_gpu=False, thread_count=2,
        blend_smoothing=smoothing,
        focus_callback=lambda win, mx: winners_raw.append((win.copy(), mx)),
    )
    assert proxy.calls == len(frames)

    monkeypatch.setattr(_native, "load_native", lambda: _NoFrameRawProxy(mod))
    reference = openfocus_c_impl(
        [frame.copy() for frame in frames], use_gpu=False, thread_count=2,
        blend_smoothing=smoothing,
        focus_callback=lambda win, mx: winners_ref.append((win.copy(), mx)),
    )
    monkeypatch.setattr(_native, "load_native", original_load)

    np.testing.assert_array_equal(
        np.ascontiguousarray(raw).view(np.uint8),
        np.ascontiguousarray(reference).view(np.uint8),
    )
    assert len(winners_raw) == len(winners_ref) == 1
    np.testing.assert_array_equal(winners_raw[0][0], winners_ref[0][0])
    assert winners_raw[0][1] == len(frames) - 1


def test_frame_raw_hooks_monkeypatched_falls_back_without_changing_output(monkeypatch):
    mod = _require_native()
    frames = _stack(np.uint16, 3, seed=911)
    expected = openfocus_c_impl([frame.copy() for frame in frames], use_gpu=False, thread_count=2)
    calls = []
    original = pyr._select_coarsest

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(pyr, "_select_coarsest", counted)
    actual = openfocus_c_impl([frame.copy() for frame in frames], use_gpu=False, thread_count=2)
    assert calls and np.array_equal(actual.view(np.uint8), expected.view(np.uint8))


AFFINE_M = np.array(((0.97, -0.08, 3.4), (0.06, 1.02, -2.1), (0.0, 0.0, 1.0)))
PERSPECTIVE_M = np.array(((1.003, -0.006, 4.5), (0.004, 0.997, -3.2), (2e-5, -1.5e-5, 1.0)))
RGB_GAINS = (
    (2.0, 1.0, 3.0),
    (1.0, 2.0, 4.0),
    (3.0, 1.0, 2.0),
    (1.0, 3.0, 2.0),
)


def _reference_warps(dtype, flags):
    src_h, src_w = 57, 51
    out_h, out_w = 43, 47
    rng = np.random.default_rng(20261201 if dtype == np.uint8 else 20261202)
    frames = rng.integers(
        0, np.iinfo(dtype).max + 1, (len(RGB_GAINS), src_h, src_w, 3), dtype=dtype,
    )
    matrices, minvs = [], []
    for index in range(len(RGB_GAINS)):
        matrix = AFFINE_M.copy() if index % 2 == 0 else PERSPECTIVE_M.copy()
        matrices.append(matrix)
        minv = lw._inverse(matrix, flags)
        assert minv is not None
        minvs.append(minv.reshape(3, 3))
    gains = np.array(RGB_GAINS, dtype=np.float32)
    warped = []
    for index, frame in enumerate(frames):
        gain = tuple(float(v) for v in gains[index])
        result = lw.warp(frame, matrices[index], (out_w, out_h), flags, exposure_gain=gain)
        if result is None:
            result = apply_exposure_gain(
                cv2.warpPerspective(
                    frame, matrices[index], (out_w, out_h), flags=flags,
                    borderMode=cv2.BORDER_CONSTANT,
                ),
                gain,
            )
        warped.append(result)
    return frames, np.stack(minvs), gains, warped, (out_h, out_w)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("smoothing", [0.0, 2.4])
@pytest.mark.parametrize("flags", [cv2.INTER_LANCZOS4, cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP],
                         ids=["forward", "inverse"])
def test_ring_fuser_matches_sequential_warp_and_openfocus_c_bit_exact(dtype, smoothing, flags):
    mod = _require_native()
    frames, minvs, gains, warped, (out_h, out_w) = _reference_warps(dtype, flags)
    winners_ref = []
    expected = openfocus_c_impl(
        warped, use_gpu=False, thread_count=2, blend_smoothing=smoothing,
        focus_callback=lambda win, mx: winners_ref.append((win.copy(), mx)),
    )
    out_dtype = np.uint8 if dtype == np.uint8 else np.float32
    output = np.empty((out_h, out_w, 3), dtype=out_dtype)
    winner = np.empty((out_h, out_w), dtype=np.uint16)
    summary = mod.of_fuse_openfocus_c_ring(
        frames, minvs, gains, lw.weight_table(dtype), output,
        out_h, out_w, smoothing,
        num_slots=3, producer_workers=4, fuse_threads=2,
        allow_simd=True, cancel_at=-1, winner=winner,
    )
    assert summary["consumed"] == len(frames)
    assert summary["order_ok"] is True and summary["checksum_ok"] is True
    assert summary["cancelled"] is False
    slot_bytes = out_h * out_w * 3 * np.dtype(dtype).itemsize
    assert summary["allocated_bytes"] == 3 * slot_bytes
    np.testing.assert_array_equal(
        np.ascontiguousarray(output).view(np.uint8),
        np.ascontiguousarray(expected).view(np.uint8),
    )
    assert len(winners_ref) == 1
    np.testing.assert_array_equal(winner, winners_ref[0][0])
    assert winners_ref[0][1] == len(frames) - 1


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_ring_fuser_cancellation_and_bounded_allocation(dtype):
    mod = _require_native()
    frames, minvs, gains, _warped, (out_h, out_w) = _reference_warps(
        dtype, cv2.INTER_LANCZOS4,
    )
    out_dtype = np.uint8 if dtype == np.uint8 else np.float32
    output = np.empty((out_h, out_w, 3), dtype=out_dtype)
    slot_bytes = out_h * out_w * 3 * np.dtype(dtype).itemsize
    for _ in range(8):
        output.fill(17)
        summary = mod.of_fuse_openfocus_c_ring(
            frames, minvs, gains, lw.weight_table(dtype), output,
            out_h, out_w, 2.4,
            num_slots=2, producer_workers=4, fuse_threads=2,
            allow_simd=False, cancel_at=2,
        )
        assert summary["cancelled"] is True
        assert summary["consumed"] == 2
        assert summary["order_ok"] is True and summary["checksum_ok"] is True
        assert summary["allocated_bytes"] == 2 * slot_bytes
        assert np.all(output == 17)

    # The ring allocation stays bounded by slots, not frame count.
    many = np.concatenate([frames, frames], axis=0)
    many_minvs = np.concatenate([minvs, minvs], axis=0)
    many_gains = np.concatenate([gains, gains], axis=0)
    summary = mod.of_fuse_openfocus_c_ring(
        many, many_minvs, many_gains, lw.weight_table(dtype), output,
        out_h, out_w, 2.4,
        num_slots=2, producer_workers=4, fuse_threads=1,
        allow_simd=False, cancel_at=-1,
    )
    assert summary["consumed"] == len(many) and summary["cancelled"] is False
    assert summary["allocated_bytes"] == 2 * slot_bytes
