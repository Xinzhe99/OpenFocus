"""C++17 M5 pre-allocated async producer-consumer ring coverage."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from core import _lanczos_warp as lw
from core import _native
from utils.image_utils import apply_exposure_gain


def _require_ring():
    mod = _native.load_native()
    if mod is None or not hasattr(mod, "of_ring_self_test_cpp"):
        pytest.skip("Native C++17 async ring not built")
    return mod


@pytest.mark.parametrize("num_slots", [2, 3, 4])
@pytest.mark.parametrize("num_workers", [1, 4, 8])
@pytest.mark.parametrize("slot_bytes", [64, 257])
def test_ring_self_test_strict_order_and_bounded_allocation(num_slots, num_workers, slot_bytes):
    mod = _require_ring()
    for _ in range(6):
        result = mod.of_ring_self_test_cpp(
            num_frames=32, num_slots=num_slots, num_workers=num_workers,
            slot_bytes=slot_bytes, cancel_at=-1, fail_at=-1,
        )
        assert result["consumed"] == 32
        assert result["order_ok"] is True
        assert result["checksum_ok"] is True
        assert result["cancelled"] is False
        assert result["allocated_bytes"] == num_slots * slot_bytes


def test_ring_self_test_clamps_slot_count_to_two():
    mod = _require_ring()
    result = mod.of_ring_self_test_cpp(8, 1, 4, 128, -1, -1)
    assert result["consumed"] == 8
    assert result["allocated_bytes"] == 2 * 128


@pytest.mark.parametrize("num_slots", [2, 3, 4])
def test_ring_self_test_instant_cancellation_without_deadlock(num_slots):
    mod = _require_ring()
    for _ in range(25):
        result = mod.of_ring_self_test_cpp(64, num_slots, 4, 256, cancel_at=5, fail_at=-1)
        assert result["cancelled"] is True
        assert result["consumed"] == 5
        assert result["order_ok"] is True
        assert result["checksum_ok"] is True
        assert result["allocated_bytes"] == num_slots * 256


def test_ring_self_test_propagates_producer_exception_without_deadlock():
    mod = _require_ring()
    for _ in range(20):
        with pytest.raises(RuntimeError, match="injected producer failure"):
            mod.of_ring_self_test_cpp(64, 3, 4, 256, cancel_at=-1, fail_at=7)
    # The failed pipeline leaves no stuck workers or poisoned global state.
    result = mod.of_ring_self_test_cpp(16, 3, 4, 256, -1, -1)
    assert result["consumed"] == 16 and result["order_ok"] and result["checksum_ok"]


AFFINE_M = np.array(((0.97, -0.08, 3.4), (0.06, 1.02, -2.1), (0.0, 0.0, 1.0)))
PERSPECTIVE_M = np.array(((1.003, -0.006, 4.5), (0.004, 0.997, -3.2), (2e-5, -1.5e-5, 1.0)))
FRAME_GAINS = (
    1.25,
    (2.0, 1.0, 3.0),
    0.75,
    None,
    (1.0, 2.0, 3.0),
)


def _build_warp_job(dtype, *, all_affine, matrix_form, flags):
    n_frames = len(FRAME_GAINS)
    src_h, src_w = 57, 51
    out_h, out_w = 43, 47
    rng = np.random.default_rng(20261201 if dtype == np.uint8 else 20261202)
    frames = rng.integers(0, np.iinfo(dtype).max + 1, (n_frames, src_h, src_w, 3), dtype=dtype)
    matrices = []
    gains = np.empty((n_frames, 3), dtype=np.float32)
    matrix_list = [AFFINE_M, PERSPECTIVE_M, AFFINE_M, PERSPECTIVE_M, AFFINE_M]
    if all_affine:
        matrix_list = [AFFINE_M, AFFINE_M, AFFINE_M, AFFINE_M, AFFINE_M]
    for index, gain in enumerate(FRAME_GAINS):
        matrix_list[index] = np.asarray(matrix_list[index], dtype=np.float64)
        minv = lw._inverse(matrix_list[index], flags)
        assert minv is not None
        if all_affine:
            np.testing.assert_array_equal(minv.reshape(3, 3)[2], (0.0, 0.0, 1.0))
        matrices.append(minv.reshape(3, 3))
        if gain is None:
            gains[index] = 1.0
        elif isinstance(gain, tuple):
            gains[index] = gain
        else:
            gains[index] = gain
    stacked = np.stack(matrices, axis=0)
    if matrix_form == "3x3":
        matrix_arg = stacked
    elif matrix_form == "9":
        matrix_arg = stacked.reshape(n_frames, 9)
    elif matrix_form == "2x3":
        matrix_arg = stacked[:, :2, :]
    else:
        matrix_arg = stacked[:, :2, :].reshape(n_frames, 6)
    return frames, matrix_list, matrix_arg, gains, (out_w, out_h), flags


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("allow_simd", [True, False], ids=["simd", "scalar"])
@pytest.mark.parametrize("flags", [cv2.INTER_LANCZOS4, cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP],
                         ids=["forward", "inverse"])
@pytest.mark.parametrize("matrix_form,all_affine", [
    ("3x3", False), ("9", False), ("2x3", True), ("6", True),
])
def test_ring_warp_gain_stack_bit_exact_matches_sequential_warp(
    dtype, allow_simd, flags, matrix_form, all_affine,
):
    mod = _require_ring()
    frames, matrix_list, matrix_arg, gains, dsize, flags = _build_warp_job(
        dtype, all_affine=all_affine, matrix_form=matrix_form, flags=flags,
    )
    n_frames, _, _, _ = frames.shape
    out_h, out_w = dsize[1], dsize[0]
    output = np.empty((n_frames, out_h, out_w, 3), dtype=dtype)
    summary = mod.of_ring_warp_gain_stack_cpp(
        frames=frames, matrices=matrix_arg, gains=gains,
        wtab=lw.weight_table(dtype), output=output,
        out_h=out_h, out_w=out_w, num_slots=3, num_workers=4,
        allow_simd=allow_simd, cancel_at=-1,
    )
    assert summary["consumed"] == n_frames
    assert summary["order_ok"] is True
    assert summary["checksum_ok"] is True
    assert summary["cancelled"] is False
    slot_bytes = out_h * out_w * 3 * np.dtype(dtype).itemsize
    assert summary["allocated_bytes"] == 3 * slot_bytes

    for index in range(n_frames):
        gain = FRAME_GAINS[index]
        expected = lw.warp(
            frames[index], matrix_list[index], dsize, flags,
            exposure_gain=gain,
        )
        if expected is None:
            expected = apply_exposure_gain(
                cv2.warpPerspective(
                    frames[index], matrix_list[index], dsize, flags=flags,
                    borderMode=cv2.BORDER_CONSTANT,
                ),
                gain,
            )
        np.testing.assert_array_equal(output[index], expected)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_ring_warp_gain_stack_fractional_rgb_gain_matches_fused_rounding(dtype):
    mod = _require_ring()
    frames, matrix_list, matrix_arg, _gains, dsize, flags = _build_warp_job(
        dtype, all_affine=False, matrix_form="3x3", flags=cv2.INTER_LANCZOS4,
    )
    n_frames = frames.shape[0]
    rgb_gain = np.tile(np.array((1.1, 0.9, 1.25), dtype=np.float32), (n_frames, 1))
    out_h, out_w = dsize[1], dsize[0]
    output = np.empty((n_frames, out_h, out_w, 3), dtype=dtype)
    summary = mod.of_ring_warp_gain_stack_cpp(
        frames, matrix_arg, rgb_gain, lw.weight_table(dtype), output,
        out_h, out_w, 2, 4, True, -1,
    )
    assert summary["consumed"] == n_frames and not summary["cancelled"]
    limit = 255.0 if dtype == np.uint8 else 65535.0
    for index in range(n_frames):
        plain = lw.warp(frames[index], matrix_list[index], dsize, flags)
        assert plain is not None
        scaled = plain.astype(np.float32) * rgb_gain[index]
        expected = np.clip(np.rint(scaled), 0.0, limit).astype(dtype)
        np.testing.assert_array_equal(output[index], expected)


def test_ring_warp_gain_stack_cancellation_is_bounded_and_ordered():
    mod = _require_ring()
    frames, matrix_list, matrix_arg, gains, dsize, flags = _build_warp_job(
        np.uint16, all_affine=False, matrix_form="3x3", flags=cv2.INTER_LANCZOS4,
    )
    out_h, out_w = dsize[1], dsize[0]
    output = np.empty((frames.shape[0], out_h, out_w, 3), dtype=np.uint16)
    for _ in range(10):
        output.fill(0)
        summary = mod.of_ring_warp_gain_stack_cpp(
            frames, matrix_arg, gains, lw.weight_table(np.uint16), output,
            out_h, out_w, 2, 4, False, 2,
        )
        assert summary["cancelled"] is True
        assert summary["consumed"] == 2
        assert summary["order_ok"] is True and summary["checksum_ok"] is True
        for index in range(2):
            expected = lw.warp(
                frames[index], matrix_list[index], dsize, flags,
                exposure_gain=FRAME_GAINS[index],
            )
            np.testing.assert_array_equal(output[index], expected)
