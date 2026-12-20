"""C++17 M6 zero-GIL ring-buffered OpenFocus A Weber fuser coverage."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from core import _lanczos_warp as lw
from core import _native
from fusion_methods import openfocus_a
from fusion_methods.openfocus_a import openfocus_a_impl
from utils.image_utils import apply_exposure_gain


def _require_native():
    mod = _native.load_native()
    if (mod is None or not hasattr(mod, "of_a_weber_process_frame")
            or not hasattr(mod, "of_fuse_openfocus_a_ring")):
        pytest.skip("Native C++17 M6 OpenFocus A ring kernels not built")
    return mod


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
    rng = np.random.default_rng(20261211 if dtype == np.uint8 else 20261212)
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
@pytest.mark.parametrize("radius,smoothing", [(2, 0.0), (5, 2.4), (8, 4.0)])
@pytest.mark.parametrize("flags", [cv2.INTER_LANCZOS4, cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP],
                         ids=["forward", "inverse"])
def test_ring_fuser_matches_sequential_warp_and_openfocus_a_bit_exact(
    monkeypatch, dtype, radius, smoothing, flags,
):
    mod = _require_native()
    frames, minvs, gains, warped, (out_h, out_w) = _reference_warps(dtype, flags)
    # Force the independent Python Weber reference path, not the same native kernel.
    monkeypatch.setattr(openfocus_a, "_weber_native", lambda *_: None)
    expected = openfocus_a_impl(
        [frame.copy() for frame in warped], use_gpu=False, thread_count=2,
        kernel_size=2 * radius, blend_smoothing=smoothing,
    )
    out_dtype = np.uint8 if dtype == np.uint8 else np.float32
    output = np.empty((out_h, out_w, 3), dtype=out_dtype)
    summary = mod.of_fuse_openfocus_a_ring(
        frames, minvs, gains, lw.weight_table(dtype), output,
        out_h, out_w, radius, smoothing,
        num_slots=3, producer_workers=4, fuse_threads=2,
        allow_simd=True, cancel_at=-1,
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
        summary = mod.of_fuse_openfocus_a_ring(
            frames, minvs, gains, lw.weight_table(dtype), output,
            out_h, out_w, 4, 2.4,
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
    summary = mod.of_fuse_openfocus_a_ring(
        many, many_minvs, many_gains, lw.weight_table(dtype), output,
        out_h, out_w, 4, 2.4,
        num_slots=2, producer_workers=4, fuse_threads=1,
        allow_simd=False, cancel_at=-1,
    )
    assert summary["consumed"] == len(many) and summary["cancelled"] is False
    assert summary["allocated_bytes"] == 2 * slot_bytes


def _bit_equal(actual: np.ndarray, expected: np.ndarray) -> None:
    np.testing.assert_array_equal(
        np.ascontiguousarray(actual).view(np.uint8),
        np.ascontiguousarray(expected).view(np.uint8),
    )


def _make_weber_frames(dtype, shape, seed):
    rng = np.random.default_rng(seed)
    if dtype == np.uint8:
        frames = [rng.integers(0, 256, shape, dtype=np.uint8) for _ in range(4)]
        frames[1][..., 0] = 0
        frames[2][..., -1] = 255
    elif dtype == np.uint16:
        frames = [rng.integers(0, 65536, shape, dtype=np.uint16) for _ in range(4)]
        frames[1][..., 0] = 0
        frames[2][..., -1] = 65535
    else:
        frames = [rng.uniform(0.0, 255.0, shape).astype(np.float32) for _ in range(4)]
        frames[1][..., 0] = 0.0
        frames[2][..., -1] = 255.0
    # Frame 3 duplicates Frame 0 so exact score ties (sc == cur) are exercised.
    frames.append(frames[0].copy())
    # Frame 4 is flat so Weber scores hit the 1e-6 score floor.
    frames.append(np.full(shape, 42, dtype=dtype))
    return frames


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
@pytest.mark.parametrize("channels", [None, 1, 3], ids=["gray2d", "gray3d", "rgb"])
@pytest.mark.parametrize("width", [7, 9, 17, 63, 129])
def test_weber_avx2_matches_scalar_bit_exact(dtype, channels, width):
    mod = _require_native()
    height = 19
    shape = (height, width) if channels is None else (height, width, channels)
    frames = _make_weber_frames(dtype, shape, seed=20261220 + width + (channels or 0))

    def _run(force_scalar: bool):
        mod.set_force_scalar(force_scalar)
        ws = mod.of_a_weber_workspace()
        max_score = np.empty((height, width), dtype=np.float32)
        weight_sum = np.empty((height, width), dtype=np.float32)
        accum = np.empty(shape, dtype=np.float32)
        for idx, frame in enumerate(frames):
            mod.of_a_weber_process_frame(
                frame, max_score, weight_sum, accum,
                radius=3, blend_smoothing=1.5, first=(idx == 0),
                num_threads=2, workspace=ws,
            )
        out_u8 = np.empty(shape, dtype=np.uint8)
        out_f32 = np.empty(shape, dtype=np.float32)
        mod.of_a_weber_finalize(accum, weight_sum, out_u8, 2)
        mod.of_a_weber_finalize(accum, weight_sum, out_f32, 2)
        ws.release()
        return max_score, weight_sum, accum, out_u8, out_f32

    try:
        avx_res = _run(False)
        sca_res = _run(True)
    finally:
        mod.set_force_scalar(False)

    for avx_arr, sca_arr in zip(avx_res, sca_res, strict=True):
        _bit_equal(avx_arr, sca_arr)


@pytest.mark.parametrize("channels", [None, 1, 3], ids=["gray2d", "gray3d", "rgb"])
@pytest.mark.parametrize("width", [1, 3, 7, 8, 9, 17, 63])
def test_weber_finalize_avx2_edge_values_bit_exact(channels, width):
    mod = _require_native()
    height = 7
    shape = (height, width) if channels is None else (height, width, channels)
    edge_vals = np.array(
        [-10.5, -0.5, -0.0, 0.0, 0.5, 1.5, 2.5, 127.5, 128.5, 254.5, 255.0, 255.6, 1000.0],
        dtype=np.float32,
    )
    accum = np.resize(edge_vals, shape).astype(np.float32, copy=True)
    weight_edges = np.array(
        [0.0, -1.0, 1e-15, 1e-12, 0.5, 1.0, 2.0, 3.3333333],
        dtype=np.float32,
    )
    weight_sum = np.resize(weight_edges, (height, width)).astype(np.float32, copy=True)

    def _run(force_scalar: bool):
        mod.set_force_scalar(force_scalar)
        out_u8 = np.empty(shape, dtype=np.uint8)
        out_f32 = np.empty(shape, dtype=np.float32)
        mod.of_a_weber_finalize(accum, weight_sum, out_u8, 2)
        mod.of_a_weber_finalize(accum, weight_sum, out_f32, 2)
        return out_u8, out_f32

    try:
        avx_u8, avx_f32 = _run(False)
        sca_u8, sca_f32 = _run(True)
    finally:
        mod.set_force_scalar(False)

    _bit_equal(avx_u8, sca_u8)
    _bit_equal(avx_f32, sca_f32)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_ring_fuser_avx2_matches_scalar_bit_exact(dtype):
    mod = _require_native()
    frames, minvs, gains, _warped, (out_h, out_w) = _reference_warps(
        dtype, cv2.INTER_LANCZOS4,
    )
    out_dtype = np.uint8 if dtype == np.uint8 else np.float32
    out_avx = np.empty((out_h, out_w, 3), dtype=out_dtype)
    out_sca = np.empty((out_h, out_w, 3), dtype=out_dtype)

    try:
        mod.set_force_scalar(False)
        s_avx = mod.of_fuse_openfocus_a_ring(
            frames, minvs, gains, lw.weight_table(dtype), out_avx,
            out_h, out_w, 5, 2.4,
            num_slots=3, producer_workers=4, fuse_threads=2,
            allow_simd=True, cancel_at=-1,
        )
        mod.set_force_scalar(True)
        s_sca = mod.of_fuse_openfocus_a_ring(
            frames, minvs, gains, lw.weight_table(dtype), out_sca,
            out_h, out_w, 5, 2.4,
            num_slots=3, producer_workers=4, fuse_threads=2,
            allow_simd=False, cancel_at=-1,
        )
    finally:
        mod.set_force_scalar(False)

    assert s_avx["consumed"] == s_sca["consumed"] == len(frames)
    _bit_equal(out_avx, out_sca)
