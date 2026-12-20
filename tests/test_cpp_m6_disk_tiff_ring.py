"""C++17 M6 Step 3: zero-GIL disk-streaming RGB TIFF ring fusers (C and A)."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
import tifffile

from core import _lanczos_warp as lw
from core import _native
from core import source_frames
from fusion_methods import openfocus_a
from fusion_methods.openfocus_a import openfocus_a_impl
from fusion_methods.openfocus_bc import openfocus_c_impl
from utils.image_utils import apply_exposure_gain


def _require_native():
    mod = _native.load_native()
    if (mod is None
            or not hasattr(mod, "of_fuse_openfocus_c_tiff_ring")
            or not hasattr(mod, "of_fuse_openfocus_a_tiff_ring")):
        pytest.skip("Native C++17 M6 disk TIFF ring kernels not built")
    return mod


AFFINE_M = np.array(((0.97, -0.08, 3.4), (0.06, 1.02, -2.1), (0.0, 0.0, 1.0)))
PERSPECTIVE_M = np.array(((1.003, -0.006, 4.5), (0.004, 0.997, -3.2), (2e-5, -1.5e-5, 1.0)))
RGB_GAINS = (
    (2.0, 1.0, 3.0),
    (1.0, 2.0, 4.0),
    (3.0, 1.0, 2.0),
    (1.0, 3.0, 2.0),
)


def _write_tiff_specs(tmp_path, frames_rgb, *, byteorder="<", swap_rb=True, prefix="frame"):
    """Write real uncompressed RGB TIFFs and parse their direct pixel offsets."""
    paths, offsets, byte_counts, big_endian_flags, swap_rb_flags = [], [], [], [], []
    for index, image in enumerate(frames_rgb):
        name = f"{prefix}_帧_αβ_ε_{index}.tif"
        path = tmp_path / name
        tifffile.imwrite(
            str(path), image,
            photometric="rgb",
            byteorder=byteorder,
            compression=None,
            metadata=None,
        )
        with tifffile.TiffFile(str(path)) as tif:
            page = tif.pages[0]
            assert page.is_memmappable
            assert int(page.compression) == 1
            assert int(page.photometric) == 2
            assert page.axes == "YXS"
            assert page.dataoffsets and page.databytecounts
            offset = int(page.dataoffsets[0])
            count = int(page.databytecounts[0])
            assert count == image.nbytes
            big = tif.byteorder == ">"
            paths.append(str(path))
            offsets.append(offset)
            byte_counts.append(count)
            big_endian_flags.append(big)
            swap_rb_flags.append(bool(swap_rb))
    return paths, offsets, byte_counts, big_endian_flags, swap_rb_flags


def _resolved_frames(paths):
    frames = []
    for path in paths:
        source = source_frames.scan_source(path)[0]
        frames.append(np.ascontiguousarray(source_frames.resolve_frame(source)).copy())
    return frames


def _out_dtype(dtype):
    return np.uint8 if dtype == np.uint8 else np.float32


def _identity_job(dtype):
    n_frames = 4
    height, width = 37, 43
    rng = np.random.default_rng(20261221 if dtype == np.uint8 else 20261222)
    frames = [
        rng.integers(0, np.iinfo(dtype).max + 1, (height, width, 3), dtype=dtype)
        for _ in range(n_frames)
    ]
    matrices = np.stack([np.eye(3, dtype=np.float64)] * n_frames)
    gains = np.ones((n_frames, 3), dtype=np.float32)
    return frames, matrices, gains, height, width


def _warp_job(dtype, flags):
    src_h, src_w = 57, 51
    out_h, out_w = 43, 47
    rng = np.random.default_rng(20261231 if dtype == np.uint8 else 20261232)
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
    return frames, matrices, np.stack(minvs), gains, (src_h, src_w), (out_h, out_w), flags


def _expected_warps(frames, matrices, gains, out_size, flags):
    out_h, out_w = out_size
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
    return warped


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("byteorder", ["<", ">"])
@pytest.mark.parametrize("smoothing", [0.0, 2.4])
def test_c_tiff_ring_identity_matches_resolved_frames_bit_exact(tmp_path, dtype, byteorder, smoothing):
    mod = _require_native()
    frames, matrices, gains, height, width = _identity_job(dtype)
    paths, offsets, counts, big_flags, swap_flags = _write_tiff_specs(
        tmp_path, frames, byteorder=byteorder, swap_rb=True, prefix="c_identity",
    )
    resolved = _resolved_frames(paths)
    expected = openfocus_c_impl(
        [frame.copy() for frame in resolved], use_gpu=False, thread_count=2,
        blend_smoothing=smoothing,
    )
    out_h, out_w = height, width
    output = np.empty((out_h, out_w, 3), dtype=_out_dtype(dtype))
    winner = np.empty((out_h, out_w), dtype=np.uint16)
    summary = mod.of_fuse_openfocus_c_tiff_ring(
        paths, offsets, counts, big_flags, swap_flags,
        height, width, np.dtype(dtype).itemsize,
        matrices, gains, lw.weight_table(dtype), output,
        out_h, out_w, smoothing,
        num_slots=3, producer_workers=3, fuse_threads=2,
        allow_simd=True, cancel_at=-1, winner=winner,
    )
    itemsize = np.dtype(dtype).itemsize
    frame_bytes = height * width * 3 * itemsize
    slot_bytes = out_h * out_w * 3 * itemsize
    assert summary["consumed"] == len(frames)
    assert summary["order_ok"] is True and summary["checksum_ok"] is True
    assert summary["cancelled"] is False
    assert summary["allocated_bytes"] == 3 * slot_bytes + min(3, len(frames)) * frame_bytes
    np.testing.assert_array_equal(
        np.ascontiguousarray(output).view(np.uint8),
        np.ascontiguousarray(expected).view(np.uint8),
    )


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("byteorder", ["<", ">"])
@pytest.mark.parametrize("smoothing", [0.0, 2.4])
def test_a_tiff_ring_identity_matches_resolved_frames_bit_exact(
    monkeypatch, tmp_path, dtype, byteorder, smoothing,
):
    mod = _require_native()
    frames, matrices, gains, height, width = _identity_job(dtype)
    paths, offsets, counts, big_flags, swap_flags = _write_tiff_specs(
        tmp_path, frames, byteorder=byteorder, swap_rb=True, prefix="a_identity",
    )
    resolved = _resolved_frames(paths)
    monkeypatch.setattr(openfocus_a, "_weber_native", lambda *_: None)
    expected = openfocus_a_impl(
        [frame.copy() for frame in resolved], use_gpu=False, thread_count=2,
        kernel_size=8, blend_smoothing=smoothing,
    )
    out_h, out_w = height, width
    output = np.empty((out_h, out_w, 3), dtype=_out_dtype(dtype))
    summary = mod.of_fuse_openfocus_a_tiff_ring(
        paths, offsets, counts, big_flags, swap_flags,
        height, width, np.dtype(dtype).itemsize,
        matrices, gains, lw.weight_table(dtype), output,
        out_h, out_w, 4, smoothing,
        num_slots=3, producer_workers=3, fuse_threads=2,
        allow_simd=True, cancel_at=-1,
    )
    itemsize = np.dtype(dtype).itemsize
    frame_bytes = height * width * 3 * itemsize
    slot_bytes = out_h * out_w * 3 * itemsize
    assert summary["consumed"] == len(frames)
    assert summary["order_ok"] is True and summary["checksum_ok"] is True
    assert summary["cancelled"] is False
    assert summary["allocated_bytes"] == 3 * slot_bytes + min(3, len(frames)) * frame_bytes
    np.testing.assert_array_equal(
        np.ascontiguousarray(output).view(np.uint8),
        np.ascontiguousarray(expected).view(np.uint8),
    )


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("flags", [cv2.INTER_LANCZOS4, cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP],
                         ids=["forward", "inverse"])
def test_c_tiff_ring_warped_and_gained_matches_sequential_bit_exact(tmp_path, dtype, flags):
    mod = _require_native()
    frames, matrices, minvs, gains, (src_h, src_w), (out_h, out_w), flags = _warp_job(dtype, flags)
    byteorder = ">" if dtype == np.uint16 else "<"
    paths, offsets, counts, big_flags, swap_flags = _write_tiff_specs(
        tmp_path, frames, byteorder=byteorder, swap_rb=True, prefix="c_warp",
    )
    resolved = _resolved_frames(paths)
    warped = _expected_warps(resolved, matrices, gains, (out_h, out_w), flags)
    expected = openfocus_c_impl(
        [frame.copy() for frame in warped], use_gpu=False, thread_count=2,
        blend_smoothing=2.4,
    )
    output = np.empty((out_h, out_w, 3), dtype=_out_dtype(dtype))
    winner = np.empty((out_h, out_w), dtype=np.uint16)
    summary = mod.of_fuse_openfocus_c_tiff_ring(
        paths, offsets, counts, big_flags, swap_flags,
        src_h, src_w, np.dtype(dtype).itemsize,
        minvs, gains, lw.weight_table(dtype), output,
        out_h, out_w, 2.4,
        num_slots=2, producer_workers=4, fuse_threads=2,
        allow_simd=True, cancel_at=-1, winner=winner,
    )
    itemsize = np.dtype(dtype).itemsize
    frame_bytes = src_h * src_w * 3 * itemsize
    slot_bytes = out_h * out_w * 3 * itemsize
    assert summary["consumed"] == len(frames)
    assert summary["order_ok"] is True and summary["checksum_ok"] is True
    assert summary["cancelled"] is False
    assert summary["allocated_bytes"] == 2 * slot_bytes + 4 * frame_bytes
    np.testing.assert_array_equal(
        np.ascontiguousarray(output).view(np.uint8),
        np.ascontiguousarray(expected).view(np.uint8),
    )


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("flags", [cv2.INTER_LANCZOS4, cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP],
                         ids=["forward", "inverse"])
def test_a_tiff_ring_warped_and_gained_matches_sequential_bit_exact(
    monkeypatch, tmp_path, dtype, flags,
):
    mod = _require_native()
    frames, matrices, minvs, gains, (src_h, src_w), (out_h, out_w), flags = _warp_job(dtype, flags)
    byteorder = ">" if dtype == np.uint16 else "<"
    paths, offsets, counts, big_flags, swap_flags = _write_tiff_specs(
        tmp_path, frames, byteorder=byteorder, swap_rb=True, prefix="a_warp",
    )
    resolved = _resolved_frames(paths)
    warped = _expected_warps(resolved, matrices, gains, (out_h, out_w), flags)
    monkeypatch.setattr(openfocus_a, "_weber_native", lambda *_: None)
    expected = openfocus_a_impl(
        [frame.copy() for frame in warped], use_gpu=False, thread_count=2,
        kernel_size=8, blend_smoothing=2.4,
    )
    output = np.empty((out_h, out_w, 3), dtype=_out_dtype(dtype))
    summary = mod.of_fuse_openfocus_a_tiff_ring(
        paths, offsets, counts, big_flags, swap_flags,
        src_h, src_w, np.dtype(dtype).itemsize,
        minvs, gains, lw.weight_table(dtype), output,
        out_h, out_w, 4, 2.4,
        num_slots=2, producer_workers=4, fuse_threads=2,
        allow_simd=True, cancel_at=-1,
    )
    itemsize = np.dtype(dtype).itemsize
    frame_bytes = src_h * src_w * 3 * itemsize
    slot_bytes = out_h * out_w * 3 * itemsize
    assert summary["consumed"] == len(frames)
    assert summary["order_ok"] is True and summary["checksum_ok"] is True
    assert summary["cancelled"] is False
    assert summary["allocated_bytes"] == 2 * slot_bytes + 4 * frame_bytes
    np.testing.assert_array_equal(
        np.ascontiguousarray(output).view(np.uint8),
        np.ascontiguousarray(expected).view(np.uint8),
    )


def test_tiff_ring_missing_and_truncated_file_propagates_without_deadlock(tmp_path):
    mod = _require_native()
    frames, matrices, gains, height, width = _identity_job(np.uint8)
    paths, offsets, counts, big_flags, swap_flags = _write_tiff_specs(
        tmp_path, frames, byteorder="<", swap_rb=True, prefix="errors",
    )
    itemsize = 1
    out_h, out_w = height, width
    output = np.empty((out_h, out_w, 3), dtype=np.uint8)

    missing_paths = list(paths)
    missing_paths[1] = str(tmp_path / "does_not_exist.tif")
    with pytest.raises(RuntimeError, match="cannot open"):
        mod.of_fuse_openfocus_c_tiff_ring(
            missing_paths, offsets, counts, big_flags, swap_flags,
            height, width, itemsize, matrices, gains,
            lw.weight_table(np.uint8), output, out_h, out_w, 2.4,
            num_slots=2, producer_workers=4, fuse_threads=2,
            allow_simd=False, cancel_at=-1,
        )

    truncated = tmp_path / "truncated.tif"
    original_bytes = Path(paths[1]).read_bytes()
    truncated.write_bytes(original_bytes[:-13])
    truncated_paths = list(paths)
    truncated_paths[1] = str(truncated)
    with pytest.raises(RuntimeError, match="short read"):
        mod.of_fuse_openfocus_a_tiff_ring(
            truncated_paths, offsets, counts, big_flags, swap_flags,
            height, width, itemsize, matrices, gains,
            lw.weight_table(np.uint8), output, out_h, out_w, 4, 2.4,
            num_slots=2, producer_workers=4, fuse_threads=2,
            allow_simd=False, cancel_at=-1,
        )

    # A valid run immediately after errors still completes, proving no stuck state.
    summary = mod.of_fuse_openfocus_c_tiff_ring(
        paths, offsets, counts, big_flags, swap_flags,
        height, width, itemsize, matrices, gains,
        lw.weight_table(np.uint8), output, out_h, out_w, 2.4,
        num_slots=2, producer_workers=4, fuse_threads=2,
        allow_simd=False, cancel_at=-1,
    )
    assert summary["consumed"] == len(frames) and not summary["cancelled"]


@pytest.mark.parametrize("algorithm", ["c", "a"])
def test_tiff_ring_clean_cancellation_and_bounded_allocation(tmp_path, algorithm):
    mod = _require_native()
    frames, matrices, gains, height, width = _identity_job(np.uint16)
    # Repeat the same real TIFF files to exercise more frames than slots/workers.
    base_paths, offsets, counts, big_flags, swap_flags = _write_tiff_specs(
        tmp_path, frames, byteorder=">", swap_rb=True, prefix=f"cancel_{algorithm}",
    )
    paths = base_paths * 2
    offsets = offsets * 2
    counts = counts * 2
    big_flags = big_flags * 2
    swap_flags = swap_flags * 2
    matrices = np.concatenate([matrices, matrices], axis=0)
    gains = np.concatenate([gains, gains], axis=0)
    out_h, out_w = height, width
    output = np.empty((out_h, out_w, 3), dtype=np.float32)
    itemsize = np.dtype(np.uint16).itemsize
    frame_bytes = height * width * 3 * itemsize
    slot_bytes = out_h * out_w * 3 * itemsize
    for _ in range(8):
        output.fill(17.0)
        if algorithm == "c":
            summary = mod.of_fuse_openfocus_c_tiff_ring(
                paths, offsets, counts, big_flags, swap_flags,
                height, width, itemsize, matrices, gains,
                lw.weight_table(np.uint16), output, out_h, out_w, 2.4,
                num_slots=2, producer_workers=4, fuse_threads=2,
                allow_simd=False, cancel_at=2,
            )
        else:
            summary = mod.of_fuse_openfocus_a_tiff_ring(
                paths, offsets, counts, big_flags, swap_flags,
                height, width, itemsize, matrices, gains,
                lw.weight_table(np.uint16), output, out_h, out_w, 4, 2.4,
                num_slots=2, producer_workers=4, fuse_threads=2,
                allow_simd=False, cancel_at=2,
            )
        assert summary["cancelled"] is True
        assert summary["consumed"] == 2
        assert summary["order_ok"] is True and summary["checksum_ok"] is True
        assert summary["allocated_bytes"] == 2 * slot_bytes + 4 * frame_bytes
        assert np.all(output == 17.0)


def test_tiff_ring_grouped_argument_form_matches_primary(tmp_path):
    mod = _require_native()
    frames, matrices, gains, height, width = _identity_job(np.uint8)
    paths, offsets, counts, big_flags, swap_flags = _write_tiff_specs(
        tmp_path, frames, byteorder="<", swap_rb=True, prefix="grouped",
    )
    resolved = _resolved_frames(paths)
    expected = openfocus_c_impl(
        [frame.copy() for frame in resolved], use_gpu=False, thread_count=2,
        blend_smoothing=2.4,
    )
    output = np.empty((height, width, 3), dtype=np.uint8)
    summary = mod.of_fuse_openfocus_c_tiff_ring(
        (paths, offsets, counts, big_flags, swap_flags),
        (height, width, 1),
        matrices, gains, lw.weight_table(np.uint8), output,
        (height, width), 2.4,
        num_slots=2, producer_workers=2, fuse_threads=1,
        allow_simd=False, cancel_at=-1,
    )
    assert summary["consumed"] == len(frames) and not summary["cancelled"]
    np.testing.assert_array_equal(
        np.ascontiguousarray(output).view(np.uint8),
        np.ascontiguousarray(expected).view(np.uint8),
    )
