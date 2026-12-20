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
        result = apply_exposure_gain(
            lw.native_warp(frame, matrices[index], (out_w, out_h), flags),
            gain,
        )
        warped.append(result)
    return warped


def _patch_non_ring_reference(patch, native, ring_mod, dtype):
    """Disable the TIFF ring and keep the same native warp kernel on non-AVX2 hosts."""
    patch.setattr(ring_mod, "extract_tiff_ring_plan", lambda *args, **kwargs: None)
    if "AVX2" not in native.simd_info() or not lw.self_check(dtype):
        patch.setattr(lw, "_eligible", lambda src, dsize, flags, destination: (
            flags in lw._FLAGS and isinstance(src, np.ndarray)
            and src.dtype in (np.uint8, np.uint16) and src.ndim == 3 and src.shape[2] == 3
        ))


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


def _integration_stack(tmp_path, dtype, *, count=3, height=72, width=80):
    rng = np.random.default_rng(20261241 if dtype == np.uint8 else 20261242)
    hi = 256 if dtype == np.uint8 else 65536
    base = rng.integers(0, hi, (height, width, 3), dtype=dtype)
    paths = []
    for index in range(count):
        image = base.copy()
        y0, x0 = (index * 11) % (height - 16), (index * 13) % (width - 16)
        delta = (hi // 5) * (index + 1)
        image[y0:y0 + 16, x0:x0 + 16] = np.clip(
            image[y0:y0 + 16, x0:x0 + 16].astype(np.uint32) + delta, 0, hi - 1).astype(dtype)
        shift = np.float32([[1, 0, index * 0.55], [0, 1, -index * 0.35]])
        image = cv2.warpAffine(image, shift, (width, height), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REFLECT)
        path = tmp_path / f"stack_{dtype.__name__}_{index}.tif"
        tifffile.imwrite(str(path), image, photometric="rgb", compression=None, metadata=None)
        paths.append(str(path))
    return paths


def _registered_sources(paths, aligned):
    sources = [source_frames.scan_source(path)[0] for path in paths]
    if not aligned:
        return sources
    from core.registration import ImageRegistration
    engine = ImageRegistration(method="ecc", defer_warps=True)
    return engine.process(sources, thread_count=1)


@pytest.mark.parametrize("algorithm,fn_name", [
    ("openfocus_c", "of_fuse_openfocus_c_tiff_ring"),
    ("openfocus_a", "of_fuse_openfocus_a_tiff_ring"),
])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("aligned", [False, True])
def test_production_ring_wiring_is_bit_exact_and_actually_executes(
    monkeypatch, tmp_path, algorithm, fn_name, dtype, aligned,
):
    native = _require_native()
    from core.multi_focus_fusion import MultiFocusFusion
    from fusion_methods import _cpp_tiff_ring as ring_mod

    paths = _integration_stack(tmp_path, dtype)
    sources = _registered_sources(paths, aligned)
    calls = []
    real = getattr(native, fn_name)

    def spy(*args, **kwargs):
        calls.append((args, kwargs))
        return real(*args, **kwargs)

    monkeypatch.setattr(native, fn_name, spy)
    opts = dict(algorithm=algorithm, use_gpu=False, exposure_match=True, tile_enabled=False)
    actual = MultiFocusFusion(**opts).fuse(sources, thread_count=1)
    assert len(calls) == 1

    with monkeypatch.context() as patch:
        _patch_non_ring_reference(patch, native, ring_mod, dtype)
        expected = MultiFocusFusion(**opts).fuse(_registered_sources(paths, aligned), thread_count=1)
    assert len(calls) == 1
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    np.testing.assert_array_equal(
        np.ascontiguousarray(actual).view(np.uint8),
        np.ascontiguousarray(expected).view(np.uint8),
    )


@pytest.mark.parametrize("algorithm,fn_name", [
    ("openfocus_c", "of_fuse_openfocus_c_tiff_ring"),
    ("openfocus_a", "of_fuse_openfocus_a_tiff_ring"),
])
def test_ring_fast_path_falls_back_for_ndarray_non_tiff_hook_and_preview(
    monkeypatch, tmp_path, algorithm, fn_name,
):
    native = _require_native()
    from core.multi_focus_fusion import MultiFocusFusion
    from fusion_methods import _openfocus_pyramid as pyr_mod
    from fusion_methods import openfocus_a as a_mod

    calls = []
    real = getattr(native, fn_name)

    def spy(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(native, fn_name, spy)
    opts = dict(algorithm=algorithm, use_gpu=False, exposure_match=False, tile_enabled=False)

    rng = np.random.default_rng(77)
    ndarray_frames = [rng.integers(0, 256, (24, 28, 3), dtype=np.uint8) for _ in range(2)]
    MultiFocusFusion(**opts).fuse(ndarray_frames, thread_count=1)
    assert calls == []

    png_sources = []
    for index, image in enumerate(ndarray_frames):
        ok, encoded = cv2.imencode(".png", image)
        assert ok
        path = tmp_path / f"non_tiff_{algorithm}_{index}.png"
        encoded.tofile(str(path))
        png_sources.append(source_frames.scan_source(str(path))[0])
    MultiFocusFusion(**opts).fuse(png_sources, thread_count=1)
    assert calls == []

    paths = _integration_stack(tmp_path, np.uint8)
    mapped = source_frames.map_native_rgb_tiffs([source_frames.scan_source(path)[0] for path in paths])
    ring_mod = __import__("fusion_methods._cpp_tiff_ring", fromlist=["TiffRingPlan"])
    plan = ring_mod.extract_tiff_ring_plan(mapped, mapped[0].shape)
    assert isinstance(plan, ring_mod.TiffRingPlan)
    assert plan.big_endian is False and plan.swap_rb is True
    assert plan.matrices.shape == (len(paths), 3, 3) and plan.gains.shape == (len(paths), 3)

    class Preview:
        publishes_rgb = True

        def ready(self):
            return True

        def update_best(self, *args):
            return None

        def show_positions(self, *args):
            return None

        def show_rgb(self, *args):
            return True

    MultiFocusFusion(**opts).fuse(mapped, thread_count=1, live_preview=Preview())
    assert calls == []

    if algorithm == "openfocus_c":
        real_select = pyr_mod._select_coarsest

        def counted_select(*args):
            return real_select(*args)

        monkeypatch.setattr(pyr_mod, "_select_coarsest", counted_select)
    else:
        real_response = a_mod._weber_burt_response

        def counted_response(*args):
            return real_response(*args)

        monkeypatch.setattr(a_mod, "_weber_burt_response", counted_response)
    MultiFocusFusion(**opts).fuse(
        source_frames.map_native_rgb_tiffs([source_frames.scan_source(path)[0] for path in paths]),
        thread_count=1,
    )
    assert calls == []

    unsupported = source_frames.process_frame(mapped[0], lambda pixels: pixels.copy())
    assert ring_mod.extract_tiff_ring_plan([unsupported], unsupported.shape) is None
    missing = tmp_path / "missing_after_scan.tif"
    tifffile.imwrite(str(missing), np.zeros((24, 28, 3), np.uint8), photometric="rgb",
                     compression=None, metadata=None)
    missing_source = source_frames.map_native_rgb_tiffs([source_frames.scan_source(str(missing))[0]])
    the_plan = ring_mod.extract_tiff_ring_plan(missing_source, missing_source[0].shape)
    assert the_plan is not None
    missing.unlink()
    assert ring_mod.extract_tiff_ring_plan(missing_source, missing_source[0].shape) is None


@pytest.mark.parametrize("algorithm", ["c", "a"])
def test_tiff_ring_multithreaded_warp_and_fuse_stress_bit_exact(tmp_path, algorithm):
    mod = _require_native()
    src_h, src_w = 520, 512
    out_h, out_w = 500, 490
    rng = np.random.default_rng(20261251 if algorithm == "c" else 20261252)
    frames = rng.integers(0, 65536, (2, src_h, src_w, 3), dtype=np.uint16)
    paths, offsets, counts, big_flags, swap_flags = [], [], [], [], []
    for index, image in enumerate(frames):
        path = tmp_path / f"mt_{algorithm}_{index}.tif"
        tifffile.imwrite(
            str(path), image, photometric="rgb", byteorder=">",
            compression=None, metadata=None,
        )
        with tifffile.TiffFile(str(path)) as tif:
            page = tif.pages[0]
            paths.append(str(path))
            offsets.append(int(page.dataoffsets[0]))
            counts.append(int(page.databytecounts[0]))
            big_flags.append(tif.byteorder == ">")
            swap_flags.append(True)
    matrices = np.stack([AFFINE_M, PERSPECTIVE_M])
    minvs = []
    for matrix in matrices:
        minv = lw._inverse(matrix, cv2.INTER_LANCZOS4)
        assert minv is not None
        minvs.append(minv.reshape(3, 3))
    matrix_array = np.stack(minvs, dtype=np.float64)
    gains = np.asarray(RGB_GAINS[:2], dtype=np.float32)
    itemsize = np.dtype(np.uint16).itemsize
    frame_bytes = src_h * src_w * 3 * itemsize
    slot_bytes = out_h * out_w * 3 * itemsize
    assert frame_bytes >= 1 << 20 and out_h >= 64

    def run(output, warp_threads, fuse_threads):
        if algorithm == "c":
            return mod.of_fuse_openfocus_c_tiff_ring(
                paths, offsets, counts, big_flags, swap_flags,
                src_h, src_w, itemsize, matrix_array, gains,
                lw.weight_table(np.uint16), output, out_h, out_w, 2.4,
                num_slots=2, producer_workers=1, warp_threads=warp_threads,
                fuse_threads=fuse_threads, allow_simd=True, cancel_at=-1,
            )
        return mod.of_fuse_openfocus_a_tiff_ring(
            paths, offsets, counts, big_flags, swap_flags,
            src_h, src_w, itemsize, matrix_array, gains,
            lw.weight_table(np.uint16), output, out_h, out_w, 4, 2.4,
            num_slots=2, producer_workers=1, warp_threads=warp_threads,
            fuse_threads=fuse_threads, allow_simd=True, cancel_at=-1,
        )

    baseline = np.empty((out_h, out_w, 3), dtype=np.float32)
    summary = run(baseline, 1, 1)
    assert summary["consumed"] == len(frames)
    assert summary["order_ok"] is True and summary["checksum_ok"] is True
    assert summary["cancelled"] is False
    assert summary["allocated_bytes"] == 2 * slot_bytes + frame_bytes
    for _ in range(5):
        output = np.empty((out_h, out_w, 3), dtype=np.float32)
        summary = run(output, 4, 4)
        assert summary["consumed"] == len(frames)
        assert summary["order_ok"] is True and summary["checksum_ok"] is True
        assert summary["cancelled"] is False
        assert summary["allocated_bytes"] == 2 * slot_bytes + frame_bytes
        np.testing.assert_array_equal(
            np.ascontiguousarray(output).view(np.uint8),
            np.ascontiguousarray(baseline).view(np.uint8),
        )


def _reference_gain(frame, gain, normalize_gain):
    """Bit-exact scalar reference for the fused exposure-gain store step."""
    g = np.asarray(gain, dtype=np.float32)
    if frame.dtype == np.uint8:
        work = frame.astype(np.float32) * g
        return np.clip(np.rint(work), np.float32(0.0), np.float32(255.0)).astype(np.uint8)
    values = frame.astype(np.float32)
    if normalize_gain:
        normalized = values * np.float32(255.0 / 65535.0)
        adjusted = np.clip(
            normalized * g, np.float32(0.0), np.float32(255.0),
        )
        out = adjusted * np.float32(65535.0 / 255.0)
        return np.clip(np.rint(out), np.float32(0.0), np.float32(65535.0)).astype(np.uint16)
    out = values * g
    return np.clip(np.rint(out), np.float32(0.0), np.float32(65535.0)).astype(np.uint16)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("normalize_gain", [False, True], ids=["raw", "normalized"])
def test_tiff_ring_identity_warp_rgb_gain_fast_path_bit_exact(tmp_path, dtype, normalize_gain):
    mod = _require_native()
    frames, matrices, gains, height, width = _identity_job(dtype)
    gain = (1.7, 0.6, 2.3)
    gains = np.asarray([gain] * len(frames), dtype=np.float32)
    paths, offsets, counts, big_flags, swap_flags = _write_tiff_specs(
        tmp_path, frames, byteorder="<", swap_rb=True, prefix="c_identity_gain",
    )
    resolved = _resolved_frames(paths)
    gained = [
        _reference_gain(frame, gain, normalize_gain and dtype == np.uint16)
        for frame in resolved
    ]
    expected = openfocus_c_impl(
        [frame.copy() for frame in gained], use_gpu=False, thread_count=2,
        blend_smoothing=2.4,
    )
    out_h, out_w = height, width
    output = np.empty((out_h, out_w, 3), dtype=_out_dtype(dtype))
    winner = np.empty((out_h, out_w), dtype=np.uint16)
    summary = mod.of_fuse_openfocus_c_tiff_ring(
        paths, offsets, counts, big_flags, swap_flags,
        height, width, np.dtype(dtype).itemsize,
        matrices, gains, lw.weight_table(dtype), output,
        out_h, out_w, 2.4,
        num_slots=3, producer_workers=3, fuse_threads=2,
        allow_simd=True, cancel_at=-1, winner=winner,
        gain_normalize_flags=[normalize_gain] * len(frames),
        warp_threads=2,
    )
    assert summary["consumed"] == len(frames)
    assert summary["order_ok"] is True and summary["checksum_ok"] is True
    assert summary["cancelled"] is False
    np.testing.assert_array_equal(
        np.ascontiguousarray(output).view(np.uint8),
        np.ascontiguousarray(expected).view(np.uint8),
    )


def _run_warp_gain_ring_case(tmp_path, dtype, byteorder, scalar, flags):
    mod = _require_native()
    frames, matrices, minvs, gains, (src_h, src_w), (out_h, out_w), flags = _warp_job(dtype, flags)
    paths, offsets, counts, big_flags, swap_flags = _write_tiff_specs(
        tmp_path, frames, byteorder=byteorder, swap_rb=True, prefix="c_warp_fused",
    )
    resolved = _resolved_frames(paths)
    warped = _expected_warps(resolved, matrices, gains, (out_h, out_w), flags)
    expected = openfocus_c_impl(
        [frame.copy() for frame in warped], use_gpu=False, thread_count=2,
        blend_smoothing=2.4,
    )
    output = np.empty((out_h, out_w, 3), dtype=_out_dtype(dtype))
    winner = np.empty((out_h, out_w), dtype=np.uint16)
    if scalar:
        mod.set_force_scalar(True)
    try:
        summary = mod.of_fuse_openfocus_c_tiff_ring(
            paths, offsets, counts, big_flags, swap_flags,
            src_h, src_w, np.dtype(dtype).itemsize,
            minvs, gains, lw.weight_table(dtype), output,
            out_h, out_w, 2.4,
            num_slots=2, producer_workers=4, fuse_threads=2,
            allow_simd=True, cancel_at=-1, winner=winner,
            warp_threads=2,
        )
    finally:
        if scalar:
            mod.set_force_scalar(False)
    assert summary["consumed"] == len(frames)
    assert summary["order_ok"] is True and summary["checksum_ok"] is True
    assert summary["cancelled"] is False
    np.testing.assert_array_equal(
        np.ascontiguousarray(output).view(np.uint8),
        np.ascontiguousarray(expected).view(np.uint8),
    )


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("scalar", [False, True], ids=["avx2", "scalar"])
def test_tiff_ring_fused_swap_rb_warp_gain_bit_exact(tmp_path, dtype, scalar):
    _run_warp_gain_ring_case(tmp_path, dtype, "<", scalar, cv2.INTER_LANCZOS4)


@pytest.mark.parametrize("scalar", [False, True], ids=["avx2", "scalar"])
def test_tiff_ring_fused_swap_rb_big_endian_tiff_bit_exact(tmp_path, scalar):
    _run_warp_gain_ring_case(tmp_path, np.uint16, ">", scalar, cv2.INTER_LANCZOS4)


@pytest.mark.parametrize("algorithm,fn_name", [
    ("openfocus_c", "of_fuse_openfocus_c_tiff_ring"),
    ("openfocus_a", "of_fuse_openfocus_a_tiff_ring"),
])
def test_tiff_ring_mid_stack_cancel_stops_early_and_raises(monkeypatch, tmp_path, algorithm, fn_name):
    native = _require_native()
    from core.multi_focus_fusion import MultiFocusFusion
    from core.registration import RegistrationCancelled

    paths = _integration_stack(tmp_path, np.uint8, count=4)
    sources = _registered_sources(paths, aligned=False)
    summaries = []
    real = getattr(native, fn_name)

    def spy(*args, **kwargs):
        result = real(*args, **kwargs)
        summaries.append(result)
        return result

    monkeypatch.setattr(native, fn_name, spy)
    progress = []
    cancel_after_first = False

    def on_progress(done, total):
        nonlocal cancel_after_first
        progress.append((done, total))
        if done >= 1:
            cancel_after_first = True

    opts = dict(algorithm=algorithm, use_gpu=False, exposure_match=False, tile_enabled=False)
    with pytest.raises(RegistrationCancelled):
        MultiFocusFusion(**opts).fuse(
            sources, thread_count=1,
            progress_callback=on_progress,
            should_cancel=lambda: cancel_after_first,
        )

    assert len(summaries) == 1
    assert summaries[0]["cancelled"] is True
    assert summaries[0]["consumed"] == 1
    expected_total = len(paths) + 1 if algorithm == "openfocus_c" else len(paths)
    assert progress == [(0, expected_total), (1, expected_total)]


@pytest.mark.parametrize("algorithm,fn_name", [
    ("openfocus_c", "of_fuse_openfocus_c_tiff_ring"),
    ("openfocus_a", "of_fuse_openfocus_a_tiff_ring"),
])
def test_tiff_ring_reports_incremental_per_frame_progress(monkeypatch, tmp_path, algorithm, fn_name):
    native = _require_native()
    from core.multi_focus_fusion import MultiFocusFusion

    paths = _integration_stack(tmp_path, np.uint8, count=4)
    sources = _registered_sources(paths, aligned=False)
    calls = []
    real = getattr(native, fn_name)

    def spy(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(native, fn_name, spy)
    progress = []
    opts = dict(algorithm=algorithm, use_gpu=False, exposure_match=False, tile_enabled=False)
    MultiFocusFusion(**opts).fuse(
        sources, thread_count=1,
        progress_callback=lambda done, total: progress.append((done, total)),
    )

    assert len(calls) == 1
    n_frames = len(paths)
    if algorithm == "openfocus_c":
        expected = [(i, n_frames + 1) for i in range(n_frames + 2)]
    else:
        expected = [(i, n_frames) for i in range(n_frames + 1)]
    assert progress == expected


def test_tiff_ring_rejects_source_transforms_and_raises_on_disk_modification(tmp_path):
    from dataclasses import replace
    from fusion_methods import _cpp_tiff_ring as ring_mod

    path = tmp_path / "validated.tif"
    image = np.zeros((24, 28, 3), dtype=np.uint8)
    tifffile.imwrite(str(path), image, photometric="rgb", compression=None, metadata=None)
    mapped = source_frames.map_native_rgb_tiffs([source_frames.scan_source(str(path))[0]])

    transformed = replace(mapped[0], transforms=({"kind": "flip", "code": 1},))
    assert ring_mod.extract_tiff_ring_plan([transformed], transformed.shape) is None

    assert ring_mod.extract_tiff_ring_plan(mapped, mapped[0].shape) is not None
    with open(path, "ab") as stream:
        stream.write(b"\x00")
    with pytest.raises(OSError):
        ring_mod.extract_tiff_ring_plan(mapped, mapped[0].shape)


def _write_noncontiguous_multistrip_tiff(path, image, *, rowsperstrip, byteorder="<"):
    """Write a valid classic RGB TIFF whose uncompressed strips are separated by padding."""
    import struct

    height, width, channels = image.shape
    assert channels == 3 and image.dtype in (np.uint8, np.uint16)
    bps = image.dtype.itemsize * 8
    raw = np.ascontiguousarray(image.astype(image.dtype.newbyteorder(byteorder))).tobytes()
    row_bytes = width * 3 * image.dtype.itemsize

    strips = []
    for y0 in range(0, height, rowsperstrip):
        y1 = min(height, y0 + rowsperstrip)
        strips.append(raw[y0 * row_bytes:y1 * row_bytes])
    n_strips = len(strips)
    assert n_strips >= 2

    endian = byteorder
    buf = bytearray()
    buf.extend(b"II" if endian == "<" else b"MM")
    buf.extend(struct.pack(f"{endian}HI", 42, 8))

    # Reserve IFD with 10 tags: 2 + 10*12 + 4 = 126 bytes starting at offset 8.
    num_tags = 10
    ifd_offset = 8
    after_ifd = ifd_offset + 2 + num_tags * 12 + 4
    bps_offset = after_ifd
    strip_offs_offset = bps_offset + 6
    strip_cnts_offset = strip_offs_offset + 4 * n_strips
    data_cursor = strip_cnts_offset + 4 * n_strips

    strip_offsets = []
    strip_counts = []
    strip_blobs = bytearray()
    gap = b"\xA5" * 19
    for chunk in strips:
        strip_offsets.append(data_cursor + len(strip_blobs))
        strip_counts.append(len(chunk))
        strip_blobs.extend(chunk)
        strip_blobs.extend(gap)

    def pack_entry(tag, ftype, count, val_or_off):
        if ftype == 3 and count == 1:
            packed_val = struct.pack(f"{endian}HH", val_or_off, 0)
        else:
            packed_val = struct.pack(f"{endian}I", val_or_off)
        return struct.pack(f"{endian}HHI", tag, ftype, count) + packed_val

    entries = [
        (256, 4, 1, width),
        (257, 4, 1, height),
        (258, 3, 3, bps_offset),
        (259, 3, 1, 1),
        (262, 3, 1, 2),
        (273, 4, n_strips, strip_offs_offset),
        (277, 3, 1, 3),
        (278, 4, 1, rowsperstrip),
        (279, 4, n_strips, strip_cnts_offset),
        (284, 3, 1, 1),
    ]
    assert len(entries) == num_tags
    buf.extend(struct.pack(f"{endian}H", num_tags))
    for tag, ftype, count, val in entries:
        buf.extend(pack_entry(tag, ftype, count, val))
    buf.extend(struct.pack(f"{endian}I", 0))
    assert len(buf) == after_ifd
    buf.extend(struct.pack(f"{endian}3H", bps, bps, bps))
    buf.extend(struct.pack(f"{endian}{n_strips}I", *strip_offsets))
    buf.extend(struct.pack(f"{endian}{n_strips}I", *strip_counts))
    assert len(buf) == data_cursor
    buf.extend(strip_blobs)
    Path(path).write_bytes(buf)


def _strip_stack(
    tmp_path, dtype, *, compression, byteorder, rowsperstrip,
    count=3, height=72, width=80, noncontiguous=False, tag="strip",
):
    rng = np.random.default_rng(20261261 if dtype == np.uint8 else 20261262)
    hi = 256 if dtype == np.uint8 else 65536
    base = rng.integers(0, hi, (height, width, 3), dtype=dtype)
    # Add smooth runs as well as high-frequency regions to exercise both PackBits literal & RLE runs.
    base[:12, :, :] = (hi // 3)
    paths = []
    for index in range(count):
        image = base.copy()
        y0, x0 = (index * 11) % (height - 16), (index * 13) % (width - 16)
        delta = (hi // 5) * (index + 1)
        image[y0:y0 + 16, x0:x0 + 16] = np.clip(
            image[y0:y0 + 16, x0:x0 + 16].astype(np.uint32) + delta, 0, hi - 1,
        ).astype(dtype)
        shift = np.float32([[1, 0, index * 0.55], [0, 1, -index * 0.35]])
        image = cv2.warpAffine(
            image, shift, (width, height), flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        )
        # Apply slight per-frame brightness shift so exposure matching computes non-unit gains.
        scale = 1.0 + 0.08 * (index - 1)
        image = np.clip(np.rint(image.astype(np.float32) * scale), 0, hi - 1).astype(dtype)
        path = tmp_path / f"{tag}_{dtype.__name__}_{index}.tif"
        if noncontiguous:
            _write_noncontiguous_multistrip_tiff(
                path, image, rowsperstrip=rowsperstrip, byteorder=byteorder,
            )
        else:
            tifffile.imwrite(
                str(path), image, photometric="rgb", byteorder=byteorder,
                compression=compression, rowsperstrip=rowsperstrip, metadata=None,
            )
        paths.append(str(path))
    return paths


@pytest.mark.parametrize("algorithm,fn_name", [
    ("openfocus_c", "of_fuse_openfocus_c_tiff_ring"),
    ("openfocus_a", "of_fuse_openfocus_a_tiff_ring"),
])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("byteorder", ["<", ">"], ids=["le", "be"])
def test_multistrip_uncompressed_tiff_ring_bit_exact(
    monkeypatch, tmp_path, algorithm, fn_name, dtype, byteorder,
):
    native = _require_native()
    from core.multi_focus_fusion import MultiFocusFusion
    from fusion_methods import _cpp_tiff_ring as ring_mod

    paths = _strip_stack(
        tmp_path, dtype, compression=None, byteorder=byteorder, rowsperstrip=11,
        noncontiguous=True, tag=f"ms_uncomp_{algorithm}_{byteorder == '>'}",
    )
    sources = _registered_sources(paths, aligned=True)
    plan = ring_mod.extract_tiff_ring_plan(sources, sources[0].shape)
    assert plan is not None
    assert plan.compressions == (1,) * len(paths)
    assert plan.big_endians == (byteorder == ">",) * len(paths)
    assert all(len(offs) > 1 for offs in plan.strip_offsets)

    calls = []
    real = getattr(native, fn_name)

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(native, fn_name, spy)
    opts = dict(algorithm=algorithm, use_gpu=False, exposure_match=True, tile_enabled=False)
    actual = MultiFocusFusion(**opts).fuse(sources, thread_count=2)
    assert len(calls) == 1
    assert calls[0]["compressions"] == [1] * len(paths)
    assert all(len(s) > 1 for s in calls[0]["strip_offsets"])

    with monkeypatch.context() as patch:
        _patch_non_ring_reference(patch, native, ring_mod, dtype)
        expected = MultiFocusFusion(**opts).fuse(_registered_sources(paths, aligned=True), thread_count=2)
    assert len(calls) == 1
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    np.testing.assert_array_equal(
        np.ascontiguousarray(actual).view(np.uint8),
        np.ascontiguousarray(expected).view(np.uint8),
    )


@pytest.mark.parametrize("algorithm,fn_name", [
    ("openfocus_c", "of_fuse_openfocus_c_tiff_ring"),
    ("openfocus_a", "of_fuse_openfocus_a_tiff_ring"),
])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("byteorder", ["<", ">"], ids=["le", "be"])
@pytest.mark.parametrize("strip_mode,rps,expected_strips", [
    ("single", 72, 1),
    ("multi", 9, 8),
])
def test_packbits_tiff_ring_aligned_gain_roi_bit_exact(
    monkeypatch, tmp_path, algorithm, fn_name, dtype, byteorder, strip_mode, rps, expected_strips,
):
    native = _require_native()
    from core.multi_focus_fusion import MultiFocusFusion
    from fusion_methods import _cpp_tiff_ring as ring_mod

    paths = _strip_stack(
        tmp_path, dtype, compression="packbits", byteorder=byteorder, rowsperstrip=rps,
        tag=f"pb_{strip_mode}_{algorithm}_{byteorder == '>'}",
    )

    def make_cropped_sources():
        aligned = _registered_sources(paths, aligned=True)
        return [source_frames.crop_frame(frame, 5, 7, 64, 56) for frame in aligned]

    sources = make_cropped_sources()
    plan = ring_mod.extract_tiff_ring_plan(sources, sources[0].shape)
    assert plan is not None
    assert plan.compressions == (32773,) * len(paths)
    assert plan.big_endians == (byteorder == ">",) * len(paths)
    assert plan.rows_per_strip == (rps,) * len(paths)
    assert all(len(offs) == expected_strips for offs in plan.strip_offsets)
    assert (plan.out_h, plan.out_w) == (56, 64)

    calls = []
    real = getattr(native, fn_name)

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(native, fn_name, spy)
    opts = dict(algorithm=algorithm, use_gpu=False, exposure_match=True, tile_enabled=False)
    # thread_count=4 with multi-strip (8 strips >= 4) exercises parallel_for PackBits strip decode.
    actual = MultiFocusFusion(**opts).fuse(sources, thread_count=4)
    assert len(calls) == 1
    assert calls[0]["compressions"] == [32773] * len(paths)
    assert all(len(s) == expected_strips for s in calls[0]["strip_offsets"])

    with monkeypatch.context() as patch:
        _patch_non_ring_reference(patch, native, ring_mod, dtype)
        expected = MultiFocusFusion(**opts).fuse(make_cropped_sources(), thread_count=4)
    assert len(calls) == 1
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    np.testing.assert_array_equal(
        np.ascontiguousarray(actual).view(np.uint8),
        np.ascontiguousarray(expected).view(np.uint8),
    )


def test_packbits_tiff_ring_rejects_unsupported_compression_and_corrupt_stream(tmp_path):
    mod = _require_native()
    frames, matrices, gains, height, width = _identity_job(np.uint8)
    rps = 8
    paths, offsets, counts, big_flags, swap_flags = [], [], [], [], []
    strip_offsets, strip_byte_counts = [], []
    for index, image in enumerate(frames):
        path = tmp_path / f"pb_err_{index}.tif"
        tifffile.imwrite(
            str(path), image, photometric="rgb", byteorder="<",
            compression="packbits", rowsperstrip=rps, metadata=None,
        )
        with tifffile.TiffFile(str(path)) as tif:
            page = tif.pages[0]
            offs = [int(o) for o in page.dataoffsets]
            cnts = [int(c) for c in page.databytecounts]
            paths.append(str(path))
            offsets.append(offs[0])
            counts.append(sum(cnts))
            big_flags.append(False)
            swap_flags.append(True)
            strip_offsets.append(offs)
            strip_byte_counts.append(cnts)

    output = np.empty((height, width, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="unsupported TIFF compression"):
        mod.of_fuse_openfocus_c_tiff_ring(
            paths, offsets, counts, big_flags, swap_flags,
            height, width, 1, matrices, gains, lw.weight_table(np.uint8),
            output, height, width, 2.4,
            num_slots=2, producer_workers=2, fuse_threads=1,
            allow_simd=False, cancel_at=-1,
            compressions=[8] * len(frames),
            rows_per_strip=[rps] * len(frames),
            strip_offsets=strip_offsets,
            strip_byte_counts=strip_byte_counts,
        )

    short_counts = [list(c) for c in strip_byte_counts]
    short_counts[1][0] = 1
    with pytest.raises(RuntimeError, match="PackBits"):
        mod.of_fuse_openfocus_a_tiff_ring(
            paths, offsets, counts, big_flags, swap_flags,
            height, width, 1, matrices, gains, lw.weight_table(np.uint8),
            output, height, width, 4, 2.4,
            num_slots=2, producer_workers=2, fuse_threads=1,
            allow_simd=False, cancel_at=-1, warp_threads=2,
            compressions=[32773] * len(frames),
            rows_per_strip=[rps] * len(frames),
            strip_offsets=strip_offsets,
            strip_byte_counts=short_counts,
        )

    # Valid run immediately after error completes cleanly without deadlock.
    summary = mod.of_fuse_openfocus_c_tiff_ring(
        paths, offsets, counts, big_flags, swap_flags,
        height, width, 1, matrices, gains, lw.weight_table(np.uint8),
        output, height, width, 2.4,
        num_slots=2, producer_workers=2, fuse_threads=1,
        allow_simd=False, cancel_at=-1, warp_threads=4,
        compressions=[32773] * len(frames),
        rows_per_strip=[rps] * len(frames),
        strip_offsets=strip_offsets,
        strip_byte_counts=strip_byte_counts,
    )
    assert summary["consumed"] == len(frames) and not summary["cancelled"]


@pytest.mark.parametrize("algorithm,fn_name", [
    ("openfocus_c", "of_fuse_openfocus_c_tiff_ring"),
    ("openfocus_a", "of_fuse_openfocus_a_tiff_ring"),
])
@pytest.mark.parametrize("kind", ["deflate", "tiled"])
def test_unsupported_tiff_compression_and_tiled_fallback_cleanly(
    monkeypatch, tmp_path, algorithm, fn_name, kind,
):
    native = _require_native()
    from core.multi_focus_fusion import MultiFocusFusion
    from fusion_methods import _cpp_tiff_ring as ring_mod

    rng = np.random.default_rng(20261271 if kind == "deflate" else 20261272)
    paths = []
    for index in range(3):
        image = rng.integers(0, 256, (48, 48, 3), dtype=np.uint8)
        path = tmp_path / f"unsupported_{kind}_{algorithm}_{index}.tif"
        if kind == "deflate":
            tifffile.imwrite(str(path), image, photometric="rgb", compression="zlib", metadata=None)
        else:
            tifffile.imwrite(
                str(path), image, photometric="rgb", compression=None, tile=(32, 32), metadata=None,
            )
        paths.append(str(path))

    sources = [source_frames.scan_source(p)[0] for p in paths]
    assert ring_mod.extract_tiff_ring_plan(sources, sources[0].shape) is None

    calls = []
    real = getattr(native, fn_name)

    def spy(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(native, fn_name, spy)
    opts = dict(algorithm=algorithm, use_gpu=False, exposure_match=False, tile_enabled=False)
    fused = MultiFocusFusion(**opts).fuse(sources, thread_count=2)
    assert calls == []
    assert fused.shape == (48, 48, 3) and fused.dtype == np.uint8
    resolved = _resolved_frames(paths)
    expected = MultiFocusFusion(**opts).fuse(resolved, thread_count=2)
    np.testing.assert_array_equal(fused, expected)
