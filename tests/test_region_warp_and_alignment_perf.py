"""Tests for region-direct deferred warping, direct-RGB digest reuse, and fused OpenFocus 4D search."""

import os
from contextlib import nullcontext
from pathlib import Path
from threading import Event

import cv2
import numpy as np
import pytest
import tifffile

from core import _alignment_kernels as kernels
from core import frame_resolution_cache as frc
from core import openfocus_alignment as oa
from core.aligned_previews import can_preview, registered_preview
from core.frame_storage import scratch_directory
from core.image_loader import ImageStackLoader
from core.registration import ImageRegistration, PerspectiveWarp, RegistrationCancelled, _perspective_source, apply_alignment_plan
from core.source_frames import (
    ProcessedFrame,
    borrow_frame_region,
    crop_frame,
    is_direct_rgb_tiff,
    map_native_rgb_tiffs,
    resolve_frame,
    resolve_region,
    select_frame_scratch,
)


def _textured_rgb(h: int, w: int, dtype=np.uint16, seed: int = 11) -> np.ndarray:
    rng = np.random.default_rng(seed)
    max_val = np.iinfo(dtype).max if np.issubdtype(dtype, np.integer) else 255.0
    lh, lw = max(8, h // 8), max(8, w // 8)
    low = (rng.integers(max(1, int(max_val) // 10), int(max_val * 0.9), (lh, lw, 3), dtype=dtype)
           if np.issubdtype(dtype, np.integer) else rng.uniform(10.0, 230.0, (lh, lw, 3)).astype(np.float32))
    base = cv2.resize(low, (w, h), interpolation=cv2.INTER_CUBIC)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    wave = (np.sin(xx * 0.13 + yy * 0.07) + np.cos(xx * 0.09 - yy * 0.11)) * (float(max_val) * 0.05)
    if np.issubdtype(dtype, np.integer):
        return np.clip(base.astype(np.int32) + wave[..., None].astype(np.int32), 0, int(max_val)).astype(dtype)
    return np.ascontiguousarray(base + wave[..., None], dtype=dtype)


def _direct_rgb_tiff_frames(tmp_path: Path, rgb_list: list[np.ndarray], prefix: str = "f"):
    paths = []
    for idx, rgb in enumerate(rgb_list):
        p = tmp_path / f"{prefix}_{idx:02d}.tif"
        tifffile.imwrite(str(p), np.ascontiguousarray(rgb), photometric="rgb", compression=None, rowsperstrip=rgb.shape[0])
        paths.append(str(p))
    ok, msg, loaded, _ = ImageStackLoader().load_from_filepaths(paths)
    assert ok, msg
    mapped = map_native_rgb_tiffs(loaded)
    assert all(is_direct_rgb_tiff(f) for f in mapped)
    return mapped, paths


@pytest.mark.parametrize('interpolation', ['linear', 'cubic'])
@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
def test_similarity_crop_uses_full_frame_coordinates_across_bands(tmp_path, interpolation, dtype):
    rgb = _textured_rgb(641, 224, dtype=dtype, seed=67)
    (frame,), _ = _direct_rgb_tiff_frames(tmp_path, [rgb])
    image = resolve_frame(frame)
    fp = oa._build_source_fingerprint(frame, image, None)
    f8 = (0., 0., -0.72430688, 2.60312271, -1.19925511, 0.98522937, 0.98522937, 1.)
    tf = oa.AlignmentTransform(1, f8, f8, fp, 0)
    full = oa.apply_alignment(image, tf, interpolation=interpolation)
    for source in (image, frame):
        crop = oa.apply_alignment_region(source, tf, 20, 18, 127, 567,
                                         interpolation=interpolation, should_cancel=lambda: False)
        np.testing.assert_array_equal(crop, full[18:585, 20:147])


def test_direct_rgb_tiff_digest_lifecycle_and_cancellation(tmp_path, monkeypatch):
    rgb = _textured_rgb(96, 128, dtype=np.uint16, seed=17)
    (frame,), (tiff_path,) = _direct_rgb_tiff_frames(tmp_path, [rgb])
    assert frc.get_source_digest(frame) is None
    calls, orig_hash = [], oa._hash_pixels
    monkeypatch.setattr(oa, "_hash_pixels", lambda img, c: (calls.append(1), orig_hash(img, c))[1])

    with frc.render_scope([frame]) as scope:
        with pytest.raises(RegistrationCancelled):
            oa._pixel_digest(resolve_frame(frame), lambda: True, source=frame)
        assert frc.get_source_digest(frame) is None

        fp = _perspective_source(frame, resolve_frame(frame), None)
        assert not scope.enabled and len(calls) == 1
        assert fp.validate_direct_source(frame, None) is True and not scope.enabled and len(calls) == 1
        fp.validate_pixels(resolve_frame(frame), None, source=frame)
        assert len(calls) == 1

        bad_fp = oa.SourceFingerprint(fp.shape, fp.dtype, "0" * 64, fp.path, fp.page, fp.file_stamp, fp.context)
        with pytest.raises(ValueError, match="pixels changed"):
            bad_fp.validate_direct_source(frame, None)
        with open(tiff_path, "ab") as stream:
            stream.write(b"\x00\x00")
        with pytest.raises(OSError, match="Source changed"):
            fp.validate_direct_source(frame, None)
    assert frc.get_source_digest(frame) is None


@pytest.mark.parametrize('mode', ['replace', 'overwrite', 'admission'])
def test_deferred_warp_rejects_modified_tiff(tmp_path, monkeypatch, mode):
    from core import resource_policy

    rgb = _textured_rgb(64, 80, seed=19)
    (frame,), (path,) = _direct_rgb_tiff_frames(tmp_path, [rgb])
    _, (replacement,) = _direct_rgb_tiff_frames(tmp_path, [np.bitwise_not(rgb)], prefix='replacement')
    with frc.render_scope([frame]):
        fp = _perspective_source(frame, resolve_frame(frame), None)
        warp = PerspectiveWarp(fp, (1, 0, -1, 0, 1, -1, 0, 0, 1), '<f8', (79, 63))
        stamp = os.stat(path)
        assert os.stat(replacement).st_size == stamp.st_size
        if mode == 'replace':
            os.utime(replacement, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
            os.replace(replacement, path)
            assert (os.stat(path).st_size, os.stat(path).st_mtime_ns) == frame.fingerprint
        elif mode == 'overwrite':
            Path(path).write_bytes(Path(replacement).read_bytes())
            os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
            assert (os.stat(path).st_size, os.stat(path).st_mtime_ns) == frame.fingerprint
        else:
            orig_req = resource_policy.require_memory
            monkeypatch.setattr(resource_policy, 'require_memory', lambda sz: (os.replace(replacement, path), orig_req(sz))[1])
        with pytest.raises(OSError, match='Source changed'):
            warp.warp_region(frame, 5, 4, 12, 10)


def test_direct_tiff_crop_cancellation_validation_and_cache_regions(tmp_path):
    rgb = _textured_rgb(64, 80, seed=20)
    (frame,), _ = _direct_rgb_tiff_frames(tmp_path, [rgb])
    cancelled = Event()
    parent = crop_frame(frame, 4, 5, 60, 45, should_cancel=cancelled.is_set)
    child = crop_frame(parent, 2, 3, 30, 25)
    np.testing.assert_array_equal(resolve_region(child, 1, 3, 6, 5), rgb[11:16, 7:13, ::-1])
    cancelled.set()
    for op in (lambda: resolve_region(child, 1, 3, 6, 5), lambda: resolve_frame(child)):
        with pytest.raises(RegistrationCancelled):
            op()
    with pytest.raises(RegistrationCancelled):
        with borrow_frame_region(child, np.s_[3:8, 1:7]):
            pytest.fail('Cancelled crop yielded pixels')

    bad_parent = crop_frame(frame, 78, 4, 4, 10)
    bad_child = crop_frame(bad_parent, 0, 0, 2, 10)
    for op in (lambda: resolve_frame(bad_child), lambda: resolve_region(bad_parent, 0, 0, 2, 10)):
        with pytest.raises(ValueError, match='declared shape'):
            op()

    with scratch_directory(), frc.render_scope([frame]) as scope:
        select_frame_scratch([frame])
        pixels = resolve_frame(frame)
        np.testing.assert_array_equal(resolve_frame(crop_frame(pixels, 1, 2, 7, 8)), rgb[2:10, 1:8, ::-1])
        np.testing.assert_array_equal(resolve_region(pixels, 1, 2, 7, 8), rgb[2:10, 1:8, ::-1])
        assert scope.enabled


@pytest.mark.parametrize('backend', ['native', 'numba', 'numpy'])
@pytest.mark.parametrize('divisor', [128, 1024])
@pytest.mark.parametrize('rotate', [False, True])
def test_rectangular_grid_retains_vertical_overlap(monkeypatch, backend, divisor, rotate):
    if backend == 'native' and kernels.load_native() is None:
        pytest.skip('C++ alignment kernels unavailable')
    if backend == 'numba':
        monkeypatch.setattr(kernels, 'load_native', lambda: None)
        if not kernels.available():
            pytest.skip('Numba alignment kernels unavailable')
    if backend == 'numpy':
        monkeypatch.setattr(kernels, 'available', lambda: False)
    rng = np.random.default_rng(23)
    if rotate:
        image = rng.integers(0, 65536, (32, 128), dtype=np.uint16)
        reference = np.zeros_like(image)
        reference[:, 48:80] = np.rot90(image[:, 1:33])
        base = (16., 16., 64., 16., 90., 1., 1., 1.)
    else:
        image = rng.integers(0, 65536, (128, 32), dtype=np.uint16)
        reference = np.zeros_like(image)
        reference[64:] = image[:64]
        base = (0., 0., 0., 64., 0., 1., 1., 1.)
    best, _, _ = oa.grid_level_4d(reference, image, base, (0, .01, 0, 0), divisor=divisor)
    np.testing.assert_array_equal(best, base)


def test_score_grid_4d_slice_matches_chunk_fallback_and_signed_ranges(monkeypatch):
    level = np.zeros((16, 16), dtype=np.uint16)
    found, _, _ = oa.grid_level_4d(level, level, oa._IDENTITY_F8, (0, 0, -0.10, -5))
    np.testing.assert_array_equal(found, oa._IDENTITY_F8)

    if not kernels.available():
        pytest.skip("Numba alignment kernels unavailable")
    ref_rgb = _textured_rgb(137, 173, dtype=np.uint16, seed=31)
    m = cv2.getRotationMatrix2D((86.0, 68.0), 1.35, 1.012)
    m[0, 2] += 3.2
    m[1, 2] -= 2.4
    test_rgb = cv2.warpAffine(ref_rgb, m, (173, 137), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    ref_u16, test_u16 = oa._alignment_gray16(ref_rgb, None), oa._alignment_gray16(test_rgb, None)
    kw = dict(h_pct=6.0, v_pct=6.0, rot_deg=3.0, mag_pct=2.5, min_dim=64, divisor=100, grid_half=6, max_rounds=12)
    f8_fast, r_fast = oa.align_pair_wide(ref_u16, test_u16, **kw)
    orig_score = oa._score_chunk
    monkeypatch.setattr(oa, "_score_chunk", lambda *a, **k: orig_score(*a, **k))
    f8_ref, r_ref = oa.align_pair_wide(ref_u16, test_u16, **kw)
    assert r_fast == r_ref
    np.testing.assert_array_equal(f8_fast.view(np.uint32), f8_ref.view(np.uint32))

    flat_a, flat_b = np.zeros((71, 93), dtype=np.uint16), np.zeros((71, 93), dtype=np.uint16)
    monkeypatch.undo()
    f8_ff, _ = oa.align_pair_wide(flat_a, flat_b, h_pct=4.0, v_pct=4.0, rot_deg=2.0, mag_pct=1.0, grid_half=4)
    monkeypatch.setattr(oa, "_score_chunk", lambda *a, **k: orig_score(*a, **k))
    f8_fr, _ = oa.align_pair_wide(flat_a, flat_b, h_pct=4.0, v_pct=4.0, rot_deg=2.0, mag_pct=1.0, grid_half=4)
    np.testing.assert_array_equal(f8_ff.view(np.uint32), f8_fr.view(np.uint32))


@pytest.mark.parametrize('pool_busy', [False, True])
def test_dense_native_search_checks_cancellation_between_small_slices(monkeypatch, pool_busy):
    if not kernels.available():
        pytest.skip('Numba alignment kernels unavailable')
    cancelled, slice_work, level = Event(), [], np.zeros((1024, 1024), dtype=np.uint16)
    monkeypatch.setattr(oa, '_alignment_workers', lambda *a, **k: 4)
    score = kernels.score_grid_4d_slice

    def cancel_inside_slice(*args):
        ref_grid, start, stop = args[0], args[-5], args[-4]
        slice_work.append((stop - start) * ref_grid.size)
        cancelled.set()
        if stop - start == 1:
            score(*args)

    monkeypatch.setattr(kernels, 'score_grid_4d_slice', cancel_inside_slice)
    with oa._PARALLEL_BATCH_LOCK if pool_busy else nullcontext():
        with pytest.raises(RegistrationCancelled):
            oa.grid_level_4d(level, level, oa._IDENTITY_F8, (0.1, 0.1, 0.05, 0), divisor=level.size, should_cancel=cancelled.is_set)
    assert slice_work and max(slice_work) == level.size
    if pool_busy:
        assert slice_work == [level.size]


def test_estimate_alignment_plan_pyramid_reuse_exact():
    base = _textured_rgb(160, 200, dtype=np.uint16, seed=41)
    rgb0 = cv2.warpAffine(base, np.float32([[1, 0, 2.0], [0, 1, -1.5]]), (200, 160), borderMode=cv2.BORDER_REFLECT)
    rgb3 = cv2.warpAffine(base, np.float32([[1, 0, -2.5], [0, 1, 1.8]]), (200, 160), borderMode=cv2.BORDER_REFLECT)
    frames = [np.ascontiguousarray(x[..., ::-1]) for x in (rgb0, base.copy(), base.copy(), rgb3)]
    plan = oa.estimate_alignment_plan(frames, reference_frame=2, max_shift_ratio=0.05, rotation=2.0, magnification=2.0)
    grays = [oa._alignment_gray16(x, None) for x in frames]
    for idx in (0, 3):
        pair, rounds = oa.align_pair_wide(grays[1], grays[idx], h_pct=5.0, v_pct=5.0, rot_deg=2.0, mag_pct=2.0)
        assert plan.transforms[idx].f8 == tuple(float(v) for v in pair) and plan.transforms[idx].rounds == rounds


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
@pytest.mark.parametrize("channels", [None, 1, 3, 4])
def test_perspective_warp_region_bit_exact(dtype, channels):
    h, w = 180, 220
    rgb = _textured_rgb(h, w, dtype=dtype, seed=53)
    if channels is None:
        img = np.ascontiguousarray(rgb[:, :, 0])
    elif channels == 1:
        img = np.ascontiguousarray(rgb[:, :, :1])
    elif channels == 3:
        img = rgb[..., ::-1]
    else:
        alpha = np.full((h, w, 1), 255 if dtype != np.float32 else 1.0, dtype=dtype)
        img = np.ascontiguousarray(np.concatenate([rgb, alpha], axis=2))
    if dtype == np.float32:
        img = np.ascontiguousarray(img)
        img[20, 30], img[40, 50] = np.nan, -0.0

    src_fp = _perspective_source(img, img, None)
    matrices = [
        np.array([[1.0, 0.0, -7.0], [0.0, 1.0, -5.0], [0.0, 0.0, 1.0]], dtype=np.float32),
        np.array([[0.985, 0.018, -11.4], [-0.014, 0.991, 9.7], [8e-5, -6e-5, 1.0]], dtype=np.float32),
        np.array([[1.02, -0.015, 25.0], [0.012, 1.01, -18.0], [-5e-5, 7e-5, 1.0]], dtype=np.float64),
    ]
    rois = [(0, 0, 64, 64), (53, 41, 79, 67), (132, 96, 64, 64), (195, 159, 1, 1), (10, 10, 0, 10)]
    view = (lambda a: a.view(np.uint32)) if dtype == np.float32 else (lambda a: a)
    for mat in matrices:
        warp = PerspectiveWarp(src_fp, tuple(mat.flat), mat.dtype.str, (196, 160))
        full = warp(img)
        for rx, ry, rw, rh in rois:
            expected = full[ry:ry + rh, rx:rx + rw]
            np.testing.assert_array_equal(view(warp.warp_region(img, rx, ry, rw, rh)), view(expected))
            if channels in (3, 4) and rw > 0 and rh > 0:
                np.testing.assert_array_equal(view(warp.warp_region(img, rx, ry, rw, rh, channels=2)), view(expected[:, :, :2]))


@pytest.mark.parametrize('use_numba', [True, False])
def test_perspective_warp_region_matches_lanczos_rounding_and_admission(monkeypatch, use_numba):
    from core import resource_policy

    if use_numba and not kernels.available():
        pytest.skip('Numba alignment kernels unavailable')
    if not use_numba:
        monkeypatch.setattr(kernels, 'available', lambda: False)
    image = np.zeros((128, 128), dtype=np.uint16)
    image[:, 57] = 65535
    p, b = 17 / 2048, 44691 / 131072
    matrix = np.array([[1, -b, 0], [0, 1, 0], [-p, p * b, 1]], dtype=np.float64)
    warp = PerspectiveWarp(_perspective_source(image, image, None), tuple(matrix.flat), matrix.dtype.str, (65, 65))
    np.testing.assert_array_equal(warp.warp_region(image, 64, 64, 1, 1), warp(image)[64:, 64:])

    if not use_numba:
        small = _textured_rgb(48, 64)
        f_warp = PerspectiveWarp(_perspective_source(small, small, None), tuple((-np.eye(3)).flat), np.dtype(np.float64).str, (64, 48))
        monkeypatch.setattr(resource_policy, 'require_memory', lambda sz: (_ for _ in ()).throw(
            resource_policy.ResourceLimitError('Only the tile fits')) if sz > small.dtype.itemsize * small.shape[2] else None)
        with pytest.raises(resource_policy.ResourceLimitError, match='Only the tile fits'):
            f_warp.warp_region(small, 4, 5, 1, 1)


def test_opencl_ecc_warp_keeps_lanczos_pixels_at_stripes_and_rounding_edges(monkeypatch):
    from core import _perspective_gpu as perspective
    from fusion_methods import _openfocus_gpu

    if perspective._host_options() is None or cv2.ipp.useIPP_NotExact():
        pytest.skip('requires the audited OpenCV Windows warp path or an ARM host')
    cl = pytest.importorskip('pyopencl')
    device = _openfocus_gpu._device(cl)
    if (device is None or not device.endian_little or 'cl_khr_fp64' not in device.extensions.split()
            or not device.double_fp_config & cl.device_fp_config.ROUND_TO_NEAREST
            or (perspective._host_options() and not perspective._has_fast_fma(cl, device))
            or not (device.host_unified_memory or _openfocus_gpu._free_vram(device))):
        pytest.skip('requires an admitted OpenCL GPU with FP64')
    monkeypatch.setattr(perspective, '_MIN_PIXELS', 0)
    image = _textured_rgb(530, 785, dtype=np.uint8, seed=55)
    p, b = 17 / 2048, 44691 / 131072
    backend = perspective.ExactPerspectiveGpu()
    try:
        for matrix, dsize in ((np.array([[.993, -.004, 5.37], [.003, 1.002, -3.81], [1e-5, -2e-5, 1]]), (777, 517)),
                              (np.array([[1, -b, 0], [0, 1, 0], [-p, p * b, 1]]), (65, 65))):
            np.testing.assert_array_equal(backend.warp(image, matrix, dsize, None),
                                          cv2.warpPerspective(image, matrix, dsize, flags=cv2.INTER_LANCZOS4))
    finally:
        backend.close()


def test_perspective_warp_region_direct_rgb_tiff_closes_handles_on_windows(tmp_path):
    rgb = _textured_rgb(200, 260, dtype=np.uint16, seed=61)
    (frame,), (tiff_path,) = _direct_rgb_tiff_frames(tmp_path, [rgb])
    expected_full = np.ascontiguousarray(rgb[..., ::-1])
    for mat in (np.array([[1.0, 0.0, -8.0], [0.0, 1.0, -6.0], [0.0, 0.0, 1.0]], dtype=np.float32),
                np.array([[0.99, 0.012, -9.25], [-0.01, 0.995, 7.5], [4e-5, -3e-5, 1.0]], dtype=np.float32)):
        warp = PerspectiveWarp(_perspective_source(frame, resolve_frame(frame), None), tuple(mat.flat), mat.dtype.str, (240, 180))
        full = warp(expected_full)
        with frc.render_scope([frame]):
            np.testing.assert_array_equal(warp.warp_region(frame, 48, 36, 96, 80), full[36:116, 48:144])
    Path(tiff_path).unlink()
    assert not Path(tiff_path).exists()


@pytest.mark.parametrize("use_numba", [True, False])
def test_apply_alignment_and_translation_region_bit_exact_and_unlinkable(tmp_path, monkeypatch, use_numba):
    if use_numba and not kernels.available():
        pytest.skip("Numba alignment kernels unavailable")
    if not use_numba:
        monkeypatch.setattr(kernels, "available", lambda: False)
    rgb0 = _textured_rgb(144, 180, dtype=np.uint16, seed=71)
    rgb1 = cv2.warpAffine(rgb0, np.float32([[1, 0, 3.2], [0, 1, -2.4]]), (180, 144), borderMode=cv2.BORDER_REFLECT)
    frames, paths = _direct_rgb_tiff_frames(tmp_path, [rgb0, rgb1])
    align_plan = oa.estimate_alignment_plan(frames, max_shift_ratio=0.05, rotation=2.0, magnification=2.0)
    trans_plan = oa.estimate_translation_plan(frames, max_shift_ratio=0.05)

    for idx, frame in enumerate(frames):
        full_arr = np.ascontiguousarray(resolve_frame(frame))
        full_a, full_t = oa.apply_alignment(full_arr, align_plan.transforms[idx]), oa.apply_translation(full_arr, trans_plan.transforms[idx])
        for rx, ry, rw, rh in [(0, 0, 64, 64), (41, 29, 75, 59), (116, 80, 64, 64)]:
            np.testing.assert_array_equal(oa.apply_alignment_region(frame, align_plan.transforms[idx], rx, ry, rw, rh), full_a[ry:ry + rh, rx:rx + rw])
            np.testing.assert_array_equal(oa.apply_translation_region(frame, trans_plan.transforms[idx], rx, ry, rw, rh), full_t[ry:ry + rh, rx:rx + rw])

    f_arr = np.ascontiguousarray(rgb1.astype(np.float32) * np.float32(255.0 / 65535.0))
    f_tf = oa.AlignmentTransform(1, align_plan.transforms[1].f8, align_plan.transforms[1].pair_f8,
                                 oa.SourceFingerprint(f_arr.shape, f_arr.dtype.str, oa._hash_pixels(f_arr, None)), 0)
    np.testing.assert_array_equal(oa.apply_alignment_region(f_arr, f_tf, 25, 19, 80, 70).view(np.uint32),
                                  oa.apply_alignment(f_arr, f_tf)[19:89, 25:105].view(np.uint32))
    for p in paths:
        Path(p).unlink()


def test_region_dispatch_borrow_cache_preview_and_accelerator(tmp_path, monkeypatch):
    from core import resource_policy
    from core.registration import PerspectiveStage, deferred_ecc_warp_accelerator
    from core.source_frames import scan_source

    rgb0 = _textured_rgb(160, 200, dtype=np.uint16, seed=83)
    rgb1 = cv2.warpAffine(rgb0, np.float32([[1, 0, 2.5], [0, 1, -1.5]]), (200, 160), borderMode=cv2.BORDER_REFLECT)
    frames, _ = _direct_rgb_tiff_frames(tmp_path, [rgb0, rgb1])
    deferred = ImageRegistration("ecc", downscale_width=128, defer_warps=True).process(frames, thread_count=2)
    expected_full = [resolve_frame(f).copy() for f in deferred]
    cropped_twice = crop_frame(crop_frame(deferred[1], 16, 12, 120, 100), 10, 8, 64, 56)
    assert can_preview(cropped_twice) and registered_preview(cropped_twice)[0].size > 0

    called_full = []
    with monkeypatch.context() as mp:
        mp.setattr(PerspectiveWarp, "_apply_to_image", lambda *a, **k: called_full.append(1))
        np.testing.assert_array_equal(resolve_frame(cropped_twice), expected_full[1][20:76, 26:90])
        tile_resolved = resolve_region(deferred[1], 26, 20, 64, 56)
        np.testing.assert_array_equal(tile_resolved, expected_full[1][20:76, 26:90])
        assert tile_resolved.flags.owndata and not called_full
        with borrow_frame_region(deferred[1], np.s_[20:76, 26:90]) as borrowed:
            np.testing.assert_array_equal(borrowed, expected_full[1][20:76, 26:90])
        assert not called_full

    with monkeypatch.context() as mp:
        orig_call, overrides = PerspectiveWarp.__call__, []
        mp.setattr(PerspectiveWarp, "__call__", lambda s, img: (overrides.append(1), orig_call(s, img))[1])
        np.testing.assert_array_equal(resolve_region(deferred[1], 26, 20, 64, 56), expected_full[1][20:76, 26:90])
        assert len(overrides) == 1

    with borrow_frame_region(frames[0], np.s_[10:42, 12:44]) as raw_slice:
        np.testing.assert_array_equal(raw_slice, rgb0[10:42, 12:44, ::-1])

    with scratch_directory():
        select_frame_scratch(frames)
        with frc.render_scope(frames) as scope:
            with borrow_frame_region(deferred[1], np.s_[10:50, 10:50]) as b1:
                np.testing.assert_array_equal(b1, expected_full[1][10:50, 10:50])
            assert scope.enabled and scope.get(deferred[1]) is not None
            monkeypatch.setattr(PerspectiveWarp, "__call__", lambda *a, **k: pytest.fail("cache hit called full warp"))
            monkeypatch.setattr(resource_policy, 'require_memory', lambda *a, **k: (_ for _ in ()).throw(resource_policy.ResourceLimitError('No additional memory')))
            with borrow_frame_region(deferred[1], np.s_[20:60, 20:60]) as b2:
                np.testing.assert_array_equal(b2, expected_full[1][20:60, 20:60])
                assert not b2.flags.writeable
            monkeypatch.undo()

    plan_oa = oa.estimate_alignment_plan(frames, max_shift_ratio=0.05, rotation=1.0, magnification=1.0)
    for e_img, d_fr in zip(apply_alignment_plan(frames, plan_oa, defer_warps=False), apply_alignment_plan(frames, plan_oa, defer_warps=True)):
        np.testing.assert_array_equal(resolve_frame(d_fr), e_img)
        if isinstance(d_fr, ProcessedFrame) and isinstance(d_fr.source, ProcessedFrame):
            assert d_fr.store_source is False

    acc_rgb = _textured_rgb(180, 240, dtype=np.uint16, seed=91)
    acc_path = tmp_path / "direct.tif"
    tifffile.imwrite(str(acc_path), np.ascontiguousarray(acc_rgb), photometric="rgb", compression=None, rowsperstrip=acc_rgb.shape[0])
    mapped = map_native_rgb_tiffs(scan_source(str(acc_path), header_only=True, page_index=0))
    assert len(mapped) == 1 and is_direct_rgb_tiff(mapped[0])
    fp = _perspective_source(mapped[0], resolve_frame(mapped[0]), None)
    mat = np.array([[1.0, 0.008, -2.3], [-0.006, 1.0, -1.7], [0.0, 0.0, 1.0]], dtype=np.float64)
    expected_acc = PerspectiveWarp(fp, tuple(mat.flat), mat.dtype.str, (240, 180))(resolve_frame(mapped[0]))
    stage = PerspectiveStage("ecc", (fp, fp), (tuple(mat.flat), tuple(mat.flat)), (mat.dtype.str, mat.dtype.str), (0, 180, 0, 240), (240, 180))
    _, processed = stage.apply([mapped[0], mapped[0]], defer_warps=True)
    monkeypatch.setattr(PerspectiveWarp, "_apply_to_image", lambda *a, **k: pytest.fail("region borrow resolved full TIFF"))
    with deferred_ecc_warp_accelerator(True):
        with borrow_frame_region(processed, np.s_[30:110, 40:160]) as tile:
            np.testing.assert_array_equal(tile, expected_acc[30:110, 40:160])
