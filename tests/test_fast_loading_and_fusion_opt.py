"""Unit tests for fast header scanning, direct-TIFF gray16, descriptor alignment, and GPU band merge."""
from __future__ import annotations

import numpy as np
import pytest
import tifffile
from PIL import Image

from core import frame_resolution_cache as frc
from core import openfocus_alignment as oa
from core import source_frames as sf
from core._device_ingest_handoff import lanczos_source_row_span
from core._fast_header_scan import (
    direct_rgb_tiff_gray16,
    fast_is_dng_tiff,
    fast_scan_jpeg_header,
    fast_scan_tiff_header,
)
from core.image_loader import is_raw_source
from core.multi_focus_fusion import MultiFocusFusion
from core.precision import FAST, precision_scope
from core.stream_align_fuse import stream_align_and_fuse
from fusion_methods import _openfocus_gpu as ogpu
from fusion_methods._openfocus_pixels import frame_gray_codes
from tests._support import opencl_gpu_has_exact_fp64


def test_fast_scan_jpeg_header_matches_fallback(tmp_path):
    rng = np.random.default_rng(7)
    rgb = rng.integers(0, 256, (64, 96, 3), dtype=np.uint8)
    gray = rng.integers(0, 256, (48, 80), dtype=np.uint8)
    p_rgb = str(tmp_path / 'rgb.jpg')
    p_gray = str(tmp_path / 'gray.jpg')
    p_prog = str(tmp_path / 'prog.jpg')
    Image.fromarray(rgb).save(p_rgb, format='JPEG', quality=90)
    Image.fromarray(gray).save(p_gray, format='JPEG', quality=90)
    Image.fromarray(rgb).save(p_prog, format='JPEG', quality=90, progressive=True)

    f_rgb, _ = fast_scan_jpeg_header(p_rgb, 1.0, None, None, None)
    assert len(f_rgb) == 1
    assert f_rgb[0].shape == (64, 96, 3) and f_rgb[0].dtype == np.uint8
    assert f_rgb[0]._jpeg_single_scan is True and f_rgb[0]._jpeg_components == 3

    f_gray, _ = fast_scan_jpeg_header(p_gray, 1.0, None, None, None)
    assert len(f_gray) == 1
    assert f_gray[0].shape == (48, 80, 3) and f_gray[0].dtype == np.uint8 and f_gray[0].grayscale is True

    # Progressive JPEG falls back cleanly to Pillow (returns None).
    assert fast_scan_jpeg_header(p_prog, 1.0, None, None, None) is None


def test_fast_scan_tiff_header_and_is_dng_tiff(tmp_path):
    rng = np.random.default_rng(11)
    rgb16 = rng.integers(0, 65536, (48, 64, 3), dtype=np.uint16)
    p_tif = str(tmp_path / 'rgb16.tif')
    tifffile.imwrite(p_tif, rgb16, photometric='rgb', software='OpenFocusTest')

    assert fast_is_dng_tiff(p_tif) is False
    assert is_raw_source(p_tif) is False

    meta_fast, prof_fast = [], []
    frames, _ = fast_scan_tiff_header(p_tif, 1.0, None, meta_fast, None, prof_fast)
    assert len(frames) == 1
    assert frames[0].shape == (48, 64, 3) and frames[0].dtype == np.uint16
    assert frames[0]._direct_tiff_hint is not None
    assert len(meta_fast) == 1 and len(prof_fast) == 1

    # Multi-page TIFF falls back cleanly to tifffile.
    p_multi = str(tmp_path / 'multi.tif')
    with tifffile.TiffWriter(p_multi) as tw:
        tw.write(rgb16, photometric='rgb')
        tw.write(rgb16, photometric='rgb')
    assert fast_scan_tiff_header(p_multi, 1.0, None, None, None, None) is None


def test_without_storing_resolved_frames_avoids_cache_writes(tmp_path):
    rng = np.random.default_rng(19)
    img = rng.integers(0, 256, (32, 48, 3), dtype=np.uint8)
    p = str(tmp_path / 'frame.jpg')
    Image.fromarray(img).save(p, format='JPEG', quality=95)
    frame = sf.scan_source(p, header_only=True)[0]

    with frc.render_scope([frame]) as scope:
        with sf.without_source_cache_growth(), sf.without_storing_resolved_frames():
            resolved = sf.resolve_frame(frame)
        assert resolved.shape == (32, 48, 3)
        assert scope.get(frame) is None


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
def test_direct_rgb_tiff_gray16_is_bit_exact(tmp_path, dtype):
    rng = np.random.default_rng(23)
    hi = 256 if dtype == np.uint8 else 65536
    rgb = rng.integers(0, hi, (64, 80, 3), dtype=dtype)
    p = str(tmp_path / f'direct_{dtype.__name__}.tif')
    tifffile.imwrite(p, rgb, photometric='rgb')

    frame = sf.scan_source(p, header_only=True)[0]
    assert frame._direct_tiff_hint is not None

    # Alignment gray16 + SHA-256 parity
    digest_box = []
    got_align = direct_rgb_tiff_gray16(frame, depth_color=False, digest_out=digest_box)
    full_bgr = sf.resolve_frame(frame)
    exp_align = oa._alignment_gray16(full_bgr, None)
    np.testing.assert_array_equal(got_align, exp_align)
    assert digest_box == [oa._file_digest(p, None)]

    # ROI parity
    roi = (8, 6, 40, 32)
    got_roi = direct_rgb_tiff_gray16(frame, roi=roi, depth_color=False)
    np.testing.assert_array_equal(got_roi, exp_align[6:38, 8:48])

    # OpenFocus B depth_color gray16 parity
    got_depth = direct_rgb_tiff_gray16(frame, depth_color=True)
    exp_depth = frame_gray_codes(full_bgr, None, None, depth_color=True)
    np.testing.assert_array_equal(got_depth, exp_depth)


def test_alignment_compute_digest_false_matches_transforms(tmp_path):
    rng = np.random.default_rng(31)
    base = rng.integers(5000, 60000, (128, 160, 3), dtype=np.uint16)
    paths = []
    for i in range(4):
        shifted = np.roll(base, shift=(i, i * 2), axis=(0, 1))
        p = str(tmp_path / f'a_{i:02d}.tif')
        tifffile.imwrite(p, shifted, photometric='rgb')
        paths.append(p)

    frames = [sf.scan_source(p, header_only=True)[0] for p in paths]
    plan_full = oa.estimate_alignment_plan(frames, compute_digest=True)
    plan_fast = oa.estimate_alignment_plan(frames, compute_digest=False)

    assert len(plan_fast.transforms) == len(plan_full.transforms) == 4
    for t_full, t_fast in zip(plan_full.transforms, plan_fast.transforms):
        assert t_fast.f8 == t_full.f8
        assert t_fast.source.digest_kind == 'descriptor'
        assert t_full.source.digest_kind == 'file'


def test_lanczos_source_row_span_bounds():
    eye = np.eye(3, dtype=np.float64)
    assert lanczos_source_row_span(eye, 100, 200, 640, 1000) == (96, 204)
    # Band covering >= 85% of source returns None (full-frame fallback).
    assert lanczos_source_row_span(eye, 0, 900, 640, 1000) is None
    # Shifted homography offsets source rows conservatively.
    shifted = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 20.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    assert lanczos_source_row_span(shifted, 100, 150, 640, 1000) == (116, 175)


def test_gpu_active_row_band_merge_is_bit_exact(tmp_path):
    if not ogpu.gpu_available():
        pytest.skip('No OpenCL GPU is available')

    rng = np.random.default_rng(47)
    h, w, n = 256, 192, 6
    sharp = rng.integers(10000, 55000, (h, w, 3), dtype=np.uint16)
    flat = np.full((h, w, 3), 30000, dtype=np.uint16)
    paths = []
    band_h = h // n + 16
    for i in range(n):
        img = flat.copy()
        y0 = max(0, i * (h // n) - 8)
        y1 = min(h, y0 + band_h)
        img[y0:y1] = sharp[y0:y1]
        p = str(tmp_path / f'v_{i:02d}.tif')
        tifffile.imwrite(p, img, photometric='rgb')
        paths.append(p)

    frames = [sf.scan_source(p, header_only=True)[0] for p in paths]
    cpu_out = MultiFocusFusion(algorithm='openfocus_b', use_gpu=False, exposure_match=False).fuse(frames)
    gpu_out = MultiFocusFusion(algorithm='openfocus_b', use_gpu=True, exposure_match=False).fuse(frames)
    np.testing.assert_array_equal(gpu_out, cpu_out)

    # Also verify streaming aligned GPU path (fused Lanczos4-gray + active-row-band Lanczos4 merge).
    with precision_scope(FAST):
        fusion = MultiFocusFusion(algorithm='openfocus_b', use_gpu=True, exposure_match=True)
        res_cached, _ = stream_align_and_fuse(frames, fusion=fusion, reg_params={'auto_crop': True},
                                              exposure_match=True, cache_plan=True)
        res_fast, _ = stream_align_and_fuse(frames, fusion=fusion, reg_params={'auto_crop': True},
                                            exposure_match=True, cache_plan=False)
    np.testing.assert_array_equal(res_fast, res_cached)


def test_direct_tiff_exposure_proxy_matches_full_mean(tmp_path):
    from core import exposure_proxy
    from core.precision import BIT_EXACT
    from utils.image_utils import _exposure_mean

    rng = np.random.default_rng(53)
    rgb16 = np.empty((1024, 1024, 3), dtype=np.uint16)
    rgb16[..., 0] = rng.integers(10000, 14000, (1024, 1024), dtype=np.uint16)  # R
    rgb16[..., 1] = rng.integers(25000, 29000, (1024, 1024), dtype=np.uint16)  # G
    rgb16[..., 2] = rng.integers(45000, 49000, (1024, 1024), dtype=np.uint16)  # B
    p = str(tmp_path / 'tint16.tif')
    tifffile.imwrite(p, rgb16, photometric='rgb')
    frame = sf.scan_source(p, header_only=True)[0]

    with precision_scope(FAST):
        got_rgb = exposure_proxy.fast_proxy_exposure_mean(frame, None, normalize_uint16=True, match_rgb=True)
        got_scalar = exposure_proxy.fast_proxy_exposure_mean(frame, None, normalize_uint16=True, match_rgb=False)
    full_bgr = sf.resolve_frame(frame)
    exp_rgb = _exposure_mean(full_bgr, None, normalize_uint16=True, match_rgb=True)
    exp_scalar = _exposure_mean(full_bgr, None, normalize_uint16=True, match_rgb=False)
    assert got_rgb is not None and got_scalar is not None
    # BGR order: channel 0 (B) >> channel 2 (R).
    assert got_rgb[0] > got_rgb[1] > got_rgb[2]
    for g, e in zip(got_rgb, exp_rgb):
        assert abs(g - e) < 0.5
    assert abs(got_scalar - exp_scalar) < 0.5

    with precision_scope(BIT_EXACT):
        assert exposure_proxy.fast_proxy_exposure_mean(frame, None, normalize_uint16=True, match_rgb=True) is None


def test_cli_stream_fusion_eligible_guards():
    from types import SimpleNamespace
    from core._cli.fusion import _stream_fusion_eligible

    dummy = [np.zeros((1024, 1024, 3), dtype=np.uint8) for _ in range(3)]
    base = dict(
        video_source=None, output='out.png', _fusion_color_plan=None,
        exposure_match=True, method='openfocus_b', tile_enabled=True,
        tile_threshold=None, cpu=False, base_frame='none',
        _registration_parameters={}, auto_defect_repair=False,
        defect_mask_path=None, dust_map=None,
    )
    assert _stream_fusion_eligible(SimpleNamespace(**base), dummy, ('openfocus',), 'asc', 0, transparent=True) is False
    for flag, val in (('auto_defect_repair', True), ('defect_mask_path', 'mask.png'), ('dust_map', 'white.tif')):
        args = SimpleNamespace(**{**base, flag: val})
        assert _stream_fusion_eligible(args, dummy, ('openfocus',), 'asc', 0) is False


@pytest.mark.parametrize('algorithm', ['openfocus_a', 'openfocus_b', 'openfocus_c'])
def test_streaming_exposure_match_rgb_and_zero_cache_writes(tmp_path, algorithm):
    if not ogpu.gpu_available():
        pytest.skip('No OpenCL GPU is available')

    rng = np.random.default_rng(61)
    h, w = 1024, 1024
    base_tex = rng.integers(8000, 48000, (h, w, 3), dtype=np.uint16)
    paths = []
    # Frame 0 is strongly blue-tinted (B high, R low); frames 1-3 are red-tinted.
    tints = ((0.70, 1.00, 1.30), (1.25, 1.00, 0.75), (1.30, 1.00, 0.70), (1.20, 1.00, 0.80))
    for i, (gr, gg, gb) in enumerate(tints):
        arr = base_tex.astype(np.float32)
        arr[..., 0] = np.clip(arr[..., 0] * gr, 0, 65535)
        arr[..., 1] = np.clip(arr[..., 1] * gg, 0, 65535)
        arr[..., 2] = np.clip(arr[..., 2] * gb, 0, 65535)
        p = str(tmp_path / f'rgb_{i:02d}.tif')
        tifffile.imwrite(p, arr.astype(np.uint16), photometric='rgb')
        paths.append(p)

    frames = [sf.scan_source(p, header_only=True)[0] for p in paths]
    with precision_scope(FAST), frc.render_scope(frames) as scope:
        fusion = MultiFocusFusion(
            algorithm=algorithm, use_gpu=True, exposure_match=True, exposure_match_rgb=True,
        )
        out, _ = stream_align_and_fuse(
            frames, fusion=fusion, reg_params={'auto_crop': False}, exposure_match=True, cache_plan=False,
        )
        # Streaming GPU fusion must not populate ResolutionCache with full-res frames.
        # OpenFocus B streams from the device only with the exact fp64 Lanczos4 warp.
        if algorithm != 'openfocus_b' or opencl_gpu_has_exact_fp64():
            assert all(scope.get(f) is None for f in frames)
    # Output is BGR; matched to frame 0 (blue-heavy), so B channel mean must clearly exceed R channel mean.
    b_mean, r_mean = float(out[..., 0].mean()), float(out[..., 2].mean())
    assert b_mean > r_mean * 1.4, f'{algorithm} RGB exposure match failed: B={b_mean:.2f}, R={r_mean:.2f}'


def test_ecc_accelerate_ecc_uses_opencl_and_respects_compute_digest(tmp_path):
    from core.registration import ImageRegistration

    rng = np.random.default_rng(71)
    base = rng.integers(5000, 55000, (256, 320, 3), dtype=np.uint16)
    paths = []
    for i in range(4):
        p = str(tmp_path / f'ecc_{i:02d}.tif')
        tifffile.imwrite(p, np.roll(base, shift=(i, i), axis=(0, 1)), photometric='rgb')
        paths.append(p)
    frames = [sf.scan_source(p, header_only=True)[0] for p in paths]

    with precision_scope(FAST):
        reg_fast = ImageRegistration(
            method='ecc', accelerate_ecc=True, use_gpu=False, defer_warps=True, compute_digest=False,
        )
        aligned_fast = reg_fast.process(frames, thread_count=2)
        assert len(aligned_fast) == 4
        assert reg_fast.alignment_plan is not None
        assert all(src.digest_kind == 'descriptor' for src in reg_fast.alignment_plan.stages[0].sources)

        reg_full = ImageRegistration(
            method='ecc', accelerate_ecc=True, use_gpu=False, defer_warps=True, compute_digest=True,
        )
        aligned_full = reg_full.process(frames, thread_count=2)
        assert len(aligned_full) == 4
        assert all(src.digest_kind == 'file' for src in reg_full.alignment_plan.stages[0].sources)


def test_ecc_gpu_device_pyramid_solve_and_close():
    from core import _ecc_gpu
    if not _ecc_gpu.gpu_available():
        pytest.skip('No OpenCL GPU is available')

    rng = np.random.default_rng(83)
    h, w = 256, 320
    tpl = rng.integers(20, 235, (h, w, 3), dtype=np.uint8)
    src = np.roll(tpl, shift=(2, -3), axis=(0, 1))
    p1 = _ecc_gpu.stage1_pyramid(tpl, out_w=w, out_h=h, coeffs=(0.299, 0.587, 0.114))
    p2 = _ecc_gpu.stage1_pyramid(src, out_w=w, out_h=h, coeffs=(0.299, 0.587, 0.114))
    try:
        cc, warp = _ecc_gpu.find_transform_ecc_homography_device_gpu(p1, p2, max_iter=30, eps=1e-4)
        assert cc is not None and cc > 0.8 and warp is not None and warp.shape == (3, 3)
    finally:
        p1.close()
        p2.close()
        assert len(p1) == 0 and len(p2) == 0


def test_fast_scan_jpeg_header_extracts_exif_directly(tmp_path):
    rng = np.random.default_rng(91)
    rgb = rng.integers(0, 256, (64, 96, 3), dtype=np.uint8)
    exif = Image.Exif()
    exif[271] = 'OpenFocusCam'
    exif[274] = 6  # Rotate 90 CW -> swapped dims (96, 64)
    p = str(tmp_path / 'camera.jpg')
    Image.fromarray(rgb).save(p, format='JPEG', quality=92, exif=exif.tobytes())

    meta, prof = [], []
    fast = fast_scan_jpeg_header(p, 1.0, None, meta, prof)
    assert fast is not None
    frames, _ = fast
    assert len(frames) == 1
    assert frames[0].shape == (96, 64, 3)
    assert frames[0].orientation == 6
    assert len(meta) == 1 and meta[0][0]  # sanitized EXIF bytes present
    assert len(prof) == 1


def test_extract_frame_geometry_guards_and_cubic_and_unaligned_exposure():
    from functools import partial
    from types import SimpleNamespace
    from core._device_ingest_handoff import build_device_ingest_plan, extract_frame_geometry
    from core.openfocus_alignment import AlignmentTransform, SourceFingerprint, _pixel_digest, apply_alignment
    from core.registration import PerspectiveWarp
    from core.source_frames import crop_frame, exposure_frames, process_frame

    rng = np.random.default_rng(97)
    src = rng.integers(0, 256, (128, 128, 3), dtype=np.uint8)
    fp = SourceFingerprint(src.shape, src.dtype.str, _pixel_digest(src, None))
    f8 = (64.5, 63.5, 64.0, 64.0, 0.0, 1.0, 1.0, 1.0)
    tr = AlignmentTransform(1, f8, f8, fp, 0)

    # 'cubic' interpolation is accepted.
    aligned_cubic = process_frame(src, partial(apply_alignment, transform=tr, interpolation='cubic'))
    found = extract_frame_geometry(aligned_cubic)
    assert found is not None and found[2] == 'cubic' and found[4] is True

    # Double alignment (e.g. openfocus + ecc) must reject passthrough instead of dropping outer warp.
    eye = tuple(np.eye(3, dtype=np.float64).reshape(-1))
    double_aligned = process_frame(
        aligned_cubic, PerspectiveWarp(source=aligned_cubic, matrix=eye, matrix_dtype='float64', dsize=(128, 128)),
    )
    assert extract_frame_geometry(double_aligned) is None

    # Crop below alignment must reject passthrough instead of mis-composing offset.
    cropped_src = crop_frame(src, 4, 6, 120, 116, channels=3, store_source=False)
    fp_c = SourceFingerprint(cropped_src.shape, cropped_src.dtype.str, _pixel_digest(src[6:122, 4:124], None))
    tr_c = AlignmentTransform(1, f8, f8, fp_c, 0)
    align_over_crop = process_frame(cropped_src, partial(apply_alignment, transform=tr_c, interpolation='lanczos'))
    assert extract_frame_geometry(align_over_crop) is None

    # Consecutive outer crops accumulate offsets cleanly.
    c1 = crop_frame(aligned_cubic, 2, 3, 120, 118, channels=3, store_source=False)
    c2 = crop_frame(c1, 5, 7, 100, 96, channels=3, store_source=False)
    found_c2 = extract_frame_geometry(c2)
    assert found_c2 is not None and found_c2[5] == (7, 10)

    # Unaligned stack with explicit exposure gains enables passthrough on Lanczos-capable GPU.
    if ogpu.gpu_available():
        import pyopencl as cl

        from fusion_methods._openfocus_gpu_lanczos import supports_exact_lanczos
        dev = cl.get_platforms()[0].get_devices(cl.device_type.GPU)[0]
        exp_frames = exposure_frames([src, src], [1.0, 1.15], normalize=False)
        plan = build_device_ingest_plan(SimpleNamespace(device=dev), exp_frames)
        assert plan.passthrough is supports_exact_lanczos(dev)
        if plan.passthrough:
            assert plan.exposure_gains == [None, 1.15]


def test_gpu_identity_ingest_and_pack_match_cpu(tmp_path):
    if not ogpu.gpu_available():
        pytest.skip('No OpenCL GPU is available')
    from fusion_methods._openfocus_gpu_post import GpuPostChain

    rng = np.random.default_rng(103)
    rgb16 = rng.integers(1000, 50000, (128, 160, 3), dtype=np.uint16)
    p = str(tmp_path / 'id_rgb16.tif')
    tifffile.imwrite(p, rgb16, photometric='rgb')
    frame = sf.scan_source(p, header_only=True)[0]
    mapped = sf.map_native_rgb_tiffs([frame])[0]
    bgr = sf.resolve_frame(mapped)  # reversed view on direct RGB mmap
    assert not bgr.flags.c_contiguous

    chain = GpuPostChain()
    gains_bgr = (1.15, 0.95, 0.85)  # B, G, R
    raw_rgb = np.ascontiguousarray(bgr[..., ::-1])
    src_buf = chain.cl.Buffer(chain.ctx, chain.mf.READ_ONLY | chain.mf.COPY_HOST_PTR, hostbuf=raw_rgb)
    dst_buf = chain.cl.Buffer(chain.ctx, chain.mf.WRITE_ONLY, raw_rgb.nbytes)
    try:
        chain.pack_identity_to_codes(
            chain.q, src_buf, dst_buf, pixels=128 * 160, channels=3,
            dtype=np.uint16, gain=gains_bgr, reverse=True,
        )
        got = np.empty_like(raw_rgb)
        chain.cl.enqueue_copy(chain.q, got, dst_buf, is_blocking=True)
    finally:
        src_buf.release()
        dst_buf.release()

    # Expected BGR output with BGR gains applied to B, G, R channels.
    exp = np.empty_like(raw_rgb)
    for c, g in enumerate(gains_bgr):
        exp[..., c] = np.clip(np.rint(bgr[..., c].astype(np.float32) * g), 0, 65535).astype(np.uint16)
    np.testing.assert_array_equal(got, exp)


def test_streaming_openfocus_b_raises_gpu_error_instead_of_unaligned_cpu_fallback(tmp_path, monkeypatch):
    from fusion_methods import _openfocus_gpu as gpu_mod
    from fusion_methods._openfocus_gpu_base import GpuError
    from fusion_methods.openfocus_bc import openfocus_b_impl

    rng = np.random.default_rng(109)
    frames = [rng.integers(0, 256, (64, 64, 3), dtype=np.uint8) for _ in range(3)]
    fake_ingest = type('FakeStream', (), {'is_streaming': True, 'chain': None, 'passthrough': True})()

    class _FailDepthMerge:
        def __init__(self, *a, **kw):
            self.device_ingest = kw.get('device_ingest')
            self.device_epilogue = kw.get('device_epilogue')
            self.failed = False

        def full_depth(self, *a, **kw):
            return None  # simulate VRAM rejection

        def close(self):
            pass

    monkeypatch.setattr(gpu_mod, 'Merge', _FailDepthMerge)
    with pytest.raises(GpuError):
        openfocus_b_impl(frames, use_gpu=True, device_ingest=fake_ingest)


def test_exposure_proxy_rejects_rgb_wrapper_for_scalar_mean_and_allows_unaligned_tiff(tmp_path):
    from core import exposure_proxy

    rng = np.random.default_rng(113)
    rgb16 = rng.integers(1000, 60000, (1024, 1024, 3), dtype=np.uint16)
    p = str(tmp_path / 'unaligned.tif')
    tifffile.imwrite(p, rgb16, photometric='rgb')
    frame = sf.scan_source(p, header_only=True)[0]

    with precision_scope(FAST):
        assert exposure_proxy.is_direct_tiff_exposure_proxy(frame) is True
        assert exposure_proxy.is_fast_exposure_proxy(frame) is True
        assert exposure_proxy.estimate_fast_proxy_bytes(frame) > 0

    wrapped_rgb = sf.exposure_frames([frame], [(1.2, 1.0, 0.8)], normalize=False)[0]
    with precision_scope(FAST):
        assert exposure_proxy.fast_proxy_exposure_mean(wrapped_rgb, None, normalize_uint16=True, match_rgb=False) is None
        assert exposure_proxy.fast_proxy_exposure_mean(wrapped_rgb, None, normalize_uint16=True, match_rgb=True) is not None


def test_gpu_dct_u16_b8_and_bgr_rev_match_cpu(tmp_path):
    if not ogpu.gpu_available():
        pytest.skip('No OpenCL GPU is available')

    rng = np.random.default_rng(127)
    h, w = 256, 320
    paths = []
    for i in range(4):
        img = rng.integers(2000, 60000, (h, w, 3), dtype=np.uint16)
        p = str(tmp_path / f'dct_{i:02d}.tif')
        tifffile.imwrite(p, img, photometric='rgb')
        paths.append(p)
    frames = [sf.scan_source(p, header_only=True)[0] for p in paths]
    with precision_scope(FAST):
        cpu_out = MultiFocusFusion(algorithm='dct', use_gpu=False, exposure_match=False).fuse(frames)
        gpu_out = MultiFocusFusion(algorithm='dct', use_gpu=True, exposure_match=False).fuse(frames)
    assert cpu_out.shape == gpu_out.shape
    assert float(np.mean(np.abs(cpu_out.astype(np.float32) - gpu_out.astype(np.float32)))) < 0.05


@pytest.mark.parametrize('algorithm', ['openfocus_a', 'openfocus_b', 'openfocus_c'])
def test_direct_rgb_tiff_base_frame_preserves_rb_channels_on_gpu(tmp_path, algorithm):
    if not ogpu.gpu_available():
        pytest.skip('No OpenCL GPU is available')

    rng = np.random.default_rng(131)
    h, w = 1024, 1024
    rgb = np.zeros((h, w, 3), dtype=np.uint16)
    rgb[..., 0] = rng.integers(50000, 60000, (h, w), dtype=np.uint16)  # R high
    rgb[..., 1] = rng.integers(8000, 12000, (h, w), dtype=np.uint16)   # G low
    rgb[..., 2] = rng.integers(3000, 7000, (h, w), dtype=np.uint16)    # B very low
    paths = []
    for i in range(3):
        p = str(tmp_path / f'base_red_{i}.tif')
        tifffile.imwrite(p, np.roll(rgb, shift=(i, i), axis=(0, 1)), photometric='rgb')
        paths.append(p)
    frames = [sf.scan_source(p, header_only=True)[0] for p in paths]
    with precision_scope(FAST):
        cpu_out = MultiFocusFusion(
            algorithm=algorithm, use_gpu=False, exposure_match=False, base_frame='first',
        ).fuse(frames)
        fusion_gpu = MultiFocusFusion(
            algorithm=algorithm, use_gpu=True, exposure_match=False, base_frame='first',
        )
        gpu_out, _ = stream_align_and_fuse(
            frames, fusion=fusion_gpu, reg_params={'auto_crop': False},
            exposure_match=False, cache_plan=False,
        )
    for ch in range(3):
        assert abs(float(cpu_out[..., ch].mean()) - float(gpu_out[..., ch].mean())) < 1.5


def test_fast_scan_tiff_exif_dpi_miniswhite_and_jpeg_dup_exif(tmp_path):
    p_dpi = str(tmp_path / 'dpi_only.tif')
    tifffile.imwrite(
        p_dpi, np.zeros((64, 64, 3), dtype=np.uint8), photometric='rgb',
        software=False, description='Scale=1.5um', resolution=(300, 300), resolutionunit='INCH',
    )
    meta_fast, prof_fast = [], []
    fast = fast_scan_tiff_header(p_dpi, 1.0, None, meta_fast, None, prof_fast)
    assert fast is not None
    meta_slow, prof_slow = [], []
    with tifffile.TiffFile(p_dpi) as tif:
        sf._scan_tiff(tif, p_dpi, (0, 0), 1.0, True, None, None, meta_slow, None, prof_slow)
    assert meta_fast[0][0] == meta_slow[0][0] and len(meta_fast[0][0]) > 0

    p_mw = str(tmp_path / 'miniswhite.tif')
    tifffile.imwrite(
        p_mw, np.zeros((2048, 2048), dtype=np.uint8),
        photometric='miniswhite', compression='zlib', rowsperstrip=64,
    )
    f_mw, _ = fast_scan_tiff_header(p_mw, 1.0, None, None, None, None)
    assert f_mw[0]._tiff_strip_bytes == 0

    # Duplicate APP1 EXIF segments keep the first orientation regardless of metadata_out.
    p_jpg = str(tmp_path / 'dup_exif.jpg')
    ex1, ex2 = Image.Exif(), Image.Exif()
    ex1[274] = 6
    ex2[274] = 1
    b1, b2 = ex1.tobytes(), ex2.tobytes()
    Image.fromarray(np.zeros((32, 48, 3), dtype=np.uint8)).save(p_jpg, format='JPEG', quality=90)
    raw = open(p_jpg, 'rb').read()
    seg1 = b'\xff\xe1' + (len(b1) + 2).to_bytes(2, 'big') + b1
    seg2 = b'\xff\xe1' + (len(b2) + 2).to_bytes(2, 'big') + b2
    p_dup = str(tmp_path / 'dup_exif2.jpg')
    with open(p_dup, 'wb') as fh:
        fh.write(raw[:2] + seg1 + seg2 + raw[2:])
    f_nometa, _ = fast_scan_jpeg_header(p_dup, 1.0, None, None, None)
    f_meta, _ = fast_scan_jpeg_header(p_dup, 1.0, None, [], None)
    assert f_nometa[0].orientation == 6 and f_meta[0].orientation == 6


def test_streaming_guards_and_context_propagation(tmp_path, monkeypatch):
    from core import exposure_proxy, precision as prec_mod
    from fusion_methods._openfocus_gpu_base import GpuError
    from fusion_methods.dct import dct_focus_stack_fusion
    from fusion_methods.openfocus_a import openfocus_a_impl

    rng = np.random.default_rng(137)
    fake_stream = type('FakeStream', (), {'is_streaming': True, 'chain': None, 'passthrough': True})()
    small = [rng.integers(0, 256, (64, 64, 3), dtype=np.uint8) for _ in range(2)]
    with pytest.raises(GpuError):
        openfocus_a_impl(small, use_gpu=True, blend_mode='soft', device_ingest=fake_stream)
    with pytest.raises(GpuError):
        dct_focus_stack_fusion(small, use_gpu=True, device_ingest=fake_stream)

    if not ogpu.gpu_available():
        return
    paths = []
    for i in range(3):
        p = str(tmp_path / f'ctx_{i}.tif')
        tifffile.imwrite(p, rng.integers(8000, 50000, (1024, 1024, 3), dtype=np.uint16), photometric='rgb')
        paths.append(p)
    frames = [sf.scan_source(p, header_only=True)[0] for p in paths]
    seen_fast = []
    orig_mean = exposure_proxy.fast_proxy_exposure_mean

    def spy_mean(frame, cancel, **kw):
        seen_fast.append(prec_mod.is_fast())
        return orig_mean(frame, cancel, **kw)

    monkeypatch.setattr(exposure_proxy, 'fast_proxy_exposure_mean', spy_mean)
    with precision_scope(FAST):
        fusion = MultiFocusFusion(
            algorithm='openfocus_a', use_gpu=True, exposure_match=True, exposure_match_rgb=True,
        )
        out, _ = stream_align_and_fuse(
            frames, fusion=fusion, reg_params={'auto_crop': False},
            exposure_match=True, thread_count=1, cache_plan=False,
        )
    assert out.shape == (1024, 1024, 3)
    assert len(seen_fast) == 3 and all(seen_fast)


def test_stacked_exposure_alpha_gain_ecc_small_roi_and_surface_guards(tmp_path):
    from types import SimpleNamespace
    from core import _ecc_gpu, _stream_batch_bridge
    from core._device_ingest_handoff import _processor_gain
    from core.watch_folder import WatchFolderConfig, _watch_stream_eligible
    from fusion_methods._openfocus_gpu_post import _gain_vector

    arr = np.zeros((64, 64, 3), dtype=np.uint8)
    e1 = sf.exposure_frames([arr], [1.5], normalize=False)[0]
    e2 = sf.exposure_frames([e1], [2.0], normalize=False)[0]
    assert _processor_gain(e2) == (True, 3.0)

    assert float(_gain_vector(0.5)[3]) == 1.0
    assert float(_gain_vector((1.2, 1.0, 0.8))[3]) == 1.0

    # Watch folder & batch streaming guards
    dummy = [np.zeros((1024, 1024, 3), dtype=np.uint8) for _ in range(2)]
    cfg = WatchFolderConfig(watch_dir=str(tmp_path), output_dir=str(tmp_path), auto_defect_repair=True)
    assert _watch_stream_eligible(cfg, dummy, ('openfocus',)) is False
    cfg2 = WatchFolderConfig(watch_dir=str(tmp_path), output_dir=str(tmp_path), defect_mask_path='mask.png')
    assert _watch_stream_eligible(cfg2, dummy, ('openfocus',)) is False
    fake_worker = SimpleNamespace(exposure_match=True, exposure_reference_index=1)
    assert _stream_batch_bridge.try_stream_batch_align_fuse(
        fake_worker, dummy, 'openfocus_a', {}, {}, steps=('openfocus',),
    ) is None

    if _ecc_gpu.gpu_available():
        rng = np.random.default_rng(149)
        t_arr = rng.integers(20, 235, (64, 64, 3), dtype=np.uint8)
        p1 = _ecc_gpu.stage1_pyramid(t_arr, out_w=64, out_h=64)
        p2 = _ecc_gpu.stage1_pyramid(t_arr, out_w=64, out_h=64)
        cl, dev = _ecc_gpu._opencl_device()
        q, ctx, k = _ecc_gpu._get_or_build_program(cl, dev)
        ws = _ecc_gpu._Workspace(cl, ctx, q, k)
        try:
            rho, cnt = ws.eval_rho(p1.level(0), p2.level(0), np.eye(3), True, roi=(10, 25, 10, 20))
            assert cnt == 150 and abs(rho - 1.0) < 1e-6
        finally:
            ws.close()
            p1.close()
            p2.close()


def test_jpeg_alignment_dct_scale_8k_fast_vs_bit_exact(tmp_path):
    from dataclasses import replace
    from core import openfocus_alignment as oa
    from core.precision import BIT_EXACT

    p = str(tmp_path / 'meta.jpg')
    Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8)).save(p, format='JPEG', quality=90)
    base = sf.scan_source(p, header_only=True)[0]
    f8k = [replace(base, shape=(4320, 7680, 3), native_shape=(4320, 7680, 3), _jpeg_single_scan=True) for _ in range(2)]
    f4k = [replace(base, shape=(2160, 3840, 3), native_shape=(2160, 3840, 3), _jpeg_single_scan=True) for _ in range(2)]

    with precision_scope(FAST):
        assert oa._jpeg_alignment_dct_scale(f8k, 7680, 4320) == 0.25
        assert oa._jpeg_alignment_dct_scale(f4k, 3840, 2160) == 0.5
    with precision_scope(BIT_EXACT):
        assert oa._jpeg_alignment_dct_scale(f8k, 7680, 4320) == 0.5
        assert oa._jpeg_alignment_dct_scale(f4k, 3840, 2160) == 0.5


def test_ecc_prepare_direct_tiff_downscales_before_gpu_stage1(tmp_path):
    import cv2
    from core._alignment_fingerprint import _ecc_prepare_direct_tiff
    from core.registration import _ecc_resize_geometry, _registration_gray

    # Small synthetic 256x256 uint16 RGB TIFF, plus test large-view path with a 1800x1600 (~17MB) TIFF
    rng = np.random.default_rng(157)
    rgb16 = rng.integers(1000, 60000, (1800, 1600, 3), dtype=np.uint16)
    p = str(tmp_path / 'ecc_large_rgb16.tif')
    tifffile.imwrite(p, rgb16, photometric='rgb', compression=None)
    frame = sf.scan_source(p, header_only=True)[0]

    seen_shapes = []

    def fake_stage1(arr, th, tw, is_rgb=False):
        seen_shapes.append((arr.shape, (th, tw), is_rgb))
        return ('fake_dev', arr.copy())

    res = _ecc_prepare_direct_tiff(
        frame, None, 400, fake_stage1, _ecc_resize_geometry, _registration_gray, None,
        need_identity=True, compute_digest=False,
    )
    assert res is not None and res[0] == 'device'
    assert len(seen_shapes) == 1
    assert seen_shapes[0] == ((450, 400, 3), (450, 400), True)
    expected = cv2.resize(rgb16, (400, 450), interpolation=cv2.INTER_AREA)
    np.testing.assert_array_equal(res[1][1], expected)

    # Fallback to CPU gray when gpu_stage1_fn returns None
    res_cpu = _ecc_prepare_direct_tiff(
        frame, None, 400, lambda *a, **kw: None, _ecc_resize_geometry, _registration_gray, None,
        need_identity=False, compute_digest=False,
    )
    assert res_cpu is not None and res_cpu[0] == 'gray'
    np.testing.assert_array_equal(res_cpu[1], _registration_gray(expected, is_rgb=True))


def test_transformed_direct_rgb_tiff_clears_mmap_and_rejects_stale_hints(tmp_path):
    from dataclasses import replace
    import cv2
    from core._alignment_fingerprint import _direct_rgb_tiff_gray16_downsampled
    from core._fast_header_scan import open_direct_rgb_tiff_mmap

    rng = np.random.default_rng(163)
    rgb16 = rng.integers(0, 65536, (64, 96, 3), dtype=np.uint16)
    p = str(tmp_path / 'xform_rgb16.tif')
    tifffile.imwrite(p, rgb16, photometric='rgb')

    frame = sf.scan_source(p, header_only=True)[0]
    assert frame._direct_tiff_hint is not None
    mapped = sf.map_native_rgb_tiffs([frame])[0]
    assert mapped._rgb_tiff_offset is not None

    for base in (frame, mapped):
        f_rot = sf.transform_frame(base, 'rotate', code=cv2.ROTATE_90_CLOCKWISE)
        f_flip = sf.transform_frame(base, 'flip', code=1)
        f_big = sf.transform_frame(base, 'resize', width=192, height=128)
        for xf in (f_rot, f_flip, f_big):
            assert xf._direct_tiff_hint is None
            assert xf._rgb_tiff_offset is None
            assert xf._rgb_tiff_generation is None
            assert direct_rgb_tiff_gray16(xf) is None
            assert open_direct_rgb_tiff_mmap(xf) is None
            assert _direct_rgb_tiff_gray16_downsampled(xf, 2) is None

    # Even with a manually retained stale hint, direct mmap helpers must refuse transformed/rotated frames.
    stale_xform = replace(frame, transforms=({'operation': 'flip', 'code': 1},))
    stale_ori = replace(frame, orientation=6)
    for stale in (stale_xform, stale_ori):
        assert direct_rgb_tiff_gray16(stale) is None
        assert open_direct_rgb_tiff_mmap(stale) is None
        assert _direct_rgb_tiff_gray16_downsampled(stale, 2) is None

    # Alignment on rotated direct RGB TIFFs must succeed and match resolved pixels.
    f_rot0 = sf.transform_frame(frame, 'rotate', code=cv2.ROTATE_90_CLOCKWISE)
    plan = oa.estimate_alignment_plan([f_rot0, f_rot0], compute_digest=False)
    assert len(plan.transforms) == 2


def test_open_direct_rgb_tiff_mmap_detects_mid_read_change(tmp_path):
    from core._fast_header_scan import open_direct_rgb_tiff_mmap

    rng = np.random.default_rng(167)
    rgb = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    p = str(tmp_path / 'changing.tif')
    tifffile.imwrite(p, rgb, photometric='rgb')
    frame = sf.scan_source(p, header_only=True)[0]

    mapped = open_direct_rgb_tiff_mmap(frame)
    assert mapped is not None
    arr, closer = mapped
    assert arr.shape == (64, 64, 3)
    # Modify file metadata/size while mmap is open (append a byte on Windows/Linux).
    arr = None
    with open(p, 'ab') as fh:
        fh.write(b'\x00')
    with pytest.raises(OSError):
        closer()


def test_alignment_compute_digest_false_preserves_pixel_digest_for_in_memory_arrays():
    rng = np.random.default_rng(173)
    a0 = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    a1 = np.roll(a0, 1, axis=0)
    plan = oa.estimate_alignment_plan([a0, a1], compute_digest=False)
    fp0 = plan.transforms[0].source
    assert fp0.digest_kind == 'pixel'
    fp0.validate_pixels(a0, None)
    different = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        fp0.validate_pixels(different, None)


@pytest.mark.parametrize('dtype,alpha_val', [(np.uint8, 128), (np.uint16, 32768)])
def test_lanczos_4ch_alpha_channel_preserved_on_gpu(dtype, alpha_val):
    if not ogpu.gpu_available():
        pytest.skip('No OpenCL GPU is available')
    if not opencl_gpu_has_exact_fp64():
        pytest.skip('Device Lanczos4 needs an OpenCL GPU with fp64 and round-to-nearest')
    from fusion_methods._openfocus_gpu_lanczos import run_lanczos_ingest, try_lanczos_merge
    from fusion_methods._openfocus_gpu_post import DeviceIngestPlan, GpuPostChain

    chain = GpuPostChain()
    h, w, ch = 32, 32, 4
    maxv = 255 if dtype == np.uint8 else 65535
    scale = 256 if dtype == np.uint8 else 1
    rgba = np.full((h, w, ch), 100 if dtype == np.uint8 else 20000, dtype=dtype)
    rgba[..., 3] = alpha_val
    depth = np.zeros((h, w), dtype=np.uint16)

    acc_buf = chain.cl.Buffer(chain.ctx, chain.mf.READ_WRITE, h * w * ch * 2)
    work_buf = chain.cl.Buffer(chain.ctx, chain.mf.READ_WRITE, h * w * ch * 4)
    src_buf = chain.cl.Buffer(chain.ctx, chain.mf.READ_ONLY | chain.mf.COPY_HOST_PTR, hostbuf=rgba)
    dep_buf = chain.cl.Buffer(chain.ctx, chain.mf.READ_ONLY | chain.mf.COPY_HOST_PTR, hostbuf=depth)
    try:
        shifted = np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
        # 1) run_lanczos_ingest preserves alpha normalized to [0, 1]
        gain_vec = np.array([1.0 / maxv, 1.0 / maxv, 1.0 / maxv, 1.0 / maxv], dtype=np.float32)
        ev = run_lanczos_ingest(chain, chain.q, src_buf, work_buf, src_shape=(h, w, ch),
                                dst_shape=(h, w), src_dtype=dtype, matrix=shifted, gain=gain_vec, hi=1.0)
        ev.wait()
        work_out = np.empty((h, w, ch), dtype=np.float32)
        chain.cl.enqueue_copy(chain.q, work_out, work_buf, is_blocking=True)
        assert abs(float(work_out[16, 16, 3]) - (alpha_val / maxv)) < 1e-3

        # 2) try_lanczos_merge (both identity and shifted) preserves alpha
        for mat in (np.eye(3, dtype=np.float64), shifted):
            ingest = DeviceIngestPlan(chain=chain, matrices=[mat], exposure_gains=[1.0],
                                      interpolation='lanczos', passthrough=True)
            ev = try_lanczos_merge(ingest, chain.q, acc_buf, src_buf, dep_buf, u16_depth=True,
                                   src_shape=(h, w, ch), dst_shape=(h, w), src_dtype=dtype,
                                   index=0, step=1024, scale=scale, reverse=False)
            ev.wait()
            out = np.empty((h, w, ch), dtype=np.uint16)
            chain.cl.enqueue_copy(chain.q, out, acc_buf, is_blocking=True)
            got_alpha = int(out[16, 16, 3]) // scale
            assert abs(got_alpha - alpha_val) <= 1
    finally:
        acc_buf.release()
        work_buf.release()
        src_buf.release()
        dep_buf.release()
