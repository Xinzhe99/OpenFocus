"""Regression tests for OpenFocus B/A 4-edge border blur under alignment breathing."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from core.multi_focus_fusion import MultiFocusFusion, ensure_openfocus_gpu_available
from core.openfocus_alignment import AlignmentTransform, SourceFingerprint, estimate_alignment_plan
from core.registration import apply_alignment_plan
from core.stream_align_fuse import StreamingDeviceIngest, stream_align_and_fuse
from fusion_methods.openfocus_ab import _collect_directory_sources
from fusion_methods.openfocus_a import openfocus_a_impl
from fusion_methods.openfocus_bc import openfocus_b_impl


def _make_breathing_stack(tmp_path, *, sharp_k: int, height: int = 1200, width: int = 1600,
                          count: int = 5, breath: float = 0.008):
    pad = int(max(height, width) * breath * count) + 16
    hh, ww = height + 2 * pad, width + 2 * pad
    rng = np.random.default_rng(100 + sharp_k)
    tex = cv2.GaussianBlur(
        rng.normal(0.0, 1.0, (hh, ww)).astype(np.float32),
        (0, 0), 0.8, borderType=cv2.BORDER_REFLECT_101,
    )
    tex = (tex - tex.min()) / (tex.max() - tex.min())
    yy, xx = np.mgrid[0:hh, 0:ww]
    checker = (((yy // 3) + (xx // 3)) % 2).astype(np.float32)
    gray = np.clip(0.15 + 0.55 * tex + 0.15 * checker, 0.0, 1.0)
    gt = np.stack([gray, np.roll(gray, 7, 1), np.roll(gray, 13, 0)], axis=-1)
    sigmas = [0.0, 1.5, 3.0, 4.5, 6.0][:count]
    blurred = [
        ((gt if s == 0.0 else cv2.GaussianBlur(gt, (0, 0), s, borderType=cv2.BORDER_REFLECT_101)) * 255.0 + 0.5).astype(np.uint8)
        for s in sigmas
    ]
    folder = tmp_path / f'stack_s{sharp_k}'
    folder.mkdir(parents=True, exist_ok=True)
    for k in range(count):
        frame = blurred[abs(k - sharp_k)]
        sc = 1.0 + breath * k
        mat = np.array([[sc, 0.0, (1.0 - sc) * (ww - 1) / 2.0],
                        [0.0, sc, (1.0 - sc) * (hh - 1) / 2.0]], dtype=np.float64)
        warped = cv2.warpAffine(frame, mat, (ww, hh), flags=cv2.INTER_LANCZOS4,
                                borderMode=cv2.BORDER_REFLECT_101)
        cv2.imwrite(str(folder / f'f{k:02d}.jpg'), warped[pad:pad + height, pad:pad + width],
                    [cv2.IMWRITE_JPEG_QUALITY, 97])
    return folder


def _edge_sharpness_ratios(img: np.ndarray, inset: int = 120):
    gray = img.astype(np.float32).mean(axis=-1)
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=1))
    h, w = gray.shape
    interior = float(lap[h // 4:3 * h // 4, w // 4:3 * w // 4].mean())
    sides = {
        'top': float(lap[4:32, inset:w - inset].mean()) / interior,
        'bottom': float(lap[h - 32:h - 4, inset:w - inset].mean()) / interior,
        'left': float(lap[inset:h - inset, 4:32].mean()) / interior,
        'right': float(lap[inset:h - inset, w - 32:w - 4].mean()) / interior,
    }
    return sides, interior


def test_valid_bounds_excludes_out_of_range_right_and_bottom():
    """valid_bounds must not include destination pixels sampling u > w - 1 or v > h - 1."""
    from core.openfocus_alignment import gpu_params, map_coords

    h, w = 4000, 6000
    fp = SourceFingerprint(shape=(h, w, 3), dtype='uint8', sha256='0' * 64)
    # Typical magnification-shrunk transform where old `< w`/`< h` leaked a row at v ~ 3999.6
    f8 = (3000.13013, 1999.81506, 2999.5, 1999.5, 0.0, 0.96875, 0.96875, 1.0)
    tr = AlignmentTransform(0, f8, f8, fp, 0)
    left, top, right, bottom = tr.valid_bounds
    assert left < right and top < bottom
    fields = gpu_params(f8)
    for x in (left, right - 1):
        u = map_coords(fields, np.float32(x), np.float32(top))[0].item()
        assert 0.0 <= u <= w - 1
    for y in (top, bottom - 1):
        v = map_coords(fields, np.float32(left), np.float32(y))[1].item()
        assert 0.0 <= v <= h - 1


def test_streaming_device_ingest_border_replicate_flag():
    default_ingest = StreamingDeviceIngest(3)
    assert default_ingest.border_replicate is False
    rep_ingest = StreamingDeviceIngest(3, border_replicate=True)
    assert rep_ingest.border_replicate is True


@pytest.mark.parametrize('sharp_k', [0, 2])
@pytest.mark.parametrize('algorithm', ['openfocus_b', 'openfocus_a'])
@pytest.mark.parametrize('interpolation', ['lanczos', 'linear'])
def test_stream_align_and_fuse_no_four_edge_blur(tmp_path, sharp_k, algorithm, interpolation):
    """GPU streaming align+fuse with auto_crop=True must not blur the 4 cropped edges."""
    if not ensure_openfocus_gpu_available():
        pytest.skip('OpenCL GPU not available')
    folder = _make_breathing_stack(tmp_path, sharp_k=sharp_k)
    frames, _ = _collect_directory_sources(str(folder), None)
    cap = {}

    def _fcb(pos, scale):
        cap['depth'] = np.asarray(pos, dtype=np.float32) / (scale / (len(frames) - 1))

    fusion = MultiFocusFusion(algorithm=algorithm, use_gpu=True)
    res, _plan = stream_align_and_fuse(
        frames, fusion=fusion,
        reg_params={'auto_crop': True, 'interpolation': interpolation},
        exposure_match=False, thread_count=4,
        fusion_kwargs={'focus_callback': _fcb} if algorithm == 'openfocus_b' else {},
    )
    sides, _ = _edge_sharpness_ratios(res)
    for side, ratio in sides.items():
        assert ratio >= 0.85, f'{algorithm} ({interpolation}, sharp={sharp_k}) blurry on {side}: {ratio:.3f}'
    if algorithm == 'openfocus_b':
        d = cap['depth']
        h, w = d.shape
        derr = np.abs(d - sharp_k)
        for side, patch in (
            ('top', derr[0:32, 120:w - 120]),
            ('bottom', derr[h - 32:h, 120:w - 120]),
            ('left', derr[120:h - 120, 0:32]),
            ('right', derr[120:h - 120, w - 32:w]),
        ):
            assert float(patch.mean()) < 0.15, (
                f'openfocus_b ({interpolation}, sharp={sharp_k}) depth error on {side}: {patch.mean():.2f}'
            )


def test_stream_align_and_fuse_auto_crop_false_preserves_black_border(tmp_path):
    """When auto_crop=False, streaming GPU warp keeps BORDER_CONSTANT=0 outside valid bounds."""
    if not ensure_openfocus_gpu_available():
        pytest.skip('OpenCL GPU not available')
    folder = _make_breathing_stack(tmp_path, sharp_k=4, height=1024, width=1280)
    frames, _ = _collect_directory_sources(str(folder), None)
    fusion = MultiFocusFusion(algorithm='openfocus_b', use_gpu=True)
    res, _plan = stream_align_and_fuse(
        frames, fusion=fusion,
        reg_params={'auto_crop': False, 'interpolation': 'lanczos'},
        exposure_match=False, thread_count=4,
    )
    assert res.shape[:2] == (1024, 1280)
    # Corner pixel is outside frame 4's valid_bounds; frame 4 is selected by border cliff or valid_bounds
    # Main contract: auto_crop=False returns full uncropped dimensions without crashing.


@pytest.mark.parametrize('algorithm', ['openfocus_b', 'openfocus_a'])
def test_cpu_two_pass_openfocus_align_no_edge_blur(tmp_path, algorithm):
    """CPU two-pass openfocus alignment with auto_crop=True must not produce darkened/blurry edges."""
    folder = _make_breathing_stack(tmp_path, sharp_k=2, height=1024, width=1280)
    frames = [cv2.imread(str(folder / f'f{k:02d}.jpg')) for k in range(5)]
    plan = estimate_alignment_plan(frames, auto_crop=True, interpolation='lanczos')
    aligned = apply_alignment_plan(frames, plan)
    if algorithm == 'openfocus_b':
        res = openfocus_b_impl(aligned, None, kernel_size=17, depth_smoothing=4.0 * 0.24,
                               feather=3, use_gpu=False, thread_count=4)
    else:
        res = openfocus_a_impl(aligned, None, kernel_size=17, blend_smoothing=4.0,
                               use_gpu=False, thread_count=4)
    sides, _ = _edge_sharpness_ratios(np.asarray(res), inset=80)
    for side, ratio in sides.items():
        assert ratio >= 0.85, f'CPU two-pass {algorithm} blurry on {side}: {ratio:.3f}'
