"""Device-resident ECC preprocessing parity and cost.

The stage-1 kernels build the whole ECC pyramid on the GPU from the raw frame
(area resize + gray + normalization + mean, then Gaussian and the coarsening
pyramid).  These tests pin the pyramid against the CPU preprocess and the
device solver against the exact CPU solver, and record the 24 MP cost.
"""
from __future__ import annotations

import time

import cv2
import numpy as np
import pytest

from core import _ecc_native as ecc_native
from tests._support import opencl_gpu_has_exact_fp64


def _textured(h: int, w: int, seed: int = 7, channels: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = 0.5 + 0.25 * np.sin(xx / 23.0) * np.cos(yy / 17.0)
    base += 0.08 * rng.normal(0.0, 1.0, (h, w)).astype(np.float32)
    gray = np.clip(cv2.GaussianBlur(base, (0, 0), 1.4), 0.0, 1.0)
    if channels == 1:
        return np.clip(np.rint(gray * 255.0), 0, 255).astype(np.uint8)
    bgr = np.stack([gray, np.roll(gray, 3, axis=1), np.roll(gray, 2, axis=0)], axis=2)
    return np.ascontiguousarray(np.clip(np.rint(bgr * 255.0), 0, 255).astype(np.uint8))


def _warp(frame: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    return cv2.warpPerspective(frame, matrix, (w, h), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REFLECT)


def _cpu_preprocess(image: np.ndarray, target_w: int) -> list[np.ndarray]:
    h, w = image.shape[:2]
    scale = target_w / float(w) if w > target_w else 1.0
    pixels = image
    if scale < 1.0:
        pixels = cv2.resize(pixels, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    if pixels.ndim == 3 and pixels.shape[2] == 3:
        gray = cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY)
    else:
        gray = pixels[..., 0] if pixels.ndim == 3 else pixels
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    normalized = np.divide(blurred, 255.0, dtype=np.float32)
    return ecc_native.build_ecc_pyramid(normalized)


def _gpu_available() -> bool:
    try:
        from core._ecc_gpu import gpu_available
        return gpu_available()
    except Exception:
        return False


def _corner_error(first: np.ndarray, second: np.ndarray, w: int, h: int) -> float:
    corners = np.array(
        [[0.0, 0.0, 1.0], [w - 1.0, 0.0, 1.0], [w - 1.0, h - 1.0, 1.0], [0.0, h - 1.0, 1.0]],
        dtype=np.float64)
    pa = corners @ np.asarray(first, np.float64).T
    pb = corners @ np.asarray(second, np.float64).T
    pa, pb = pa[:, :2] / pa[:, 2:3], pb[:, :2] / pb[:, 2:3]
    return float(np.sqrt(np.sum((pa - pb) ** 2, axis=1)).max())


@pytest.fixture(scope="module")
def pair():
    h, w, target = 600, 800, 600
    tpl = _textured(h, w, seed=5)
    motion = np.array([[1.004, 0.0015, 3.2], [-0.0012, 0.9986, -2.4], [2e-6, -3e-6, 1.0]])
    src = _warp(tpl, motion)
    return tpl, src, target, w, h


@pytest.mark.skipif(not _gpu_available(), reason="OpenCL GPU is unavailable")
def test_stage1_pyramid_matches_cpu_preprocess(pair):
    from core._ecc_gpu import stage1_pyramid

    tpl, src, target, _, _ = pair
    for frame in (tpl, src):
        reference = _cpu_preprocess(frame, target)
        device = stage1_pyramid(frame, out_w=target, out_h=reference[0].shape[0])
        try:
            assert len(device) == len(reference)
            for level, expected in enumerate(reference):
                actual = device[level]
                assert actual.shape == expected.shape
                diff = np.abs(actual - expected)
                # Rounding-level agreement with the CPU pipeline: the pyramid
                # must carry the same image, not merely a similar one.
                assert diff.max() <= 2.0 / 255.0, f"level {level}: max {diff.max()}"
                assert diff.mean() <= 0.5 / 255.0, f"level {level}: mean {diff.mean()}"
        finally:
            device.close()


@pytest.mark.skipif(not _gpu_available(), reason="OpenCL GPU is unavailable")
def test_device_solve_matches_cpu_solver(pair):
    from core._ecc_gpu import find_transform_ecc_homography_device_gpu, stage1_pyramid

    tpl, src, target, w, h = pair
    tpl_pyr = _cpu_preprocess(tpl, target)
    src_pyr = _cpu_preprocess(src, target)
    cpu_cc, cpu_w = ecc_native.find_transform_ecc_homography_pyramids(tpl_pyr, src_pyr)
    assert cpu_cc is not None and cpu_w is not None

    tpl_dev = stage1_pyramid(tpl, out_w=target, out_h=tpl_pyr[0].shape[0])
    src_dev = stage1_pyramid(src, out_w=target, out_h=tpl_pyr[0].shape[0])
    try:
        gpu_cc, gpu_w = find_transform_ecc_homography_device_gpu(tpl_dev, src_dev)
    finally:
        tpl_dev.close()
        src_dev.close()
    assert gpu_cc is not None and gpu_w is not None
    assert abs(cpu_cc - gpu_cc) <= 1e-6, f"cc {cpu_cc} vs {gpu_cc}"
    assert _corner_error(cpu_w, gpu_w, w, h) < 0.01


@pytest.mark.skipif(not _gpu_available(), reason="OpenCL GPU is unavailable")
def test_registration_preprocess_uses_the_device_pyramid(pair):
    from core.registration import ImageRegistration, alignment_report

    tpl, src, _, _, _ = pair
    frames = [tpl, src, _warp(tpl, np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]]))]

    def run(use_gpu):
        report = []
        token = alignment_report.set(report)
        try:
            registration = ImageRegistration(method="ecc", downscale_width=400, use_gpu=use_gpu)
            try:
                registration.process(frames, output_path=None, thread_count=1)
            except RuntimeError:
                # The warp-application backend may need CuPy; the ECC transforms
                # are reported before that stage and are what we compare here.
                pass
        finally:
            alignment_report.reset(token)
        return [entry["transform"] for entry in report if "transform" in entry]

    cpu_transforms, gpu_transforms = run(False), run(True)
    assert cpu_transforms and len(cpu_transforms) == len(gpu_transforms)
    for cpu_w, gpu_w in zip(cpu_transforms, gpu_transforms):
        assert _corner_error(cpu_w, gpu_w, src.shape[1], src.shape[0]) < 0.05


@pytest.mark.skipif(not _gpu_available(), reason="OpenCL GPU is unavailable")
@pytest.mark.skipif(not opencl_gpu_has_exact_fp64(), reason="the device ECC solve needs an OpenCL GPU with fp64")
def test_24mp_ecc_prep_and_solve_cost():
    from core._ecc_gpu import find_transform_ecc_homography_device_gpu, stage1_pyramid

    h, w, target = 4000, 6000, 1000
    tpl = _textured(h, w, seed=9)
    src = np.ascontiguousarray(np.roll(tpl, 5, axis=1))
    tpl_dev = src_dev = None
    try:
        start = time.perf_counter()
        tpl_dev = stage1_pyramid(tpl, out_w=target, out_h=667)
        src_dev = stage1_pyramid(src, out_w=target, out_h=667)
        prep_ms = (time.perf_counter() - start) * 1e3
        start = time.perf_counter()
        cc, matrix = find_transform_ecc_homography_device_gpu(tpl_dev, src_dev)
        solve_ms = (time.perf_counter() - start) * 1e3
    finally:
        if tpl_dev is not None:
            tpl_dev.close()
        if src_dev is not None:
            src_dev.close()
    assert cc is not None and matrix is not None
    # Generous ceilings: they guard against losing the zero-roundtrip property
    # while staying far from shared-machine noise.  The measured 24 MP cost is
    # reported by -s and in the PR notes (target: prep + solve <= 120 ms).
    print(f"24 MP ECC: prep {prep_ms:.1f} ms + solve {solve_ms:.1f} ms = {prep_ms + solve_ms:.1f} ms")
    assert solve_ms < 1000.0
