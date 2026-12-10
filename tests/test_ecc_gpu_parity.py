"""OpenCL ECC parity against the exact CPU solver on a deterministic stack."""
from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from core import _ecc_native as ecc_native


def _textured(h: int, w: int, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = (
        0.5
        + 0.2 * np.sin(xx * (2.0 * math.pi / 43.0)) * np.cos(yy * (2.0 * math.pi / 37.0))
        + 0.12 * np.cos((xx * 0.7 + yy * 1.2) * (2.0 * math.pi / 19.0))
    )
    base += 0.08 * rng.normal(0.0, 1.0, (h, w)).astype(np.float32)
    return np.clip(cv2.GaussianBlur(base, (0, 0), 1.4), 0.0, 1.0).astype(np.float32)


def _warp(w: int, h: int, index: int) -> np.ndarray:
    """A small, deterministic per-frame motion (translation + scale + perspective)."""
    cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
    a = 1.0 + 0.0012 * index
    tx, ty = 1.4 * index, -1.1 * index
    px, py = 2e-6 * index, -1.5e-6 * index
    mat = np.array([
        [a, -0.0004 * index, tx + cx - (a * cx - 0.0004 * index * cy)],
        [0.0004 * index, a, ty + cy - (0.0004 * index * cx + a * cy)],
        [px, py, 1.0],
    ], dtype=np.float64)
    return mat / mat[2, 2]


@pytest.fixture(scope="module")
def stack():
    h, w, frames = 480, 640, 6
    base = _textured(h, w)
    out = []
    for index in range(frames):
        # Vary focus as well as geometry so the stack is not a pure warp.
        sigma = 0.4 + 0.35 * index
        blurred = cv2.GaussianBlur(base, (0, 0), sigma)
        warped = cv2.warpPerspective(
            blurred, _warp(w, h, index), (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        out.append(warped.astype(np.float32))
    return out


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


def _psnr(reference: np.ndarray, test: np.ndarray, data_range: float) -> float:
    mse = float(np.mean((reference.astype(np.float64) - test.astype(np.float64)) ** 2))
    return 99.0 if mse <= 1e-12 else float(10.0 * np.log10(data_range ** 2 / mse))


@pytest.mark.parametrize("warm_start", [False, True], ids=["cold", "z-warm"])
def test_gpu_ecc_matches_cpu_on_six_frame_stack(stack, warm_start):
    from core import _native

    if not _native.native_available():
        pytest.skip("the native ECC solver is unavailable")
    if not _gpu_available():
        pytest.skip("OpenCL GPU is unavailable")
    from core._ecc_gpu import find_transform_ecc_homography_pyramids_gpu

    h, w = stack[0].shape
    cpu_chain = np.eye(3)
    gpu_chain = np.eye(3)
    previous = None
    for index in range(len(stack) - 1):
        tpl_pyr = ecc_native.build_ecc_pyramid(stack[index])
        src_pyr = ecc_native.build_ecc_pyramid(stack[index + 1])
        cpu_cc, cpu_w = ecc_native.find_transform_ecc_homography_pyramids(
            tpl_pyr, src_pyr, fast=False, use_gpu=False)
        assert cpu_cc is not None and cpu_w is not None

        warm = previous if warm_start else None
        gpu_cc, gpu_w = find_transform_ecc_homography_pyramids_gpu(
            tpl_pyr, src_pyr, W_coarsest_init=warm)
        assert gpu_cc is not None and gpu_w is not None

        assert abs(cpu_cc - gpu_cc) <= 1e-6, f"pair {index}: cc {cpu_cc} vs {gpu_cc}"
        corner = _corner_error(cpu_w, gpu_w, w, h)
        assert corner < 0.01, f"pair {index}: corner error {corner:.4f} px"
        cpu_chain = np.asarray(cpu_w, np.float64) @ cpu_chain
        gpu_chain = np.asarray(gpu_w, np.float64) @ gpu_chain
        previous = gpu_w

    # The rendered (registered) stack must satisfy the same fast-parity gates
    # used elsewhere: 8-bit PSNR >= 60 dB and P99.9(|diff|) <= 1.
    for frame in stack:
        cpu_out = cv2.warpPerspective(
            (frame * 255.0).astype(np.uint8), cpu_chain, (w, h),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        gpu_out = cv2.warpPerspective(
            (frame * 255.0).astype(np.uint8), gpu_chain, (w, h),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        assert _psnr(cpu_out, gpu_out, 255.0) >= 60.0
        diff = np.abs(cpu_out.astype(np.int16) - gpu_out.astype(np.int16))
        assert float(np.percentile(diff, 99.9)) <= 1.0
